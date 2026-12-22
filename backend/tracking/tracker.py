"""ByteTrack-inspired two-stage multi-object tracker using IoU + Kalman prediction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

from backend.compliance.engine import RawDetection
from backend.compliance.geometry import Box, compute_iou
from backend.tracking.kalman import BoxKalmanFilter


@dataclass
class Track:
    """Active object track across video frames."""

    track_id: int
    kf: BoxKalmanFilter
    confidence: float
    class_id: int
    raw_label: str
    canonical_label: str
    hits: int = 1
    age: int = 0
    time_since_update: int = 0

    @property
    def box(self) -> Box:
        return self.kf.current_box()

    def predict(self) -> Box:
        self.age += 1
        self.time_since_update += 1
        return self.kf.predict()

    def update(self, det: RawDetection) -> None:
        self.kf.update(det.box)
        self.confidence = det.confidence
        self.class_id = det.class_id
        self.raw_label = det.raw_label
        self.canonical_label = det.label
        self.hits += 1
        self.time_since_update = 0


def _greedy_iou_match(
    tracks: Sequence[Track],
    detections: Sequence[RawDetection],
    iou_threshold: float,
    require_same_class: bool = True,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Match tracks and detections by descending IoU score."""
    if not tracks or not detections:
        return [], list(range(len(tracks))), list(range(len(detections)))

    candidates: List[Tuple[float, int, int]] = []
    for t_idx, track in enumerate(tracks):
        t_box = track.box
        for d_idx, det in enumerate(detections):
            if require_same_class and track.canonical_label != det.label:
                continue
            iou = compute_iou(t_box, det.box)
            if iou >= iou_threshold:
                candidates.append((iou, t_idx, d_idx))

    candidates.sort(key=lambda item: item[0], reverse=True)

    matched_tracks = set()
    matched_dets = set()
    matches: List[Tuple[int, int]] = []
    for _, t_idx, d_idx in candidates:
        if t_idx in matched_tracks or d_idx in matched_dets:
            continue
        matched_tracks.add(t_idx)
        matched_dets.add(d_idx)
        matches.append((t_idx, d_idx))

    unmatched_tracks = [i for i in range(len(tracks)) if i not in matched_tracks]
    unmatched_dets = [i for i in range(len(detections)) if i not in matched_dets]
    return matches, unmatched_tracks, unmatched_dets


class ByteStyleTracker:
    """Two-stage association tracker maintaining persistent IDs across frames.

    Stage 1 matches existing tracks against high-confidence detections.
    Stage 2 recovers temporarily occluded tracks using low-confidence detections
    before initializing new tracks only from unmatched high-confidence boxes.
    """

    def __init__(
        self,
        high_thresh: float = 0.50,
        low_thresh: float = 0.15,
        match_iou: float = 0.25,
        max_age: int = 15,
        min_hits: int = 1,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.match_iou = match_iou
        self.max_age = max(1, max_age)
        self.min_hits = max(1, min_hits)
        self._next_id = 1
        self._tracks: List[Track] = []

    @property
    def active_count(self) -> int:
        return sum(1 for t in self._tracks if t.time_since_update == 0)

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def update(self, detections: Sequence[RawDetection]) -> List[RawDetection]:
        """Advance tracker with frame detections and attach stable `track_id`s."""
        for track in self._tracks:
            track.predict()

        high_dets = [d for d in detections if d.confidence >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.confidence < self.high_thresh]

        # Stage 1: match active tracks with high-confidence detections.
        matches_1, unmatched_track_idx, unmatched_high_idx = _greedy_iou_match(
            self._tracks,
            high_dets,
            iou_threshold=self.match_iou,
            require_same_class=True,
        )
        matched_outputs: List[RawDetection] = []

        for t_idx, d_idx in matches_1:
            track = self._tracks[t_idx]
            det = high_dets[d_idx]
            track.update(det)
            box = track.box
            matched_outputs.append(
                RawDetection(
                    x1=box[0],
                    y1=box[1],
                    x2=box[2],
                    y2=box[3],
                    confidence=det.confidence,
                    class_id=det.class_id,
                    raw_label=det.raw_label,
                    track_id=track.track_id,
                )
            )

        # Stage 2: recover remaining tracks with low-confidence detections.
        remaining_tracks = [self._tracks[i] for i in unmatched_track_idx]
        matches_2, still_unmatched_rel, _ = _greedy_iou_match(
            remaining_tracks,
            low_dets,
            iou_threshold=max(0.15, self.match_iou - 0.05),
            require_same_class=True,
        )
        for rel_t_idx, d_idx in matches_2:
            track = remaining_tracks[rel_t_idx]
            det = low_dets[d_idx]
            track.update(det)
            box = track.box
            matched_outputs.append(
                RawDetection(
                    x1=box[0],
                    y1=box[1],
                    x2=box[2],
                    y2=box[3],
                    confidence=det.confidence,
                    class_id=det.class_id,
                    raw_label=det.raw_label,
                    track_id=track.track_id,
                )
            )

        # Create new tracks from unmatched high-confidence detections.
        for d_idx in unmatched_high_idx:
            det = high_dets[d_idx]
            track = Track(
                track_id=self._next_id,
                kf=BoxKalmanFilter.from_box(det.box),
                confidence=det.confidence,
                class_id=det.class_id,
                raw_label=det.raw_label,
                canonical_label=det.label,
            )
            self._next_id += 1
            self._tracks.append(track)
            if track.hits >= self.min_hits:
                matched_outputs.append(
                    RawDetection(
                        x1=det.x1,
                        y1=det.y1,
                        x2=det.x2,
                        y2=det.y2,
                        confidence=det.confidence,
                        class_id=det.class_id,
                        raw_label=det.raw_label,
                        track_id=track.track_id,
                    )
                )

        # Also emit any below-min-hits matched outputs? Already emitted above.
        # Prune expired tracks.
        self._tracks = [t for t in self._tracks if t.time_since_update <= self.max_age]
        return matched_outputs
