"""Label normalization and helmet-to-person compliance association engine."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Sequence, Tuple

from backend.compliance.debouncer import ViolationDebouncer
from backend.compliance.geometry import (
    Box,
    Point,
    compute_iou,
    containment_ratio,
    head_region_box,
    matching_zones,
)

CanonicalLabel = Literal["helmet", "no_helmet", "person", "unknown"]

_NO_HELMET_PATTERNS = (
    "no_helmet",
    "no-helmet",
    "nohelmet",
    "without_helmet",
    "without-helmet",
    "withouthelmet",
    "no_hardhat",
    "no-hardhat",
    "nohardhat",
    "unhelmeted",
    "bare_head",
    "barehead",
    "bare_face",
    "face",
    "head",
)

_HELMET_PATTERNS = (
    "motorcycle-helmet",
    "motorcycle_helmet",
    "motorcyclehelmet",
    "safety-helmet",
    "safety_helmet",
    "safetyhelmet",
    "hard-hat",
    "hard_hat",
    "hardhat",
    "with_helmet",
    "with-helmet",
    "helmet",
)

_PERSON_PATTERNS = ("person", "rider", "cyclist", "motorcyclist", "worker", "pedestrian")


def normalize_label(raw_label: str) -> CanonicalLabel:
    """Map dataset-specific class names to canonical compliance labels.

    Fixes the original repo bug where `motorcycle-helmets` failed equality
    against `"helmet"` and triggered continuous false alarms.
    """
    cleaned = re.sub(r"\s+", "_", raw_label.strip().lower())
    # Check negative helmet patterns BEFORE positive ones so "no-helmet" never maps to "helmet".
    for token in _NO_HELMET_PATTERNS:
        if token in cleaned:
            return "no_helmet"
    for token in _HELMET_PATTERNS:
        if token in cleaned:
            return "helmet"
    for token in _PERSON_PATTERNS:
        if token in cleaned:
            return "person"
    return "unknown"


@dataclass
class RawDetection:
    """Detector output prior to tracking and compliance evaluation."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    raw_label: str
    track_id: Optional[int] = None

    @property
    def box(self) -> Box:
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def label(self) -> CanonicalLabel:
        return normalize_label(self.raw_label)


@dataclass
class EvaluatedDetection:
    """Detection enriched with canonical label, ROI membership, and compliance state."""

    track_id: Optional[int]
    x1: float
    y1: float
    x2: float
    y2: float
    label: CanonicalLabel
    raw_label: str
    confidence: float
    in_zone: bool
    zone_names: List[str] = field(default_factory=list)
    compliance_status: Optional[str] = None
    associated_helmet_conf: Optional[float] = None
    consecutive_violations: int = 0


@dataclass
class ComplianceEvent:
    """Violation event emitted when temporal debouncing confirms a breach."""

    track_id: Optional[int]
    zone_name: str
    severity: Literal["high", "medium", "low"]
    confidence: float
    bbox: Box
    consecutive_frames: int


@dataclass
class ComplianceEvaluationResult:
    """Full frame-level evaluation summary."""

    detections: List[EvaluatedDetection]
    events: List[ComplianceEvent]
    helmet_count: int
    no_helmet_count: int
    person_count: int
    compliant_count: int
    pending_violations: int
    confirmed_violations: int
    compliance_rate: Optional[float]
    frame_status: str
    alert_active: bool


def infer_model_mode(class_names: Dict[int, str], requested_mode: str = "auto") -> str:
    """Determine operating compliance mode from available model classes.

    - `multi_class`: Model emits both `helmet` and `no_helmet` classes directly.
    - `dual_stage`: Model emits both `person` and `helmet` (spatial head association).
    - `helmet_only`: Model emits only helmet class (cannot prove absence without a person detector).
    """
    if requested_mode in {"multi_class", "dual_stage", "helmet_only"}:
        return requested_mode

    canonical = {normalize_label(name) for name in class_names.values()}
    if "helmet" in canonical and "no_helmet" in canonical:
        return "multi_class"
    if "person" in canonical and "helmet" in canonical:
        return "dual_stage"
    return "helmet_only"


def associate_helmet_to_person(
    person_box: Box,
    helmets: Sequence[RawDetection],
    min_containment: float = 0.35,
    min_iou: float = 0.08,
) -> Optional[RawDetection]:
    """Match the best candidate helmet to a person's upper head region."""
    head_box = head_region_box(person_box)
    best_det: Optional[RawDetection] = None
    best_score = 0.0

    for helmet in helmets:
        cont = containment_ratio(helmet.box, head_box)
        iou = compute_iou(helmet.box, head_box)
        if cont < min_containment and iou < min_iou:
            continue
        score = cont * 0.65 + iou * 0.35 + helmet.confidence * 0.1
        if score > best_score:
            best_score = score
            best_det = helmet

    return best_det


class ComplianceEngine:
    """Evaluates tracked detections against ROI zones and temporal rules."""

    def __init__(self, debouncer: Optional[ViolationDebouncer] = None) -> None:
        self.debouncer = debouncer or ViolationDebouncer()

    def evaluate(
        self,
        detections: Sequence[RawDetection],
        image_width: int,
        image_height: int,
        model_mode: str,
        zones: Optional[Sequence[Tuple[str, Sequence[Point], bool, str]]] = None,
        now: Optional[float] = None,
    ) -> ComplianceEvaluationResult:
        """Produce per-object compliance statuses, frame KPIs, and new incidents."""
        zone_defs = list(zones) if zones else []
        zone_geom = [(name, pts, enabled) for name, pts, enabled, _ in zone_defs]
        zone_severity = {name: sev for name, _, _, sev in zone_defs}

        evaluated: List[EvaluatedDetection] = []
        events: List[ComplianceEvent] = []

        helmets = [d for d in detections if d.label == "helmet"]
        no_helmets = [d for d in detections if d.label == "no_helmet"]
        persons = [d for d in detections if d.label == "person"]

        helmet_count = len(helmets)
        no_helmet_count = len(no_helmets)
        person_count = len(persons)
        compliant_count = 0
        pending_count = 0
        confirmed_count = 0

        # Track whether any monitored subject triggered a violation in this frame.
        def _record_subject(
            det: RawDetection,
            is_violation: bool,
            in_zone: bool,
            z_names: List[str],
            matched_helmet_conf: Optional[float] = None,
        ) -> EvaluatedDetection:
            nonlocal compliant_count, pending_count, confirmed_count

            status = "compliant"
            consecutive = 0

            if in_zone:
                tid = det.track_id if det.track_id is not None else -1
                if tid >= 0:
                    decision = self.debouncer.update(tid, is_violation_frame=is_violation, now=now)
                    status = decision.status
                    consecutive = decision.consecutive_violations
                    if decision.should_emit_incident:
                        primary_zone = z_names[0] if z_names else "full_frame"
                        sev_raw = zone_severity.get(primary_zone, "high")
                        sev: Literal["high", "medium", "low"] = (
                            sev_raw if sev_raw in {"high", "medium", "low"} else "high"
                        )
                        events.append(
                            ComplianceEvent(
                                track_id=det.track_id,
                                zone_name=primary_zone,
                                severity=sev,
                                confidence=det.confidence,
                                bbox=det.box,
                                consecutive_frames=decision.consecutive_violations,
                            )
                        )
                else:
                    status = "pending_violation" if is_violation else "compliant"
                    consecutive = 1 if is_violation else 0

                if status == "violation":
                    confirmed_count += 1
                elif status == "pending_violation":
                    pending_count += 1
                else:
                    compliant_count += 1
            else:
                status = "compliant"

            return EvaluatedDetection(
                track_id=det.track_id,
                x1=det.x1,
                y1=det.y1,
                x2=det.x2,
                y2=det.y2,
                label=det.label,
                raw_label=det.raw_label,
                confidence=det.confidence,
                in_zone=in_zone,
                zone_names=z_names,
                compliance_status=status,
                associated_helmet_conf=matched_helmet_conf,
                consecutive_violations=consecutive,
            )

        if model_mode == "dual_stage" and persons:
            for person in persons:
                in_zone, z_names = matching_zones(person.box, zone_geom, image_width, image_height)
                matched = associate_helmet_to_person(person.box, helmets)
                evaluated.append(
                    _record_subject(
                        person,
                        is_violation=(matched is None),
                        in_zone=in_zone,
                        z_names=z_names,
                        matched_helmet_conf=matched.confidence if matched else None,
                    )
                )
            # Keep helmet boxes visible for UI overlay without double-counting violations.
            for helmet in helmets:
                in_zone, z_names = matching_zones(helmet.box, zone_geom, image_width, image_height)
                evaluated.append(
                    EvaluatedDetection(
                        track_id=helmet.track_id,
                        x1=helmet.x1,
                        y1=helmet.y1,
                        x2=helmet.x2,
                        y2=helmet.y2,
                        label="helmet",
                        raw_label=helmet.raw_label,
                        confidence=helmet.confidence,
                        in_zone=in_zone,
                        zone_names=z_names,
                        compliance_status="compliant",
                    )
                )
        elif model_mode == "multi_class":
            for det in detections:
                in_zone, z_names = matching_zones(det.box, zone_geom, image_width, image_height)
                if det.label == "no_helmet":
                    evaluated.append(_record_subject(det, True, in_zone, z_names))
                elif det.label == "helmet":
                    evaluated.append(_record_subject(det, False, in_zone, z_names))
                else:
                    evaluated.append(
                        EvaluatedDetection(
                            track_id=det.track_id,
                            x1=det.x1,
                            y1=det.y1,
                            x2=det.x2,
                            y2=det.y2,
                            label=det.label,
                            raw_label=det.raw_label,
                            confidence=det.confidence,
                            in_zone=in_zone,
                            zone_names=z_names,
                        )
                    )
        else:
            # `helmet_only` mode: honestly report detected helmets WITHOUT fabricating
            # false "no helmet" violations on empty frames.
            for det in detections:
                in_zone, z_names = matching_zones(det.box, zone_geom, image_width, image_height)
                is_helmet = det.label == "helmet"
                if is_helmet and in_zone:
                    compliant_count += 1
                evaluated.append(
                    EvaluatedDetection(
                        track_id=det.track_id,
                        x1=det.x1,
                        y1=det.y1,
                        x2=det.x2,
                        y2=det.y2,
                        label=det.label,
                        raw_label=det.raw_label,
                        confidence=det.confidence,
                        in_zone=in_zone,
                        zone_names=z_names,
                        compliance_status="compliant" if is_helmet else None,
                    )
                )

        # Prune stale debouncer states.
        active_ids = [d.track_id for d in detections if d.track_id is not None]
        self.debouncer.prune_stale(active_ids, now=now)

        # Compute frame-level compliance rate and banner status.
        total_subjects = compliant_count + pending_count + confirmed_count
        if model_mode == "helmet_only":
            compliance_rate = 100.0 if compliant_count > 0 else None
            frame_status = "helmet_only" if compliant_count > 0 else "no_person"
            alert_active = False
        elif total_subjects == 0:
            compliance_rate = None
            frame_status = "no_person"
            alert_active = False
        else:
            compliance_rate = round((compliant_count / total_subjects) * 100.0, 2)
            if confirmed_count > 0:
                frame_status = "violation"
                alert_active = True
            elif pending_count > 0:
                frame_status = "pending_violation"
                alert_active = False
            else:
                frame_status = "compliant"
                alert_active = False

        return ComplianceEvaluationResult(
            detections=evaluated,
            events=events,
            helmet_count=helmet_count,
            no_helmet_count=no_helmet_count,
            person_count=person_count,
            compliant_count=compliant_count,
            pending_violations=pending_count,
            confirmed_violations=confirmed_count,
            compliance_rate=compliance_rate,
            frame_status=frame_status,
            alert_active=alert_active,
        )
