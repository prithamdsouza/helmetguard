"""Temporal hysteresis debouncer to prevent single-frame safety alert flicker."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class TrackComplianceState:
    """Per-track temporal state for violation confirmation and alert cooldown."""

    track_id: int
    consecutive_violations: int = 0
    consecutive_compliant: int = 0
    confirmed_violation: bool = False
    last_incident_ts: float = 0.0
    last_seen_ts: float = field(default_factory=time.monotonic)


@dataclass
class DebounceDecision:
    """Result of updating a track's temporal compliance state."""

    track_id: int
    status: str  # "compliant" | "pending_violation" | "violation"
    consecutive_violations: int
    should_emit_incident: bool


class ViolationDebouncer:
    """State machine requiring N consecutive frames to confirm or clear a violation.

    Also enforces a per-track cooldown so an active unhelmeted rider does not
    flood the incident database on every processed frame.
    """

    def __init__(
        self,
        confirm_frames: int = 4,
        clear_frames: int = 3,
        cooldown_seconds: float = 15.0,
        stale_seconds: float = 30.0,
    ) -> None:
        self.confirm_frames = max(1, confirm_frames)
        self.clear_frames = max(1, clear_frames)
        self.cooldown_seconds = max(0.0, cooldown_seconds)
        self.stale_seconds = max(1.0, stale_seconds)
        self._states: Dict[int, TrackComplianceState] = {}

    def update(
        self,
        track_id: int,
        is_violation_frame: bool,
        now: Optional[float] = None,
    ) -> DebounceDecision:
        """Advance state for `track_id` based on current frame's violation flag."""
        ts = time.monotonic() if now is None else now
        state = self._states.get(track_id)
        if state is None:
            state = TrackComplianceState(track_id=track_id, last_seen_ts=ts)
            self._states[track_id] = state
        else:
            state.last_seen_ts = ts

        should_emit = False

        if is_violation_frame:
            state.consecutive_violations += 1
            state.consecutive_compliant = 0

            if state.consecutive_violations >= self.confirm_frames:
                newly_confirmed = not state.confirmed_violation
                state.confirmed_violation = True
                cooldown_elapsed = (
                    state.last_incident_ts == 0.0
                    or (ts - state.last_incident_ts) >= self.cooldown_seconds
                )
                if newly_confirmed or cooldown_elapsed:
                    should_emit = True
                    state.last_incident_ts = ts
                status = "violation"
            else:
                status = "pending_violation"
        else:
            state.consecutive_compliant += 1
            state.consecutive_violations = 0
            if state.confirmed_violation and state.consecutive_compliant >= self.clear_frames:
                state.confirmed_violation = False
            status = "violation" if state.confirmed_violation else "compliant"

        return DebounceDecision(
            track_id=track_id,
            status=status,
            consecutive_violations=state.consecutive_violations,
            should_emit_incident=should_emit,
        )

    def prune_stale(self, active_track_ids: Optional[List[int]] = None, now: Optional[float] = None) -> int:
        """Remove inactive track states to keep memory bounded."""
        ts = time.monotonic() if now is None else now
        active_set = set(active_track_ids) if active_track_ids is not None else None
        to_remove = [
            tid
            for tid, state in self._states.items()
            if (ts - state.last_seen_ts) > self.stale_seconds
            and (active_set is None or tid not in active_set)
        ]
        for tid in to_remove:
            del self._states[tid]
        return len(to_remove)

    def reset(self) -> None:
        """Clear all tracked temporal states."""
        self._states.clear()

    def stats(self) -> Tuple[int, int]:
        """Return (tracked_states_count, currently_confirmed_violations)."""
        confirmed = sum(1 for s in self._states.values() if s.confirmed_violation)
        return len(self._states), confirmed
