"""Lightweight constant-velocity bounding-box filter for multi-object tracking.

Uses a decoupled alpha-beta (steady-state Kalman) filter on box center (cx, cy),
width (w), and height (h) with velocity damping so tracks glide cleanly through
brief occlusions without requiring matrix libraries.
"""

from __future__ import annotations

from dataclasses import dataclass

from backend.compliance.geometry import Box


def box_to_cxywh(box: Box) -> tuple[float, float, float, float]:
    """Convert (x1, y1, x2, y2) box to (cx, cy, w, h)."""
    w = max(1.0, box[2] - box[0])
    h = max(1.0, box[3] - box[1])
    cx = box[0] + w * 0.5
    cy = box[1] + h * 0.5
    return cx, cy, w, h


def cxywh_to_box(cx: float, cy: float, w: float, h: float) -> Box:
    """Convert (cx, cy, w, h) back to (x1, y1, x2, y2)."""
    half_w = max(0.5, w * 0.5)
    half_h = max(0.5, h * 0.5)
    return (cx - half_w, cy - half_h, cx + half_w, cy + half_h)


@dataclass
class BoxKalmanFilter:
    """Steady-state alpha-beta Kalman filter tracking position, scale, and velocity."""

    cx: float
    cy: float
    w: float
    h: float
    vx: float = 0.0
    vy: float = 0.0
    vw: float = 0.0
    vh: float = 0.0
    alpha: float = 0.65
    beta: float = 0.25
    velocity_damping: float = 0.85

    @classmethod
    def from_box(cls, box: Box) -> "BoxKalmanFilter":
        cx, cy, w, h = box_to_cxywh(box)
        return cls(cx=cx, cy=cy, w=w, h=h)

    def predict(self, dt: float = 1.0) -> Box:
        """Advance state estimate by one step and return predicted box."""
        self.cx += self.vx * dt
        self.cy += self.vy * dt
        self.w = max(1.0, self.w + self.vw * dt)
        self.h = max(1.0, self.h + self.vh * dt)
        # Dampen velocity slightly to prevent runaway drift during occlusions.
        self.vx *= self.velocity_damping
        self.vy *= self.velocity_damping
        self.vw *= self.velocity_damping
        self.vh *= self.velocity_damping
        return self.current_box()

    def update(self, box: Box, dt: float = 1.0) -> Box:
        """Incorporate a matched detection measurement and return filtered box."""
        mcx, mcy, mw, mh = box_to_cxywh(box)
        safe_dt = max(1e-3, dt)

        rx = mcx - self.cx
        ry = mcy - self.cy
        rw = mw - self.w
        rh = mh - self.h

        self.cx += self.alpha * rx
        self.cy += self.alpha * ry
        self.w = max(1.0, self.w + self.alpha * rw)
        self.h = max(1.0, self.h + self.alpha * rh)

        self.vx += (self.beta / safe_dt) * rx
        self.vy += (self.beta / safe_dt) * ry
        self.vw += (self.beta / safe_dt) * rw
        self.vh += (self.beta / safe_dt) * rh

        return self.current_box()

    def current_box(self) -> Box:
        """Return the current estimated (x1, y1, x2, y2) bounding box."""
        return cxywh_to_box(self.cx, self.cy, self.w, self.h)
