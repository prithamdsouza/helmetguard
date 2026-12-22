"""Thread-safe runtime metrics with sliding-window latency percentiles and FPS."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Deque, Dict


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    low = int(rank)
    high = min(low + 1, len(sorted_vals) - 1)
    frac = rank - low
    return sorted_vals[low] + frac * (sorted_vals[high] - sorted_vals[low])


class MetricsRegistry:
    """Tracks inference performance, frame drops, and compliance counters."""

    def __init__(self, latency_window: int = 300, fps_window_seconds: float = 5.0) -> None:
        self._lock = threading.Lock()
        self._start_time = time.monotonic()
        self._latencies_ms: Deque[float] = deque(maxlen=max(10, latency_window))
        self._frame_timestamps: Deque[float] = deque(maxlen=600)
        self._fps_window = max(0.5, fps_window_seconds)

        self.total_frames = 0
        self.dropped_frames = 0
        self.total_detections = 0
        self.total_violations_confirmed = 0
        self.active_tracks = 0

    def record_frame(
        self,
        latency_ms: float,
        detections_count: int,
        new_violations: int,
        active_tracks: int,
    ) -> None:
        now = time.monotonic()
        with self._lock:
            self.total_frames += 1
            self.total_detections += detections_count
            self.total_violations_confirmed += new_violations
            self.active_tracks = active_tracks
            self._latencies_ms.append(float(latency_ms))
            self._frame_timestamps.append(now)
            cutoff = now - self._fps_window
            while self._frame_timestamps and self._frame_timestamps[0] < cutoff:
                self._frame_timestamps.popleft()

    def record_drop(self) -> None:
        with self._lock:
            self.dropped_frames += 1

    def snapshot(self) -> Dict[str, float | int]:
        now = time.monotonic()
        with self._lock:
            uptime = max(0.0, now - self._start_time)
            vals = sorted(self._latencies_ms)
            cutoff = now - self._fps_window
            recent = [t for t in self._frame_timestamps if t >= cutoff]
            if len(recent) >= 2:
                span = max(1e-3, recent[-1] - recent[0])
                fps = (len(recent) - 1) / span
            elif len(recent) == 1:
                fps = 1.0 / max(0.1, now - recent[0])
            else:
                fps = 0.0

            mean_ms = sum(vals) / len(vals) if vals else 0.0
            return {
                "uptime_seconds": round(uptime, 2),
                "total_frames": self.total_frames,
                "dropped_frames": self.dropped_frames,
                "total_detections": self.total_detections,
                "total_violations_confirmed": self.total_violations_confirmed,
                "active_tracks": self.active_tracks,
                "current_fps": round(fps, 2),
                "latency_p50_ms": round(_percentile(vals, 50.0), 2),
                "latency_p95_ms": round(_percentile(vals, 95.0), 2),
                "latency_p99_ms": round(_percentile(vals, 99.0), 2),
                "latency_mean_ms": round(mean_ms, 2),
            }

    def render_prometheus(self, backend_name: str) -> str:
        """Render metrics in Prometheus text exposition format."""
        s = self.snapshot()
        lines = [
            "# HELP helmetguard_frames_total Total processed video/image frames.",
            "# TYPE helmetguard_frames_total counter",
            f'helmetguard_frames_total{{backend="{backend_name}"}} {s["total_frames"]}',
            "# HELP helmetguard_frames_dropped_total Frames dropped due to backpressure.",
            "# TYPE helmetguard_frames_dropped_total counter",
            f'helmetguard_frames_dropped_total{{backend="{backend_name}"}} {s["dropped_frames"]}',
            "# HELP helmetguard_detections_total Cumulative object detections emitted.",
            "# TYPE helmetguard_detections_total counter",
            f'helmetguard_detections_total{{backend="{backend_name}"}} {s["total_detections"]}',
            "# HELP helmetguard_violations_confirmed_total Confirmed debounced safety violations.",
            "# TYPE helmetguard_violations_confirmed_total counter",
            f'helmetguard_violations_confirmed_total{{backend="{backend_name}"}} {s["total_violations_confirmed"]}',
            "# HELP helmetguard_active_tracks Currently active tracked subjects.",
            "# TYPE helmetguard_active_tracks gauge",
            f'helmetguard_active_tracks{{backend="{backend_name}"}} {s["active_tracks"]}',
            "# HELP helmetguard_fps Rolling processing throughput in frames per second.",
            "# TYPE helmetguard_fps gauge",
            f'helmetguard_fps{{backend="{backend_name}"}} {s["current_fps"]}',
            "# HELP helmetguard_latency_ms Sliding-window end-to-end latency in milliseconds.",
            "# TYPE helmetguard_latency_ms gauge",
            f'helmetguard_latency_ms{{backend="{backend_name}",quantile="0.50"}} {s["latency_p50_ms"]}',
            f'helmetguard_latency_ms{{backend="{backend_name}",quantile="0.95"}} {s["latency_p95_ms"]}',
            f'helmetguard_latency_ms{{backend="{backend_name}",quantile="0.99"}} {s["latency_p99_ms"]}',
            f'helmetguard_latency_ms{{backend="{backend_name}",quantile="mean"}} {s["latency_mean_ms"]}',
            "# HELP helmetguard_uptime_seconds Service uptime in seconds.",
            "# TYPE helmetguard_uptime_seconds gauge",
            f'helmetguard_uptime_seconds {s["uptime_seconds"]}',
        ]
        return "\n".join(lines) + "\n"
