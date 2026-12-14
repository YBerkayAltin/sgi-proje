from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class FrameMetrics:
    capture_ms: float
    comparison_ms: float
    total_ms: float
    fps: float | None
    region_count: int
    changed_ratio: float


class FpsMeter:
    def __init__(self, max_gap: float = 1) -> None:
        self.frame_times: deque[float] = deque(maxlen=31)
        self.count = 0
        self.max_gap = max_gap

    def measure(self, now: float) -> float | None:
        self.count += 1
        if self.frame_times and now - self.frame_times[-1] > self.max_gap:
            self.frame_times.clear()
        self.frame_times.append(now)
        return self.rate(now)

    def rate(self, now: float) -> float | None:
        if not self.frame_times:
            return None
        if now - self.frame_times[-1] > self.max_gap:
            return 0.0
        elapsed = self.frame_times[-1] - self.frame_times[0]
        return (len(self.frame_times) - 1) / elapsed if elapsed > 0 else None
