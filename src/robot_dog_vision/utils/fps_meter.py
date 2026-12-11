import time
from collections import deque


class FPSMeter:
    def __init__(self, window_size: int = 30):
        if window_size <= 0:
            raise ValueError("window_size must be positive")

        self._durations = deque(maxlen=window_size)
        self._started_at = 0.0
        self.latency_ms = 0.0

    def __enter__(self):
        self._started_at = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        duration = time.perf_counter() - self._started_at
        self.latency_ms = duration * 1000
        self._durations.append(duration)

    @property
    def fps(self) -> float:
        total = sum(self._durations)
        return len(self._durations) / total if total > 0 else 0.0
