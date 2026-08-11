"""Fixed-capacity circular buffer holding the most recent PPG window."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray


class RingBuffer:
    """Circular sample buffer bounded by a wall-clock window.

    Capacity is derived from ``window_seconds * sample_rate_hz`` so memory stays
    constant regardless of how long a scan runs.
    """

    def __init__(self, window_seconds: float, sample_rate_hz: float) -> None:
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        if sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive")
        self.window_seconds = window_seconds
        self.sample_rate_hz = sample_rate_hz
        self.capacity = max(1, int(round(window_seconds * sample_rate_hz)))
        self._samples: deque[float] = deque(maxlen=self.capacity)
        self._total_written = 0

    def __len__(self) -> int:
        return len(self._samples)

    @property
    def total_written(self) -> int:
        """Number of samples ever pushed, including those already evicted."""
        return self._total_written

    @property
    def is_full(self) -> bool:
        return len(self._samples) == self.capacity

    @property
    def duration_seconds(self) -> float:
        return len(self._samples) / self.sample_rate_hz

    def extend(self, samples: Iterable[float]) -> None:
        for sample in samples:
            self._samples.append(float(sample))
            self._total_written += 1

    def append(self, sample: float) -> None:
        self.extend((sample,))

    def snapshot(self) -> NDArray[np.float64]:
        """Copy the current window, oldest sample first."""
        return np.fromiter(self._samples, dtype=float, count=len(self._samples))

    def clear(self) -> None:
        self._samples.clear()
