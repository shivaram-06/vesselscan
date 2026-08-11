"""Second-derivative PPG (SDPPG) wave extraction.

Each cardiac cycle of the second derivative contains five landmarks, ``a``-``e``.
Their amplitudes relative to ``a`` are the established surrogates for arterial
stiffness (``b/a``) and for the loss of the reflected wave associated with
arterial blockage (``d/a``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import signal

_MIN_BEAT_INTERVAL_S = 0.4
_SMOOTHING_WINDOW_S = 0.03


@dataclass(frozen=True)
class BeatWaves:
    """Landmark amplitudes of one cardiac cycle of the second derivative."""

    a: float
    b: float
    c: float
    d: float
    e: float

    @property
    def b_over_a(self) -> float:
        return self.b / self.a

    @property
    def c_over_a(self) -> float:
        return self.c / self.a

    @property
    def d_over_a(self) -> float:
        return self.d / self.a

    @property
    def e_over_a(self) -> float:
        return self.e / self.a

    @property
    def aging_index(self) -> float:
        """``(b - c - d - e) / a`` — Takazawa's vascular aging index."""
        return (self.b - self.c - self.d - self.e) / self.a


@dataclass(frozen=True)
class SdppgFeatures:
    """Beat-averaged SDPPG features for a whole scan window."""

    heart_rate_bpm: float
    beat_count: int
    b_over_a: float
    c_over_a: float
    d_over_a: float
    e_over_a: float
    aging_index: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "heart_rate_bpm": round(self.heart_rate_bpm, 1),
            "beat_count": self.beat_count,
            "b_over_a": round(self.b_over_a, 4),
            "c_over_a": round(self.c_over_a, 4),
            "d_over_a": round(self.d_over_a, 4),
            "e_over_a": round(self.e_over_a, 4),
            "aging_index": round(self.aging_index, 4),
        }


class WaveExtractionError(RuntimeError):
    """Raised when no usable cardiac cycle can be located in a window."""


def second_derivative(samples: NDArray[np.float64], sample_rate_hz: float) -> NDArray[np.float64]:
    """Smoothed second derivative of the conditioned pulse wave.

    A Savitzky-Golay filter differentiates and smooths in one pass, which keeps
    the small ``c``-``e`` inflections from being buried in differentiation noise.
    """
    window = int(round(_SMOOTHING_WINDOW_S * sample_rate_hz)) | 1
    window = max(window, 5)
    if samples.size <= window:
        raise WaveExtractionError("window too short for second derivative")
    return np.asarray(
        signal.savgol_filter(
            samples, window_length=window, polyorder=3, deriv=2, delta=1.0 / sample_rate_hz
        ),
        dtype=float,
    )


def detect_beats(sdppg: NDArray[np.float64], sample_rate_hz: float) -> NDArray[np.intp]:
    """Locate the ``a`` peak of each cardiac cycle in the second derivative."""
    distance = max(1, int(round(_MIN_BEAT_INTERVAL_S * sample_rate_hz)))
    height = float(np.mean(sdppg) + np.std(sdppg))
    peaks, _ = signal.find_peaks(sdppg, distance=distance, height=height)
    return np.asarray(peaks, dtype=np.intp)


def _local_extrema(segment: NDArray[np.float64]) -> list[tuple[int, bool]]:
    """Indices of the local extrema of a cycle, ordered in time.

    Each entry is ``(index, is_trough)``.
    """
    peaks, _ = signal.find_peaks(segment)
    troughs, _ = signal.find_peaks(-segment)
    extrema = [(int(index), False) for index in peaks] + [(int(index), True) for index in troughs]
    extrema.sort()
    return extrema


def _extract_beat(sdppg: NDArray[np.float64], start: int, end: int) -> BeatWaves | None:
    """Pull the ``a``-``e`` landmarks out of a single cycle slice.

    After the ``a`` peak the landmarks alternate in direction, so they are the
    first trough (``b``), peak (``c``), trough (``d``) and peak (``e``) that
    follow it inside the cycle.
    """
    segment = sdppg[start:end]
    if segment.size < 8:
        return None
    a_value = float(segment[0])
    if a_value <= 0.0:
        return None

    landmarks: list[float] = []
    want_trough = True
    for index, is_trough in _local_extrema(segment):
        if is_trough is not want_trough:
            continue
        landmarks.append(float(segment[index]))
        want_trough = not want_trough
        if len(landmarks) == 4:
            break

    if len(landmarks) < 4:
        return None
    b_value, c_value, d_value, e_value = landmarks
    return BeatWaves(a=a_value, b=b_value, c=c_value, d=d_value, e=e_value)


def extract_features(samples: NDArray[np.float64], sample_rate_hz: float) -> SdppgFeatures:
    """Average the SDPPG landmark ratios across every complete beat."""
    sdppg = second_derivative(samples, sample_rate_hz)
    peaks = detect_beats(sdppg, sample_rate_hz)
    if peaks.size < 2:
        raise WaveExtractionError("fewer than two cardiac cycles detected")

    beats = [
        beat
        for start, end in zip(peaks[:-1], peaks[1:], strict=True)
        if (beat := _extract_beat(sdppg, int(start), int(end))) is not None
    ]
    if not beats:
        raise WaveExtractionError("no cycle contained a complete a-e wave set")

    intervals = np.diff(peaks) / sample_rate_hz
    heart_rate = float(60.0 / np.median(intervals))

    return SdppgFeatures(
        heart_rate_bpm=heart_rate,
        beat_count=len(beats),
        b_over_a=float(np.median([beat.b_over_a for beat in beats])),
        c_over_a=float(np.median([beat.c_over_a for beat in beats])),
        d_over_a=float(np.median([beat.d_over_a for beat in beats])),
        e_over_a=float(np.median([beat.e_over_a for beat in beats])),
        aging_index=float(np.median([beat.aging_index for beat in beats])),
    )
