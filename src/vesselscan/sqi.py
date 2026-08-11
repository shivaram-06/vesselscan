"""Signal Quality Index gating.

A scan is only analysed when motion artefacts stay below
:data:`MAX_ARTIFACT_FRACTION` of the window and the pulse is periodic enough for
the wave landmarks to be trustworthy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import signal

from .dsp import PPG_BAND_HZ

MAX_ARTIFACT_FRACTION = 0.15
MIN_QUALITY_SCORE = 0.6
_PULSE_BAND_HZ = (0.7, 3.5)
_MIN_UPSTROKE_S = 0.08


@dataclass(frozen=True)
class QualityReport:
    """Outcome of the quality gate for a single conditioned window."""

    artifact_fraction: float
    perfusion_index: float
    spectral_purity: float
    score: float
    accepted: bool
    reason: str

    def as_dict(self) -> dict[str, float | bool | str]:
        return {
            "artifact_fraction": round(self.artifact_fraction, 4),
            "perfusion_index": round(self.perfusion_index, 4),
            "spectral_purity": round(self.spectral_purity, 4),
            "score": round(self.score, 4),
            "accepted": self.accepted,
            "reason": self.reason,
        }


def artifact_fraction(samples: NDArray[np.float64], sample_rate_hz: float) -> float:
    """Fraction of the window whose sample-to-sample jump is non-physiological.

    Even the steepest cardiac upstroke needs roughly 80 ms to cross the pulse's
    full amplitude, so any single step larger than that slew limit is motion
    rather than blood volume.
    """
    if samples.size < 3:
        return 1.0
    span = float(np.ptp(samples))
    if span == 0.0:
        return 0.0
    threshold = span / (_MIN_UPSTROKE_S * sample_rate_hz)
    diffs = np.abs(np.diff(samples))
    return float(np.count_nonzero(diffs > threshold) / diffs.size)


def perfusion_index(samples: NDArray[np.float64]) -> float:
    """Pulsatile amplitude relative to the window's own dynamic range."""
    if samples.size == 0:
        return 0.0
    span = float(np.ptp(samples))
    if span == 0.0:
        return 0.0
    return float(np.percentile(samples, 95) - np.percentile(samples, 5)) / span


def spectral_purity(samples: NDArray[np.float64], sample_rate_hz: float) -> float:
    """Share of in-band power concentrated around the dominant pulse rate."""
    if samples.size < 16:
        return 0.0
    freqs, power = signal.welch(
        samples, fs=sample_rate_hz, nperseg=min(samples.size, int(sample_rate_hz * 4) or 16)
    )
    in_band = (freqs >= PPG_BAND_HZ[0]) & (freqs <= PPG_BAND_HZ[1])
    total = float(np.sum(power[in_band]))
    if total <= 0.0:
        return 0.0
    pulse_band = (freqs >= _PULSE_BAND_HZ[0]) & (freqs <= _PULSE_BAND_HZ[1])
    if not pulse_band.any():
        return 0.0
    peak_index = int(np.argmax(np.where(pulse_band, power, 0.0)))
    peak_freq = freqs[peak_index]
    harmonic = (freqs >= peak_freq * 0.75) & (freqs <= peak_freq * 2.25)
    return float(np.sum(power[harmonic & in_band]) / total)


def evaluate(samples: NDArray[np.float64], sample_rate_hz: float) -> QualityReport:
    """Score a conditioned window and decide whether it may be analysed."""
    artifacts = artifact_fraction(samples, sample_rate_hz)
    perfusion = perfusion_index(samples)
    purity = spectral_purity(samples, sample_rate_hz)
    score = float(
        np.clip(0.5 * (1.0 - artifacts / MAX_ARTIFACT_FRACTION), 0.0, 0.5)
        + 0.3 * purity
        + 0.2 * perfusion
    )

    if artifacts > MAX_ARTIFACT_FRACTION:
        reason = f"motion artifacts cover {artifacts:.1%} of the window (limit 15%)"
        accepted = False
    elif score < MIN_QUALITY_SCORE:
        reason = f"composite quality score {score:.2f} below {MIN_QUALITY_SCORE}"
        accepted = False
    else:
        reason = "clean"
        accepted = True

    return QualityReport(artifacts, perfusion, purity, score, accepted, reason)
