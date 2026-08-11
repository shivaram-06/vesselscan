"""Signal conditioning shared by every device profile.

The pipeline order is deliberate: resample first so filter cut-offs mean the
same thing for every device, filter next, then scale, because min-max scaling
before filtering would let a single artefact set the whole window's range.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import interpolate, signal

MODEL_SAMPLE_RATE_HZ = 100.0
DEFAULT_MAINS_HZ = 50.0
PPG_BAND_HZ = (0.5, 8.0)


def resample_to(
    samples: NDArray[np.float64],
    source_rate_hz: float,
    target_rate_hz: float = MODEL_SAMPLE_RATE_HZ,
) -> NDArray[np.float64]:
    """Resample a window onto the model's input frequency.

    Upsampling uses a cubic spline (falling back to linear when there are too
    few points for a cubic fit) so the ``a``-``e`` inflection points of the
    second derivative survive on low-rate hardware.
    """
    if source_rate_hz <= 0 or target_rate_hz <= 0:
        raise ValueError("sample rates must be positive")
    if samples.size < 2 or source_rate_hz == target_rate_hz:
        return samples.astype(float, copy=True)

    duration = (samples.size - 1) / source_rate_hz
    source_t = np.linspace(0.0, duration, samples.size)
    target_count = max(2, int(round(duration * target_rate_hz)) + 1)
    target_t = np.linspace(0.0, duration, target_count)

    kind = "cubic" if samples.size >= 4 else "linear"
    spline = interpolate.interp1d(source_t, samples, kind=kind, assume_sorted=True)
    return np.asarray(spline(target_t), dtype=float)


def bandpass(
    samples: NDArray[np.float64],
    sample_rate_hz: float,
    band_hz: tuple[float, float] = PPG_BAND_HZ,
    order: int = 4,
) -> NDArray[np.float64]:
    """Zero-phase Butterworth band-pass removing baseline wander and hiss."""
    nyquist = sample_rate_hz / 2.0
    low, high = band_hz
    high = min(high, nyquist * 0.99)
    if samples.size <= order * 3 or low >= high:
        return samples.astype(float, copy=True)
    sos = signal.butter(order, (low / nyquist, high / nyquist), btype="bandpass", output="sos")
    return np.asarray(signal.sosfiltfilt(sos, samples), dtype=float)


def notch(
    samples: NDArray[np.float64],
    sample_rate_hz: float,
    frequency_hz: float = DEFAULT_MAINS_HZ,
    quality: float = 30.0,
) -> NDArray[np.float64]:
    """Remove mains hum (50 Hz in most of the world, 60 Hz in the Americas)."""
    nyquist = sample_rate_hz / 2.0
    if samples.size < 12 or frequency_hz >= nyquist:
        return samples.astype(float, copy=True)
    b, a = signal.iirnotch(frequency_hz / nyquist, quality)
    return np.asarray(signal.filtfilt(b, a, samples), dtype=float)


def min_max_scale(samples: NDArray[np.float64]) -> NDArray[np.float64]:
    """Scale a window into ``[0, 1]``, cancelling per-sensor voltage drift."""
    if samples.size == 0:
        return samples.astype(float, copy=True)
    low = float(np.min(samples))
    high = float(np.max(samples))
    if high - low < np.finfo(float).eps:
        return np.zeros_like(samples, dtype=float)
    return (samples.astype(float) - low) / (high - low)


def adaptive_threshold_mask(
    samples: NDArray[np.float64], sample_rate_hz: float, sensitivity: float = 3.0
) -> NDArray[np.bool_]:
    """Flag spectral bins dominated by ambient-light and skin-tone artefacts.

    Bins whose magnitude exceeds ``sensitivity`` median absolute deviations
    above the local median are considered noise rather than pulse energy.
    """
    if samples.size < 8:
        return np.zeros(samples.size // 2 + 1, dtype=bool)
    spectrum = np.abs(np.fft.rfft(samples))
    median = float(np.median(spectrum))
    mad = float(np.median(np.abs(spectrum - median)))
    if mad == 0.0:
        return np.zeros_like(spectrum, dtype=bool)
    freqs = np.fft.rfftfreq(samples.size, d=1.0 / sample_rate_hz)
    outliers = spectrum > median + sensitivity * 1.4826 * mad
    return outliers & (freqs > PPG_BAND_HZ[1])


def suppress_ambient_noise(
    samples: NDArray[np.float64], sample_rate_hz: float
) -> NDArray[np.float64]:
    """Zero out the spectral bins flagged by :func:`adaptive_threshold_mask`."""
    mask = adaptive_threshold_mask(samples, sample_rate_hz)
    if not mask.any():
        return samples.astype(float, copy=True)
    spectrum = np.fft.rfft(samples)
    spectrum[mask] = 0.0
    return np.asarray(np.fft.irfft(spectrum, n=samples.size), dtype=float)


def prepare_for_quality(
    samples: NDArray[np.float64],
    source_rate_hz: float,
    mains_hz: float = DEFAULT_MAINS_HZ,
    target_rate_hz: float = MODEL_SAMPLE_RATE_HZ,
) -> NDArray[np.float64]:
    """Resample and de-hum a window without removing artefacts.

    Quality has to be judged before the band-pass, otherwise the filter hides
    the very motion artefacts the quality gate exists to catch.
    """
    resampled = resample_to(samples, source_rate_hz, target_rate_hz)
    return min_max_scale(notch(resampled, target_rate_hz, mains_hz))


def condition(
    samples: NDArray[np.float64],
    source_rate_hz: float,
    mains_hz: float = DEFAULT_MAINS_HZ,
    target_rate_hz: float = MODEL_SAMPLE_RATE_HZ,
) -> NDArray[np.float64]:
    """Run the full conditioning chain for one raw window."""
    resampled = resample_to(samples, source_rate_hz, target_rate_hz)
    denoised = notch(resampled, target_rate_hz, mains_hz)
    denoised = suppress_ambient_noise(denoised, target_rate_hz)
    filtered = bandpass(denoised, target_rate_hz)
    return min_max_scale(filtered)
