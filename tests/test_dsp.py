from __future__ import annotations

import numpy as np
import pytest

from conftest import synthetic_ppg
from vesselscan import dsp


def test_resample_upsamples_low_rate_hardware_to_model_rate():
    source = synthetic_ppg(duration_s=10.0, sample_rate_hz=25.0)
    resampled = dsp.resample_to(source, 25.0, 100.0)
    assert resampled.size == pytest.approx(source.size * 4, rel=0.02)


def test_resample_preserves_waveform_shape():
    source = synthetic_ppg(duration_s=8.0, sample_rate_hz=25.0)
    resampled = dsp.resample_to(source, 25.0, 100.0)
    assert np.max(resampled) == pytest.approx(np.max(source), abs=0.1)
    assert resampled[::4][: source.size - 1] == pytest.approx(source[: source.size - 1], abs=1e-6)


def test_resample_is_a_noop_for_matching_rates():
    source = synthetic_ppg(duration_s=2.0)
    assert dsp.resample_to(source, 100.0, 100.0) == pytest.approx(source)


def test_notch_removes_mains_hum():
    t = np.arange(0, 5, 1 / 200.0)
    pulse = np.sin(2 * np.pi * 1.2 * t)
    hum = 0.5 * np.sin(2 * np.pi * 50.0 * t)
    cleaned = dsp.notch(pulse + hum, 200.0, 50.0)
    spectrum = np.abs(np.fft.rfft(cleaned))
    freqs = np.fft.rfftfreq(cleaned.size, 1 / 200.0)
    hum_power = spectrum[np.argmin(np.abs(freqs - 50.0))]
    pulse_power = spectrum[np.argmin(np.abs(freqs - 1.2))]
    assert hum_power < 0.02 * pulse_power


def test_bandpass_removes_baseline_wander():
    t = np.arange(0, 12, 0.01)
    drift = 3.0 * t / t.max()
    filtered = dsp.bandpass(np.sin(2 * np.pi * 1.2 * t) + drift, 100.0)
    assert abs(float(np.mean(filtered))) < 0.05
    assert float(np.ptp(filtered)) < float(np.ptp(np.sin(2 * np.pi * 1.2 * t) + drift))


def test_min_max_scale_normalises_voltage_drift():
    scaled = dsp.min_max_scale(np.array([120.0, 130.0, 140.0]))
    assert scaled.tolist() == [0.0, 0.5, 1.0]


def test_min_max_scale_handles_flat_signal():
    assert dsp.min_max_scale(np.full(5, 3.3)).tolist() == [0.0] * 5


def test_suppress_ambient_noise_targets_out_of_band_energy():
    t = np.arange(0, 6, 0.01)
    pulse = np.sin(2 * np.pi * 1.2 * t)
    noisy = pulse + 0.8 * np.sin(2 * np.pi * 33.0 * t)
    cleaned = dsp.suppress_ambient_noise(noisy, 100.0)
    assert np.std(cleaned - pulse) < np.std(noisy - pulse)


def test_condition_outputs_unit_range_at_model_rate():
    conditioned = dsp.condition(synthetic_ppg(sample_rate_hz=25.0), 25.0)
    assert conditioned.min() == pytest.approx(0.0)
    assert conditioned.max() == pytest.approx(1.0)
    assert conditioned.size == pytest.approx(15 * 100, rel=0.02)
