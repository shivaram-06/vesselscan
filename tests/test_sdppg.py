from __future__ import annotations

import numpy as np
import pytest

from conftest import synthetic_ppg
from vesselscan import dsp
from vesselscan.sdppg import WaveExtractionError, detect_beats, extract_features, second_derivative


def test_heart_rate_recovered_from_second_derivative():
    conditioned = dsp.condition(synthetic_ppg(heart_rate_bpm=72.0), 100.0)
    features = extract_features(conditioned, 100.0)
    assert features.heart_rate_bpm == pytest.approx(72.0, abs=3.0)
    assert features.beat_count >= 10


def test_beat_count_scales_with_heart_rate():
    slow = extract_features(dsp.condition(synthetic_ppg(heart_rate_bpm=55.0), 100.0), 100.0)
    fast = extract_features(dsp.condition(synthetic_ppg(heart_rate_bpm=95.0), 100.0), 100.0)
    assert fast.heart_rate_bpm > slow.heart_rate_bpm
    assert fast.beat_count > slow.beat_count


def test_wave_ratios_are_normalised_against_the_a_wave():
    features = extract_features(dsp.condition(synthetic_ppg(), 100.0), 100.0)
    assert features.b_over_a < 0.0
    assert -3.0 < features.aging_index < 3.0
    assert features.aging_index == pytest.approx(
        features.b_over_a - features.c_over_a - features.d_over_a - features.e_over_a, abs=0.2
    )


def test_detect_beats_finds_one_peak_per_cycle():
    conditioned = dsp.condition(synthetic_ppg(duration_s=10.0, heart_rate_bpm=60.0), 100.0)
    peaks = detect_beats(second_derivative(conditioned, 100.0), 100.0)
    assert 8 <= peaks.size <= 12


def test_flat_window_raises():
    with pytest.raises(WaveExtractionError):
        extract_features(np.zeros(1500), 100.0)


def test_short_window_raises():
    with pytest.raises(WaveExtractionError):
        second_derivative(np.zeros(4), 100.0)
