from __future__ import annotations

import numpy as np
import pytest

from vesselscan.prevent import Ethnicity, PatientProfile, Sex


def synthetic_ppg(
    duration_s: float = 15.0,
    sample_rate_hz: float = 100.0,
    heart_rate_bpm: float = 72.0,
    noise: float = 0.0,
    seed: int = 7,
) -> np.ndarray:
    """A physiologically shaped pulse wave with systolic and dicrotic peaks."""
    t = np.arange(0.0, duration_s, 1.0 / sample_rate_hz)
    beat_hz = heart_rate_bpm / 60.0
    phase = 2.0 * np.pi * beat_hz * t
    wave = (
        1.0 * np.sin(phase)
        + 0.45 * np.sin(2 * phase + 0.6)
        + 0.20 * np.sin(3 * phase + 1.1)
        + 0.08 * np.sin(4 * phase + 2.0)
    )
    if noise:
        wave = wave + np.random.default_rng(seed).normal(0.0, noise, size=wave.size)
    return wave


@pytest.fixture
def clean_wave() -> np.ndarray:
    return synthetic_ppg()


@pytest.fixture
def patient() -> PatientProfile:
    return PatientProfile(
        age_years=52,
        sex=Sex.MALE,
        ethnicity=Ethnicity.SOUTH_ASIAN,
        total_cholesterol_mmol_l=5.6,
        hdl_cholesterol_mmol_l=1.1,
        systolic_bp_mmhg=136,
        egfr_ml_min=88,
        bmi=27.4,
    )
