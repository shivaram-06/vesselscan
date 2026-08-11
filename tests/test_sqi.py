from __future__ import annotations

import numpy as np

from conftest import synthetic_ppg
from vesselscan import dsp, sqi


def test_clean_window_is_accepted():
    report = sqi.evaluate(dsp.condition(synthetic_ppg(), 100.0), 100.0)
    assert report.accepted
    assert report.artifact_fraction < sqi.MAX_ARTIFACT_FRACTION


def test_motion_artifacts_above_fifteen_percent_are_rejected():
    wave = synthetic_ppg()
    rng = np.random.default_rng(3)
    indices = rng.choice(wave.size, size=int(wave.size * 0.3), replace=False)
    wave[indices] += rng.normal(0.0, 6.0, size=indices.size)
    report = sqi.evaluate(dsp.min_max_scale(wave), 100.0)
    assert not report.accepted
    assert "motion artifacts" in report.reason


def test_flat_signal_is_rejected():
    report = sqi.evaluate(np.zeros(1500), 100.0)
    assert not report.accepted


def test_report_serialises_rounded_values():
    payload = sqi.evaluate(dsp.condition(synthetic_ppg(), 100.0), 100.0).as_dict()
    assert set(payload) == {
        "artifact_fraction",
        "perfusion_index",
        "spectral_purity",
        "score",
        "accepted",
        "reason",
    }
