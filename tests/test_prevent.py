from __future__ import annotations

import dataclasses

import pytest

from vesselscan.prevent import (
    Ethnicity,
    PatientProfile,
    RiskCategory,
    Sex,
    categorise,
    estimate_risk,
    ethnicity_modifier,
    vascular_modifier,
)


def test_south_asian_calibration_raises_risk_above_white_baseline(patient):
    south_asian = estimate_risk(patient, aging_index=-0.2, d_over_a=-0.1)
    white = estimate_risk(
        dataclasses.replace(patient, ethnicity=Ethnicity.WHITE), -0.2, -0.1
    )
    assert south_asian.base_risk == pytest.approx(white.base_risk)
    assert south_asian.adjusted_risk > white.adjusted_risk
    assert ethnicity_modifier(Ethnicity.SOUTH_ASIAN) > 1.0


def test_risk_increases_with_conventional_factors(patient):
    baseline = estimate_risk(patient, -0.2, -0.1)
    worse = estimate_risk(
        dataclasses.replace(patient, has_diabetes=True, is_smoker=True, systolic_bp_mmhg=160),
        -0.2,
        -0.1,
    )
    assert worse.adjusted_risk > baseline.adjusted_risk


def test_stiffer_vessels_increase_the_vascular_modifier():
    assert vascular_modifier(0.4, -0.05) > vascular_modifier(-0.5, -0.24)


def test_vascular_modifier_is_bounded():
    assert 0.7 <= vascular_modifier(-10.0, -10.0) <= 1.6
    assert 0.7 <= vascular_modifier(10.0, 10.0) <= 1.6


def test_categories_follow_clinical_thresholds():
    assert categorise(0.03) is RiskCategory.LOW
    assert categorise(0.06) is RiskCategory.BORDERLINE
    assert categorise(0.12) is RiskCategory.INTERMEDIATE
    assert categorise(0.35) is RiskCategory.HIGH


def test_age_outside_validated_range_is_rejected():
    with pytest.raises(ValueError, match="ages 30-79"):
        PatientProfile(age_years=25, sex=Sex.FEMALE)


def test_non_hdl_is_derived():
    profile = PatientProfile(
        age_years=60,
        sex=Sex.FEMALE,
        total_cholesterol_mmol_l=5.5,
        hdl_cholesterol_mmol_l=1.5,
    )
    assert profile.non_hdl_cholesterol_mmol_l == pytest.approx(4.0)
