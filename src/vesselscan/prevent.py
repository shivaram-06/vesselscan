"""PREVENT-style cardiovascular risk scoring with an ethnicity modifier.

The published AHA PREVENT equations are a sex-specific linear predictor over
centred and log-transformed clinical terms, converted to a 10-year absolute risk
by a logistic link.  This module implements that structure and loads the
coefficients from :mod:`vesselscan.data`.

The shipped coefficient file is a calibration placeholder: the structure matches
the published model but the values are internal estimates. They must be replaced
with the published coefficients (and the ethnicity modifiers validated against
cohort data) before any clinical use — see ``data/prevent_coefficients.json``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from importlib import resources
from typing import cast


class Sex(str, Enum):
    FEMALE = "female"
    MALE = "male"


class Ethnicity(str, Enum):
    """Ethnicity groups carrying a distinct risk calibration."""

    SOUTH_ASIAN = "south_asian"
    EAST_ASIAN = "east_asian"
    BLACK = "black"
    HISPANIC = "hispanic"
    WHITE = "white"
    OTHER = "other"


class RiskCategory(str, Enum):
    LOW = "low"
    BORDERLINE = "borderline"
    INTERMEDIATE = "intermediate"
    HIGH = "high"


@dataclass(frozen=True)
class PatientProfile:
    """Clinical inputs required by the risk model."""

    age_years: float
    sex: Sex
    ethnicity: Ethnicity = Ethnicity.OTHER
    total_cholesterol_mmol_l: float = 5.0
    hdl_cholesterol_mmol_l: float = 1.3
    systolic_bp_mmhg: float = 120.0
    egfr_ml_min: float = 90.0
    bmi: float = 25.0
    has_diabetes: bool = False
    is_smoker: bool = False
    on_antihypertensives: bool = False
    on_statins: bool = False

    def __post_init__(self) -> None:
        if not 30.0 <= self.age_years <= 79.0:
            raise ValueError("PREVENT is only validated for ages 30-79")
        if self.hdl_cholesterol_mmol_l <= 0 or self.total_cholesterol_mmol_l <= 0:
            raise ValueError("cholesterol values must be positive")
        if self.egfr_ml_min <= 0:
            raise ValueError("eGFR must be positive")

    @property
    def non_hdl_cholesterol_mmol_l(self) -> float:
        return self.total_cholesterol_mmol_l - self.hdl_cholesterol_mmol_l


@dataclass(frozen=True)
class RiskEstimate:
    """A 10-year risk estimate, before and after the SDPPG adjustment."""

    base_risk: float
    adjusted_risk: float
    category: RiskCategory
    ethnicity_modifier: float
    vascular_modifier: float

    def as_dict(self) -> dict[str, float | str]:
        return {
            "base_risk": round(self.base_risk, 4),
            "adjusted_risk": round(self.adjusted_risk, 4),
            "category": self.category.value,
            "ethnicity_modifier": round(self.ethnicity_modifier, 3),
            "vascular_modifier": round(self.vascular_modifier, 3),
        }


@lru_cache(maxsize=1)
def load_coefficients() -> Mapping[str, Mapping[str, float]]:
    raw = resources.files("vesselscan.data").joinpath("prevent_coefficients.json").read_text()
    return cast(Mapping[str, Mapping[str, float]], json.loads(raw))


def _linear_predictor(profile: PatientProfile) -> float:
    coefficients = load_coefficients()
    beta = coefficients[profile.sex.value]
    terms = {
        "age": (profile.age_years - 55.0) / 10.0,
        "non_hdl": profile.non_hdl_cholesterol_mmol_l - 3.5,
        "hdl": (profile.hdl_cholesterol_mmol_l - 1.3) / 0.3,
        "sbp_below_110": (min(profile.systolic_bp_mmhg, 110.0) - 110.0) / 20.0,
        "sbp_above_110": (max(profile.systolic_bp_mmhg, 110.0) - 130.0) / 20.0,
        "diabetes": float(profile.has_diabetes),
        "smoking": float(profile.is_smoker),
        "egfr_below_60": (min(profile.egfr_ml_min, 60.0) - 60.0) / -15.0,
        "egfr_above_60": (max(profile.egfr_ml_min, 60.0) - 90.0) / -15.0,
        "bmi": (profile.bmi - 25.0) / 5.0,
        "antihypertensives": float(profile.on_antihypertensives),
        "statins": float(profile.on_statins),
        "age_x_diabetes": ((profile.age_years - 55.0) / 10.0) * float(profile.has_diabetes),
        "age_x_smoking": ((profile.age_years - 55.0) / 10.0) * float(profile.is_smoker),
    }
    return beta["intercept"] + sum(beta[name] * value for name, value in terms.items())


def ethnicity_modifier(ethnicity: Ethnicity) -> float:
    """Multiplicative calibration factor for under-represented populations.

    South Asian populations carry excess atherosclerotic risk that pooled-cohort
    style equations systematically underestimate.
    """
    modifiers = load_coefficients()["ethnicity_modifiers"]
    return float(modifiers.get(ethnicity.value, 1.0))


def vascular_modifier(aging_index: float, d_over_a: float) -> float:
    """Scale risk by the SDPPG stiffness and reflected-wave markers.

    A higher aging index and a ``d/a`` closer to zero both indicate stiffer
    vessels with a diminished reflected wave.
    """
    stiffness = max(0.0, aging_index + 0.6)
    reflection = max(0.0, 0.25 + d_over_a)
    return float(min(1.6, max(0.7, 1.0 + 0.35 * stiffness + 0.4 * reflection)))


def categorise(risk: float) -> RiskCategory:
    if risk < 0.05:
        return RiskCategory.LOW
    if risk < 0.075:
        return RiskCategory.BORDERLINE
    if risk < 0.20:
        return RiskCategory.INTERMEDIATE
    return RiskCategory.HIGH


def estimate_risk(
    profile: PatientProfile, aging_index: float, d_over_a: float
) -> RiskEstimate:
    """Combine the clinical risk model with the SDPPG derived vascular markers."""
    base = 1.0 / (1.0 + math.exp(-_linear_predictor(profile)))
    ethnic = ethnicity_modifier(profile.ethnicity)
    vascular = vascular_modifier(aging_index, d_over_a)
    adjusted = min(0.99, base * ethnic * vascular)
    return RiskEstimate(base, adjusted, categorise(adjusted), ethnic, vascular)
