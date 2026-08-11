"""Run the full pipeline on a synthetic waveform, no hardware required.

    python -m examples.simulate_scan
"""

from __future__ import annotations

import json
import tempfile

import numpy as np

from vesselscan.audit import AuditTrail, LocalObjectStore
from vesselscan.gatt import Vendor
from vesselscan.pipeline import ScanRequest, analyse
from vesselscan.prevent import Ethnicity, PatientProfile, Sex

SAMPLE_RATE_HZ = 25.0
DURATION_S = 15.0


def synthetic_ppg() -> np.ndarray:
    t = np.arange(0.0, DURATION_S, 1.0 / SAMPLE_RATE_HZ)
    phase = 2.0 * np.pi * (72.0 / 60.0) * t
    wave = (
        np.sin(phase)
        + 0.45 * np.sin(2 * phase + 0.6)
        + 0.20 * np.sin(3 * phase + 1.1)
        + 0.08 * np.sin(4 * phase + 2.0)
    )
    return 2048 + 400 * wave


def main() -> None:
    request = ScanRequest(
        samples=synthetic_ppg().tolist(),
        sample_rate_hz=SAMPLE_RATE_HZ,
        vendor=Vendor.GARMIN,
        patient=PatientProfile(
            age_years=52,
            sex=Sex.MALE,
            ethnicity=Ethnicity.SOUTH_ASIAN,
            systolic_bp_mmhg=136,
            bmi=27.4,
        ),
    )
    with tempfile.TemporaryDirectory() as directory:
        trail = AuditTrail(LocalObjectStore(directory))
        result = analyse(request, trail)
        print(json.dumps(result.as_dict(), indent=2))
        print(f"audit chain intact: {trail.verify()}")


if __name__ == "__main__":
    main()
