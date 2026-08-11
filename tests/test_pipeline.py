from __future__ import annotations

import numpy as np

from conftest import synthetic_ppg
from vesselscan.audit import AuditTrail, LocalObjectStore
from vesselscan.gatt import Vendor
from vesselscan.pipeline import ScanRequest, analyse


def _request(samples, rate, patient, vendor=Vendor.WEAROS, scan_id=None) -> ScanRequest:
    return ScanRequest(
        samples=samples.tolist(),
        sample_rate_hz=rate,
        vendor=vendor,
        patient=patient,
        scan_id=scan_id,
    )


def test_clean_scan_produces_features_and_risk(patient):
    result = analyse(_request(synthetic_ppg(sample_rate_hz=50.0), 50.0, patient))
    assert result.accepted
    assert result.features is not None
    assert result.risk is not None
    assert 0.0 < result.risk.adjusted_risk < 1.0
    assert result.rejection_reason is None


def test_low_rate_device_is_interpolated_and_still_analysed(patient):
    result = analyse(
        _request(synthetic_ppg(sample_rate_hz=25.0), 25.0, patient, Vendor.GARMIN)
    )
    assert result.accepted
    assert result.device.startswith("Garmin")


def test_noisy_scan_is_rejected_without_a_risk_score(patient):
    rng = np.random.default_rng(11)
    wave = synthetic_ppg(sample_rate_hz=50.0)
    indices = rng.choice(wave.size, size=int(wave.size * 0.4), replace=False)
    wave[indices] += rng.normal(0.0, 10.0, size=indices.size)
    result = analyse(_request(wave, 50.0, patient))
    assert not result.accepted
    assert result.risk is None
    assert result.rejection_reason


def test_results_are_archived_in_the_audit_trail(tmp_path, patient):
    trail = AuditTrail(LocalObjectStore(tmp_path))
    result = analyse(
        _request(synthetic_ppg(sample_rate_hz=50.0), 50.0, patient, scan_id="scan-1"), trail
    )
    assert result.audit is not None
    assert result.audit.scan_id == "scan-1"
    assert trail.verify()


def test_rejected_scans_are_archived_too(tmp_path, patient):
    trail = AuditTrail(LocalObjectStore(tmp_path))
    analyse(_request(np.zeros(750), 50.0, patient, scan_id="scan-flat"), trail)
    assert [record.scan_id for record in trail.records()] == ["scan-flat"]


def test_result_serialises_to_json_friendly_types(patient):
    payload = analyse(_request(synthetic_ppg(sample_rate_hz=50.0), 50.0, patient)).as_dict()
    assert payload["features"]["heart_rate_bpm"] > 0
    assert payload["risk"]["category"] in {"low", "borderline", "intermediate", "high"}
