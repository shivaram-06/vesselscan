from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from conftest import synthetic_ppg
from vesselscan.api import app, get_audit_trail
from vesselscan.audit import AuditTrail, LocalObjectStore


@pytest.fixture
def client(tmp_path):
    trail = AuditTrail(LocalObjectStore(tmp_path))
    app.dependency_overrides[get_audit_trail] = lambda: trail
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def _payload(**overrides):
    payload = {
        "vendor": "wearos",
        "sample_rate_hz": 50.0,
        "samples": synthetic_ppg(sample_rate_hz=50.0).tolist(),
        "patient": {"age_years": 52, "sex": "male", "ethnicity": "south_asian"},
    }
    payload.update(overrides)
    return payload


def test_healthz(client):
    assert client.get("/healthz").json() == {"status": "ok"}


def test_device_catalogue_lists_every_profile(client):
    devices = client.get("/v1/devices").json()
    assert {device["vendor"] for device in devices} == {"apple", "garmin", "wearos", "generic"}


def test_scan_returns_features_risk_and_audit_record(client):
    body = client.post("/v1/scans", json=_payload()).json()
    assert body["accepted"]
    assert body["features"]["heart_rate_bpm"] > 0
    assert body["risk"]["category"]
    assert body["audit"]["entry_hash"]


def test_scan_rejects_out_of_range_age(client):
    response = client.post(
        "/v1/scans", json=_payload(patient={"age_years": 21, "sex": "male"})
    )
    assert response.status_code == 422


def test_scan_rejects_too_few_samples(client):
    assert client.post("/v1/scans", json=_payload(samples=[1.0, 2.0])).status_code == 422


def test_audit_verification_endpoint(client):
    client.post("/v1/scans", json=_payload())
    body = client.get("/v1/audit/verify").json()
    assert body["intact"]
    assert body["record_count"] == 1
