"""Cloud Run ingestion service."""

from __future__ import annotations

import hmac
import os
from functools import lru_cache
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from . import dsp
from .audit import (
    GENESIS_HASH,
    SCAN_ID_PATTERN,
    AuditTrail,
    GcsObjectStore,
    LocalObjectStore,
    ObjectStore,
    ScanIdError,
)
from .gatt import PROFILES, Vendor
from .pipeline import ScanRequest, analyse
from .prevent import Ethnicity, PatientProfile, Sex

MAX_SAMPLES = 60_000
API_KEY_HEADER = "X-API-Key"


class PatientPayload(BaseModel):
    age_years: float = Field(ge=30, le=79)
    sex: Sex
    ethnicity: Ethnicity = Ethnicity.OTHER
    total_cholesterol_mmol_l: float = Field(default=5.0, gt=0)
    hdl_cholesterol_mmol_l: float = Field(default=1.3, gt=0)
    systolic_bp_mmhg: float = Field(default=120.0, gt=0)
    egfr_ml_min: float = Field(default=90.0, gt=0)
    bmi: float = Field(default=25.0, gt=0)
    has_diabetes: bool = False
    is_smoker: bool = False
    on_antihypertensives: bool = False
    on_statins: bool = False

    def to_profile(self) -> PatientProfile:
        return PatientProfile(**self.model_dump())


class ScanPayload(BaseModel):
    vendor: Vendor
    sample_rate_hz: float = Field(gt=0, le=1000)
    samples: list[float] = Field(min_length=16, max_length=MAX_SAMPLES)
    patient: PatientPayload
    mains_hz: float = Field(default=dsp.DEFAULT_MAINS_HZ, gt=0, le=400)
    scan_id: str | None = Field(default=None, pattern=SCAN_ID_PATTERN)


def require_api_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
    """Gate the service on ``VESSELSCAN_API_KEY`` when one is configured.

    The endpoints carry patient data, so a deployment must set the variable;
    leaving it unset keeps local development and tests open.
    """
    expected = os.getenv("VESSELSCAN_API_KEY")
    if not expected:
        return
    if x_api_key is None or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail=f"missing or invalid {API_KEY_HEADER}")


@lru_cache(maxsize=1)
def get_audit_trail() -> AuditTrail:
    """Build the audit trail from the environment.

    ``VESSELSCAN_GCS_BUCKET`` selects Google Cloud Storage; otherwise records go
    to ``VESSELSCAN_AUDIT_DIR`` on the local filesystem.
    """
    bucket = os.getenv("VESSELSCAN_GCS_BUCKET")
    store: ObjectStore = (
        GcsObjectStore(bucket)
        if bucket
        else LocalObjectStore(os.getenv("VESSELSCAN_AUDIT_DIR", "/tmp/vesselscan-audit"))
    )
    return AuditTrail(store)


app = FastAPI(
    title="Universal VesselScan AI",
    version="3.0.0",
    dependencies=[Depends(require_api_key)],
)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/devices")
def list_devices() -> list[dict[str, Any]]:
    """Translation profiles the bridge can negotiate."""
    return [
        {
            "vendor": profile.vendor.value,
            "display_name": profile.display_name,
            "service_uuid": profile.service_uuid,
            "characteristic_uuid": profile.characteristic_uuid,
            "nominal_rate_hz": profile.nominal_rate_hz,
            "notes": profile.notes,
        }
        for profile in PROFILES.values()
    ]


@app.post("/v1/scans")
def create_scan(
    payload: ScanPayload, trail: Annotated[AuditTrail, Depends(get_audit_trail)]
) -> dict[str, Any]:
    """Analyse one buffered window and archive it in the audit trail."""
    try:
        patient = payload.patient.to_profile()
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    try:
        result = analyse(
            ScanRequest(
                samples=payload.samples,
                sample_rate_hz=payload.sample_rate_hz,
                vendor=payload.vendor,
                patient=patient,
                mains_hz=payload.mains_hz,
                scan_id=payload.scan_id,
            ),
            trail=trail,
        )
    except ScanIdError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return result.as_dict()


@app.get("/v1/audit/verify")
def verify_audit(trail: Annotated[AuditTrail, Depends(get_audit_trail)]) -> dict[str, Any]:
    """Recompute the hash chain over every archived scan."""
    records = trail.records()
    return {
        "intact": trail.verify(records),
        "record_count": len(records),
        "head": records[-1].entry_hash if records else GENESIS_HASH,
    }
