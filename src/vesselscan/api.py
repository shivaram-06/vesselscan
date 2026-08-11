"""Cloud Run ingestion service."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import dsp
from .audit import AuditTrail, GcsObjectStore, LocalObjectStore, ObjectStore
from .gatt import PROFILES, Vendor
from .pipeline import ScanRequest, analyse
from .prevent import Ethnicity, PatientProfile, Sex

MAX_SAMPLES = 60_000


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
    scan_id: str | None = None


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


app = FastAPI(title="Universal VesselScan AI", version="3.0.0")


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
    return result.as_dict()


@app.get("/v1/audit/verify")
def verify_audit(trail: Annotated[AuditTrail, Depends(get_audit_trail)]) -> dict[str, Any]:
    """Recompute the hash chain over every archived scan."""
    records = trail.records()
    return {"intact": trail.verify(), "record_count": len(records), "head": trail.head_hash()}
