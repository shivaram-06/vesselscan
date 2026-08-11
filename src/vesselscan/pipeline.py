"""The linear scan pipeline: condition, gate, extract, score, archive."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import dsp, sqi
from .audit import AuditRecord, AuditTrail
from .gatt import Vendor, profile_for
from .prevent import PatientProfile, RiskEstimate, estimate_risk
from .sdppg import SdppgFeatures, WaveExtractionError, extract_features


@dataclass(frozen=True)
class ScanRequest:
    """One conditioned-ready scan submitted by the local middleware."""

    samples: Sequence[float]
    sample_rate_hz: float
    vendor: Vendor
    patient: PatientProfile
    mains_hz: float = dsp.DEFAULT_MAINS_HZ
    scan_id: str | None = None


@dataclass(frozen=True)
class ScanResult:
    """Verdict for a scan; ``features`` and ``risk`` are unset when rejected."""

    scan_id: str
    device: str
    accepted: bool
    quality: sqi.QualityReport
    features: SdppgFeatures | None = None
    risk: RiskEstimate | None = None
    rejection_reason: str | None = None
    audit: AuditRecord | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "scan_id": self.scan_id,
            "device": self.device,
            "accepted": self.accepted,
            "quality": self.quality.as_dict(),
            "features": self.features.as_dict() if self.features else None,
            "risk": self.risk.as_dict() if self.risk else None,
            "rejection_reason": self.rejection_reason,
            "audit": self.audit.as_dict() if self.audit else None,
        }


def analyse(request: ScanRequest, trail: AuditTrail | None = None) -> ScanResult:
    """Run a scan end to end and, when a trail is given, archive the outcome."""
    profile = profile_for(request.vendor)
    scan_id = request.scan_id or uuid.uuid4().hex
    raw = np.asarray(request.samples, dtype=float)

    gated = dsp.prepare_for_quality(raw, request.sample_rate_hz, request.mains_hz)
    quality = sqi.evaluate(gated, dsp.MODEL_SAMPLE_RATE_HZ)

    features: SdppgFeatures | None = None
    risk: RiskEstimate | None = None
    reason: str | None = None if quality.accepted else quality.reason

    if quality.accepted:
        conditioned = dsp.condition(raw, request.sample_rate_hz, request.mains_hz)
        try:
            features = extract_features(conditioned, dsp.MODEL_SAMPLE_RATE_HZ)
            risk = estimate_risk(request.patient, features.aging_index, features.d_over_a)
        except WaveExtractionError as error:
            reason = str(error)

    result = ScanResult(
        scan_id=scan_id,
        device=profile.display_name,
        accepted=risk is not None,
        quality=quality,
        features=features,
        risk=risk,
        rejection_reason=reason,
    )

    if trail is None:
        return result

    record = trail.append(
        scan_id=scan_id,
        device=profile.display_name,
        sample_rate_hz=request.sample_rate_hz,
        waveform=raw.tolist(),
        result=result.as_dict(),
    )
    return ScanResult(
        scan_id=result.scan_id,
        device=result.device,
        accepted=result.accepted,
        quality=result.quality,
        features=result.features,
        risk=result.risk,
        rejection_reason=result.rejection_reason,
        audit=record,
    )
