"""Tamper-evident audit trail for raw waveforms and their verdicts.

Records form a hash chain: every entry commits to the SHA-256 of the previous
one, so altering an archived scan invalidates every record written after it.
Storage is pluggable — a local directory for development, Google Cloud Storage
in production.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

GENESIS_HASH = "0" * 64


class ObjectStore(Protocol):
    """Minimal blob store interface shared by the local and GCS backends."""

    def put(self, key: str, payload: bytes) -> None: ...

    def get(self, key: str) -> bytes: ...

    def list_keys(self, prefix: str) -> list[str]: ...


class LocalObjectStore:
    """Filesystem backed store used for development and tests."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.root / key

    def put(self, key: str, payload: bytes) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)

    def get(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def list_keys(self, prefix: str) -> list[str]:
        base = self.root / prefix
        if not base.exists():
            return []
        return sorted(
            str(path.relative_to(self.root)) for path in base.rglob("*") if path.is_file()
        )


class GcsObjectStore:
    """Google Cloud Storage backend.

    ``google-cloud-storage`` is an optional dependency; it is imported lazily so
    the analysis pipeline runs without cloud credentials.
    """

    def __init__(self, bucket_name: str, client: Any | None = None) -> None:
        if client is None:
            from google.cloud import storage  # noqa: PLC0415 - optional dependency

            client = storage.Client()
        self._bucket = client.bucket(bucket_name)

    def put(self, key: str, payload: bytes) -> None:
        self._bucket.blob(key).upload_from_string(payload, content_type="application/json")

    def get(self, key: str) -> bytes:
        return bytes(self._bucket.blob(key).download_as_bytes())

    def list_keys(self, prefix: str) -> list[str]:
        return sorted(blob.name for blob in self._bucket.list_blobs(prefix=prefix))


@dataclass(frozen=True)
class AuditRecord:
    """One immutable entry of the scan ledger."""

    scan_id: str
    recorded_at: str
    device: str
    sample_rate_hz: float
    waveform_sha256: str
    result_sha256: str
    previous_hash: str
    entry_hash: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _canonical(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()


class AuditTrail:
    """Append-only, hash-chained ledger of every analysed scan."""

    def __init__(self, store: ObjectStore, prefix: str = "scans") -> None:
        self._store = store
        self._prefix = prefix.strip("/")

    def _record_key(self, scan_id: str) -> str:
        return f"{self._prefix}/{scan_id}/record.json"

    def _waveform_key(self, scan_id: str) -> str:
        return f"{self._prefix}/{scan_id}/waveform.json"

    def _record_keys(self) -> list[str]:
        return [key for key in self._store.list_keys(self._prefix) if key.endswith("record.json")]

    def head_hash(self) -> str:
        """Hash of the most recent entry, or the genesis hash for an empty trail."""
        records = self.records()
        return records[-1].entry_hash if records else GENESIS_HASH

    def append(  # noqa: PLR0913, PLR0917 - one archived scan needs all of these
        self,
        scan_id: str,
        device: str,
        sample_rate_hz: float,
        waveform: Sequence[float],
        result: dict[str, Any],
        recorded_at: datetime | None = None,
    ) -> AuditRecord:
        """Archive a waveform plus its verdict and link it into the chain."""
        waveform_payload = _canonical(
            {"scan_id": scan_id, "sample_rate_hz": sample_rate_hz, "samples": list(waveform)}
        )
        self._store.put(self._waveform_key(scan_id), waveform_payload)

        previous_hash = self.head_hash()
        timestamp = (recorded_at or datetime.now(timezone.utc)).isoformat()
        header = {
            "scan_id": scan_id,
            "recorded_at": timestamp,
            "device": device,
            "sample_rate_hz": sample_rate_hz,
            "waveform_sha256": _sha256(waveform_payload),
            "result_sha256": _sha256(_canonical(result)),
            "previous_hash": previous_hash,
        }
        record = AuditRecord(
            scan_id=scan_id,
            recorded_at=timestamp,
            device=device,
            sample_rate_hz=sample_rate_hz,
            waveform_sha256=str(header["waveform_sha256"]),
            result_sha256=str(header["result_sha256"]),
            previous_hash=previous_hash,
            entry_hash=_sha256(_canonical(header)),
        )
        self._store.put(self._record_key(scan_id), _canonical(record.as_dict()))
        return record

    def _load_record(self, key: str) -> AuditRecord:
        payload: dict[str, Any] = json.loads(self._store.get(key))
        return AuditRecord(
            scan_id=str(payload["scan_id"]),
            recorded_at=str(payload["recorded_at"]),
            device=str(payload["device"]),
            sample_rate_hz=float(payload["sample_rate_hz"]),
            waveform_sha256=str(payload["waveform_sha256"]),
            result_sha256=str(payload["result_sha256"]),
            previous_hash=str(payload["previous_hash"]),
            entry_hash=str(payload["entry_hash"]),
        )

    def records(self) -> list[AuditRecord]:
        """Every record, ordered by recording time."""
        loaded = [self._load_record(key) for key in self._record_keys()]
        return sorted(loaded, key=lambda record: record.recorded_at)

    def verify(self) -> bool:
        """Recompute the chain and confirm no archived entry was altered."""
        previous_hash = GENESIS_HASH
        for record in self.records():
            header = record.as_dict()
            expected_hash = header.pop("entry_hash")
            if header["previous_hash"] != previous_hash:
                return False
            if _sha256(_canonical(header)) != expected_hash:
                return False
            stored_waveform = self._store.get(self._waveform_key(record.scan_id))
            if _sha256(stored_waveform) != record.waveform_sha256:
                return False
            previous_hash = expected_hash
        return True
