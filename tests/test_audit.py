from __future__ import annotations

import json

from vesselscan.audit import GENESIS_HASH, AuditTrail, LocalObjectStore


def _trail(tmp_path) -> AuditTrail:
    return AuditTrail(LocalObjectStore(tmp_path))


def test_records_chain_to_the_previous_entry(tmp_path):
    trail = _trail(tmp_path)
    first = trail.append("scan-1", "Garmin", 25.0, [1.0, 2.0], {"accepted": True})
    second = trail.append("scan-2", "Garmin", 25.0, [3.0, 4.0], {"accepted": False})
    assert first.previous_hash == GENESIS_HASH
    assert second.previous_hash == first.entry_hash
    assert trail.verify()
    assert trail.head_hash() == second.entry_hash


def test_tampering_with_an_archived_waveform_breaks_verification(tmp_path):
    trail = _trail(tmp_path)
    trail.append("scan-1", "Apple Watch", 100.0, [1.0, 2.0, 3.0], {"accepted": True})
    trail.append("scan-2", "Apple Watch", 100.0, [4.0, 5.0], {"accepted": True})

    waveform_path = tmp_path / "scans" / "scan-1" / "waveform.json"
    payload = json.loads(waveform_path.read_text())
    payload["samples"] = [9.9, 9.9, 9.9]
    waveform_path.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))

    assert not trail.verify()


def test_tampering_with_a_record_header_breaks_verification(tmp_path):
    trail = _trail(tmp_path)
    trail.append("scan-1", "WearOS", 50.0, [1.0], {"accepted": True})

    record_path = tmp_path / "scans" / "scan-1" / "record.json"
    record = json.loads(record_path.read_text())
    record["device"] = "Garmin"
    record_path.write_text(json.dumps(record, sort_keys=True, separators=(",", ":")))

    assert not trail.verify()


def test_empty_trail_verifies(tmp_path):
    trail = _trail(tmp_path)
    assert trail.verify()
    assert trail.head_hash() == GENESIS_HASH
    assert trail.records() == []
