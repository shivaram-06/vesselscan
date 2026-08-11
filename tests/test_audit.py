from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from vesselscan.audit import GENESIS_HASH, AuditTrail, LocalObjectStore, ScanIdError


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


@pytest.mark.parametrize("scan_id", ["../escape", "a/b", "", "x" * 65, "with space"])
def test_scan_ids_that_could_escape_the_archive_are_rejected(tmp_path, scan_id):
    trail = _trail(tmp_path)
    with pytest.raises(ScanIdError):
        trail.append(scan_id, "Garmin", 25.0, [1.0], {"accepted": True})
    assert list(tmp_path.rglob("record.json")) == []


def test_reusing_a_scan_id_is_refused_and_leaves_the_chain_intact(tmp_path):
    trail = _trail(tmp_path)
    first = trail.append("scan-1", "Garmin", 25.0, [1.0], {"accepted": True})
    with pytest.raises(ScanIdError):
        trail.append("scan-1", "Garmin", 25.0, [2.0], {"accepted": False})
    assert trail.verify()
    assert trail.head_hash() == first.entry_hash


def test_concurrent_appends_produce_a_verifiable_chain(tmp_path):
    trail = _trail(tmp_path)
    with ThreadPoolExecutor(max_workers=8) as pool:
        records = list(
            pool.map(
                lambda index: trail.append(
                    f"scan-{index:03d}", "WearOS", 50.0, [float(index)], {"accepted": True}
                ),
                range(24),
            )
        )
    assert len({record.entry_hash for record in records}) == len(records)
    assert trail.verify()
