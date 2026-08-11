from __future__ import annotations

import struct

from vesselscan.gatt import (
    PROFILES,
    Vendor,
    decode_ascii_serial,
    decode_heart_rate_measurement,
    decode_uint16_le_stream,
    decode_uint24_le_stream,
    identify_device,
    profile_for,
)


def test_heart_rate_measurement_uint8_and_uint16():
    assert decode_heart_rate_measurement(bytes([0x00, 72])) == [72.0]
    assert decode_heart_rate_measurement(bytes([0x01]) + struct.pack("<H", 310)) == [310.0]


def test_heart_rate_measurement_rejects_truncated_packets():
    assert decode_heart_rate_measurement(b"") == []
    assert decode_heart_rate_measurement(bytes([0x01, 0x05])) == []


def test_uint16_stream_ignores_trailing_odd_byte():
    payload = struct.pack("<3H", 100, 200, 300) + b"\x99"
    assert decode_uint16_le_stream(payload) == [100.0, 200.0, 300.0]


def test_uint24_stream():
    assert decode_uint24_le_stream(bytes([0x01, 0x00, 0x01, 0xFF, 0xFF, 0xFF])) == [
        65537.0,
        16777215.0,
    ]


def test_ascii_serial_skips_garbage_tokens():
    assert decode_ascii_serial(b"12.5, 13.0, xx, 14") == [12.5, 13.0, 14.0]


def test_identify_device_by_name():
    assert identify_device("Galaxy Watch6").vendor is Vendor.WEAROS
    assert identify_device("Garmin Venu 3").vendor is Vendor.GARMIN
    assert identify_device("Apple Watch Series 9").vendor is Vendor.APPLE


def test_identify_device_by_service_uuid_when_name_unknown():
    profile = identify_device("XYZ-77", [PROFILES[Vendor.GARMIN].service_uuid.upper()])
    assert profile.vendor is Vendor.GARMIN


def test_identify_device_falls_back_to_generic():
    assert identify_device(None).vendor is Vendor.GENERIC
    assert identify_device("Fire-Boltt Ninja").vendor is Vendor.GENERIC


def test_profile_for_accepts_string():
    assert profile_for("apple") is PROFILES[Vendor.APPLE]
