"""GATT translation profiles for the universal hardware-agnostic bridge.

Every vendor exposes raw PPG through a different service/characteristic pair and
packs the samples differently.  A :class:`GattProfile` describes both, so the
rest of the pipeline only ever sees a plain list of floats plus a sampling rate.
"""

from __future__ import annotations

import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum


class Vendor(str, Enum):
    APPLE = "apple"
    GARMIN = "garmin"
    WEAROS = "wearos"
    GENERIC = "generic"


def _full_uuid(short: str) -> str:
    """Expand a 16-bit GATT UUID into its 128-bit Bluetooth base form."""
    return f"0000{short.lower()}-0000-1000-8000-00805f9b34fb"


def decode_heart_rate_measurement(payload: bytes) -> list[float]:
    """Decode a standard 0x2A37 Heart Rate Measurement packet.

    Bit 0 of the flags byte selects a uint8 or uint16 heart rate value; the
    remaining fields (energy expended, RR intervals) are not PPG data and are
    ignored.
    """
    if not payload:
        return []
    flags = payload[0]
    if flags & 0x01:
        if len(payload) < 3:
            return []
        return [float(struct.unpack_from("<H", payload, 1)[0])]
    if len(payload) < 2:
        return []
    return [float(payload[1])]


def decode_uint16_le_stream(payload: bytes) -> list[float]:
    """Decode a packed little-endian uint16 sample stream."""
    usable = len(payload) - (len(payload) % 2)
    return [float(v) for v in struct.unpack_from(f"<{usable // 2}H", payload, 0)]


def decode_uint24_le_stream(payload: bytes) -> list[float]:
    """Decode 24-bit little-endian samples, as emitted by most AFE4404 sensors."""
    samples: list[float] = []
    for offset in range(0, len(payload) - 2, 3):
        samples.append(
            float(payload[offset] | (payload[offset + 1] << 8) | (payload[offset + 2] << 16))
        )
    return samples


def decode_ascii_serial(payload: bytes) -> list[float]:
    """Decode comma/whitespace separated ASCII values from a BLE UART bridge."""
    text = payload.decode("ascii", errors="ignore").replace(",", " ")
    samples: list[float] = []
    for token in text.split():
        try:
            samples.append(float(token))
        except ValueError:
            continue
    return samples


@dataclass(frozen=True)
class GattProfile:
    """A vendor specific translation map from BLE bytes to PPG samples."""

    vendor: Vendor
    display_name: str
    service_uuid: str
    characteristic_uuid: str
    nominal_rate_hz: float
    decoder: Callable[[bytes], list[float]]
    name_prefixes: tuple[str, ...] = field(default=())
    notes: str = ""

    def decode(self, payload: bytes) -> list[float]:
        return self.decoder(payload)


PROFILES: dict[Vendor, GattProfile] = {
    Vendor.APPLE: GattProfile(
        vendor=Vendor.APPLE,
        display_name="Apple Watch (Series 6+)",
        service_uuid=_full_uuid("180d"),
        characteristic_uuid=_full_uuid("2a37"),
        nominal_rate_hz=1.0,
        decoder=decode_heart_rate_measurement,
        name_prefixes=("apple watch",),
        notes="HealthKit delivers batched 1 Hz values; upsampled to the model rate.",
    ),
    Vendor.GARMIN: GattProfile(
        vendor=Vendor.GARMIN,
        display_name="Garmin Connect IQ",
        service_uuid="0000ffe0-0000-1000-8000-00805f9b34fb",
        characteristic_uuid="0000ffe1-0000-1000-8000-00805f9b34fb",
        nominal_rate_hz=25.0,
        decoder=decode_uint16_le_stream,
        name_prefixes=("garmin", "forerunner", "venu", "fenix"),
        notes="Sensor stream exposed through a Connect IQ companion app.",
    ),
    Vendor.WEAROS: GattProfile(
        vendor=Vendor.WEAROS,
        display_name="WearOS (Samsung/Pixel)",
        service_uuid=_full_uuid("180d"),
        characteristic_uuid=_full_uuid("2a37"),
        nominal_rate_hz=50.0,
        decoder=decode_uint16_le_stream,
        name_prefixes=("galaxy watch", "pixel watch", "wear os"),
        notes="Android sensor APIs; motion artifacts require aggressive SQI gating.",
    ),
    Vendor.GENERIC: GattProfile(
        vendor=Vendor.GENERIC,
        display_name="Generic BLE (Fire-Boltt and others)",
        service_uuid="0000ffe0-0000-1000-8000-00805f9b34fb",
        characteristic_uuid="0000ffe1-0000-1000-8000-00805f9b34fb",
        nominal_rate_hz=100.0,
        decoder=decode_ascii_serial,
        name_prefixes=("fire-boltt", "noise", "boat"),
        notes="Raw UART over BLE with no standardised packet framing.",
    ),
}


def profile_for(vendor: Vendor | str) -> GattProfile:
    return PROFILES[Vendor(vendor)]


def identify_device(
    device_name: str | None, advertised_services: Sequence[str] = ()
) -> GattProfile:
    """Pick the translation profile for a discovered peripheral.

    The advertised name is the strongest signal; when it is missing or unknown
    the advertised service UUIDs are matched instead, and an unrecognised
    peripheral falls back to the generic serial profile.
    """
    lowered_name = (device_name or "").lower()
    for profile in PROFILES.values():
        if any(prefix in lowered_name for prefix in profile.name_prefixes):
            return profile

    advertised = {uuid.lower() for uuid in advertised_services}
    for vendor in (Vendor.WEAROS, Vendor.GARMIN):
        profile = PROFILES[vendor]
        if profile.service_uuid in advertised:
            return profile

    return PROFILES[Vendor.GENERIC]
