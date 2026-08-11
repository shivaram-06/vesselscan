from __future__ import annotations

import asyncio
import struct
from collections.abc import AsyncIterator, Sequence

import pytest

from conftest import synthetic_ppg
from vesselscan.bridge import Batch, DiscoveredDevice, UniversalBridge
from vesselscan.gatt import Vendor


class FakeTransport:
    """Replays a canned sample stream as BLE notification packets."""

    def __init__(self, devices: Sequence[DiscoveredDevice], packets: Sequence[bytes]) -> None:
        self._devices = list(devices)
        self._packets = list(packets)
        self.connected: list[str] = []
        self.disconnected: list[str] = []

    async def scan(self, timeout: float) -> Sequence[DiscoveredDevice]:
        return self._devices

    async def connect(self, address: str) -> None:
        self.connected.append(address)

    async def disconnect(self, address: str) -> None:
        self.disconnected.append(address)

    async def notifications(self, address: str, characteristic_uuid: str) -> AsyncIterator[bytes]:
        for packet in self._packets:
            await asyncio.sleep(0)
            yield packet


def _garmin_packets(sample_count: int) -> list[bytes]:
    samples = ((synthetic_ppg(duration_s=180.0, sample_rate_hz=25.0) + 2) * 1000).astype(int)
    chunk = 10
    return [
        struct.pack(f"<{chunk}H", *samples[i : i + chunk])
        for i in range(0, sample_count, chunk)
    ]


def test_handshake_selects_matching_profile():
    transport = FakeTransport([DiscoveredDevice("AA:BB", "Garmin Venu 3")], [])
    bridge = UniversalBridge(transport)
    handshake = asyncio.run(bridge.handshake())
    assert handshake.profile.vendor is Vendor.GARMIN


def test_handshake_raises_when_nothing_is_advertising():
    bridge = UniversalBridge(FakeTransport([], []))
    with pytest.raises(RuntimeError, match="no BLE peripherals"):
        asyncio.run(bridge.handshake())


def test_batches_are_emitted_once_per_full_window():
    # 15 s window at Garmin's 25 Hz nominal rate = 375 samples per batch.
    transport = FakeTransport(
        [DiscoveredDevice("AA:BB", "Garmin Venu 3")], _garmin_packets(800)
    )
    bridge = UniversalBridge(transport)

    async def collect() -> list[Batch]:
        handshake = await bridge.handshake()
        return [batch async for batch in bridge.stream_batches(handshake)]

    batches = asyncio.run(collect())
    assert len(batches) == 2
    assert all(len(batch.samples) == 375 for batch in batches)
    assert batches[0].vendor == "garmin"
    assert transport.disconnected == ["AA:BB"]


def test_run_forwards_every_batch_to_the_sink():
    transport = FakeTransport(
        [DiscoveredDevice("AA:BB", "Garmin Venu 3")], _garmin_packets(800)
    )
    received: list[Batch] = []

    async def sink(batch: Batch) -> None:
        received.append(batch)

    count = asyncio.run(UniversalBridge(transport).run(sink))
    assert count == 2
    assert len(received) == 2
    assert received[0].as_payload()["sample_rate_hz"] == 25.0


def test_stream_stops_at_max_batches():
    transport = FakeTransport(
        [DiscoveredDevice("AA:BB", "Garmin Venu 3")], _garmin_packets(1600)
    )
    bridge = UniversalBridge(transport)

    async def collect() -> list[Batch]:
        handshake = await bridge.handshake()
        return [batch async for batch in bridge.stream_batches(handshake, max_batches=1)]

    assert len(asyncio.run(collect())) == 1
