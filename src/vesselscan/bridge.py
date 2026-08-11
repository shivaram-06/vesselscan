"""Local middleware: universal handshake, ring buffering and async batching.

The bridge is written against the :class:`BleTransport` protocol rather than a
concrete BLE stack, so the same logic drives a real ``bleak`` connection, an
Android companion app or a replayed capture in tests.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable, Coroutine, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from .dsp import MODEL_SAMPLE_RATE_HZ
from .gatt import GattProfile, identify_device
from .ring_buffer import RingBuffer

logger = logging.getLogger(__name__)

WINDOW_SECONDS = 15.0


@dataclass(frozen=True)
class DiscoveredDevice:
    """A peripheral seen during a BLE scan."""

    address: str
    name: str | None
    service_uuids: tuple[str, ...] = ()


@dataclass(frozen=True)
class Batch:
    """One window of raw samples ready for cloud ingestion."""

    device_address: str
    vendor: str
    sample_rate_hz: float
    samples: list[float]

    def as_payload(self) -> dict[str, object]:
        return {
            "device_address": self.device_address,
            "vendor": self.vendor,
            "sample_rate_hz": self.sample_rate_hz,
            "samples": self.samples,
        }


class BleTransport(Protocol):
    """The subset of a BLE stack the bridge depends on."""

    async def scan(self, timeout: float) -> Sequence[DiscoveredDevice]: ...

    async def connect(self, address: str) -> None: ...

    async def disconnect(self, address: str) -> None: ...

    def notifications(self, address: str, characteristic_uuid: str) -> AsyncIterator[bytes]: ...


@dataclass(frozen=True)
class Handshake:
    """Result of matching a discovered peripheral to a translation profile."""

    device: DiscoveredDevice
    profile: GattProfile


class UniversalBridge:
    """Streams normalised sample batches from any supported wearable."""

    def __init__(
        self,
        transport: BleTransport,
        window_seconds: float = WINDOW_SECONDS,
        target_rate_hz: float = MODEL_SAMPLE_RATE_HZ,
    ) -> None:
        self._transport = transport
        self._window_seconds = window_seconds
        self._target_rate_hz = target_rate_hz

    async def handshake(self, timeout: float = 5.0) -> Handshake:
        """Scan for peripherals and select the first one we can translate."""
        devices = await self._transport.scan(timeout)
        if not devices:
            raise RuntimeError("no BLE peripherals found")
        device = devices[0]
        profile = identify_device(device.name, device.service_uuids)
        logger.info("matched %s to profile %s", device.name or device.address, profile.vendor)
        return Handshake(device=device, profile=profile)

    async def stream_batches(
        self, handshake: Handshake, max_batches: int | None = None
    ) -> AsyncIterator[Batch]:
        """Yield one batch per filled window until the notifications stop.

        Notification payloads are decoded and pushed into a circular buffer, so
        a stalled consumer drops the oldest samples instead of growing memory.
        """
        profile = handshake.profile
        buffer = RingBuffer(self._window_seconds, profile.nominal_rate_hz)
        emitted = 0

        await self._transport.connect(handshake.device.address)
        try:
            notifications = self._transport.notifications(
                handshake.device.address, profile.characteristic_uuid
            )
            async for payload in notifications:
                buffer.extend(profile.decode(payload))
                if not buffer.is_full:
                    continue
                yield Batch(
                    device_address=handshake.device.address,
                    vendor=profile.vendor.value,
                    sample_rate_hz=profile.nominal_rate_hz,
                    samples=buffer.snapshot().tolist(),
                )
                buffer.clear()
                emitted += 1
                if max_batches is not None and emitted >= max_batches:
                    return
        finally:
            await self._transport.disconnect(handshake.device.address)

    async def run(
        self,
        sink: Callable[[Batch], Coroutine[Any, Any, None]],
        timeout: float = 5.0,
        max_batches: int | None = None,
    ) -> int:
        """Drive a full session, forwarding each batch to ``sink`` concurrently.

        Uploads run as background tasks so a slow network round trip never
        blocks sample acquisition.
        """
        handshake = await self.handshake(timeout)
        pending: list[asyncio.Task[None]] = []
        async for batch in self.stream_batches(handshake, max_batches):
            pending.append(asyncio.create_task(sink(batch)))
        if pending:
            await asyncio.gather(*pending)
        return len(pending)
