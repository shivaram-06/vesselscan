"""Concrete BLE transports for :class:`~vesselscan.bridge.UniversalBridge`."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from typing import Any

from .bridge import DiscoveredDevice

_NOTIFICATION_QUEUE_SIZE = 256
_DISCONNECTED = object()


class BleakTransport:
    """Cross-platform BLE transport backed by ``bleak``.

    ``bleak`` is an optional dependency (``pip install vesselscan[ble]``) and is
    imported lazily so the analysis pipeline runs on machines without a radio.
    """

    def __init__(self) -> None:
        from bleak import BleakClient, BleakScanner  # noqa: PLC0415 - optional dependency

        self._scanner_cls = BleakScanner
        self._client_cls = BleakClient
        self._clients: dict[str, Any] = {}
        self._queues: dict[str, asyncio.Queue[object]] = {}

    async def scan(self, timeout: float) -> Sequence[DiscoveredDevice]:
        found = await self._scanner_cls.discover(timeout=timeout, return_adv=True)
        return [
            DiscoveredDevice(
                address=device.address,
                name=device.name,
                service_uuids=tuple(advertisement.service_uuids),
            )
            for device, advertisement in found.values()
        ]

    async def connect(self, address: str) -> None:
        loop = asyncio.get_running_loop()

        def on_disconnect(_: Any) -> None:
            queue = self._queues.get(address)
            if queue is not None:
                loop.call_soon_threadsafe(queue.put_nowait, _DISCONNECTED)

        client = self._client_cls(address, disconnected_callback=on_disconnect)
        await client.connect()
        self._clients[address] = client

    async def disconnect(self, address: str) -> None:
        client = self._clients.pop(address, None)
        if client is not None:
            await client.disconnect()

    async def notifications(
        self, address: str, characteristic_uuid: str
    ) -> AsyncIterator[bytes]:
        """Bridge bleak's callback API onto an async iterator.

        A bounded queue applies backpressure: if the consumer falls behind, the
        oldest pending packet is dropped rather than growing the queue without
        limit. Packets are the only thing that wakes the consumer, so the
        disconnect callback pushes a sentinel — otherwise a watch that drops
        the link would park the session forever.
        """
        client = self._clients[address]
        queue: asyncio.Queue[object] = asyncio.Queue(maxsize=_NOTIFICATION_QUEUE_SIZE)
        self._queues[address] = queue

        def on_packet(_: Any, payload: bytearray) -> None:
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(bytes(payload))

        await client.start_notify(characteristic_uuid, on_packet)
        try:
            while True:
                packet = await queue.get()
                if not isinstance(packet, bytes):  # _DISCONNECTED sentinel
                    return
                yield packet
        finally:
            self._queues.pop(address, None)
            if client.is_connected:
                await client.stop_notify(characteristic_uuid)
