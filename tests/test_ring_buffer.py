from __future__ import annotations

import pytest

from vesselscan.ring_buffer import RingBuffer


def test_capacity_derives_from_window_and_rate():
    buffer = RingBuffer(window_seconds=15.0, sample_rate_hz=100.0)
    assert buffer.capacity == 1500


def test_buffer_evicts_oldest_samples_and_stays_bounded():
    buffer = RingBuffer(window_seconds=1.0, sample_rate_hz=10.0)
    buffer.extend(range(25))
    assert len(buffer) == 10
    assert buffer.total_written == 25
    assert buffer.snapshot().tolist() == [float(v) for v in range(15, 25)]


def test_is_full_and_duration():
    buffer = RingBuffer(window_seconds=2.0, sample_rate_hz=5.0)
    buffer.extend(range(5))
    assert not buffer.is_full
    assert buffer.duration_seconds == pytest.approx(1.0)
    buffer.extend(range(5))
    assert buffer.is_full


def test_clear_resets_window_but_not_total():
    buffer = RingBuffer(window_seconds=1.0, sample_rate_hz=4.0)
    buffer.extend(range(4))
    buffer.clear()
    assert len(buffer) == 0
    assert buffer.total_written == 4


@pytest.mark.parametrize(("window", "rate"), [(0, 100), (15, 0), (-1, 10)])
def test_invalid_construction(window, rate):
    with pytest.raises(ValueError):
        RingBuffer(window, rate)
