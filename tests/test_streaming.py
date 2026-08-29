"""Tests for the MJPEG broadcaster.

The three properties worth protecting here are the ones that are invisible
until the day the Pi is under load:

* the publisher (the camera's capture thread) is never made to wait;
* a viewer on a bad connection degrades **its own** stream and nobody else's;
* the client limit and the frame-rate limit actually hold.

Frames are published with explicit timestamps rather than ``time.time()``, so
the ``mjpeg_fps`` throttle is exercised exactly instead of approximately, and
nothing here has to sleep to make a rate limit elapse.

Every ``await`` on a client is bounded, and the generators are always closed --
an un-awaited ``aclose`` leaves a subscription behind and the next assertion on
``client_count`` becomes a mystery.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator

import pytest

from pisentry.config import Config
from pisentry.streaming.mjpeg import (
    MULTIPART_BOUNDARY,
    MJPEGBroadcaster,
    TooManyClientsError,
    multipart_chunk,
)

#: No await in this module should take more than a scheduler tick.
TIMEOUT = 2.0


def jpeg(number: int) -> bytes:
    """A distinguishable stand-in for an encoded frame."""
    return b"\xff\xd8" + f"frame-{number:03d}".encode() + b"\xff\xd9"


def payload_of(chunk: bytes) -> bytes:
    """Pull the JPEG back out of one multipart part."""
    _headers, _, body = chunk.partition(b"\r\n\r\n")
    assert body.endswith(b"\r\n")
    return body[:-2]


async def next_chunk(stream: AsyncIterator[bytes]) -> bytes:
    """``anext`` with a deadline, so a stalled client fails instead of hanging.

    ``asyncio.wait_for`` would cancel the pending ``__anext__`` on timeout,
    which throws ``CancelledError`` into the generator and unsubscribes it --
    correct in production, but it turns a missing frame into a cascade of
    confusing teardown errors. Waiting explicitly keeps the failure readable.
    """
    task = asyncio.ensure_future(stream.__anext__())
    done, _pending = await asyncio.wait({task}, timeout=TIMEOUT)
    if task not in done:
        task.cancel()
        # Let the cancellation land before failing, or the generator is still
        # "running" and the test's own aclose() raises over the real failure.
        with contextlib.suppress(asyncio.CancelledError, StopAsyncIteration):
            await task
        raise AssertionError(f"no frame within {TIMEOUT}s")
    return task.result()


# ======================================================================
# Framing
# ======================================================================
def test_multipart_framing_is_byte_exact() -> None:
    """The browser parses these bytes literally; a stray CRLF breaks the feed."""
    body = b"\xff\xd8payload\xff\xd9"
    assert multipart_chunk(body) == (
        b"--pisentryframe\r\n"
        b"Content-Type: image/jpeg\r\n"
        b"Content-Length: 11\r\n"
        b"\r\n" + body + b"\r\n"
    )
    assert MULTIPART_BOUNDARY == "pisentryframe"


async def test_the_stream_yields_exactly_that_framing(config: Config) -> None:
    broadcaster = MJPEGBroadcaster(config.streaming)
    broadcaster.publish_jpeg(jpeg(1), 100.0)
    stream = broadcaster.stream()
    try:
        assert await next_chunk(stream) == multipart_chunk(jpeg(1))
    finally:
        await stream.aclose()


# ======================================================================
# Fan-out
# ======================================================================
async def test_several_clients_each_get_every_frame(config: Config) -> None:
    broadcaster = MJPEGBroadcaster(config.streaming)
    broadcaster.publish_jpeg(jpeg(0), 100.0)

    streams = [broadcaster.stream() for _ in range(3)]
    try:
        # Subscription happens on the first __anext__, and a new client is
        # primed with the latest frame so the browser paints immediately.
        assert [payload_of(await next_chunk(s)) for s in streams] == [jpeg(0)] * 3
        assert broadcaster.client_count == 3

        broadcaster.publish_jpeg(jpeg(1), 101.0)
        assert [payload_of(await next_chunk(s)) for s in streams] == [jpeg(1)] * 3
    finally:
        for stream in streams:
            await stream.aclose()
    assert broadcaster.client_count == 0


async def test_a_new_client_is_primed_with_the_latest_frame(config: Config) -> None:
    """Without priming a viewer stares at nothing until the next capture."""
    broadcaster = MJPEGBroadcaster(config.streaming)
    assert broadcaster.latest() is None
    broadcaster.publish_jpeg(jpeg(7), 100.0)
    assert broadcaster.latest() == (jpeg(7), 100.0)

    stream = broadcaster.stream()
    try:
        assert payload_of(await next_chunk(stream)) == jpeg(7)
    finally:
        await stream.aclose()


async def test_a_slow_client_drops_its_own_oldest_frames(config: Config) -> None:
    """The core back-pressure rule, and the reason nothing here can stall.

    ``fast`` drains every frame; ``slow`` never reads after subscribing. The
    publisher must stay non-blocking, ``fast`` must see the whole sequence, and
    ``slow`` must end up holding the *newest* frames -- not the oldest, and not
    an unbounded backlog.
    """
    config.streaming.client_queue_size = 2
    broadcaster = MJPEGBroadcaster(config.streaming)
    broadcaster.publish_jpeg(jpeg(0), 100.0)

    fast = broadcaster.stream()
    slow = broadcaster.stream()
    try:
        seen = [payload_of(await next_chunk(fast))]
        assert payload_of(await next_chunk(slow)) == jpeg(0)

        started = time.perf_counter()
        for number in range(1, 8):
            broadcaster.publish_jpeg(jpeg(number), 100.0 + number)
            await asyncio.sleep(0)  # let the queued hand-offs run
            seen.append(payload_of(await next_chunk(fast)))
        elapsed = time.perf_counter() - started
        assert elapsed < 1.0, "publishing waited on a client"

        assert seen == [jpeg(n) for n in range(8)]
        # The slow client kept only the last `client_queue_size` frames.
        assert [payload_of(await next_chunk(slow)) for _ in range(2)] == [jpeg(6), jpeg(7)]

        viewers = broadcaster.status()["viewers"]
        dropped = {viewer["id"]: viewer["dropped"] for viewer in viewers}
        assert dropped[1] == 0, "the client that kept up dropped nothing"
        assert dropped[2] == 5, "the slow client dropped every frame it outran"
    finally:
        await fast.aclose()
        await slow.aclose()


async def test_frames_published_from_a_worker_thread_arrive(config: Config) -> None:
    """publish_jpeg() is called from the capture thread, never from the loop."""
    broadcaster = MJPEGBroadcaster(config.streaming)
    broadcaster.publish_jpeg(jpeg(0), 100.0)
    stream = broadcaster.stream()
    try:
        await next_chunk(stream)
        await asyncio.to_thread(broadcaster.publish_jpeg, jpeg(1), 200.0)
        assert payload_of(await next_chunk(stream)) == jpeg(1)
    finally:
        await stream.aclose()


# ======================================================================
# Limits
# ======================================================================
async def test_the_client_limit_is_enforced_and_recovers(config: Config) -> None:
    config.streaming.max_clients = 2
    broadcaster = MJPEGBroadcaster(config.streaming)
    broadcaster.publish_jpeg(jpeg(0), 100.0)

    accepted = [broadcaster.stream() for _ in range(2)]
    refused = broadcaster.stream()
    try:
        for stream in accepted:
            await next_chunk(stream)
        assert broadcaster.client_count == 2

        with pytest.raises(TooManyClientsError, match="2 viewer"):
            await refused.__anext__()
        # A refusal must not consume a slot on the way out.
        assert broadcaster.client_count == 2
        assert broadcaster.status()["clients_rejected"] == 1

        await accepted[0].aclose()
        assert broadcaster.client_count == 1
        # ...and the freed slot is usable again.
        replacement = broadcaster.stream()
        assert payload_of(await next_chunk(replacement)) == jpeg(0)
        await replacement.aclose()
    finally:
        for stream in (*accepted, refused):
            await stream.aclose()
    assert broadcaster.client_count == 0


async def test_disconnecting_mid_frame_still_unsubscribes(config: Config) -> None:
    """A browser closing its tab arrives as a cancellation inside `await`."""
    broadcaster = MJPEGBroadcaster(config.streaming)
    stream = broadcaster.stream()
    pending = asyncio.ensure_future(stream.__anext__())
    await asyncio.sleep(0)  # let the generator subscribe and block
    assert broadcaster.client_count == 1

    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    await stream.aclose()
    assert broadcaster.client_count == 0


def test_the_frame_rate_is_throttled_for_viewers(config: Config) -> None:
    """A 50 fps publisher must not become a 50 fps push at four browsers."""
    config.streaming.mjpeg_fps = 10  # one frame per 100 ms
    broadcaster = MJPEGBroadcaster(config.streaming)

    # 60 ms apart: every other frame clears the 100 ms gate.
    stamps = [100.0 + number * 0.06 for number in range(11)]
    for number, stamp in enumerate(stamps):
        broadcaster.publish_jpeg(jpeg(number), stamp)

    status = broadcaster.status()
    assert status["frames_published"] == 11
    assert status["frames_throttled"] == 5
    # The still image stays as fresh as the sensor even while throttled.
    assert broadcaster.latest() == (jpeg(10), stamps[-1])


async def test_throttled_frames_never_reach_a_client(config: Config) -> None:
    config.streaming.mjpeg_fps = 10
    config.streaming.client_queue_size = 8
    broadcaster = MJPEGBroadcaster(config.streaming)
    broadcaster.publish_jpeg(jpeg(0), 100.0)

    stream = broadcaster.stream()
    try:
        assert payload_of(await next_chunk(stream)) == jpeg(0)
        for number in range(1, 11):
            broadcaster.publish_jpeg(jpeg(number), 100.0 + number * 0.06)
            await asyncio.sleep(0)
        delivered = [payload_of(await next_chunk(stream)) for _ in range(5)]
        assert delivered == [jpeg(2), jpeg(4), jpeg(6), jpeg(8), jpeg(10)]
    finally:
        await stream.aclose()


# ======================================================================
# Housekeeping
# ======================================================================
def test_publishing_with_no_clients_is_harmless(config: Config) -> None:
    broadcaster = MJPEGBroadcaster(config.streaming)
    broadcaster.publish_jpeg(b"", 100.0)  # an empty frame is simply ignored
    assert broadcaster.latest() is None
    broadcaster.publish_jpeg(jpeg(1), 101.0)
    assert broadcaster.latest() == (jpeg(1), 101.0)
    assert broadcaster.client_count == 0


def test_status_reports_the_configured_limits(config: Config) -> None:
    broadcaster = MJPEGBroadcaster(config.streaming)
    status = broadcaster.status()
    assert status["max_clients"] == config.streaming.max_clients
    assert status["queue_size"] == config.streaming.client_queue_size
    assert status["mjpeg_fps"] == float(config.streaming.mjpeg_fps)
    assert status["boundary"] == MULTIPART_BOUNDARY
    assert status["clients"] == 0
    assert status["viewers"] == []
