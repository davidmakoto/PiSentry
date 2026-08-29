"""MJPEG fan-out: one capture thread publishes, many browsers consume.

``multipart/x-mixed-replace`` is the lowest-friction way to put live video in a
browser: ``<img src="/stream.mjpg">`` works with no JavaScript, no codec
negotiation and no WebRTC signalling. The price is that every viewer needs its
own copy of every frame, which is exactly the thing that must not be allowed to
slow the sensor down.

Three rules follow from that, and they are the whole design:

**The publisher never blocks and never awaits.** :meth:`MJPEGBroadcaster.
publish_jpeg` is called from the camera's capture thread, which also feeds the
recorder and the detectors; a stall there costs recorded video. So publishing
does no I/O, takes one short lock, and hands each subscriber its frame with
``loop.call_soon_threadsafe``. It is deliberately *not* ``async``: the capture
thread has no event loop and must never wait for one.

**Every client is bounded, and a slow one only hurts itself.** Each subscriber
owns an :class:`asyncio.Queue` of ``client_queue_size`` frames. When it is full
the *oldest* queued frame is discarded to make room for the new one. Dropping
the newest instead would show a viewer on a slow link an ever-growing lag; an
unbounded queue would turn that lag into unbounded memory. Live video is only
useful if it is live, so old frames are the ones worth throwing away.

**Clients are capped and the rate is capped.** ``max_clients`` refusals raise
:class:`TooManyClientsError` out of :meth:`MJPEGBroadcaster.stream` so the web
layer can answer 503 before any bytes are written, and ``mjpeg_fps`` throttles
the fan-out so a 30 fps sensor does not push 30 fps at four browsers. Both
limits exist to protect the Pi's CPU, which the recorder has first claim on.

Queues are only ever mutated from the loop thread that owns them: the capture
thread schedules :meth:`MJPEGBroadcaster._offer` onto each client's loop rather
than touching ``asyncio.Queue`` (which is not thread-safe) itself. The client
list is guarded by a plain :class:`threading.Lock` held for a few instructions.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import threading
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    from pisentry.config import StreamingConfig

log = logging.getLogger(__name__)

#: Separator between parts of the ``multipart/x-mixed-replace`` body. It is
#: exported because the web layer has to repeat it verbatim in the response's
#: ``Content-Type`` header -- a mismatch there and the browser shows nothing.
#: Any token would do; this one cannot occur inside JPEG data.
MULTIPART_BOUNDARY = "pisentryframe"

#: Sent once before the first part. Some clients tolerate a body that starts
#: straight with ``--boundary``, but the RFC 2046 shape (a preamble, then the
#: delimiter) is what every browser and ``ffmpeg -i`` expects.
_PART_HEADER = "--{boundary}\r\nContent-Type: image/jpeg\r\nContent-Length: {length}\r\n\r\n"


class TooManyClientsError(Exception):
    """Raised by :meth:`MJPEGBroadcaster.stream` past ``max_clients``.

    The web layer turns this into ``503 Service Unavailable``. It is a distinct
    exception type (rather than, say, returning ``None``) so that the refusal
    cannot be mistaken for a stream that simply ended.
    """


def multipart_chunk(jpeg: bytes, boundary: str = MULTIPART_BOUNDARY) -> bytes:
    """Frame one JPEG as a complete multipart part.

    ``Content-Length`` is included because without it a client has to scan for
    the next boundary inside binary data, which is both slower and ambiguous.
    The trailing CRLF terminates the part body before the next delimiter.
    """
    header = _PART_HEADER.format(boundary=boundary, length=len(jpeg))
    return header.encode("ascii") + jpeg + b"\r\n"


@dataclass(slots=True)
class _Client:
    """One connected viewer: its queue, its loop and its own drop count."""

    id: int
    loop: asyncio.AbstractEventLoop
    queue: asyncio.Queue[tuple[bytes, float]]
    subscribed_at: float
    delivered: int = 0
    dropped: int = 0
    #: Set once the client's loop is gone, so a doomed client is only reported
    #: (and removed) once no matter how many frames are published meanwhile.
    lost: bool = field(default=False)


class MJPEGBroadcaster:
    """Implements :class:`~pisentry.camera.base.FrameSink`.

    Lifecycle is implicit: there is no ``start``/``stop``. The object is created
    with the app and simply holds whatever clients are currently connected, so
    it is safe to publish into before, between and after any client exists.
    """

    #: Exposed on the instance too, because the web layer asks the broadcaster
    #: for its boundary before falling back to the module constant.
    MULTIPART_BOUNDARY = MULTIPART_BOUNDARY

    def __init__(self, config: StreamingConfig) -> None:
        self.config = config
        self._max_clients = int(config.max_clients)
        self._queue_size = int(config.client_queue_size)
        self._min_interval = 1.0 / float(config.mjpeg_fps)

        self._lock = threading.Lock()
        self._clients: list[_Client] = []
        self._ids = itertools.count(1)

        # A single immutable tuple, swapped atomically, so `latest()` can be
        # read from any thread without taking the lock.
        self._latest: tuple[bytes, float] | None = None

        # Capture-thread-only state: no lock needed, one writer.
        self._last_sent_ts = 0.0

        # Counters are plain ints. They are incremented from the capture thread
        # and from client loops, and only ever read for `status()`, where an
        # occasional lost increment is worth far less than a lock on the hot path.
        self._frames_published = 0
        self._frames_throttled = 0
        self._frames_dropped = 0
        self._frames_delivered = 0
        self._clients_rejected = 0
        self._clients_total = 0

    # -- capture thread ---------------------------------------------------
    def publish_jpeg(self, jpeg: bytes, timestamp: float) -> None:
        """Offer one frame to every viewer. Never blocks, awaits or raises.

        The frame is cached for ``/snapshot.jpg`` *before* the rate limit is
        applied, so a still is always as fresh as the sensor even when the live
        fan-out is throttled down to ``mjpeg_fps``.
        """
        if not jpeg:
            return
        self._frames_published += 1
        self._latest = (jpeg, timestamp)

        # Throttling is driven by the caller's timestamp rather than the clock
        # so it stays exact under test and immune to scheduling jitter. A
        # negative delta (clock step, replayed frames) always passes: better a
        # brief burst than a stream that stalls until the clock catches up.
        elapsed = timestamp - self._last_sent_ts
        if 0.0 <= elapsed < self._min_interval:
            self._frames_throttled += 1
            return
        self._last_sent_ts = timestamp

        with self._lock:
            if not self._clients:
                return
            clients = list(self._clients)
        for client in clients:
            try:
                client.loop.call_soon_threadsafe(self._offer, client, jpeg, timestamp)
            except RuntimeError:
                # The client's loop has closed, so its `finally` will never run
                # and it would otherwise occupy a slot forever.
                self._forget(client)

    # -- client loop threads ----------------------------------------------
    def _offer(self, client: _Client, jpeg: bytes, timestamp: float) -> None:
        """Enqueue a frame for one client. Runs on that client's loop thread.

        Keeping every ``asyncio.Queue`` mutation on its own loop thread is what
        makes the hand-off correct: the queue is not thread-safe, and the
        capture thread only ever schedules this callback.
        """
        queue = client.queue
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:  # pragma: no cover - drained meanwhile
                pass
            else:
                client.dropped += 1
                self._frames_dropped += 1
        try:
            queue.put_nowait((jpeg, timestamp))
        except asyncio.QueueFull:  # pragma: no cover - we just made room
            client.dropped += 1
            self._frames_dropped += 1

    async def stream(self) -> AsyncIterator[bytes]:
        """Yield multipart parts for one HTTP client until it disconnects.

        This is an async *generator*, so the body (subscription included) does
        not run until the first ``__anext__``. That is deliberate: it means the
        subscription happens on the serving loop, which is the loop whose
        ``call_soon_threadsafe`` the capture thread must use, and it is where
        :class:`TooManyClientsError` surfaces for the web layer to catch.

        Unsubscription is in a ``finally`` so it also runs when the browser
        disappears -- which arrives as ``GeneratorExit`` or ``CancelledError``
        thrown into the ``await`` below, not as a normal return.
        """
        client = self._subscribe()
        log.info("mjpeg client %d connected (%d total)", client.id, self.client_count)
        try:
            while True:
                jpeg, _timestamp = await client.queue.get()
                client.delivered += 1
                self._frames_delivered += 1
                yield multipart_chunk(jpeg)
        finally:
            self._forget(client)
            log.info(
                "mjpeg client %d disconnected after %d frame(s), %d dropped (%d left)",
                client.id,
                client.delivered,
                client.dropped,
                self.client_count,
            )

    # -- subscription bookkeeping -----------------------------------------
    def _subscribe(self) -> _Client:
        """Register the calling coroutine's loop as a viewer, or refuse."""
        loop = asyncio.get_running_loop()
        client = _Client(
            id=next(self._ids),
            loop=loop,
            queue=asyncio.Queue(maxsize=self._queue_size),
            subscribed_at=time.time(),
        )
        with self._lock:
            if len(self._clients) >= self._max_clients:
                self._clients_rejected += 1
                raise TooManyClientsError(
                    f"the live preview is limited to {self._max_clients} viewer(s)"
                )
            self._clients.append(client)
            self._clients_total += 1
        # Prime the new client with the most recent frame so the browser paints
        # something immediately instead of staring at the next capture. Safe to
        # touch the queue directly: `stream()` runs on the client's own loop.
        latest = self._latest
        if latest is not None:
            self._offer(client, *latest)
        return client

    def _forget(self, client: _Client) -> None:
        """Drop a client from the fan-out. Idempotent and safe from any thread."""
        with self._lock:
            if client.lost:
                return
            client.lost = True
            try:
                self._clients.remove(client)
            except ValueError:  # pragma: no cover - already removed
                pass

    # -- introspection ----------------------------------------------------
    def latest(self) -> tuple[bytes, float] | None:
        """The most recently published frame, or ``None`` before the first one.

        Serves ``/snapshot.jpg`` without waking the sensor: a dashboard tile or
        a scripted poll costs one attribute read.
        """
        return self._latest

    @property
    def client_count(self) -> int:
        """How many viewers are connected right now."""
        with self._lock:
            return len(self._clients)

    def status(self) -> dict[str, Any]:
        """Health snapshot for ``GET /api/status``. Never raises."""
        with self._lock:
            clients = list(self._clients)
        latest = self._latest
        return {
            "clients": len(clients),
            "max_clients": self._max_clients,
            "queue_size": self._queue_size,
            "mjpeg_fps": float(self.config.mjpeg_fps),
            "boundary": MULTIPART_BOUNDARY,
            "frames_published": self._frames_published,
            "frames_delivered": self._frames_delivered,
            "frames_throttled": self._frames_throttled,
            "frames_dropped": self._frames_dropped,
            "clients_total": self._clients_total,
            "clients_rejected": self._clients_rejected,
            "last_frame_at": latest[1] if latest else None,
            "last_frame_bytes": len(latest[0]) if latest else 0,
            "viewers": [
                {
                    "id": client.id,
                    "connected_for": round(time.time() - client.subscribed_at, 3),
                    "delivered": client.delivered,
                    "dropped": client.dropped,
                    "queued": client.queue.qsize(),
                }
                for client in clients
            ],
        }
