"""JSON API and media endpoints.

Every route here is deliberately thin: read ``request.app.state.ctx``, ask the
:class:`~pisentry.recording.index.Index` a question, shape the answer with a
Pydantic model. Response models are not decoration -- they are the contract
``docs/API.md`` documents and the browser code consumes, and they stop an
internal dataclass field (a filesystem path, say) from leaking into JSON by
accident.

Timestamps stay unix floats on the wire. Formatting them is a presentation
concern, and the browser knows the viewer's timezone while the Pi may not.

Database calls are blocking SQLite, so the JSON routes are declared ``def``
rather than ``async def``: FastAPI then runs them in its worker threadpool and
the event loop stays free to pump MJPEG frames. Only the genuinely async
streaming routes are ``async def``.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from pisentry.recording.index import Event, Index, Segment, Still
from pisentry.web.deps import get_ctx, resolve_media_path, status_payload

if TYPE_CHECKING:  # pragma: no cover - typing only
    from pisentry.context import AppContext

log = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["api"])
#: Live media lives at the root because ``<img src="/stream.mjpg">`` is what
#: every MJPEG-consuming tool expects; it is not part of the JSON API.
media_router = APIRouter(tags=["media"])

#: Hard ceiling on ``limit`` so one request cannot make the Pi materialise the
#: whole index. Chosen well above any UI page size.
MAX_LIMIT = 1000

#: How long ``/stream.mjpg`` waits for the broadcaster's first chunk before
#: giving up on turning a refusal into a clean 503 and just starting the
#: response. See :func:`stream_mjpeg`.
FIRST_CHUNK_TIMEOUT = 2.0

EventTypeName = Literal["motion", "human"]

#: Stills carry three kinds an event never does: ``heartbeat`` (the
#: proof-of-life capture), ``interval`` (a frame kept by ``stills.keep: all``
#: with nothing happening in it) and ``manual`` (an operator asked for one).
StillTypeName = Literal["motion", "human", "heartbeat", "interval", "manual"]


# ======================================================================
# Response models
# ======================================================================
class DayOut(BaseModel):
    """One calendar day that has footage, for the recordings browser."""

    day: str = Field(description="Local calendar day, YYYY-MM-DD")
    segments: int = Field(description="Number of live (non-deleted) segments")
    bytes: int = Field(description="Total size on disk of those segments")


class EventOut(BaseModel):
    """A motion/human event as the UI consumes it."""

    id: int
    camera_id: str
    type: str
    started_at: float
    ended_at: float | None = None
    duration: float | None = Field(default=None, description="Seconds, if the event has closed")
    score: float | None = None
    label: str | None = None
    segment_id: int | None = None
    #: Seconds from the start of ``segment_id``'s video. This is what makes the
    #: "jump to this event" links work, so it is computed server-side rather
    #: than making every client fetch the segment to subtract two numbers.
    offset: float | None = None
    thumbnail_url: str | None = None
    #: Stills saved for this event, oldest first, so ``still_ids[0]`` is the
    #: picture from the moment the event opened. Empty outside stills mode.
    still_ids: list[int] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def build(
        cls,
        event: Event,
        *,
        segment: Segment | None = None,
        stills: list[Still] | None = None,
    ) -> EventOut:
        duration = None if event.ended_at is None else max(0.0, event.ended_at - event.started_at)
        offset = None
        if segment is not None and segment.id == event.segment_id:
            offset = max(0.0, event.started_at - segment.started_at)
        thumbnail_url = f"/api/events/{event.id}/thumbnail" if event.thumbnail else None
        if thumbnail_url is None and stills:
            # A stills camera writes no thumbnails -- the saved image is better
            # than a re-encode of the preview, and one encode per event is real
            # money on that board. The first still is the event's picture.
            thumbnail_url = f"/api/stills/{stills[0].id}/image"
        return cls(
            id=event.id,
            camera_id=event.camera_id,
            type=event.type,
            started_at=event.started_at,
            ended_at=event.ended_at,
            duration=duration,
            score=event.score,
            label=event.label,
            segment_id=event.segment_id,
            offset=offset,
            thumbnail_url=thumbnail_url,
            still_ids=[still.id for still in stills] if stills else [],
            meta=event.meta,
        )


class SegmentOut(BaseModel):
    """A recorded MP4 as the UI consumes it. Note the absence of ``path``."""

    id: int
    camera_id: str
    started_at: float
    ended_at: float | None = None
    duration: float | None = None
    size_bytes: int = 0
    width: int | None = None
    height: int | None = None
    complete: bool = False
    event_count: int = Field(default=0, description="Events attached to this segment")
    video_url: str

    @classmethod
    def build(cls, segment: Segment, *, event_count: int = 0) -> SegmentOut:
        return cls(
            id=segment.id,
            camera_id=segment.camera_id,
            started_at=segment.started_at,
            ended_at=segment.ended_at,
            duration=segment.duration,
            size_bytes=segment.size_bytes,
            width=segment.width,
            height=segment.height,
            complete=segment.complete,
            event_count=event_count,
            video_url=f"/api/segments/{segment.id}/video",
        )


class SegmentDetailOut(SegmentOut):
    """A segment plus the events marked against its timeline."""

    events: list[EventOut] = Field(default_factory=list)


class StillOut(BaseModel):
    """A saved JPEG as the UI consumes it. Note the absence of ``path``."""

    id: int
    camera_id: str
    captured_at: float
    type: str
    score: float | None = None
    label: str | None = None
    width: int | None = None
    height: int | None = None
    size_bytes: int = 0
    event_id: int | None = None
    #: ``[x, y, w, h]`` as fractions of the frame, so the UI can draw the
    #: detection over the image at whatever size it rendered.
    box: list[float] | None = None
    image_url: str

    @classmethod
    def build(cls, still: Still) -> StillOut:
        return cls(
            id=still.id,
            camera_id=still.camera_id,
            captured_at=still.captured_at,
            type=still.type,
            score=still.score,
            label=still.label,
            width=still.width,
            height=still.height,
            size_bytes=still.size_bytes,
            event_id=still.event_id,
            box=list(still.box) if still.box else None,
            image_url=f"/api/stills/{still.id}/image",
        )


class AlertOut(BaseModel):
    """One row of the alert audit log."""

    id: int
    event_id: int | None = None
    channel: str
    status: str
    detail: str | None = None
    created_at: float


# ======================================================================
# Helpers
# ======================================================================
def _playable_duration(segment: Segment) -> float | None:
    """Best guess at how long the video is, for positioning event marks.

    ``duration`` is only filled in when the segment closes, but the UI wants to
    place marks on the segment currently being written too.
    """
    if segment.duration is not None:
        return segment.duration
    if segment.ended_at is not None:
        return max(0.0, segment.ended_at - segment.started_at)
    return None


def _attach_offsets(index: Index, events: list[Event], *, stills: bool = False) -> list[EventOut]:
    """Resolve each event's segment once, so offsets come back with the list.

    Events cluster into a handful of segments, so the per-segment cache keeps
    this to a few SQLite lookups even for a full page of events.

    ``stills`` additionally attaches each event's saved images, which is what
    gives a stills-mode event a picture. That is one indexed lookup per event
    and is skipped entirely in video mode, where there are no stills to find.
    """
    cache: dict[int, Segment | None] = {}
    out: list[EventOut] = []
    for event in events:
        segment = None
        if event.segment_id is not None:
            if event.segment_id not in cache:
                cache[event.segment_id] = index.get_segment(event.segment_id)
            segment = cache[event.segment_id]
        attached = index.stills_for_event(event.id) if stills else None
        out.append(EventOut.build(event, segment=segment, stills=attached))
    return out


def _segment_or_404(index: Index, segment_id: int) -> Segment:
    segment = index.get_segment(segment_id)
    if segment is None or segment.deleted_at is not None:
        raise HTTPException(status_code=404, detail=f"segment {segment_id} not found")
    return segment


def _event_or_404(index: Index, event_id: int) -> Event:
    event = index.get_event(event_id)
    if event is None:
        raise HTTPException(status_code=404, detail=f"event {event_id} not found")
    return event


def _still_or_404(index: Index, still_id: int) -> Still:
    still = index.get_still(still_id)
    if still is None:
        raise HTTPException(status_code=404, detail=f"still {still_id} not found")
    return still


# ======================================================================
# JSON routes
# ======================================================================
@router.get("/status", summary="Live system status")
def read_status(request: Request) -> dict[str, Any]:
    """``AppContext.snapshot()`` plus disk usage, with secrets redacted."""
    return status_payload(get_ctx(request))


@router.get("/days", response_model=list[DayOut], summary="Days that have footage")
def read_days(
    request: Request,
    limit: int = Query(default=60, ge=1, le=366),
) -> list[DayOut]:
    days = get_ctx(request).index.segment_days(limit=limit)
    return [DayOut(day=day, segments=count, bytes=total) for day, count, total in days]


@router.get("/segments", response_model=list[SegmentOut], summary="List recorded segments")
def read_segments(
    request: Request,
    since: float | None = Query(default=None, description="Unix seconds, inclusive"),
    until: float | None = Query(default=None, description="Unix seconds, exclusive"),
    limit: int = Query(default=200, ge=1, le=MAX_LIMIT),
    offset: int = Query(default=0, ge=0),
    include_incomplete: bool = Query(
        default=False, description="Include the segment currently being written"
    ),
) -> list[SegmentOut]:
    index = get_ctx(request).index
    segments = index.list_segments(
        since=since,
        until=until,
        limit=limit,
        offset=offset,
        include_incomplete=include_incomplete,
    )
    # One count query per row. Index has no bulk counter; at limit<=1000 rows of
    # local SQLite this stays well under a millisecond apiece.
    return [
        SegmentOut.build(segment, event_count=len(index.events_for_segment(segment.id)))
        for segment in segments
    ]


@router.get(
    "/segments/{segment_id}",
    response_model=SegmentDetailOut,
    responses={404: {"description": "Unknown or deleted segment"}},
    summary="One segment with its event marks",
)
def read_segment(request: Request, segment_id: int) -> SegmentDetailOut:
    index = get_ctx(request).index
    segment = _segment_or_404(index, segment_id)
    events = index.events_for_segment(segment.id)
    detail = SegmentDetailOut.build(segment, event_count=len(events))
    detail.events = [EventOut.build(event, segment=segment) for event in events]
    if detail.duration is None:
        detail.duration = _playable_duration(segment)
    return detail


@router.get(
    "/segments/{segment_id}/video",
    response_class=FileResponse,
    responses={
        200: {"content": {"video/mp4": {}}, "description": "Whole file"},
        206: {"description": "Partial content (Range request)"},
        404: {"description": "Unknown segment, or its file is gone"},
        416: {"description": "Unsatisfiable Range"},
    },
    summary="Stream a segment's MP4",
)
def read_segment_video(request: Request, segment_id: int) -> FileResponse:
    """Serve the MP4 for ``segment_id``.

    The caller supplies an integer id, never a path: the path comes from the
    index and is checked against the configured recordings directory before it
    is opened (see :func:`resolve_media_path`).

    Range handling is Starlette's -- ``FileResponse`` answers ``Range`` with a
    206 and the right ``Content-Range``/``Content-Length``, and an unsatisfiable
    range with a 416 -- which is what makes scrubbing work in the browser.
    """
    ctx = get_ctx(request)
    segment = _segment_or_404(ctx.index, segment_id)
    path = resolve_media_path(segment.path, [ctx.config.recording.directory])
    if path is None:
        raise HTTPException(status_code=404, detail=f"segment {segment_id} file is not available")
    return FileResponse(path, media_type="video/mp4", headers={"Accept-Ranges": "bytes"})


@router.get("/events", response_model=list[EventOut], summary="List events")
def read_events(
    request: Request,
    since: float | None = Query(default=None, description="Unix seconds, inclusive"),
    until: float | None = Query(default=None, description="Unix seconds, exclusive"),
    types: list[EventTypeName] | None = Query(
        default=None, description="Repeatable; motion and/or human"
    ),
    limit: int = Query(default=100, ge=1, le=MAX_LIMIT),
    offset: int = Query(default=0, ge=0),
) -> list[EventOut]:
    ctx = get_ctx(request)
    events = ctx.index.list_events(
        since=since,
        until=until,
        types=list(types) if types else None,
        limit=limit,
        offset=offset,
    )
    return _attach_offsets(ctx.index, events, stills=ctx.config.stills.enabled)


@router.get(
    "/events/{event_id}",
    response_model=EventOut,
    responses={404: {"description": "Unknown event"}},
    summary="One event",
)
def read_event(request: Request, event_id: int) -> EventOut:
    ctx = get_ctx(request)
    index = ctx.index
    event = _event_or_404(index, event_id)
    segment = index.get_segment(event.segment_id) if event.segment_id is not None else None
    stills = index.stills_for_event(event.id) if ctx.config.stills.enabled else None
    return EventOut.build(event, segment=segment, stills=stills)


@router.get(
    "/events/{event_id}/thumbnail",
    response_class=FileResponse,
    responses={
        200: {"content": {"image/jpeg": {}}},
        404: {"description": "Unknown event, or no thumbnail on disk"},
    },
    summary="An event's JPEG thumbnail",
)
def read_event_thumbnail(request: Request, event_id: int) -> FileResponse:
    """Same containment rule as the video route; the id is the only input."""
    ctx = get_ctx(request)
    event = _event_or_404(ctx.index, event_id)
    if not event.thumbnail:
        raise HTTPException(status_code=404, detail=f"event {event_id} has no thumbnail")
    path = resolve_media_path(event.thumbnail, [ctx.config.recording.thumbnail_directory])
    if path is None:
        raise HTTPException(status_code=404, detail=f"event {event_id} thumbnail is not available")
    # Thumbnails never change once written, so let the browser keep them.
    return FileResponse(
        path, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"}
    )


# ======================================================================
# Stills
# ======================================================================
@router.get("/still-days", response_model=list[DayOut], summary="Days that have stills")
def read_still_days(
    request: Request,
    limit: int = Query(default=60, ge=1, le=366),
) -> list[DayOut]:
    days = get_ctx(request).index.still_days(limit=limit)
    return [DayOut(day=day, segments=count, bytes=total) for day, count, total in days]


@router.get("/stills", response_model=list[StillOut], summary="List saved stills")
def read_stills(
    request: Request,
    since: float | None = Query(default=None, description="Unix seconds, inclusive"),
    until: float | None = Query(default=None, description="Unix seconds, exclusive"),
    types: list[StillTypeName] | None = Query(
        default=None, description="Repeatable; human, motion, heartbeat, interval and/or manual"
    ),
    limit: int = Query(default=100, ge=1, le=MAX_LIMIT),
    offset: int = Query(default=0, ge=0),
) -> list[StillOut]:
    stills = get_ctx(request).index.list_stills(
        since=since,
        until=until,
        types=list(types) if types else None,
        limit=limit,
        offset=offset,
    )
    return [StillOut.build(still) for still in stills]


@router.get(
    "/stills/{still_id}",
    response_model=StillOut,
    responses={404: {"description": "Unknown still"}},
    summary="One still",
)
def read_still(request: Request, still_id: int) -> StillOut:
    return StillOut.build(_still_or_404(get_ctx(request).index, still_id))


@router.get(
    "/stills/{still_id}/image",
    response_class=FileResponse,
    responses={
        200: {"content": {"image/jpeg": {}}},
        404: {"description": "Unknown still, or its file is gone"},
    },
    summary="A still's JPEG",
)
def read_still_image(request: Request, still_id: int) -> FileResponse:
    """Same containment rule as the video route; the id is the only input."""
    ctx = get_ctx(request)
    still = _still_or_404(ctx.index, still_id)
    path = resolve_media_path(still.path, [ctx.config.stills.directory])
    if path is None:
        raise HTTPException(status_code=404, detail=f"still {still_id} file is not available")
    # A still never changes once written, so let the browser keep it.
    return FileResponse(
        path, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"}
    )


@router.get("/alerts", response_model=list[AlertOut], summary="Alert audit log")
def read_alerts(
    request: Request,
    limit: int = Query(default=50, ge=1, le=MAX_LIMIT),
) -> list[AlertOut]:
    rows = get_ctx(request).index.list_alerts(limit=limit)
    return [AlertOut.model_validate(row) for row in rows]


# ======================================================================
# Live media
# ======================================================================
def _multipart_boundary(ctx: AppContext) -> str:
    """Find the boundary the broadcaster separates its chunks with.

    The broadcaster owns the framing, so the instance is asked first (which also
    lets a test double pick its own). ``pisentry.streaming.mjpeg`` is imported
    lazily and defensively because importing this module must never depend on
    the streaming module being present or importable.
    """
    for attribute in ("MULTIPART_BOUNDARY", "boundary"):
        value = getattr(ctx.broadcaster, attribute, None)
        if isinstance(value, str) and value:
            return value
    try:
        from pisentry.streaming.mjpeg import MULTIPART_BOUNDARY

        return MULTIPART_BOUNDARY
    except Exception:  # noqa: BLE001 - module may not exist yet / at all
        return "frame"


def _is_too_many_clients(exc: BaseException) -> bool:
    """Recognise the broadcaster's client-limit refusal by name.

    Matching on the class name rather than importing the exception keeps this
    working when :mod:`pisentry.streaming.mjpeg` is absent, and when a test
    double raises its own equivalent.
    """
    return any(klass.__name__ == "TooManyClientsError" for klass in type(exc).__mro__)


async def _open_stream(ctx: AppContext) -> AsyncIterator[bytes]:
    """Call ``broadcaster.stream()``, tolerating either async shape."""
    result = ctx.broadcaster.stream()  # type: ignore[union-attr]
    if inspect.isawaitable(result):
        result = await result
    return result.__aiter__() if hasattr(result, "__aiter__") else result


@media_router.get(
    "/stream.mjpg",
    responses={
        200: {"content": {"multipart/x-mixed-replace": {}}, "description": "Live MJPEG"},
        503: {"description": "No camera, or the viewer limit is reached"},
    },
    summary="Live MJPEG preview",
)
async def stream_mjpeg(request: Request) -> StreamingResponse:
    """Relay the broadcaster's ready-made multipart chunks to one browser.

    The client-limit refusal has to become a 503 *before* any bytes go out, but
    an ``async def stream()`` generator does not run its body -- and so cannot
    raise -- until the first ``__anext__``. So the first chunk is pulled here,
    with a timeout, and handed to the response.

    The timeout is awaited with :func:`asyncio.wait` rather than
    :func:`asyncio.wait_for` on purpose: on a slow first frame we must *not*
    cancel the pending ``__anext__``, because that would throw ``CancelledError``
    into a live generator and lose the frame. Instead the un-finished task is
    passed to the body, which simply awaits it.
    """
    ctx = get_ctx(request)
    if ctx.broadcaster is None:
        raise HTTPException(status_code=503, detail="live preview is unavailable: no broadcaster")

    try:
        iterator = await _open_stream(ctx)
    except Exception as exc:  # noqa: BLE001 - classify, then re-raise
        if _is_too_many_clients(exc):
            raise HTTPException(
                status_code=503, detail=f"too many live viewers: {exc}"
            ) from exc
        raise

    first_chunk: bytes | None = None
    pending: asyncio.Task[bytes] | None = asyncio.ensure_future(iterator.__anext__())
    done, _ = await asyncio.wait({pending}, timeout=FIRST_CHUNK_TIMEOUT)
    if pending in done:
        task, pending = pending, None
        try:
            first_chunk = task.result()
        except StopAsyncIteration:
            first_chunk = None
        except Exception as exc:  # noqa: BLE001 - classify, then re-raise
            if _is_too_many_clients(exc):
                raise HTTPException(
                    status_code=503, detail=f"too many live viewers: {exc}"
                ) from exc
            raise

    async def body() -> AsyncIterator[bytes]:
        try:
            if first_chunk is not None:
                yield first_chunk
            if pending is not None:
                try:
                    yield await pending
                except StopAsyncIteration:
                    return
            async for chunk in iterator:
                yield chunk
        finally:
            closer = getattr(iterator, "aclose", None)
            if closer is not None:
                await closer()

    boundary = _multipart_boundary(ctx)
    return StreamingResponse(
        body(),
        media_type=f"multipart/x-mixed-replace; boundary={boundary}",
        # A live stream must never be cached, and buffering proxies must not
        # hold frames back waiting for a full buffer.
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@media_router.get(
    "/snapshot.jpg",
    responses={
        200: {"content": {"image/jpeg": {}}, "description": "Latest frame"},
        503: {"description": "No frame available and no camera to ask"},
    },
    summary="Single still frame",
)
async def snapshot_jpeg(request: Request) -> Response:
    """The broadcaster's most recent frame, or a fresh capture as a fallback.

    Preferring the cached frame means the common case (a dashboard tile, a
    scripted poll) costs nothing on the sensor.
    """
    ctx = get_ctx(request)
    headers = {"Cache-Control": "no-store"}

    if ctx.broadcaster is not None:
        try:
            latest = ctx.broadcaster.latest()
        except Exception:  # noqa: BLE001 - a broken broadcaster must not 500
            log.exception("broadcaster.latest() failed")
            latest = None
        if latest:
            return Response(latest[0], media_type="image/jpeg", headers=headers)

    if ctx.camera is not None:
        try:
            jpeg = await asyncio.to_thread(ctx.camera.capture_snapshot_jpeg)
        except Exception as exc:  # noqa: BLE001 - degrade to 503, never 500
            log.warning("snapshot capture failed: %s", exc)
        else:
            if jpeg:
                return Response(jpeg, media_type="image/jpeg", headers=headers)

    raise HTTPException(status_code=503, detail="no snapshot available: camera is not running")
