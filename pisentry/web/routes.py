"""Server-rendered pages.

The UI is progressive by design: every page renders its content from the index
on the server, and the JavaScript in ``static/`` only *enhances* it (live status
polling, in-place segment switching, click-to-seek event marks). A Pi on a LAN
is exactly the environment where a stale browser or a blocked script is
plausible, and "the recordings list still loads" is worth more than a SPA.

Like the JSON routes these handlers are ``def`` rather than ``async def`` so
FastAPI runs their blocking SQLite reads in the threadpool.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse

from pisentry.recording.index import Event, Index, Segment
from pisentry.web.api import (
    EventOut,
    EventTypeName,
    SegmentOut,
    StillOut,
    StillTypeName,
    _attach_offsets,
)
from pisentry.web.deps import day_bounds, get_ctx, local_day, redact, status_payload, templates

if TYPE_CHECKING:  # pragma: no cover - typing only
    from pisentry.context import AppContext

log = logging.getLogger(__name__)

router = APIRouter(include_in_schema=False)

#: A day never holds more than a few hundred segments at the default five
#: minutes each, so one page is always the whole day.
DAY_SEGMENT_LIMIT = 512


def _page_context(request: Request, **extra: Any) -> dict[str, Any]:
    """Values every template needs: the site name, the mode and the nav item.

    ``stills_mode`` drives which of "Recordings" and "Stills" the navigation
    offers. A stills camera has no recordings and never will, so linking to a
    page that can only ever say "no footage" would be a bug report waiting to
    happen.
    """
    ctx = get_ctx(request)
    base: dict[str, Any] = {
        "site_name": ctx.config.web.site_name,
        "camera_id": ctx.config.camera_id,
        "stills_mode": bool(ctx.config.stills.enabled),
        "nav": "",
    }
    base.update(extra)
    return base


def _segment_marks(segment: Segment, events: list[Event]) -> list[dict[str, Any]]:
    """Position each event on the segment's timeline as a percentage.

    Computed here so the marks are in the initial HTML: without JavaScript they
    still render as a readable strip, and with it they become seek targets.
    """
    span = segment.duration
    if span is None and segment.ended_at is not None:
        span = segment.ended_at - segment.started_at
    marks: list[dict[str, Any]] = []
    for event in events:
        offset = max(0.0, event.started_at - segment.started_at)
        percent = 0.0 if not span or span <= 0 else min(100.0, offset / span * 100.0)
        marks.append(
            {
                "id": event.id,
                "type": event.type,
                "offset": offset,
                "percent": percent,
                "started_at": event.started_at,
                "score": event.score,
                "label": event.label,
                "thumbnail_url": f"/api/events/{event.id}/thumbnail" if event.thumbnail else None,
            }
        )
    return marks


def _day_segments(index: Index, day: str) -> list[Segment]:
    since, until = day_bounds(day)
    return index.list_segments(
        since=since, until=until, limit=DAY_SEGMENT_LIMIT, include_incomplete=True
    )


def _media_days(ctx: AppContext) -> list[tuple[str, int, int]]:
    """Days this camera has media for, from whichever table holds it."""
    if ctx.config.stills.enabled:
        return ctx.index.still_days()
    return ctx.index.segment_days()


@router.get("/", response_class=HTMLResponse)
def page_dashboard(request: Request) -> Any:
    """Live view, health at a glance, and the last handful of events."""
    ctx = get_ctx(request)
    status = status_payload(ctx)
    events = ctx.index.list_events(limit=8)
    stills_mode = ctx.config.stills.enabled
    return templates.TemplateResponse(
        request,
        "dashboard.html",
        _page_context(
            request,
            nav="dashboard",
            title="Live",
            status=status,
            recent=[
                e.model_dump()
                for e in _attach_offsets(ctx.index, events, stills=stills_mode)
            ],
        ),
    )


@router.get("/stills", response_class=HTMLResponse)
def page_stills(
    request: Request,
    types: list[StillTypeName] | None = Query(
        default=None, description="human, motion, heartbeat, interval and/or manual"
    ),
    day: str | None = Query(default=None, description="YYYY-MM-DD"),
    limit: int = Query(default=120, ge=1, le=500),
) -> Any:
    """The saved images, newest first, filterable by day and type.

    This is the stills-mode equivalent of the recordings page. Like it, the
    filter form is a plain GET so the gallery works with JavaScript off.
    """
    ctx = get_ctx(request)
    if not ctx.config.stills.enabled:
        # The mirror image of the guard on /recordings: a video camera has no
        # stills and never will, so say that rather than showing an empty page.
        raise HTTPException(
            status_code=404,
            detail="this camera records video, not stills. Its footage is at /recordings.",
        )
    since = until = None
    if day:
        try:
            since, until = day_bounds(day)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"invalid day {day!r}") from exc

    stills = ctx.index.list_stills(
        since=since, until=until, types=list(types) if types else None, limit=limit
    )
    return templates.TemplateResponse(
        request,
        "stills.html",
        _page_context(
            request,
            nav="stills",
            title="Stills",
            stills=[StillOut.build(still).model_dump() for still in stills],
            selected_types=list(types) if types else [],
            day=day or "",
            limit=limit,
            days=[name for name, _count, _total in ctx.index.still_days()],
            status=status_payload(ctx),
        ),
    )


@router.get("/recordings", response_class=HTMLResponse)
def page_recordings(
    request: Request,
    day: str | None = Query(default=None, description="YYYY-MM-DD"),
    segment: int | None = Query(default=None, description="Segment to open in the player"),
    t: float = Query(default=0.0, ge=0, description="Seek offset in seconds"),
) -> Any:
    """Browse by day, play a segment, and see its events marked on the timeline.

    ``?segment=`` wins over ``?day=``: the events page links straight to a
    segment and the day it belongs to should follow, not the other way round.
    """
    ctx = get_ctx(request)
    if ctx.config.stills.enabled:
        # Not "no recordings yet" -- there will never be any. Say so and point
        # at the page that does hold this camera's pictures.
        raise HTTPException(
            status_code=404,
            detail="this camera stores stills, not video. Its pictures are at /stills.",
        )
    index = ctx.index
    days = [
        {"day": name, "segments": count, "bytes": total}
        for name, count, total in index.segment_days()
    ]

    selected: Segment | None = None
    if segment is not None:
        selected = index.get_segment(segment)
        if selected is not None and selected.deleted_at is not None:
            selected = None
        if selected is not None:
            day = local_day(selected.started_at)

    if day is None:
        day = days[0]["day"] if days else local_day(_now())
    try:
        segments = _day_segments(index, day)
    except ValueError as exc:  # malformed ?day=
        raise HTTPException(status_code=400, detail=f"invalid day {day!r}") from exc

    if selected is None and segments:
        # Default to the newest *finished* segment. The one currently being
        # recorded has no moov atom on disk yet, so a browser cannot play it --
        # offering it as the default would make a working camera look broken.
        # It still appears in the day list below, marked as recording.
        selected = next((seg for seg in segments if seg.complete), None)

    marks: list[dict[str, Any]] = []
    selected_out: dict[str, Any] | None = None
    if selected is not None:
        events = index.events_for_segment(selected.id)
        marks = _segment_marks(selected, events)
        selected_out = SegmentOut.build(selected, event_count=len(events)).model_dump()

    rows = [
        SegmentOut.build(seg, event_count=len(index.events_for_segment(seg.id))).model_dump()
        for seg in segments
    ]
    return templates.TemplateResponse(
        request,
        "recordings.html",
        _page_context(
            request,
            nav="recordings",
            title="Recordings",
            days=days,
            day=day,
            segments=rows,
            selected=selected_out,
            marks=marks,
            seek=t,
        ),
    )


@router.get("/events", response_class=HTMLResponse)
def page_events(
    request: Request,
    types: list[EventTypeName] | None = Query(default=None, description="motion and/or human"),
    day: str | None = Query(default=None, description="YYYY-MM-DD"),
    limit: int = Query(default=100, ge=1, le=500),
) -> Any:
    """Filterable event list. The form submits as a plain GET so it works
    without JavaScript; the script only avoids the reload."""
    ctx = get_ctx(request)
    since = until = None
    if day:
        try:
            since, until = day_bounds(day)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"invalid day {day!r}") from exc

    events = ctx.index.list_events(
        since=since, until=until, types=list(types) if types else None, limit=limit
    )
    rows: list[EventOut] = _attach_offsets(
        ctx.index, events, stills=ctx.config.stills.enabled
    )
    return templates.TemplateResponse(
        request,
        "events.html",
        _page_context(
            request,
            nav="events",
            title="Events",
            events=[e.model_dump() for e in rows],
            selected_types=list(types) if types else [],
            day=day or "",
            limit=limit,
            days=[name for name, _count, _total in _media_days(ctx)],
        ),
    )


@router.get("/settings", response_class=HTMLResponse)
def page_settings(request: Request) -> Any:
    """Read-only view of the effective configuration.

    Rendered through :func:`redact`, so Twilio's ``account_sid``/``auth_token``
    never reach the browser even though they are present in the live config
    object. This page is read-only on purpose: config comes from YAML plus the
    environment, and a web form that silently disagreed with the file on disk
    would be worse than no form.
    """
    ctx = get_ctx(request)
    config = redact(ctx.config.model_dump(mode="json"))
    return templates.TemplateResponse(
        request,
        "settings.html",
        _page_context(
            request,
            nav="settings",
            title="Settings",
            config=config,
            status=status_payload(ctx),
        ),
    )


def _now() -> float:
    """Indirection so the "no footage yet" day is easy to freeze in tests."""
    import time

    return time.time()
