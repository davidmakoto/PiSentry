"""Shared plumbing for the web layer: context access, safe paths, formatting.

Everything here exists so that :mod:`pisentry.web.api` and
:mod:`pisentry.web.routes` stay thin. Routes reach the running system only
through ``request.app.state.ctx`` (an :class:`~pisentry.context.AppContext`),
which is what makes them testable against fake components.

Two things in this module are load-bearing for safety:

* :func:`resolve_media_path` -- the API serves files whose paths come out of
  SQLite. A tampered or buggy row must never let a caller read outside the
  configured media roots, so every path is resolved (symlinks included) and
  checked for containment before it is opened.
* :func:`redact` -- Twilio credentials live in the config object. The settings
  page and the status payload are rendered from that object, so secrets are
  stripped centrally rather than being remembered at every call site.
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Iterable
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import Request
from fastapi.templating import Jinja2Templates

if TYPE_CHECKING:  # pragma: no cover - typing only
    from pisentry.context import AppContext
    from pisentry.recording.index import Index

log = logging.getLogger(__name__)

#: Resolved relative to this file, never the cwd, so the app works when the
#: package is installed (site-packages) and when uvicorn is started elsewhere.
PACKAGE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = PACKAGE_DIR / "templates"
STATIC_DIR = PACKAGE_DIR / "static"

REDACTED = "••• redacted •••"

#: A config/status key is treated as a secret when it contains any of these.
#: Substrings rather than exact names so a future ``twilio.api_secret`` is
#: covered without anyone remembering to update this list.
_SECRET_MARKERS = ("token", "secret", "password", "passwd", "sid", "api_key", "apikey")

#: Phone numbers are not secrets but they are personal data, and the settings
#: page is the sort of thing people screenshot for support threads.
_PHONE_KEYS = ("from_number", "to_numbers")


# -- context access ------------------------------------------------------
def get_ctx(request: Request) -> AppContext:
    """Return the :class:`AppContext` the app was created with."""
    return request.app.state.ctx  # type: ignore[no-any-return]


def get_index(request: Request) -> Index:
    """Shortcut for the storage index; the great majority of routes want it."""
    return get_ctx(request).index


# -- path safety ---------------------------------------------------------
def resolve_media_path(candidate: str | Path, roots: Iterable[str | Path]) -> Path | None:
    """Resolve ``candidate`` and return it only if it is a file inside ``roots``.

    ``candidate`` always comes from the database, never from the request, but
    "never" is exactly the assumption that rots. Returning ``None`` (which the
    routes turn into a 404) for anything unresolvable, outside the roots, or not
    a regular file keeps a corrupted row from becoming an arbitrary-file-read.

    ``resolve()`` collapses ``..`` and follows symlinks *before* the containment
    check, so a symlink planted inside the recordings directory cannot be used
    to escape it either.
    """
    try:
        target = Path(candidate).resolve(strict=False)
    except (OSError, RuntimeError, ValueError):  # pragma: no cover - defensive
        return None
    for root in roots:
        try:
            base = Path(root).resolve(strict=False)
        except (OSError, RuntimeError, ValueError):  # pragma: no cover - defensive
            continue
        if target == base or target.is_relative_to(base):
            return target if target.is_file() else None
    log.warning("refusing to serve %s: outside every configured media root", candidate)
    return None


# -- status --------------------------------------------------------------
def disk_usage(path: str | Path) -> dict[str, Any] | None:
    """Free/used bytes for the volume holding ``path``, or ``None`` if unknown.

    Walks up to the nearest existing parent so a not-yet-created recordings
    directory still reports the volume it will land on.
    """
    probe = Path(path)
    for candidate in (probe, *probe.parents):
        if candidate.exists():
            try:
                total, used, free = shutil.disk_usage(candidate)
            except OSError:  # pragma: no cover - defensive
                return None
            return {"path": str(candidate), "total": total, "used": used, "free": free}
    return None  # pragma: no cover - "/" always exists


def status_payload(ctx: AppContext) -> dict[str, Any]:
    """``ctx.snapshot()`` plus the disk figure the dashboard needs.

    ``AppContext`` deliberately knows nothing about filesystems, but "how full
    is the card?" is the first question an operator asks, so the web layer adds
    it here. The whole payload goes through :func:`redact` because parts of it
    come from components (the alert dispatcher) that may include credentials in
    their own status dicts.
    """
    payload = dict(ctx.snapshot())
    # The directory that actually fills up differs by mode; ``media_directory``
    # is the one the retention budget is measured against either way.
    payload["disk"] = disk_usage(ctx.config.media_directory)
    return redact(payload)


# -- redaction -----------------------------------------------------------
def _mask_phone(value: Any) -> Any:
    if isinstance(value, list):
        return [_mask_phone(item) for item in value]
    if not isinstance(value, str) or len(value) <= 4:
        return value
    return f"{value[:2]}{'*' * (len(value) - 6)}{value[-4:]}" if len(value) > 6 else "****"


def redact(value: Any) -> Any:
    """Recursively blank out secret-looking values in a config/status tree."""
    if isinstance(value, dict):
        clean: dict[str, Any] = {}
        for key, item in value.items():
            lowered = str(key).lower()
            if any(marker in lowered for marker in _SECRET_MARKERS):
                clean[key] = None if item in (None, "", [], {}) else REDACTED
            elif lowered in _PHONE_KEYS:
                clean[key] = _mask_phone(item)
            else:
                clean[key] = redact(item)
        return clean
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, tuple):
        return [redact(item) for item in value]
    return value


# -- time helpers --------------------------------------------------------
def day_bounds(day: str) -> tuple[float, float]:
    """Unix range ``[start, end)`` for a local calendar day ``YYYY-MM-DD``.

    Naive datetimes are interpreted in local time, which is exactly what
    ``Index.segment_days`` does with SQLite's ``'localtime'`` modifier, so the
    two agree about where a day starts.
    """
    start = datetime.strptime(day, "%Y-%m-%d")
    return start.timestamp(), (start + timedelta(days=1)).timestamp()


def local_day(timestamp: float) -> str:
    """``YYYY-MM-DD`` for a unix timestamp, matching ``Index.segment_days``."""
    return datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d")


# -- template formatting -------------------------------------------------
def fmt_clock(timestamp: float | None) -> str:
    if timestamp is None:
        return "--:--:--"
    return datetime.fromtimestamp(timestamp).strftime("%H:%M:%S")


def fmt_datetime(timestamp: float | None) -> str:
    if timestamp is None:
        return "never"
    return datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M:%S")


def fmt_day(day: str) -> str:
    """``2024-05-04`` -> ``Sat 04 May 2024``; falls back to the raw string."""
    try:
        return datetime.strptime(day, "%Y-%m-%d").strftime("%a %d %b %Y")
    except ValueError:  # pragma: no cover - defensive
        return day


def fmt_bytes(count: float | None) -> str:
    if count is None:
        return "-"
    size = float(count)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(size) < 1024 or unit == "TB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"  # pragma: no cover - unreachable


def fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    total = int(max(0.0, seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def fmt_ago(timestamp: float | None) -> str:
    """Coarse relative time; the dashboard cares about orders of magnitude."""
    if timestamp is None:
        return "never"
    delta = datetime.now().timestamp() - timestamp
    if delta < 0:
        return "just now"
    if delta < 60:
        return f"{int(delta)}s ago"
    if delta < 3600:
        return f"{int(delta // 60)}m ago"
    if delta < 86400:
        return f"{int(delta // 3600)}h ago"
    return f"{int(delta // 86400)}d ago"


def build_templates() -> Jinja2Templates:
    """Jinja environment with the formatting filters the templates rely on."""
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
    templates.env.filters.update(
        clock=fmt_clock,
        datetime=fmt_datetime,
        day=fmt_day,
        bytes=fmt_bytes,
        duration=fmt_duration,
        ago=fmt_ago,
    )
    return templates


#: One environment for the process; the template directory never changes.
templates = build_templates()
