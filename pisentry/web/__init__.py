"""FastAPI web layer: JSON API, live media endpoints and the browser UI.

Import :func:`create_app` from here; the submodules are an implementation
detail. ``create_app`` is imported lazily so that merely importing
``pisentry.web`` does not pull in FastAPI, which keeps ``pisentry.config`` and
friends usable in a minimal install.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    from pisentry.web.app import create_app

__all__ = ["create_app"]


def __getattr__(name: str) -> Any:
    if name == "create_app":
        from pisentry.web.app import create_app as _create_app

        return _create_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
