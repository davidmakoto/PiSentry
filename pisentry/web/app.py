"""The FastAPI application factory.

``create_app`` is pure wiring: it attaches an already-built
:class:`~pisentry.context.AppContext` to the app, mounts static files, and
registers the routers. It deliberately does **not** start the camera, recorder
or retention janitor in a lifespan hook -- ``AppContext.start()`` is the CLI's
job, and owning it here would mean the components' lifetime was tied to
whichever ASGI server happened to import this module (and would start hardware
twice under ``--workers 2``, or during a test that only wanted to call a route).

The consequence is that ``create_app(ctx)`` is cheap and side-effect free, which
is what lets the tests build a context out of fakes and exercise every route.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from pisentry.context import AppContext
from pisentry.web import api, routes
from pisentry.web.deps import STATIC_DIR, TEMPLATES_DIR, templates

log = logging.getLogger(__name__)

#: Paths under these prefixes are machine-facing and always answer with JSON,
#: even for errors. Everything else is a browser page and gets an HTML error.
_JSON_PREFIXES = ("/api", "/healthz", "/openapi.json", "/docs", "/redoc")

DESCRIPTION = """\
LAN-only control surface for a Raspberry Pi security camera: live MJPEG
preview, continuous recording browsed by day, and motion/human events marked
against each segment's timeline.

There is no authentication. Bind to the LAN and put a VPN in front of it.
"""


def _wants_json(request: Request) -> bool:
    path = request.url.path
    return path.endswith((".jpg", ".mjpg")) or path.startswith(_JSON_PREFIXES)


def create_app(ctx: AppContext) -> FastAPI:
    """Build the ASGI app around an existing :class:`AppContext`."""
    app = FastAPI(
        title=ctx.config.web.site_name,
        description=DESCRIPTION,
        version="0.1.0",
        docs_url="/docs",
        redoc_url=None,
    )
    # Routes reach the system through here and nowhere else.
    app.state.ctx = ctx
    app.state.templates = templates

    # Resolved from ``__file__`` in deps, so this works from any cwd and from
    # an installed wheel. Guarded because a source checkout that has not built
    # the static assets should still serve the JSON API.
    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    else:  # pragma: no cover - only in a broken install
        log.warning("static directory missing at %s; UI will be unstyled", STATIC_DIR)
    if not TEMPLATES_DIR.is_dir():  # pragma: no cover - only in a broken install
        log.warning("template directory missing at %s; HTML pages will 500", TEMPLATES_DIR)

    app.include_router(api.router)
    app.include_router(api.media_router)
    app.include_router(routes.router)

    @app.get("/healthz", include_in_schema=False)
    def healthz() -> dict[str, Any]:
        """Liveness probe for systemd/uptime checks. Never touches the disk."""
        return {
            "status": "ok",
            "running": ctx.running,
            "degraded": list(ctx.degraded),
        }

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: Exception) -> Response:
        """JSON for the API, a themed page for the browser.

        A 404 typed into the address bar should not hand the operator a bare
        ``{"detail": "Not Found"}``, but a fetch from the UI's JavaScript very
        much wants exactly that.
        """
        assert isinstance(exc, StarletteHTTPException)
        detail = exc.detail if isinstance(exc.detail, str) else "error"
        if not _wants_json(request):
            try:
                return templates.TemplateResponse(
                    request,
                    "error.html",
                    {
                        "site_name": ctx.config.web.site_name,
                        "camera_id": ctx.config.camera_id,
                        "nav": "",
                        "title": f"{exc.status_code}",
                        "status_code": exc.status_code,
                        "detail": detail,
                    },
                    status_code=exc.status_code,
                )
            except Exception:  # noqa: BLE001 - never fail while reporting failure
                log.exception("error page render failed")
        return JSONResponse(
            {"detail": detail, "status": exc.status_code},
            status_code=exc.status_code,
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> Response:
        """Turn a crash into a JSON 500 rather than an ASGI-level blow-up.

        The message is deliberately generic; the traceback goes to the log where
        it belongs, not to a browser on the LAN.
        """
        log.exception("unhandled error serving %s", request.url.path)
        return JSONResponse(
            {"detail": "internal server error", "status": 500},
            status_code=500,
        )

    return app
