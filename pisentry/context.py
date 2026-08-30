"""The wiring seam between components.

:class:`AppContext` owns every long-lived object and the order in which they
start and stop. The web layer receives one via ``request.app.state.ctx`` and
must reach through it rather than importing components directly, which keeps
the routes testable against fakes.

Attribute types are quoted/``TYPE_CHECKING``-only so this module stays
importable regardless of which optional components are installed.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pisentry.config import Config
from pisentry.recording.index import Index

if TYPE_CHECKING:  # pragma: no cover - typing only
    from pisentry.alerts.base import AlertDispatcher
    from pisentry.camera.base import CameraSource
    from pisentry.events.pipeline import EventPipeline
    from pisentry.recording.retention import RetentionManager
    from pisentry.recording.segmenter import SegmentRecorder
    from pisentry.stills.writer import StillWriter
    from pisentry.streaming.mjpeg import MJPEGBroadcaster

log = logging.getLogger(__name__)


@dataclass
class AppContext:
    """Holds the running system. Build with :func:`build_context`."""

    config: Config
    index: Index
    camera: CameraSource | None = None
    #: Exactly one of these two is ever built: the mode decides whether this
    #: camera stores video segments or JPEG stills.
    recorder: SegmentRecorder | None = None
    stills: StillWriter | None = None
    retention: RetentionManager | None = None
    broadcaster: MJPEGBroadcaster | None = None
    events: EventPipeline | None = None
    alerts: AlertDispatcher | None = None
    started_at: float | None = None
    #: Non-fatal startup problems, surfaced in the UI (e.g. "camera not found").
    degraded: list[str] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _running: bool = field(default=False, repr=False)

    @property
    def running(self) -> bool:
        return self._running

    def start(self) -> None:
        """Start components in dependency order.

        The camera starts last so its sinks exist before frames arrive. A camera
        failure is recorded in :attr:`degraded` rather than raised: the web UI
        should still come up so the operator can see *why* it is broken.
        """
        import time

        with self._lock:
            if self._running:
                return
            if self.recorder is not None:
                self.recorder.start()
            if self.retention is not None:
                self.retention.start()
            if self.events is not None:
                self.events.start()
            if self.camera is not None:
                try:
                    self.camera.start()
                except Exception as exc:  # noqa: BLE001 - degrade, don't crash
                    log.exception("camera failed to start")
                    self.degraded.append(f"camera: {exc}")
            self.started_at = time.time()
            self._running = True

    def stop(self) -> None:
        """Stop in reverse order. Every step is best-effort."""
        with self._lock:
            if not self._running:
                return
            for name, component in (
                ("camera", self.camera),
                ("events", self.events),
                ("retention", self.retention),
                ("recorder", self.recorder),
            ):
                if component is None:
                    continue
                try:
                    component.stop()
                except Exception:  # noqa: BLE001 - shutdown must not raise
                    log.exception("error stopping %s", name)
            self.index.close()
            self._running = False

    def snapshot(self) -> dict[str, Any]:
        """Status payload for ``GET /api/status``."""
        camera_status = self.camera.status().__dict__ if self.camera else None
        return {
            "running": self._running,
            "started_at": self.started_at,
            "mode": self.config.mode,
            "camera_id": self.config.camera_id,
            "site_name": self.config.web.site_name,
            "degraded": list(self.degraded),
            "camera": camera_status,
            "recorder": self.recorder.status() if self.recorder else None,
            "stills": self.stills.status() if self.stills else None,
            "retention": self.retention.status() if self.retention else None,
            "events": self.events.status() if self.events else None,
            "alerts": self.alerts.status() if self.alerts else None,
            "viewers": self.broadcaster.client_count if self.broadcaster else 0,
            "index": self.index.stats(),
        }

    def __enter__(self) -> AppContext:
        self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.stop()


def build_context(config: Config) -> AppContext:
    """Construct every component and wire the camera's sinks to them.

    Imports are local so that a machine missing an optional dependency (no
    ``picamera2``, no ``twilio``) can still import :mod:`pisentry.context`.

    The two modes differ only in what consumes the sensor's full-resolution
    image: a :class:`SegmentRecorder` fed encoded video, or a
    :class:`StillWriter` that pulls a JPEG when a detector says one is worth
    keeping. Everything else -- detection, events, alerts, retention, the web
    layer -- is shared, and none of it knows which mode it is running in.
    """
    from pisentry.alerts.base import AlertDispatcher
    from pisentry.camera.base import create_camera
    from pisentry.events.pipeline import EventPipeline
    from pisentry.recording.retention import RetentionManager
    from pisentry.recording.segmenter import SegmentRecorder
    from pisentry.stills.writer import StillWriter
    from pisentry.streaming.mjpeg import MJPEGBroadcaster

    config.ensure_directories()
    index = Index(config.database_path)

    broadcaster = MJPEGBroadcaster(config.streaming)
    recorder = SegmentRecorder(config, index) if config.recording.enabled else None
    stills = StillWriter(config, index) if config.stills.enabled else None
    retention = RetentionManager(config, index) if config.retention.enabled else None
    alerts = AlertDispatcher.from_config(config, index)
    events = EventPipeline(config, index, alerts=alerts, recorder=recorder, stills=stills)

    camera = create_camera(config.camera, config.stills)
    camera.attach_frame_sink(broadcaster)
    camera.attach_recording_sink(recorder)
    camera.attach_analysis_sink(events)
    events.attach_camera(camera)
    if stills is not None:
        stills.attach_camera(camera)

    return AppContext(
        config=config,
        index=index,
        camera=camera,
        recorder=recorder,
        stills=stills,
        retention=retention,
        broadcaster=broadcaster,
        events=events,
        alerts=alerts,
    )
