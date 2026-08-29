"""Contracts shared by every camera backend.

A backend produces three things from one sensor:

* an **encoded H.264 elementary stream** of the full-resolution image, pushed to
  a :class:`RecordingSink` (the recorder turns that into MP4 segments);
* **JPEG preview frames** of the low-resolution image, pushed to a
  :class:`FrameSink` (the MJPEG broadcaster serves those to browsers);
* **raw analysis frames** of the low-resolution image, pushed to an
  :class:`AnalysisSink` (motion and human detection consume those).

Backends push rather than being polled so a single capture loop can feed all
three consumers without duplicating work on the Pi's limited CPU.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:  # pragma: no cover - typing only
    import numpy as np

    from pisentry.config import CameraConfig


class CameraError(RuntimeError):
    """Raised when a backend cannot start or has failed irrecoverably."""


@dataclass(frozen=True, slots=True)
class AnalysisFrame:
    """A low-resolution greyscale/YUV frame handed to the detectors.

    ``data`` is a 2-D ``uint8`` array of shape ``(height, width)`` holding the
    luma plane. Consumers must treat it as read-only: the backend may reuse the
    underlying buffer for the next frame.
    """

    data: "np.ndarray"
    timestamp: float
    width: int
    height: int
    sequence: int


@dataclass(frozen=True, slots=True)
class EncodedChunk:
    """One unit of encoded video coming out of the hardware encoder."""

    data: bytes
    #: Wall-clock time (``time.time()``) the frame was captured.
    timestamp: float
    #: True when this chunk begins an IDR frame, i.e. a safe place to split a
    #: recording segment.
    keyframe: bool


@runtime_checkable
class RecordingSink(Protocol):
    """Receives the encoded H.264 stream. Implemented by the recorder."""

    def write_chunk(self, chunk: EncodedChunk) -> None:
        """Append encoded video. Must not block the capture thread for long."""


@runtime_checkable
class FrameSink(Protocol):
    """Receives JPEG preview frames. Implemented by the MJPEG broadcaster."""

    def publish_jpeg(self, jpeg: bytes, timestamp: float) -> None: ...


@runtime_checkable
class AnalysisSink(Protocol):
    """Receives raw low-resolution frames. Implemented by the event pipeline."""

    def submit_frame(self, frame: AnalysisFrame) -> None: ...


@dataclass
class CameraStatus:
    """Snapshot of backend health, surfaced by the web UI."""

    running: bool = False
    backend: str = "unknown"
    model: str | None = None
    main_size: tuple[int, int] = (0, 0)
    lores_size: tuple[int, int] = (0, 0)
    fps: float = 0.0
    frames_captured: int = 0
    dropped_frames: int = 0
    started_at: float | None = None
    last_frame_at: float | None = None
    last_error: str | None = None
    extra: dict[str, str] = field(default_factory=dict)


class CameraSource(abc.ABC):
    """Base class for camera backends.

    Lifecycle: ``__init__`` -> ``attach_*`` (any order, before ``start``) ->
    ``start`` -> ``stop``. ``stop`` must be idempotent and safe to call from a
    signal handler path.
    """

    #: Short backend name reported in the UI and logs.
    name: str = "base"

    def __init__(self, config: "CameraConfig") -> None:
        self.config = config
        self._recording_sink: RecordingSink | None = None
        self._frame_sink: FrameSink | None = None
        self._analysis_sink: AnalysisSink | None = None

    # -- wiring -----------------------------------------------------------
    def attach_recording_sink(self, sink: RecordingSink | None) -> None:
        self._recording_sink = sink

    def attach_frame_sink(self, sink: FrameSink | None) -> None:
        self._frame_sink = sink

    def attach_analysis_sink(self, sink: AnalysisSink | None) -> None:
        self._analysis_sink = sink

    # -- lifecycle --------------------------------------------------------
    @abc.abstractmethod
    def start(self) -> None:
        """Open the sensor and begin pushing to the attached sinks."""

    @abc.abstractmethod
    def stop(self) -> None:
        """Stop capture and release the sensor. Idempotent."""

    @abc.abstractmethod
    def status(self) -> CameraStatus:
        """Return a health snapshot. Must never raise."""

    @abc.abstractmethod
    def capture_snapshot_jpeg(self) -> bytes:
        """Return a single JPEG of the current view (used for thumbnails)."""

    def __enter__(self) -> "CameraSource":
        self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.stop()


def create_camera(config: "CameraConfig") -> CameraSource:
    """Instantiate the backend named by ``config.backend``.

    Importing a backend is deferred so a development machine without
    ``picamera2`` installed can still run the synthetic backend.
    """
    if config.backend == "picamera2":
        from pisentry.camera.picamera2_source import PiCamera2Source

        return PiCamera2Source(config)
    if config.backend == "synthetic":
        from pisentry.camera.synthetic_source import SyntheticSource

        return SyntheticSource(config)
    raise CameraError(f"unknown camera backend: {config.backend!r}")
