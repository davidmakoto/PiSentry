"""Camera backends that only ever grab images.

Why a second family of backends
-------------------------------
:mod:`pisentry.camera.picamera2_source` is built around a hardware H.264
encoder running continuously. On a Pi Zero W there is no budget for that: one
ARMv6 core at 1 GHz with no NEON, 512 MB of RAM shared with the GPU, and Wi-Fi
as the only link. What *does* fit is a duty cycle -- wake up every couple of
seconds, take one picture, look at it, go back to sleep -- and that is a
different shape of backend, not a tuning of the first one.

So these backends:

* start **no encoder of any kind**. Nothing is encoded per frame; a JPEG is
  produced only when something downstream decides an image is worth keeping.
* refuse a :class:`~pisentry.camera.base.RecordingSink` outright, so "the Pi
  Zero build accidentally started recording" is structurally impossible rather
  than a setting somebody has to keep right.
* run one thread of their own at ``stills.interval_seconds``. picamera2's
  callbacks are not used: they fire per sensor frame, which is exactly the rate
  we are trying not to pay for.

What one grab produces
----------------------
Two planes come out of a single sensor read, mirroring the video backend:

* **lores** (YUV420) -- its luma plane is the analysis frame, sliced not
  converted, and it is also what the live preview is encoded from. Small and
  cheap, and the detectors read luma only.
* **main** -- the full-resolution colour image, kept as one retained numpy copy
  and encoded to JPEG *lazily*. That laziness is the point: with
  ``stills.keep: human`` an empty scene costs a memcpy and nothing else, and
  the expensive encode happens on the handful of frames a person is in.

The retained copy is also what makes the saved picture the *right* picture. The
detector runs on the analysis thread, so by the time it says "person" the
sensor request it looked at is long released; asking the sensor again would
photograph a different moment.

Failure policy is the video backend's: anything per-grab logs, bumps a counter,
records ``last_error`` and continues. A camera that fails one read at dusk must
still be a camera at dawn.
"""

from __future__ import annotations

import abc
import logging
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from pisentry.camera.base import (
    AnalysisFrame,
    CameraError,
    CameraSource,
    CameraStatus,
    RecordingSink,
)
from pisentry.camera.jpeg import JpegEncodeError, encode_jpeg, encoder_name

if TYPE_CHECKING:  # pragma: no cover - typing only
    from pisentry.config import CameraConfig, StillsConfig

log = logging.getLogger(__name__)

#: Quality of the live-preview JPEG. It is a 640x360-ish greyscale image on a
#: LAN, so there is nothing to gain from a higher number and a real cost per
#: grab on a board this small.
PREVIEW_QUALITY = 70

#: How long ``stop()`` waits for the capture thread to finish its grab.
_JOIN_TIMEOUT = 10.0

#: Sleep after a failed grab, on top of the normal interval. A sensor that has
#: gone away fails instantly and would otherwise spin.
_ERROR_BACKOFF_SECONDS = 1.0

_OVERLAY_FORMAT = "%Y-%m-%d %H:%M:%S"


@dataclass(slots=True)
class Grab:
    """One sensor read, as a backend hands it to the loop.

    ``luma`` and ``main`` must be arrays the loop may keep: a backend that maps
    a hardware buffer has to copy before it releases it.
    """

    #: 2-D uint8 luma plane at ``lores_size``, for detection and the preview.
    luma: np.ndarray
    #: Full-resolution image to save, ``(h, w, 3)`` or 2-D greyscale.
    #: ``None`` when the backend has no separate full-size plane.
    main: np.ndarray | None
    #: Channel order of ``main``; see :mod:`pisentry.camera.jpeg`.
    main_order: str = "RGB"
    timestamp: float = 0.0


class StillSource(CameraSource):
    """Base class for image-only backends: the capture cadence and the plumbing.

    Subclasses implement :meth:`_open`, :meth:`_grab` and :meth:`_close`; the
    threading, rate, counters, retained frame and JPEG encoding all live here so
    the two backends differ only in where the pixels come from.
    """

    name = "still"

    def __init__(self, config: CameraConfig, stills: StillsConfig | None = None) -> None:
        super().__init__(config)
        from pisentry.config import StillsConfig as _StillsConfig

        self.stills = stills if stills is not None else _StillsConfig()
        self._main_size = (int(config.main_size[0]), int(config.main_size[1]))
        self._lores_size = (int(config.lores_size[0]), int(config.lores_size[1]))
        self._interval = float(self.stills.interval_seconds)
        self._quality = int(self.stills.jpeg_quality)

        self._lifecycle = threading.Lock()
        self._running = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        # -- retained frame, read by any thread ---------------------------
        self._latest_lock = threading.Lock()
        self._latest_main: np.ndarray | None = None
        self._latest_main_order = "RGB"
        self._latest_luma: np.ndarray | None = None
        self._latest_preview: bytes | None = None

        self._model: str | None = None
        self._started_at: float | None = None
        self._last_frame_at: float | None = None
        self._last_error: str | None = None
        self._grabs = 0
        self._failures = 0
        self._sequence = 0
        self._previews = 0
        self._stills_encoded = 0

    # -- wiring -----------------------------------------------------------
    def attach_recording_sink(self, sink: RecordingSink | None) -> None:
        """Refuse a recording sink: there is no encoded video to give it.

        Ignoring it rather than raising keeps a mis-wired context from taking
        the camera down, but the warning has to be loud -- an operator who
        believes this is recording would find out only when they went looking
        for footage that was never written.
        """
        if sink is not None:
            log.warning(
                "%s produces no video stream; the recording sink will never be called. "
                "Set mode: stills (which disables recording) to silence this.",
                self.name,
            )

    # -- lifecycle --------------------------------------------------------
    def start(self) -> None:
        """Open the sensor and start the capture loop. Idempotent."""
        with self._lifecycle:
            if self._running:
                return
            if encoder_name() is None:
                # Checked here, not at the first save: a stills camera that
                # cannot make a JPEG is not degraded, it is useless, and the
                # operator should learn that from `pisentry check`.
                from pisentry.camera.jpeg import INSTALL_HINT

                raise CameraError(f"no JPEG encoder is available ({INSTALL_HINT})")
            self._open()
            self._stop_event.clear()
            self._started_at = time.time()
            self._running = True
            thread = threading.Thread(target=self._run, name="pisentry-stills", daemon=True)
            self._thread = thread
            thread.start()
        log.info(
            "%s started: %dx%d stills every %.1fs, %dx%d analysis (%s)",
            self.name,
            *self._main_size,
            self._interval,
            *self._lores_size,
            self._model or "no sensor model",
        )

    def stop(self) -> None:
        """Stop the loop and release the sensor. Idempotent, never raises."""
        with self._lifecycle:
            if not self._running:
                return
            self._running = False
            thread, self._thread = self._thread, None
            self._stop_event.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=_JOIN_TIMEOUT)
            if thread.is_alive():  # pragma: no cover - only if a sensor read wedges
                log.warning("still capture thread did not stop within %.0fs", _JOIN_TIMEOUT)
        try:
            self._close()
        except Exception:  # noqa: BLE001 - shutdown must not raise
            log.exception("error closing %s", self.name)
        log.info(
            "%s stopped after %d grab(s), %d failure(s)", self.name, self._grabs, self._failures
        )

    # -- capture loop -----------------------------------------------------
    def _run(self) -> None:
        """Grab on a fixed cadence that does not drift with grab duration."""
        deadline = time.monotonic()
        while not self._stop_event.is_set():
            try:
                grab = self._grab()
            except Exception as exc:  # noqa: BLE001 - one bad read is not the end
                self._failures += 1
                self._last_error = str(exc)
                log.warning("still capture failed: %s", exc, exc_info=self._failures == 1)
                if self._stop_event.wait(_ERROR_BACKOFF_SECONDS):
                    break
                deadline = time.monotonic()
                continue
            try:
                self._publish(grab)
            except Exception as exc:  # noqa: BLE001 - a sink must not stop capture
                self._failures += 1
                self._last_error = str(exc)
                log.exception("could not publish grab %d", self._sequence)
            deadline += self._interval
            wait = deadline - time.monotonic()
            if wait <= 0:
                # Grabs are taking longer than the interval; re-anchor rather
                # than accumulating a debt the loop can never pay back.
                deadline = time.monotonic()
                continue
            if self._stop_event.wait(wait):
                break

    def _publish(self, grab: Grab) -> None:
        """Retain the grab, hand the luma to analysis, feed the preview."""
        timestamp = grab.timestamp or time.time()
        luma = np.ascontiguousarray(grab.luma)
        self._grabs += 1
        self._last_frame_at = timestamp

        preview: bytes | None = None
        if self._frame_sink is not None:
            preview = self._encode_preview(luma)

        with self._latest_lock:
            self._latest_luma = luma
            self._latest_main = grab.main
            self._latest_main_order = grab.main_order
            if preview is not None:
                self._latest_preview = preview

        sink = self._analysis_sink
        if sink is not None:
            height, width = luma.shape[:2]
            frame = AnalysisFrame(
                data=luma,
                timestamp=timestamp,
                width=width,
                height=height,
                sequence=self._sequence,
            )
            self._sequence += 1
            sink.submit_frame(frame)

        if preview is not None and self._frame_sink is not None:
            self._frame_sink.publish_jpeg(preview, timestamp)

    def _encode_preview(self, luma: np.ndarray) -> bytes | None:
        """Greyscale JPEG of the analysis plane, or ``None`` if encoding failed.

        Greyscale on purpose: this is the picture the detectors see, it costs a
        few milliseconds at preview size, and colour would mean downscaling the
        full-resolution plane on every grab for a browser tab that is usually
        not open.
        """
        try:
            jpeg = encode_jpeg(luma, PREVIEW_QUALITY)
        except JpegEncodeError as exc:
            self._last_error = str(exc)
            log.warning("preview encode failed: %s", exc)
            return None
        self._previews += 1
        return jpeg

    # -- snapshots --------------------------------------------------------
    def capture_snapshot_jpeg(self) -> bytes:
        """Small JPEG of the current view, for thumbnails and ``/snapshot.jpg``.

        The preview is reused when the broadcaster is attached; otherwise the
        retained luma is encoded here, so a headless install still gets event
        thumbnails without paying for a preview it has no viewer for.
        """
        with self._latest_lock:
            cached = self._latest_preview
            luma = self._latest_luma
        if cached is not None:
            return cached
        if luma is None:
            raise CameraError(f"{self.name} has not captured a frame yet")
        return self._encode_preview(luma) or b""

    def capture_still_jpeg(self) -> bytes:
        """Full-resolution JPEG of the most recent grab.

        This is what :class:`~pisentry.stills.writer.StillWriter` saves. It
        encodes the retained frame rather than asking the sensor for a new one,
        so the picture on disk is the picture the detector fired on.
        """
        with self._latest_lock:
            main = self._latest_main
            order = self._latest_main_order
            luma = self._latest_luma
        image = main if main is not None else luma
        if image is None:
            raise CameraError(f"{self.name} has not captured a frame yet")
        try:
            jpeg = encode_jpeg(image, self._quality, order=order)
        except JpegEncodeError as exc:
            self._last_error = str(exc)
            raise CameraError(f"still encode failed: {exc}") from exc
        self._stills_encoded += 1
        return jpeg

    # -- introspection ----------------------------------------------------
    def status(self) -> CameraStatus:
        """Health snapshot. Never raises."""
        return CameraStatus(
            running=self._running,
            backend=self.name,
            model=self._model,
            main_size=self._main_size,
            lores_size=self._lores_size,
            # Frames per second is the honest unit even when it is a fraction:
            # the dashboard renders one number for both modes.
            fps=round(1.0 / self._interval, 4) if self._interval else 0.0,
            frames_captured=self._grabs,
            dropped_frames=self._failures,
            started_at=self._started_at,
            last_frame_at=self._last_frame_at,
            last_error=self._last_error,
            extra={
                "mode": "stills",
                "interval_seconds": f"{self._interval:g}",
                "jpeg_encoder": encoder_name() or "none",
                "jpeg_quality": str(self._quality),
                "previews": str(self._previews),
                "stills_encoded": str(self._stills_encoded),
            },
        )

    # -- subclass hooks ---------------------------------------------------
    @abc.abstractmethod
    def _open(self) -> None:
        """Acquire the sensor. May raise :class:`CameraError`."""

    @abc.abstractmethod
    def _grab(self) -> Grab:
        """Read one image. Called only between :meth:`_open` and :meth:`_close`."""

    @abc.abstractmethod
    def _close(self) -> None:
        """Release the sensor. Idempotent, must not raise."""


# ======================================================================
# Raspberry Pi
# ======================================================================
class PiStillSource(StillSource):
    """picamera2 configured for stills: two streams, zero encoders.

    A *preview* configuration is used rather than a still one. picamera2's still
    configuration switches the sensor into its full-resolution mode on every
    capture, which costs hundreds of milliseconds each time; a preview
    configuration streams continuously and lets us simply take the most recent
    frame whenever the cadence says so. ``camera.fps`` pins how fast the sensor
    runs underneath that, so an interval of 5 s does not mean 30 discarded
    frames per second of ISP work.
    """

    name = "picamera2-still"

    def __init__(self, config: CameraConfig, stills: StillsConfig | None = None) -> None:
        super().__init__(config, stills)
        self._camera: Any = None
        self._modules: Any = None

    def _open(self) -> None:
        from pisentry.camera.picamera2_source import _import_picamera2

        modules = _import_picamera2()
        picamera2 = modules.picamera2
        try:
            camera = picamera2.Picamera2()
        except Exception as exc:  # noqa: BLE001 - classify for the operator
            raise CameraError(
                f"no Raspberry Pi camera could be opened: {exc}. Check the ribbon cable and "
                "that the camera is enabled (`libcamera-hello --list-cameras`)."
            ) from exc
        try:
            self._model = str(camera.camera_properties.get("Model")) or None
        except Exception:  # noqa: BLE001 - purely cosmetic
            self._model = None
        try:
            self._configure(modules, camera)
            camera.start()
        except Exception:
            # Never leave a half-open camera behind: the device node stays busy
            # and the next start fails with a baffling EBUSY.
            for step in ("stop", "close"):
                try:
                    getattr(camera, step)()
                except Exception:  # noqa: BLE001 - best effort
                    log.debug("camera.%s() failed", step, exc_info=True)
            raise
        self._camera = camera
        self._modules = modules

    def _configure(self, modules: Any, camera: Any) -> None:
        from pisentry.camera.picamera2_source import frame_duration_limits, transform_flags

        hflip, vflip = transform_flags(
            self.config.hflip, self.config.vflip, int(self.config.rotation)
        )
        configuration = camera.create_preview_configuration(
            # "RGB888" names the packed byte order, which little-endian makes
            # BGR once numpy sees it -- see pisentry.camera.jpeg. The encoder is
            # told the real order rather than the format name.
            main={"size": self._main_size, "format": "RGB888"},
            lores={"size": self._lores_size, "format": "YUV420"},
            controls={"FrameDurationLimits": frame_duration_limits(float(self.config.fps))},
            transform=modules.transform(hflip=hflip, vflip=vflip),
            # Two buffers is enough for a loop that reads one frame every few
            # seconds, and every buffer saved is ~3 MB of a 512 MB board.
            buffer_count=2,
        )
        camera.configure(configuration)

    def _grab(self) -> Grab:
        camera = self._camera
        if camera is None:  # pragma: no cover - the loop only runs after _open
            raise CameraError("camera is not running")
        width, height = self._lores_size
        request = camera.capture_request()
        try:
            # Both planes come out of this one request, so the picture that is
            # saved and the picture that is analysed are the same instant.
            from pisentry.camera.picamera2_source import luma_view

            luma = np.array(luma_view(request.make_array("lores"), width, height), copy=True)
            main = np.array(request.make_array("main"), copy=True)
        finally:
            # Requests come from a pool of `buffer_count`; holding one across
            # the sleep would starve the sensor within two grabs.
            request.release()
        if self.config.timestamp_overlay:
            _draw_timestamp(main)
            _draw_timestamp(luma)
        return Grab(luma=luma, main=main, main_order="BGR", timestamp=time.time())

    def _close(self) -> None:
        camera, self._camera = self._camera, None
        if camera is None:
            return
        for step in ("stop", "close"):
            try:
                getattr(camera, step)()
            except Exception:  # noqa: BLE001 - shutdown must not raise
                log.debug("camera.%s() failed", step, exc_info=True)


# ======================================================================
# Development and CI
# ======================================================================
class SyntheticStillSource(StillSource):
    """The stills pipeline with no camera and no ffmpeg.

    It reuses :class:`~pisentry.camera.synthetic_source.SyntheticScene`, so the
    same scripted intruder that exercises motion detection in video mode also
    exercises it here -- and because nothing is encoded to video, this backend
    needs no subprocess at all. That is what lets the whole stills path (grab,
    detect, save, index, serve) run in CI on a laptop.
    """

    name = "synthetic-still"

    def __init__(self, config: CameraConfig, stills: StillsConfig | None = None) -> None:
        super().__init__(config, stills)
        self._scene: Any = None
        self._index = 0
        self._model = "synthetic"

    def _open(self) -> None:
        from pisentry.camera.synthetic_source import SyntheticScene

        self._scene = SyntheticScene(
            self._main_size,
            self._lores_size,
            fps=1.0 / self._interval if self._interval else 1.0,
            timestamp_overlay=bool(self.config.timestamp_overlay),
        )
        self._index = 0

    def set_motion(self, enabled: bool) -> None:
        """Move the scripted object, or hold it still. For tests."""
        scene = self._scene
        if scene is not None:
            scene.motion_enabled = bool(enabled)

    def _grab(self) -> Grab:
        scene = self._scene
        if scene is None:  # pragma: no cover - the loop only runs after _open
            raise CameraError("scene is not initialised")
        now = time.time()
        main = scene.render(self._index, now)
        self._index += 1
        return Grab(luma=scene.to_lores(main), main=main, timestamp=now)

    def _close(self) -> None:
        self._scene = None


def _draw_timestamp(image: np.ndarray) -> None:
    """Burn the clock into a grab, best effort.

    Uses the pure-numpy glyph blitter rather than OpenCV: cv2 is a heavy package
    that a minimal Raspberry Pi OS Lite image does not carry, and on a stills
    camera the timestamp is the difference between a picture and evidence.
    """
    from pisentry.camera.synthetic_source import GLYPH_HEIGHT, draw_text

    try:
        height = image.shape[0]
        scale = max(1, height // 240)
        margin = 4 * scale
        draw_text(
            image,
            time.strftime(_OVERLAY_FORMAT),
            (margin, height - GLYPH_HEIGHT * scale - margin),
            scale=scale,
        )
    except Exception:  # noqa: BLE001 - an overlay is never worth a lost frame
        log.debug("could not draw the timestamp overlay", exc_info=True)
