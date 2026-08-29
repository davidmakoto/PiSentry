"""The real sensor: libcamera / picamera2 on a Raspberry Pi.

This module must import cleanly on a machine with no camera and no
``picamera2`` -- ``pisentry.camera.base.create_camera`` imports it lazily, but
the tests, the linter and anyone reading the code still import it. So every
picamera2, libcamera and OpenCV name is resolved inside :meth:`PiCamera2Source.
start` (or a helper it calls), and everything above that line is plain Python
and numpy that can be unit-tested anywhere.

What the Pi does for us
-----------------------
The camera is configured with two streams from one sensor read:

* **main** -- full resolution, encoded to H.264 *in hardware* and pushed to the
  :class:`~pisentry.camera.base.RecordingSink`. The recorder only ever remuxes
  it, so these bytes travel from the ISP to the SD card without the CPU ever
  touching a pixel.
* **lores** -- a small YUV420 image the ISP produces for free alongside the main
  one. It feeds both the browser preview and the detectors. Its first ``height``
  rows *are* the luma plane, so analysis needs a slice, not a colour conversion.

Two encoder settings are load-bearing
-------------------------------------
``repeat=True`` makes the encoder emit SPS/PPS inline before every IDR. Without
it the parameter sets appear exactly once, at the start of the run, and every
recording segment after the first begins with a stream no decoder can interpret
-- the files exist, have plausible sizes, and play as a black screen.
``SegmentRecorder`` explicitly does not parse NAL units to compensate, so this
flag is the only thing making rotation safe.

``iperiod`` fixes the IDR interval at ``fps * keyframe_interval_seconds``. It
is the granularity of segment rotation (the recorder waits for a keyframe) and
therefore the upper bound on how much a segment can overshoot its nominal
length.

Failure policy
--------------
Anything that happens per frame -- a callback, an encoder output, an overlay --
is wrapped: it logs, bumps ``dropped_frames``, records ``last_error`` and
returns. A raise from a picamera2 callback propagates into the camera's own
thread and takes the whole capture down, which would cost recording as well as
preview.
"""

from __future__ import annotations

import io
import logging
import threading
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from pisentry.camera.base import (
    AnalysisFrame,
    CameraError,
    CameraSource,
    CameraStatus,
    EncodedChunk,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from pisentry.config import CameraConfig

log = logging.getLogger(__name__)

#: Actionable install hint. picamera2 comes from the OS, not from pip: the pip
#: wheel cannot see the system ``libcamera`` bindings, so telling someone to
#: ``pip install picamera2`` sends them into an hour of confusing errors.
INSTALL_HINT = "install it with: sudo apt install -y python3-picamera2"

#: Colour the burned-in timestamp is drawn in, and where it sits. White text on
#: a filled black box survives both a bright doorway and a dark hallway.
_OVERLAY_COLOUR = (255, 255, 255)
_OVERLAY_BOX = (0, 0, 0)
_OVERLAY_FORMAT = "%Y-%m-%d %H:%M:%S"
_OVERLAY_MARGIN = 12

#: Bounded waits at shutdown.
_STOP_TIMEOUT = 5.0


# ======================================================================
# Pure helpers -- importable and testable with no picamera2 present
# ======================================================================
def frame_duration_limits(fps: float) -> tuple[int, int]:
    """``FrameDurationLimits`` (microseconds) that pin the sensor to ``fps``.

    libcamera takes a *range*; setting both ends to the same value is how you
    ask for a fixed frame rate rather than an auto-exposure-driven variable one.
    A variable rate would make the H.264 timeline drift against wall-clock,
    which is what the segment timestamps are compared to.
    """
    if fps <= 0:  # pragma: no cover - config validation forbids it
        raise CameraError(f"camera.fps must be positive, got {fps}")
    duration = int(round(1_000_000 / float(fps)))
    return (duration, duration)


def iperiod_for(fps: float, keyframe_interval_seconds: float) -> int:
    """Frames between IDRs: the encoder's ``iperiod``.

    Rounded to at least one frame, because a zero here means "no periodic IDR"
    and the recorder would then wait forever for a place to start a segment.
    """
    return max(1, int(round(float(fps) * float(keyframe_interval_seconds))))


def transform_flags(hflip: bool, vflip: bool, rotation: int) -> tuple[bool, bool]:
    """Fold ``rotation`` into the horizontal/vertical flips libcamera offers.

    A 180 degree rotation is exactly both flips, which the ISP does for free.
    90 and 270 are not expressible as flips: they need a transpose, which the
    Pi's ISP does not do, so we refuse loudly instead of silently ignoring the
    setting and recording a fortnight of sideways video.
    """
    if rotation in (90, 270):
        raise CameraError(
            f"camera.rotation={rotation} is not supported by the ISP: libcamera can only "
            "flip, not transpose. Rotate the module in its mount, or use 0/180."
        )
    if rotation == 180:
        return (not hflip, not vflip)
    return (bool(hflip), bool(vflip))


def luma_view(array: np.ndarray, width: int, height: int) -> np.ndarray:
    """The luma plane of a YUV420 lores buffer, as a view (no copy, no convert).

    picamera2 hands back one 2-D ``uint8`` array holding all three planes: the
    first ``height`` rows are Y, the U and V half-planes follow. Every detector
    here works on luma alone, so the whole colour conversion -- the expensive
    part of most naive pipelines -- is replaced by a slice. The width slice
    trims the row stride, which the ISP pads to a hardware alignment.
    """
    plane = np.asarray(array)
    if plane.ndim == 3:  # pragma: no cover - only if a caller passes RGB
        plane = plane[..., 0]
    return plane[:height, :width]


# ======================================================================
# Backend
# ======================================================================
class PiCamera2Source(CameraSource):
    """Camera backend for the official Raspberry Pi camera modules.

    ``start()``/``stop()`` are idempotent. Frames are delivered by picamera2's
    own threads: the encoders call our :class:`Output` subclasses, and the
    ``pre_callback`` runs once per request before it is handed to the encoders.
    We never spin a capture thread of our own.
    """

    name = "picamera2"

    def __init__(self, config: CameraConfig) -> None:
        super().__init__(config)
        self._main_size = (int(config.main_size[0]), int(config.main_size[1]))
        self._lores_size = (int(config.lores_size[0]), int(config.lores_size[1]))
        self._fps = float(config.fps)

        self._lifecycle = threading.Lock()
        self._running = False
        self._camera: Any = None
        self._video_encoder: Any = None
        self._preview_encoder: Any = None
        self._cv2: Any = None

        self._latest_jpeg: bytes | None = None
        self._model: str | None = None

        self._started_at: float | None = None
        self._last_frame_at: float | None = None
        self._last_error: str | None = None
        self._frames = 0
        self._dropped = 0
        self._chunks = 0
        self._keyframes = 0
        self._jpeg_count = 0
        self._sequence = 0

    # -- lifecycle --------------------------------------------------------
    def start(self) -> None:
        """Open the sensor, start both encoders, begin delivering frames."""
        with self._lifecycle:
            if self._running:
                return
            modules = _import_picamera2()
            camera = self._open_camera(modules)
            try:
                self._configure(modules, camera)
                self._start_encoders(modules, camera)
                camera.start()
            except Exception:
                # Never leave a half-open camera behind: the device node stays
                # busy and the next start fails with a baffling EBUSY.
                self._safe_close(camera)
                raise
            self._camera = camera
            self._started_at = time.time()
            self._running = True
        log.info(
            "picamera2 started: main %dx%d, lores %dx%d @ %.0f fps (%s)",
            *self._main_size,
            *self._lores_size,
            self._fps,
            self._model or "unknown sensor",
        )

    def stop(self) -> None:
        """Stop encoders and release the sensor. Idempotent, never raises."""
        with self._lifecycle:
            if not self._running:
                return
            self._running = False
            camera, self._camera = self._camera, None
            video, self._video_encoder = self._video_encoder, None
            preview, self._preview_encoder = self._preview_encoder, None
        if camera is not None:
            camera.pre_callback = None
            for encoder in (video, preview):
                if encoder is None:
                    continue
                try:
                    _stop_encoder(camera, encoder)
                except Exception:  # noqa: BLE001 - shutdown is best effort
                    log.exception("error stopping an encoder")
            self._safe_close(camera)
        log.info(
            "picamera2 stopped after %d frame(s), %d chunk(s), %d keyframe(s)",
            self._frames,
            self._chunks,
            self._keyframes,
        )

    # -- construction steps -----------------------------------------------
    def _open_camera(self, modules: _Picamera2Modules) -> Any:
        """Instantiate ``Picamera2``, with the tuning file if one is configured.

        A tuning file is how a NoIR module is told not to apply the daylight
        AWB, so getting it wrong is the difference between usable and useless
        night footage -- but a missing file must not be fatal, since the camera
        still works with the stock tuning.
        """
        picamera2 = modules.picamera2
        kwargs: dict[str, Any] = {}
        tuning_path = self.config.tuning_file
        if tuning_path is not None:
            try:
                # load_tuning_file() searches libcamera's tuning directories by
                # name, so an absolute path is split into name + directory.
                kwargs["tuning"] = picamera2.Picamera2.load_tuning_file(
                    tuning_path.name, dir=str(tuning_path.parent)
                )
            except Exception as exc:  # noqa: BLE001 - degrade to stock tuning
                self._record_error(f"tuning file {tuning_path} could not be loaded: {exc}")
                log.warning("%s; continuing with the default tuning", self._last_error)
        try:
            camera = picamera2.Picamera2(**kwargs)
        except Exception as exc:  # noqa: BLE001 - classify for the operator
            raise CameraError(
                f"no Raspberry Pi camera could be opened: {exc}. Check the ribbon cable and "
                "that the camera is enabled (`libcamera-hello --list-cameras`)."
            ) from exc
        try:
            self._model = str(camera.camera_properties.get("Model")) or None
        except Exception:  # noqa: BLE001 - purely cosmetic
            self._model = None
        return camera

    def _configure(self, modules: _Picamera2Modules, camera: Any) -> None:
        """Build and apply the two-stream video configuration."""
        hflip, vflip = transform_flags(
            self.config.hflip, self.config.vflip, int(self.config.rotation)
        )
        controls: dict[str, Any] = {"FrameDurationLimits": frame_duration_limits(self._fps)}
        configuration = camera.create_video_configuration(
            main={"size": self._main_size},
            # YUV420 is what the ISP produces natively for the lores stream;
            # asking for RGB here would add a conversion per frame for data we
            # only ever read the luma of.
            lores={"size": self._lores_size, "format": "YUV420"},
            controls=controls,
            transform=modules.transform(hflip=hflip, vflip=vflip),
        )
        camera.configure(configuration)
        if self.config.timestamp_overlay:
            self._cv2 = modules.cv2
            if self._cv2 is None:
                # Guarded rather than fatal: the overlay is a nicety, and cv2 is
                # a heavy dependency that a minimal image may not carry.
                self._record_error("timestamp_overlay needs OpenCV (python3-opencv); disabled")
                log.warning("%s", self._last_error)
        if self._cv2 is not None or self._analysis_sink is not None:
            camera.pre_callback = self._pre_callback

    def _start_encoders(self, modules: _Picamera2Modules, camera: Any) -> None:
        """Attach an H.264 encoder to main and, if wanted, a JPEG one to lores."""
        output_class = _make_output_class(modules.output_base)
        if self._recording_sink is not None:
            encoder = modules.h264_encoder(
                bitrate=int(self.config.bitrate),
                # See the module docstring: inline parameter sets are what make
                # every rotated segment decodable on its own.
                repeat=True,
                iperiod=iperiod_for(self._fps, float(self.config.keyframe_interval_seconds)),
            )
            encoder.output = output_class(self._on_encoded_chunk)
            _start_encoder(camera, encoder, "main")
            self._video_encoder = encoder
        if self._frame_sink is not None:
            preview = modules.make_preview_encoder()
            if preview is None:
                self._record_error("no JPEG encoder available: the live preview is disabled")
                log.warning("%s", self._last_error)
            else:
                preview.output = output_class(self._on_preview_frame)
                # The encoder runs on the *lores* stream inside picamera2's own
                # encode thread, using the hardware JPEG block where there is
                # one. The alternative -- pulling arrays with capture_array()
                # and encoding them in Python -- copies every frame across the
                # GIL and encodes on the CPU, for the same pixels.
                try:
                    _start_encoder(camera, preview, "lores")
                except Exception as exc:  # noqa: BLE001 - recording comes first
                    # A hardware JPEG encoder can construct and only fail when
                    # it opens its V4L2 device (there is no such block on a Pi
                    # 5). Losing the preview is survivable; losing the recording
                    # because of it is not.
                    self._record_error(f"the live preview could not start: {exc}")
                    log.warning("%s", self._last_error, exc_info=True)
                else:
                    self._preview_encoder = preview

    # -- picamera2 callbacks ----------------------------------------------
    def _pre_callback(self, request: Any) -> None:
        """Runs per request, before the encoders see it.

        Two jobs: burn in the timestamp (so it lands in the recording *and* the
        preview, since both are encoded from these buffers) and hand the lores
        luma to the detectors. Everything is wrapped, because raising here would
        kill picamera2's camera thread and with it all three consumers.
        """
        self._frames += 1
        self._last_frame_at = time.time()
        try:
            if self._cv2 is not None:
                self._draw_timestamp(request)
            self._submit_analysis(request)
        except Exception as exc:  # noqa: BLE001 - never kill the camera thread
            self._dropped += 1
            self._record_error(str(exc))
            log.exception("pre_callback failed on frame %d", self._frames)

    def _draw_timestamp(self, request: Any) -> None:
        """Draw the clock into every stream this request carries."""
        cv2 = self._cv2
        text = time.strftime(_OVERLAY_FORMAT)
        modules = _MODULES
        if modules is None:  # pragma: no cover - set before any callback runs
            return
        for stream, size in (("main", self._main_size), ("lores", self._lores_size)):
            try:
                with modules.mapped_array(request, stream) as mapped:
                    array = mapped.array
                    origin = (_OVERLAY_MARGIN, size[1] - _OVERLAY_MARGIN)
                    scale = max(0.5, size[1] / 720.0)
                    thickness = max(1, int(round(scale * 2)))
                    # Black outline first, white glyph over it: legible against
                    # both an overexposed sky and a dark hallway.
                    for colour, extra in ((_OVERLAY_BOX, thickness + 2), (_OVERLAY_COLOUR, 0)):
                        cv2.putText(
                            array,
                            text,
                            origin,
                            cv2.FONT_HERSHEY_SIMPLEX,
                            scale,
                            colour,
                            thickness + extra,
                            cv2.LINE_AA,
                        )
            except Exception:  # noqa: BLE001 - a stream may not be mappable
                # Only ever cosmetic; do not let it cost us the analysis frame.
                log.debug("could not draw the overlay on %s", stream, exc_info=True)

    def _submit_analysis(self, request: Any) -> None:
        """Slice the lores luma plane out of the request and hand it over."""
        sink = self._analysis_sink
        if sink is None:
            return
        modules = _MODULES
        if modules is None:  # pragma: no cover - set before any callback runs
            return
        width, height = self._lores_size
        with modules.mapped_array(request, "lores") as mapped:
            frame = AnalysisFrame(
                data=luma_view(mapped.array, width, height),
                timestamp=time.time(),
                width=width,
                height=height,
                sequence=self._sequence,
            )
            self._sequence += 1
            # submit_frame() copies what it needs before returning; the mapping
            # is only valid inside this `with`.
            sink.submit_frame(frame)

    def _on_encoded_chunk(self, frame: Any, keyframe: bool, timestamp: float | None) -> None:
        """Hand one encoded access unit to the recorder."""
        self._chunks += 1
        if keyframe:
            self._keyframes += 1
        sink = self._recording_sink
        if sink is None:
            return
        payload = bytes(frame)
        sink.write_chunk(
            EncodedChunk(
                data=payload,
                # picamera2's timestamp is a monotonic sensor clock in
                # microseconds; the recorder compares against wall-clock, so use
                # wall-clock here and keep the sensor stamp out of the index.
                timestamp=time.time(),
                keyframe=bool(keyframe),
            )
        )

    def _on_preview_frame(self, frame: Any, keyframe: bool, timestamp: float | None) -> None:
        """Hand one JPEG to the broadcaster and remember it for snapshots."""
        jpeg = bytes(frame)
        self._jpeg_count += 1
        self._latest_jpeg = jpeg
        sink = self._frame_sink
        if sink is not None:
            sink.publish_jpeg(jpeg, time.time())

    # -- introspection ----------------------------------------------------
    def status(self) -> CameraStatus:
        """Health snapshot. Never raises."""
        return CameraStatus(
            running=self._running,
            backend=self.name,
            model=self._model,
            main_size=self._main_size,
            lores_size=self._lores_size,
            fps=self._fps,
            frames_captured=self._frames,
            dropped_frames=self._dropped,
            started_at=self._started_at,
            last_frame_at=self._last_frame_at,
            last_error=self._last_error,
            extra={
                "chunks": str(self._chunks),
                "keyframes": str(self._keyframes),
                "jpegs": str(self._jpeg_count),
                "iperiod": str(
                    iperiod_for(self._fps, float(self.config.keyframe_interval_seconds))
                ),
                "video_encoder": "on" if self._video_encoder is not None else "off",
                "preview_encoder": "on" if self._preview_encoder is not None else "off",
                "overlay": "on" if self._cv2 is not None else "off",
            },
        )

    def capture_snapshot_jpeg(self) -> bytes:
        """A JPEG of the current view, for event thumbnails.

        The preview encoder's latest output is free, so it wins whenever the
        preview is running. Otherwise the sensor is asked for a still, which
        costs a capture and a software encode -- fine for the occasional
        thumbnail, not something to do per frame.
        """
        cached = self._latest_jpeg
        if cached is not None:
            return cached
        camera = self._camera
        if camera is None:
            raise CameraError("camera is not running")
        buffer = io.BytesIO()
        try:
            camera.capture_file(buffer, format="jpeg")
        except Exception as exc:  # noqa: BLE001 - a thumbnail is never worth a crash
            raise CameraError(f"snapshot capture failed: {exc}") from exc
        return buffer.getvalue()

    # -- internals --------------------------------------------------------
    def _safe_close(self, camera: Any) -> None:
        for step in ("stop", "close"):
            try:
                getattr(camera, step)()
            except Exception:  # noqa: BLE001 - shutdown must not raise
                log.debug("camera.%s() failed", step, exc_info=True)

    def _record_error(self, message: str) -> None:
        self._last_error = message


# ======================================================================
# Lazy picamera2 binding
# ======================================================================
class _Picamera2Modules:
    """The picamera2/libcamera/cv2 names this backend needs, resolved once.

    Bundling them keeps every import in one place, so the rest of the module is
    ordinary Python that a laptop can import, lint and unit-test.
    """

    def __init__(self) -> None:
        import picamera2
        from picamera2 import MappedArray
        from picamera2.encoders import H264Encoder
        from picamera2.outputs import Output

        self.picamera2 = picamera2
        self.mapped_array = MappedArray
        self.h264_encoder = H264Encoder
        self.output_base = Output

        try:
            from libcamera import Transform

            self.transform = Transform
        except ImportError:  # pragma: no cover - libcamera ships with picamera2
            self.transform = _NullTransform

        try:
            import cv2

            self.cv2: Any = cv2
        except ImportError:
            self.cv2 = None

    def make_preview_encoder(self) -> Any:
        """The cheapest MJPEG encoder this board has.

        ``MJPEGEncoder`` is the V4L2 mem2mem wrapper around the Pi 4's hardware
        JPEG block -- effectively free. Pi 5 dropped that block, so there the
        import or the construction fails and we fall back to ``JpegEncoder``,
        which is multi-threaded C (libjpeg-turbo) and still far cheaper than
        encoding numpy arrays in Python.
        """
        from picamera2.encoders import JpegEncoder, MJPEGEncoder

        for factory in (MJPEGEncoder, JpegEncoder):
            try:
                return factory()
            except Exception:  # noqa: BLE001 - try the next one
                log.debug("%s is unavailable", factory.__name__, exc_info=True)
        return None


class _NullTransform:  # pragma: no cover - only without libcamera
    """Stand-in so a missing ``libcamera.Transform`` cannot break start()."""

    def __init__(self, **_kwargs: Any) -> None:
        pass


#: Resolved on the first successful ``start()``; the callbacks need
#: ``MappedArray`` and cannot take an argument to reach it.
_MODULES: _Picamera2Modules | None = None


def _import_picamera2() -> _Picamera2Modules:
    """Bind picamera2, or explain exactly how to install it."""
    global _MODULES
    if _MODULES is not None:
        return _MODULES
    try:
        modules = _Picamera2Modules()
    except Exception as exc:  # noqa: BLE001 - a broken libcamera binding is not
        # an ImportError but is the same problem for the operator: the backend
        # is unusable and the message has to say what to do about it.
        raise CameraError(
            f"the picamera2 backend needs the picamera2 package ({exc}). "
            f"On a Raspberry Pi, {INSTALL_HINT}. "
            "On any other machine set camera.backend to 'synthetic'."
        ) from exc
    _MODULES = modules
    return modules


def _make_output_class(output_base: type) -> type:
    """Build an :class:`picamera2.outputs.Output` that calls one of our sinks.

    picamera2 delivers encoded data by calling ``outputframe`` on an ``Output``
    subclass, so bridging to our sinks means subclassing it -- which can only
    happen once picamera2 is imported, hence the factory.

    The signature is taken defensively. ``outputframe`` gained arguments across
    picamera2 releases (``packet`` and ``audio`` in the 0.3.1x series), and a
    backend that only works on the exact version it was written against is a
    backend that breaks on the next ``apt upgrade``.
    """

    class _SinkOutput(output_base):  # type: ignore[misc, valid-type]
        def __init__(self, handler: Any) -> None:
            super().__init__()
            self._handler = handler

        def outputframe(
            self,
            frame: Any,
            keyframe: bool = True,
            timestamp: int | None = None,
            *args: Any,
            **kwargs: Any,
        ) -> None:
            try:
                self._handler(frame, bool(keyframe), timestamp)
            except Exception:  # noqa: BLE001 - never raise into the encoder
                log.exception("error forwarding an encoded frame")

    return _SinkOutput


def _start_encoder(camera: Any, encoder: Any, stream: str) -> None:
    """``start_encoder`` with the stream name, tolerating older signatures."""
    try:
        camera.start_encoder(encoder, name=stream)
    except TypeError:  # pragma: no cover - picamera2 < 0.3.9 has no `name`
        encoder.name = stream
        camera.start_encoder(encoder)


def _stop_encoder(camera: Any, encoder: Any) -> None:
    """``stop_encoder`` with the encoder, tolerating older signatures."""
    try:
        camera.stop_encoder(encoder)
    except TypeError:  # pragma: no cover - older picamera2 stops them all
        camera.stop_encoder()
