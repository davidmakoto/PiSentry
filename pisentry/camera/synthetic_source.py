"""A camera that needs no camera.

The point of this backend is that every other part of PiSentry -- the segment
recorder, the MJPEG broadcaster, the motion detector, the event pipeline, the
web UI -- can be run and tested on a laptop or in CI, against the *same*
contracts the Pi uses. That only works if what comes out of here is real:

* the recording sink receives a genuine **H.264 Annex-B elementary stream**,
  produced by ffmpeg, that ``SegmentRecorder`` can hand to ``ffmpeg -c copy``
  and get a playable MP4 out of;
* :attr:`~pisentry.camera.base.EncodedChunk.keyframe` is derived by **parsing
  NAL units**, not guessed, because that flag is the only thing telling the
  recorder where a segment may start (see below);
* the scene contains a **scripted moving object** that can be switched on and
  off, so a test can assert that motion detection fires exactly when it should.

Why the keyframe flag is parsed rather than counted
---------------------------------------------------
``SegmentRecorder`` rotates files on the first chunk flagged ``keyframe`` at or
after ``segment_seconds``, and refuses to open a file on anything else. Flagging
"every N-th chunk" would eventually flag a P-frame, producing a segment that no
player can decode until its next IDR. So the reader thread splits the stream on
Annex-B start codes, reads each NAL's ``nal_unit_type``, and flags an access
unit when it contains an IDR (type 5) or the parameter sets (SPS 7 / PPS 8) that
x264 repeats immediately before every IDR. Chunks are whole access units --
detected via ``first_mb_in_slice == 0`` in the slice header -- so a chunk is
never half a picture.

Threading
---------
One generator thread renders frames at ``config.fps`` and writes them to at most
two ffmpeg subprocesses (H.264 for the recorder, MJPEG for the preview). Each
subprocess gets a reader thread draining stdout into parsed chunks/frames, and a
reader thread draining stderr -- an ffmpeg whose stderr pipe fills stops reading
its stdin, which would deadlock the generator against it. An encoder is only
spawned if something is actually attached to consume it, so a test that only
wants analysis frames pays for no subprocess at all.

Frames are 8-bit greyscale. Colour would double the bytes pushed through every
pipe to no benefit: the detectors read luma only, and the preview of a synthetic
test pattern gains nothing from chroma.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from datetime import datetime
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

# ======================================================================
# H.264 Annex-B parsing
# ======================================================================
#: Three-byte start code. The four-byte form ``00 00 00 01`` is found by the
#: same search, leaving its leading zero as a trailing byte of the previous NAL,
#: which is legal padding and changes nothing for a muxer or a decoder.
START_CODE = b"\x00\x00\x01"

#: ``nal_unit_type`` values that carry coded picture data (slices).
VCL_NAL_TYPES = frozenset({1, 2, 3, 4, 5})
#: An IDR slice: the only kind of picture that can be decoded with no history.
IDR_NAL_TYPE = 5
#: Sequence and picture parameter sets. x264 repeats them inline before every
#: IDR, so a chunk carrying them is the head of a self-contained segment.
PARAMETER_SET_NAL_TYPES = frozenset({7, 8})
#: Non-VCL units that may only appear *before* the picture they describe, so
#: seeing one closes the access unit being accumulated.
AU_PREFIX_NAL_TYPES = frozenset({6, 7, 8, 9})


def nal_unit_type(nal: bytes) -> int:
    """``nal_unit_type`` of a NAL that begins with a 3-byte start code."""
    return nal[3] & 0x1F


def starts_new_picture(nal: bytes) -> bool:
    """True when this VCL NAL is the first slice of a new picture.

    The first syntax element of a slice header is ``first_mb_in_slice``, an
    exp-Golomb code whose value is zero exactly when its leading bit is 1. That
    single bit is all we need, and it is always in the byte right after the NAL
    header: emulation-prevention bytes cannot appear that early because they
    need two preceding zero bytes and the NAL header is never zero.

    Checking this (rather than assuming one slice per frame) keeps the splitter
    correct if the encoder ever emits multiple slices per picture -- which
    ``-tune zerolatency`` will do the moment sliced threading is enabled.
    """
    return len(nal) > 4 and bool(nal[4] & 0x80)


class AnnexBSplitter:
    """Turns a byte stream of H.264 Annex-B into access units.

    Stateful and incremental: ``feed`` is called with whatever ffmpeg's stdout
    happened to give us, which is not aligned to anything. A NAL can only be
    emitted once the *next* start code proves where it ends, so the last partial
    unit stays buffered until :meth:`flush`.
    """

    def __init__(self) -> None:
        self._buffer = bytearray()
        self._pending = bytearray()
        self._pending_keyframe = False
        self._pending_has_vcl = False

    def feed(self, data: bytes) -> list[tuple[bytes, bool]]:
        """Consume encoder output; return ``(access unit, keyframe)`` pairs."""
        buffer = self._buffer
        buffer += data
        starts: list[int] = []
        position = buffer.find(START_CODE)
        while position != -1:
            starts.append(position)
            position = buffer.find(START_CODE, position + 3)
        if not starts:
            # Nothing parseable yet. Keep only what could be the head of a start
            # code straddling this read and the next.
            if len(buffer) > 2:
                del buffer[: len(buffer) - 2]
            return []
        out: list[tuple[bytes, bool]] = []
        for begin, end in zip(starts, starts[1:], strict=False):
            completed = self._append(bytes(buffer[begin:end]))
            if completed is not None:
                out.append(completed)
        del buffer[: starts[-1]]
        return out

    def flush(self) -> list[tuple[bytes, bool]]:
        """Emit whatever is still buffered. Call once the encoder has exited.

        Up to two units can come out: the buffered NAL may itself complete the
        access unit being accumulated *and* begin a new one.
        """
        tail = bytes(self._buffer)
        self._buffer = bytearray()
        out: list[tuple[bytes, bool]] = []
        if tail.startswith(START_CODE):
            completed = self._append(tail)
            if completed is not None:
                out.append(completed)
        final = self._take()
        if final is not None:
            out.append(final)
        return out

    def _append(self, nal: bytes) -> tuple[bytes, bool] | None:
        """Add one NAL, returning the access unit it displaced (if any)."""
        if len(nal) <= 3:  # pragma: no cover - a start code with no payload
            return None
        kind = nal_unit_type(nal)
        completed: tuple[bytes, bool] | None = None
        if self._pending_has_vcl and (
            kind in AU_PREFIX_NAL_TYPES
            or (kind in VCL_NAL_TYPES and starts_new_picture(nal))
        ):
            completed = self._take()
        self._pending += nal
        if kind in VCL_NAL_TYPES:
            self._pending_has_vcl = True
        if kind == IDR_NAL_TYPE or kind in PARAMETER_SET_NAL_TYPES:
            self._pending_keyframe = True
        return completed

    def _take(self) -> tuple[bytes, bool] | None:
        if not self._pending:
            return None
        unit = (bytes(self._pending), self._pending_keyframe)
        self._pending = bytearray()
        self._pending_keyframe = False
        self._pending_has_vcl = False
        return unit


# ======================================================================
# JPEG framing
# ======================================================================
#: Markers that stand alone, with no length field after them.
_JPEG_STANDALONE = frozenset({0x01, *range(0xD0, 0xD8)})
_SOI = b"\xff\xd8"
#: A stuck splitter would otherwise grow without bound; a 320x240 JPEG is a few
#: kilobytes, so anything past this means the stream is not what we think.
_MAX_JPEG_BUFFER = 8 * 1024 * 1024


def _scan_entropy(buffer: bytearray, index: int) -> int | None:
    """Skip entropy-coded data, returning the index of the next real marker.

    Inside compressed scan data a ``0xFF`` byte is always followed by ``0x00``
    (byte stuffing) or a restart marker, so anything else is the marker that
    ends the scan. This is why the splitter walks the structure instead of
    searching for ``FFD9``: a quantisation table is free to contain those exact
    two bytes as data.
    """
    while True:
        found = buffer.find(b"\xff", index)
        if found == -1 or found + 1 >= len(buffer):
            return None
        following = buffer[found + 1]
        if following == 0x00 or 0xD0 <= following <= 0xD7:
            index = found + 2
            continue
        return found


def find_jpeg_end(buffer: bytearray) -> int | None:
    """Index just past the EOI of the JPEG at the head of ``buffer``.

    ``None`` means "not complete yet" (or not a JPEG at all, which the caller
    resolves by resynchronising on the next SOI).
    """
    size = len(buffer)
    if size < 4 or buffer[0] != 0xFF or buffer[1] != 0xD8:
        return None
    index = 2
    while index + 1 < size:
        if buffer[index] != 0xFF:
            return None
        marker = buffer[index + 1]
        if marker == 0xFF:  # pragma: no cover - fill byte, ffmpeg emits none
            index += 1
            continue
        if marker == 0xD9:
            return index + 2
        if marker in _JPEG_STANDALONE:  # pragma: no cover - not emitted here
            index += 2
            continue
        if index + 3 >= size:
            return None
        length = (buffer[index + 2] << 8) | buffer[index + 3]
        if length < 2:  # pragma: no cover - corrupt
            return None
        index += 2 + length
        if marker == 0xDA:  # start of scan
            found = _scan_entropy(buffer, index)
            if found is None:
                return None
            index = found
    return None


class JpegSplitter:
    """Splits ffmpeg's concatenated MJPEG output into individual JPEGs."""

    def __init__(self) -> None:
        self._buffer = bytearray()
        self.resyncs = 0

    def feed(self, data: bytes) -> list[bytes]:
        buffer = self._buffer
        buffer += data
        out: list[bytes] = []
        while buffer:
            if not buffer.startswith(_SOI):
                start = buffer.find(_SOI)
                if start == -1:
                    self.resyncs += 1
                    del buffer[: max(0, len(buffer) - 1)]
                    break
                self.resyncs += 1
                del buffer[:start]
                continue
            end = find_jpeg_end(buffer)
            if end is None:
                if len(buffer) > _MAX_JPEG_BUFFER:  # pragma: no cover - defensive
                    log.warning("discarding %d bytes of unparsable MJPEG", len(buffer))
                    buffer.clear()
                break
            out.append(bytes(buffer[:end]))
            del buffer[:end]
        return out


# ======================================================================
# Scene generation
# ======================================================================
#: 5x7 glyphs for the burned-in timestamp. A bitmap font avoids a font file and
#: any dependency on PIL/cv2, which would defeat the purpose of a backend whose
#: whole job is to run anywhere.
_FONT_ROWS: dict[str, tuple[str, ...]] = {
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    "3": ("11111", "00010", "00100", "00010", "00001", "10001", "01110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("00110", "01000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    ":": ("00000", "00100", "00100", "00000", "00100", "00100", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    " ": ("00000",) * 7,
}
_GLYPHS: dict[str, np.ndarray] = {
    char: np.array([[int(bit) for bit in row] for row in rows], dtype=np.uint8)
    for char, rows in _FONT_ROWS.items()
}
GLYPH_WIDTH = 5
GLYPH_HEIGHT = 7
#: One blank column between characters.
GLYPH_ADVANCE = GLYPH_WIDTH + 1

_TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"


def draw_text(
    frame: np.ndarray,
    text: str,
    origin: tuple[int, int],
    *,
    scale: int = 2,
    value: int = 255,
    background: int | None = 0,
) -> None:
    """Blit ``text`` into ``frame`` (2-D uint8) at ``origin`` = ``(x, y)``.

    Clipped rather than wrapped: an overlay that silently runs off the edge is
    better than one that raises inside the capture loop.
    """
    height, width = frame.shape[:2]
    x, y = origin
    if background is not None:
        pad = scale
        box_w = len(text) * GLYPH_ADVANCE * scale + 2 * pad
        box_h = GLYPH_HEIGHT * scale + 2 * pad
        y0, x0 = max(0, y - pad), max(0, x - pad)
        frame[y0 : min(height, y0 + box_h), x0 : min(width, x0 + box_w)] = background
    for char in text:
        glyph = _GLYPHS.get(char)
        if glyph is not None and glyph.any():
            pixels = np.repeat(np.repeat(glyph, scale, axis=0), scale, axis=1)
            rows = min(pixels.shape[0], height - y)
            cols = min(pixels.shape[1], width - x)
            if rows > 0 and cols > 0 and y >= 0 and x >= 0:
                target = frame[y : y + rows, x : x + cols]
                mask = pixels[:rows, :cols].astype(bool)
                target[mask] = value
        x += GLYPH_ADVANCE * scale
        if x >= width:
            break


class SyntheticScene:
    """Renders the test pattern: static background, timestamp, moving object.

    The background is generated once and reused, and the noise in it is drawn
    from a seeded generator. Both matter: a background that changes every frame
    would keep the motion detector permanently triggered, and the whole reason
    this class exists is to make detection assertions deterministic.
    """

    #: Fraction of the frame width the intruder rectangle covers.
    OBJECT_WIDTH_FRACTION = 0.12
    OBJECT_HEIGHT_FRACTION = 0.25
    #: Frame widths per second the intruder travels.
    OBJECT_SPEED_FRACTION = 0.35

    def __init__(
        self,
        main_size: tuple[int, int],
        lores_size: tuple[int, int],
        *,
        fps: float = 15.0,
        timestamp_overlay: bool = True,
        motion: bool = True,
        seed: int = 20240501,
    ) -> None:
        self.main_size = (int(main_size[0]), int(main_size[1]))
        self.lores_size = (int(lores_size[0]), int(lores_size[1]))
        self.fps = float(fps)
        self.timestamp_overlay = bool(timestamp_overlay)
        #: Plain bool: assignment is atomic, so `set_motion` needs no lock.
        self.motion_enabled = bool(motion)
        self._background = self._make_background(seed)
        # Nearest-neighbour index maps, precomputed once. The background is
        # static, so no smoothing is needed to keep the downscale from shimmer.
        source_w, source_h = self.main_size
        target_w, target_h = self.lores_size
        self._rows = (np.arange(target_h) * source_h // target_h).astype(np.intp)
        self._cols = (np.arange(target_w) * source_w // target_w).astype(np.intp)

    def _make_background(self, seed: int) -> np.ndarray:
        """A diagonal gradient plus fixed grain, so edges exist to be disturbed."""
        width, height = self.main_size
        columns = np.linspace(20, 150, width, dtype=np.float32)
        rows = np.linspace(0, 60, height, dtype=np.float32)
        gradient = rows[:, None] + columns[None, :]
        grain = np.random.default_rng(seed).normal(0.0, 6.0, size=(height, width))
        return np.clip(gradient + grain, 0, 255).astype(np.uint8)

    def object_bounds(self, index: int) -> tuple[int, int, int, int]:
        """``(x0, y0, x1, y1)`` of the intruder for frame ``index``.

        It travels left to right and wraps, entering and leaving frame so a
        test can watch motion start and stop instead of only ever seeing a
        rectangle that is always present.
        """
        width, height = self.main_size
        box_w = max(4, int(width * self.OBJECT_WIDTH_FRACTION))
        box_h = max(4, int(height * self.OBJECT_HEIGHT_FRACTION))
        span = width + box_w
        step = max(1.0, width * self.OBJECT_SPEED_FRACTION / max(self.fps, 1.0))
        x0 = int((index * step) % span) - box_w
        y0 = (height - box_h) // 2
        return (max(0, x0), y0, min(width, x0 + box_w), y0 + box_h)

    def render(self, index: int, when: float) -> np.ndarray:
        """Render one full-resolution greyscale frame."""
        frame = self._background.copy()
        if self.motion_enabled:
            x0, y0, x1, y1 = self.object_bounds(index)
            if x1 > x0:
                frame[y0:y1, x0:x1] = 250
        if self.timestamp_overlay:
            scale = max(1, self.main_size[1] // 180)
            margin = 4 * scale
            draw_text(
                frame,
                datetime.fromtimestamp(when).strftime(_TIMESTAMP_FORMAT),
                (margin, self.main_size[1] - GLYPH_HEIGHT * scale - margin),
                scale=scale,
            )
        return frame

    def to_lores(self, frame: np.ndarray) -> np.ndarray:
        """Downscale a main frame to the lores size (a fresh, contiguous copy)."""
        return np.ascontiguousarray(frame[self._rows][:, self._cols])


# ======================================================================
# ffmpeg plumbing
# ======================================================================
#: How much encoder output to take per read. One read normally holds a whole
#: access unit at these resolutions.
_READ_SIZE = 1 << 16
#: Bounded waits at shutdown; nothing here may hang a signal handler.
_PROCESS_EXIT_TIMEOUT = 5.0
_SIGNAL_TIMEOUT = 2.0
_THREAD_JOIN_TIMEOUT = 5.0
#: ffmpeg's MJPEG quality scale runs 2 (best) to 31. 5 is visually clean at
#: preview sizes and small enough to push over a LAN. ``StreamingConfig.
#: mjpeg_quality`` is deliberately not consulted: a ``CameraSource`` is
#: constructed with a ``CameraConfig`` alone and must not reach past it.
_JPEG_QSCALE = 5
_SNAPSHOT_TIMEOUT = 5.0


class _FFmpegPipe:
    """One ffmpeg subprocess with its stdout and stderr drained by threads.

    Draining both is not optional. ffmpeg blocks once a pipe it is writing to
    fills, and a blocked ffmpeg stops reading its stdin -- so an undrained
    stderr deadlocks the generator thread against the encoder within a couple of
    seconds of output.
    """

    def __init__(
        self,
        command: list[str],
        *,
        name: str,
        on_output: Callable[[bytes], None],
        on_error: Callable[[str], None],
    ) -> None:
        self.command = command
        self.name = name
        self._on_output = on_output
        self._on_error = on_error
        self._process: subprocess.Popen[bytes] | None = None
        self._threads: list[threading.Thread] = []
        self.bytes_written = 0
        self.write_failures = 0

    def start(self) -> None:
        try:
            process = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                close_fds=True,
            )
        except OSError as exc:
            raise CameraError(f"cannot start ffmpeg for the {self.name} stream: {exc}") from exc
        self._process = process
        # The streams are passed in rather than read back off `self`: stop()
        # clears `_process`, and a reader that started late would then find
        # nothing to drain -- leaving ffmpeg blocked on a full pipe.
        for target, stream, suffix in (
            (self._read_stdout, process.stdout, "out"),
            (self._read_stderr, process.stderr, "err"),
        ):
            thread = threading.Thread(
                target=target,
                args=(stream,),
                name=f"pisentry-synthetic-{self.name}-{suffix}",
                daemon=True,
            )
            thread.start()
            self._threads.append(thread)
        log.debug("%s encoder started: %s", self.name, " ".join(self.command))

    @property
    def alive(self) -> bool:
        process = self._process
        return process is not None and process.poll() is None

    def write(self, payload: bytes) -> bool:
        """Push one raw frame. False once the encoder is gone."""
        process = self._process
        if process is None or process.stdin is None or process.poll() is not None:
            return False
        try:
            process.stdin.write(payload)
            process.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            self.write_failures += 1
            self._on_error(f"{self.name} encoder write failed: {exc}")
            return False
        self.bytes_written += len(payload)
        return True

    def stop(self) -> None:
        """Close stdin, let ffmpeg flush, then make sure it is really dead."""
        process = self._process
        self._process = None
        if process is not None:
            stdin = process.stdin
            if stdin is not None and not stdin.closed:
                try:
                    stdin.close()
                except OSError:  # pragma: no cover - already broken
                    pass
            self._terminate(process)
        for thread in self._threads:
            thread.join(timeout=_THREAD_JOIN_TIMEOUT)
        self._threads.clear()

    @staticmethod
    def _terminate(process: subprocess.Popen[bytes]) -> None:
        """Bounded wait, escalating so no ffmpeg is ever orphaned."""
        try:
            process.wait(timeout=_PROCESS_EXIT_TIMEOUT)
            return
        except subprocess.TimeoutExpired:  # pragma: no cover - ffmpeg exits on EOF
            process.terminate()
        try:  # pragma: no cover - only reached after a missed exit
            process.wait(timeout=_SIGNAL_TIMEOUT)
            return
        except subprocess.TimeoutExpired:
            process.kill()
        try:  # pragma: no cover - defensive
            process.wait(timeout=_SIGNAL_TIMEOUT)
        except subprocess.TimeoutExpired:
            log.error("ffmpeg pid %d survived SIGKILL", process.pid)

    def _read_stdout(self, stream: Any) -> None:
        if stream is None:  # pragma: no cover - stdout is always a pipe
            return
        try:
            while True:
                data = stream.read1(_READ_SIZE)
                if not data:
                    break
                try:
                    self._on_output(data)
                except Exception as exc:  # noqa: BLE001 - one bad chunk, not the thread
                    log.exception("error handling %s encoder output", self.name)
                    self._on_error(str(exc))
        except (OSError, ValueError):  # pragma: no cover - closed under us
            pass

    def _read_stderr(self, stream: Any) -> None:
        if stream is None:  # pragma: no cover - stderr is always a pipe
            return
        try:
            for raw in stream:
                line = raw.decode("utf-8", "replace").strip()
                if line:
                    log.debug("ffmpeg[%s]: %s", self.name, line)
                    self._on_error(line)
        except (OSError, ValueError):  # pragma: no cover - closed under us
            pass


def encode_jpeg_once(frame: np.ndarray, ffmpeg: str, *, qscale: int = _JPEG_QSCALE) -> bytes:
    """Encode one greyscale frame to JPEG with a throwaway ffmpeg run.

    Only used for snapshots when the preview encoder is not running; the live
    path never pays for a process launch per frame.
    """
    height, width = frame.shape[:2]
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{width}x{height}", "-i", "pipe:0",
        "-frames:v", "1", "-c:v", "mjpeg", "-q:v", str(qscale), "-pix_fmt", "yuvj420p",
        "-f", "image2", "pipe:1",
    ]  # fmt: skip
    try:
        result = subprocess.run(  # noqa: S603 - fixed argv, no shell
            command,
            input=np.ascontiguousarray(frame).tobytes(),
            capture_output=True,
            timeout=_SNAPSHOT_TIMEOUT,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise CameraError(f"snapshot encoding failed: {exc}") from exc
    if result.returncode != 0 or not result.stdout:
        detail = result.stderr.decode("utf-8", "replace").strip() or f"exit {result.returncode}"
        raise CameraError(f"snapshot encoding failed: {detail}")
    return result.stdout


# ======================================================================
# The backend
# ======================================================================
class SyntheticSource(CameraSource):
    """A :class:`~pisentry.camera.base.CameraSource` backed by numpy + ffmpeg.

    ``start()`` and ``stop()`` are idempotent. ``stop()`` joins every thread and
    reaps every subprocess with bounded waits, so it is safe on a signal path.
    """

    name = "synthetic"

    def __init__(self, config: CameraConfig) -> None:
        super().__init__(config)
        self._main_size = (int(config.main_size[0]), int(config.main_size[1]))
        self._lores_size = (int(config.lores_size[0]), int(config.lores_size[1]))
        self._fps = float(config.fps)
        self._frame_interval = 1.0 / self._fps
        self._gop = max(1, round(self._fps * float(config.keyframe_interval_seconds)))
        self._bitrate = int(config.bitrate)
        self.scene = SyntheticScene(
            self._main_size,
            self._lores_size,
            fps=self._fps,
            timestamp_overlay=bool(config.timestamp_overlay),
        )

        self._ffmpeg = shutil.which("ffmpeg")
        self._lifecycle = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._running = False

        self._video: _FFmpegPipe | None = None
        self._preview: _FFmpegPipe | None = None
        self._splitter = AnnexBSplitter()
        self._jpegs = JpegSplitter()

        self._latest_lores: np.ndarray | None = None
        self._latest_jpeg: bytes | None = None

        self._started_at: float | None = None
        self._last_frame_at: float | None = None
        self._last_error: str | None = None
        self._frames = 0
        self._dropped = 0
        self._chunks = 0
        self._keyframes = 0
        self._jpeg_count = 0

    # -- scripted motion --------------------------------------------------
    def set_motion(self, enabled: bool) -> None:
        """Show or hide the moving intruder. Safe to call while running."""
        self.scene.motion_enabled = bool(enabled)

    @property
    def motion_active(self) -> bool:
        """Whether the intruder is currently in the scene."""
        return self.scene.motion_enabled

    # -- lifecycle --------------------------------------------------------
    def start(self) -> None:
        """Spawn the encoders that have a consumer, then the generator thread.

        An encoder is only started when a sink is attached for it: nothing
        should burn CPU producing H.264 nobody records or JPEGs nobody watches,
        and it keeps a test that only wants analysis frames subprocess-free.
        """
        with self._lifecycle:
            if self._running:
                return
            self._check_even_sizes()
            self._stop.clear()
            self._splitter = AnnexBSplitter()
            self._jpegs = JpegSplitter()
            if self._ffmpeg is None:
                # Degrade rather than refuse: analysis frames still flow, and
                # `status()` says why the rest is missing.
                self._last_error = "ffmpeg not found: recording and preview are disabled"
                log.warning("%s; install ffmpeg to enable them", self._last_error)
            else:
                if self._recording_sink is not None:
                    self._video = _FFmpegPipe(
                        self._video_command(self._ffmpeg),
                        name="h264",
                        on_output=self._on_video_bytes,
                        on_error=self._record_error,
                    )
                    self._video.start()
                if self._frame_sink is not None:
                    self._preview = _FFmpegPipe(
                        self._preview_command(self._ffmpeg),
                        name="mjpeg",
                        on_output=self._on_preview_bytes,
                        on_error=self._record_error,
                    )
                    self._preview.start()
            self._started_at = time.time()
            self._running = True
            thread = threading.Thread(
                target=self._capture_loop, name="pisentry-synthetic-capture", daemon=True
            )
            self._thread = thread
            thread.start()
        log.info(
            "synthetic camera started: %dx%d @ %.0f fps (lores %dx%d, gop %d)",
            *self._main_size,
            self._fps,
            *self._lores_size,
            self._gop,
        )

    def stop(self) -> None:
        """Stop generating, flush the encoders, join everything. Idempotent."""
        with self._lifecycle:
            if not self._running:
                return
            self._running = False
            thread, self._thread = self._thread, None
            video, self._video = self._video, None
            preview, self._preview = self._preview, None
        # Order matters: stop producing frames first, so closing an encoder's
        # stdin cannot race a write and log a spurious broken pipe.
        self._stop.set()
        if thread is not None:
            thread.join(timeout=_THREAD_JOIN_TIMEOUT)
            if thread.is_alive():  # pragma: no cover - every wait is bounded
                log.error("synthetic capture thread did not stop")
        for pipe in (video, preview):
            if pipe is not None:
                pipe.stop()
        # ffmpeg has now flushed and exited, so the reader threads are done and
        # the last access units can be released without racing them.
        for payload, keyframe in self._splitter.flush():
            self._emit_chunk(payload, keyframe)
        log.info(
            "synthetic camera stopped after %d frame(s), %d chunk(s), %d keyframe(s)",
            self._frames,
            self._chunks,
            self._keyframes,
        )

    # -- capture thread ---------------------------------------------------
    def _capture_loop(self) -> None:
        """Render and distribute frames at ``fps`` until stopped.

        A per-frame failure is counted and logged, never propagated: the loop
        surviving is worth more than any single frame.
        """
        index = 0
        next_at = time.monotonic()
        while not self._stop.is_set():
            try:
                self._produce(index)
            except Exception as exc:  # noqa: BLE001 - the loop must survive
                self._dropped += 1
                self._record_error(str(exc))
                log.exception("synthetic frame %d failed", index)
            index += 1
            next_at += self._frame_interval
            delay = next_at - time.monotonic()
            if delay < -self._frame_interval:
                # Fell behind (a slow encoder, a suspended laptop). Resync to
                # now rather than sprinting through a backlog of stale frames.
                next_at = time.monotonic()
                delay = 0.0
            if delay > 0 and self._stop.wait(delay):
                break

    def _produce(self, index: int) -> None:
        """Render one frame and hand it to every attached consumer."""
        now = time.time()
        frame = self.scene.render(index, now)
        lores = self.scene.to_lores(frame)
        self._latest_lores = lores
        self._frames += 1
        self._last_frame_at = now

        video = self._video
        if video is not None and not video.write(frame.tobytes()):
            self._dropped += 1
        preview = self._preview
        if preview is not None and not preview.write(lores.tobytes()):
            self._dropped += 1

        sink = self._analysis_sink
        if sink is not None:
            width, height = self._lores_size
            sink.submit_frame(
                AnalysisFrame(
                    data=lores,
                    timestamp=now,
                    width=width,
                    height=height,
                    sequence=index,
                )
            )

    # -- encoder reader threads -------------------------------------------
    def _on_video_bytes(self, data: bytes) -> None:
        for payload, keyframe in self._splitter.feed(data):
            self._emit_chunk(payload, keyframe)

    def _emit_chunk(self, payload: bytes, keyframe: bool) -> None:
        """Push one access unit at the recorder.

        The timestamp is taken here rather than carried from the generator: the
        encoder is a pipeline of unknown depth, and pairing output units with
        input frames would silently desynchronise the first time one is dropped.
        With ``-tune zerolatency`` the error is well under a frame, and the
        recorder only ever uses it for segment boundaries.
        """
        self._chunks += 1
        if keyframe:
            self._keyframes += 1
        sink = self._recording_sink
        if sink is None:
            return
        try:
            sink.write_chunk(EncodedChunk(data=payload, timestamp=time.time(), keyframe=keyframe))
        except Exception as exc:  # noqa: BLE001 - a bad sink is not our failure
            self._record_error(str(exc))
            log.exception("recording sink rejected a chunk")

    def _on_preview_bytes(self, data: bytes) -> None:
        for jpeg in self._jpegs.feed(data):
            self._jpeg_count += 1
            self._latest_jpeg = jpeg
            sink = self._frame_sink
            if sink is None:
                continue
            try:
                sink.publish_jpeg(jpeg, time.time())
            except Exception as exc:  # noqa: BLE001 - a bad sink is not our failure
                self._record_error(str(exc))
                log.exception("frame sink rejected a JPEG")

    # -- ffmpeg command lines ---------------------------------------------
    def _video_command(self, ffmpeg: str) -> list[str]:
        """Raw grey frames in, H.264 Annex-B out.

        ``-bf 0`` and ``-tune zerolatency`` matter for correctness here, not
        just latency: B-frames would reorder output relative to capture, and
        lookahead would hold several frames inside the encoder, so chunks would
        reach the recorder in bursts long after the moment they describe.
        ``sliced-threads=0`` (which ``zerolatency`` would otherwise enable)
        keeps one slice per picture, which is what makes an access unit a single
        NAL and keeps chunks whole frames.

        The parameter sets are repeated before every IDR because the muxer is
        ``-f h264``, which asks for no global header -- exactly the inline-header
        behaviour ``SegmentRecorder`` depends on to make each segment decodable.
        """
        width, height = self._main_size
        return [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
            "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{width}x{height}",
            "-r", f"{self._fps:g}", "-i", "pipe:0",
            "-an",
            "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency",
            "-bf", "0", "-g", str(self._gop), "-keyint_min", str(self._gop),
            "-b:v", str(self._bitrate), "-pix_fmt", "yuv420p",
            "-x264-params", "sliced-threads=0",
            "-flush_packets", "1", "-f", "h264", "pipe:1",
        ]  # fmt: skip

    def _preview_command(self, ffmpeg: str) -> list[str]:
        """Raw grey lores frames in, a concatenation of JPEGs out."""
        width, height = self._lores_size
        return [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
            "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{width}x{height}",
            "-r", f"{self._fps:g}", "-i", "pipe:0",
            "-an", "-c:v", "mjpeg", "-q:v", str(_JPEG_QSCALE), "-pix_fmt", "yuvj420p",
            "-flush_packets", "1", "-f", "mjpeg", "pipe:1",
        ]  # fmt: skip

    def _check_even_sizes(self) -> None:
        """4:2:0 chroma is subsampled by two, so both axes must be even."""
        for label, (width, height) in (
            ("main_size", self._main_size),
            ("lores_size", self._lores_size),
        ):
            if width % 2 or height % 2:
                raise CameraError(
                    f"camera.{label} = {width}x{height}: H.264/JPEG 4:2:0 needs even dimensions"
                )

    # -- introspection ----------------------------------------------------
    def status(self) -> CameraStatus:
        """Health snapshot. Never raises."""
        return CameraStatus(
            running=self._running,
            backend=self.name,
            model="synthetic test pattern",
            main_size=self._main_size,
            lores_size=self._lores_size,
            fps=self._fps,
            frames_captured=self._frames,
            dropped_frames=self._dropped,
            started_at=self._started_at,
            last_frame_at=self._last_frame_at,
            last_error=self._last_error,
            extra={
                "motion": "on" if self.scene.motion_enabled else "off",
                "timestamp_overlay": "on" if self.scene.timestamp_overlay else "off",
                "chunks": str(self._chunks),
                "keyframes": str(self._keyframes),
                "gop": str(self._gop),
                "jpegs": str(self._jpeg_count),
                "video_encoder": self._pipe_state(self._video),
                "preview_encoder": self._pipe_state(self._preview),
                "ffmpeg": self._ffmpeg or "missing",
            },
        )

    @staticmethod
    def _pipe_state(pipe: _FFmpegPipe | None) -> str:
        if pipe is None:
            return "off"
        return "running" if pipe.alive else "exited"

    def capture_snapshot_jpeg(self) -> bytes:
        """A JPEG of the current view, for event thumbnails and ``/snapshot.jpg``.

        Prefers the preview encoder's most recent output, which costs nothing.
        Only when there is no preview running does it pay for a one-shot encode.
        """
        cached = self._latest_jpeg
        if cached is not None:
            return cached
        if self._ffmpeg is None:
            raise CameraError("cannot encode a snapshot: ffmpeg is not installed")
        frame = self._latest_lores
        if frame is None:
            frame = self.scene.to_lores(self.scene.render(self._frames, time.time()))
        return encode_jpeg_once(frame, self._ffmpeg)

    def _record_error(self, message: str) -> None:
        self._last_error = message

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        state: dict[str, Any] = {
            "running": self._running,
            "frames": self._frames,
            "chunks": self._chunks,
        }
        return f"<SyntheticSource {state}>"
