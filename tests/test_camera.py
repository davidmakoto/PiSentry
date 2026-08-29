"""Tests for the camera backends.

Split deliberately into three groups:

* **pure parsing** -- the Annex-B and JPEG splitters, exercised with crafted
  byte streams. These are where the correctness of ``EncodedChunk.keyframe``
  lives, and a hand-built stream can express cases (multi-slice pictures, a
  ``FFD9`` hiding inside a marker segment) that a real encoder emits rarely and
  a test could never provoke on demand;
* **scene generation** -- numpy only, no subprocesses, so the "is the intruder
  visible" question is answered deterministically;
* **end to end** -- one ``SyntheticSource`` with all three sinks attached,
  gated on ffmpeg being installed. It is one test rather than five because each
  start costs an ffmpeg launch, and the whole file has to stay quick.

Every wait in this file is bounded. A camera test that hangs blocks CI on a
machine nobody is watching, so :func:`wait_for` polls with a deadline and fails
with a readable message instead.
"""

from __future__ import annotations

import subprocess
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from pisentry.camera.base import AnalysisFrame, CameraError, EncodedChunk, create_camera
from pisentry.camera.picamera2_source import (
    INSTALL_HINT,
    PiCamera2Source,
    frame_duration_limits,
    iperiod_for,
    luma_view,
    transform_flags,
)
from pisentry.camera.synthetic_source import (
    START_CODE,
    AnnexBSplitter,
    JpegSplitter,
    SyntheticScene,
    SyntheticSource,
    draw_text,
    find_jpeg_end,
    nal_unit_type,
    starts_new_picture,
)
from pisentry.config import Config

#: Nothing here should need anywhere near this long; it exists so a failure is
#: a failed assertion rather than a hung suite.
TIMEOUT = 8.0


def wait_for(predicate: Callable[[], bool], *, timeout: float = TIMEOUT, what: str = "") -> None:
    """Poll ``predicate`` until it is true or the deadline passes."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out after {timeout}s waiting for {what or 'a condition'}")


class Collector:
    """A stand-in for all three sinks that just records what it is given."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.chunks: list[EncodedChunk] = []
        self.jpegs: list[tuple[bytes, float]] = []
        self.frames: list[AnalysisFrame] = []

    def write_chunk(self, chunk: EncodedChunk) -> None:
        with self.lock:
            self.chunks.append(chunk)

    def publish_jpeg(self, jpeg: bytes, timestamp: float) -> None:
        with self.lock:
            self.jpegs.append((jpeg, timestamp))

    def submit_frame(self, frame: AnalysisFrame) -> None:
        # Copy: the source is allowed to reuse the buffer once we return, and
        # these tests compare frames against each other afterwards.
        with self.lock:
            self.frames.append(
                AnalysisFrame(
                    data=np.array(frame.data, copy=True),
                    timestamp=frame.timestamp,
                    width=frame.width,
                    height=frame.height,
                    sequence=frame.sequence,
                )
            )


# ======================================================================
# Annex-B parsing: where the keyframe flag comes from
# ======================================================================
def nal(kind: int, payload: bytes = b"\x80\x00\x00", *, ref: int = 3) -> bytes:
    """One NAL with a 3-byte start code.

    The first payload byte doubles as the slice header for VCL types: a leading
    1 bit means ``first_mb_in_slice == 0``, i.e. the start of a picture.
    """
    return START_CODE + bytes([(ref << 5) | kind]) + payload


def types_in(unit: bytes) -> list[int]:
    """The ``nal_unit_type`` of every NAL inside one access unit."""
    out = []
    index = unit.find(START_CODE)
    while index != -1:
        out.append(unit[index + 3] & 0x1F)
        index = unit.find(START_CODE, index + 3)
    return out


def test_nal_helpers_read_the_header_bits() -> None:
    assert nal_unit_type(nal(5)) == 5
    assert nal_unit_type(nal(7)) == 7
    assert starts_new_picture(nal(1, b"\x80\x00")) is True
    # A leading 0 bit means first_mb_in_slice > 0: a later slice of the same
    # picture, which must not be split into its own chunk.
    assert starts_new_picture(nal(1, b"\x40\x00")) is False


def test_splitter_groups_parameter_sets_with_their_idr() -> None:
    """The first chunk of a stream must be flagged as a keyframe.

    ``SegmentRecorder`` refuses to open a file until it sees ``keyframe=True``,
    so if the SPS/PPS/IDR access unit were not flagged, nothing would ever be
    recorded at all.
    """
    splitter = AnnexBSplitter()
    units = splitter.feed(nal(7) + nal(8) + nal(6) + nal(5) + nal(1) + nal(1))

    # Only the first access unit is complete: a NAL can only be closed by the
    # start code of the next one, so the tail waits for flush().
    assert [keyframe for _, keyframe in units] == [True]
    assert types_in(units[0][0]) == [7, 8, 6, 5]

    tail = splitter.flush()
    assert [types_in(unit) for unit, _ in tail] == [[1], [1]]
    assert [keyframe for _, keyframe in tail] == [False, False]


def test_splitter_keeps_the_slices_of_one_picture_in_one_chunk() -> None:
    """Multi-slice pictures stay whole, so a chunk is never half a frame."""
    splitter = AnnexBSplitter()
    stream = (
        nal(7) + nal(8) + nal(5, b"\x80\x00") + nal(5, b"\x40\x00") + nal(1, b"\x80\x00")
    )
    units = splitter.feed(stream) + splitter.flush()

    assert [types_in(unit) for unit, _ in units] == [[7, 8, 5, 5], [1]]
    assert [keyframe for _, keyframe in units] == [True, False]


def test_splitter_survives_arbitrary_fragmentation() -> None:
    """A pipe read splits wherever it likes, including inside a start code."""
    stream = nal(7) + nal(8) + nal(5) + nal(1) + nal(1) + nal(7) + nal(8) + nal(5)
    whole = AnnexBSplitter()
    expected = whole.feed(stream) + whole.flush()

    piecewise = AnnexBSplitter()
    got: list[tuple[bytes, bool]] = []
    for offset in range(0, len(stream), 3):
        got += piecewise.feed(stream[offset : offset + 3])
    got += piecewise.flush()

    assert got == expected
    assert [keyframe for _, keyframe in got] == [True, False, False, True]
    assert b"".join(unit for unit, _ in got) == stream


def test_splitter_discards_bytes_before_the_first_start_code() -> None:
    splitter = AnnexBSplitter()
    units = splitter.feed(b"\xde\xad\xbe\xef" + nal(7) + nal(5) + nal(1)) + splitter.flush()
    assert [types_in(unit) for unit, _ in units] == [[7, 5], [1]]


# ======================================================================
# JPEG framing
# ======================================================================
def build_jpeg(marker_payload: bytes, scan: bytes) -> bytes:
    """A structurally valid JPEG skeleton, complete with traps.

    ``marker_payload`` goes inside a quantisation table, which is arbitrary
    binary data; ``scan`` goes into the entropy-coded segment, where ``0xFF``
    is stuffed. Both are places a naive "search for FFD9" splitter breaks.
    """
    dqt = b"\xff\xdb" + (2 + len(marker_payload)).to_bytes(2, "big") + marker_payload
    sos = b"\xff\xda" + (2 + 2).to_bytes(2, "big") + b"\x01\x00"
    return b"\xff\xd8" + dqt + sos + scan + b"\xff\xd9"


#: A quantisation table whose bytes happen to spell EOI, and a scan containing a
#: stuffed 0xFF and a restart marker.
POISONED = build_jpeg(b"\xff\xd9\x00\x11", b"\x12\xff\x00\x34\xff\xd0\x56")


def test_find_jpeg_end_walks_the_structure_instead_of_searching_for_eoi() -> None:
    assert find_jpeg_end(bytearray(POISONED)) == len(POISONED)
    # The naive implementation would have stopped here, mid-header.
    assert POISONED.find(b"\xff\xd9") < len(POISONED) - 2


def test_find_jpeg_end_waits_for_the_whole_image() -> None:
    assert find_jpeg_end(bytearray(POISONED[:-1])) is None
    assert find_jpeg_end(bytearray(b"not a jpeg")) is None


def test_jpeg_splitter_reassembles_images_across_reads() -> None:
    second = build_jpeg(b"\x01\x02", b"\x99\xff\x00")
    stream = POISONED + second
    splitter = JpegSplitter()
    out: list[bytes] = []
    for offset in range(0, len(stream), 5):
        out += splitter.feed(stream[offset : offset + 5])
    assert out == [POISONED, second]


def test_jpeg_splitter_resynchronises_on_garbage() -> None:
    splitter = JpegSplitter()
    assert splitter.feed(b"\x00\x01\x02" + POISONED) == [POISONED]
    assert splitter.resyncs == 1


# ======================================================================
# Scene generation
# ======================================================================
def test_the_background_is_stable_so_a_still_scene_reads_as_still() -> None:
    scene = SyntheticScene((64, 48), (32, 24), fps=10, timestamp_overlay=False, motion=False)
    first = scene.render(0, 1_700_000_000.0)
    later = scene.render(37, 1_700_000_099.0)
    assert np.array_equal(first, later)


def test_the_intruder_moves_and_can_be_switched_off() -> None:
    scene = SyntheticScene((64, 48), (32, 24), fps=10, timestamp_overlay=False, motion=True)
    a = scene.render(2, 0.0)
    b = scene.render(5, 0.0)
    assert not np.array_equal(a, b)

    scene.motion_enabled = False
    assert np.array_equal(scene.render(2, 0.0), scene.render(5, 0.0))


def test_the_timestamp_overlay_burns_in_and_changes_with_the_clock() -> None:
    scene = SyntheticScene((160, 120), (80, 60), fps=10, timestamp_overlay=True, motion=False)
    plain = SyntheticScene((160, 120), (80, 60), fps=10, timestamp_overlay=False, motion=False)
    stamped = scene.render(0, 1_700_000_000.0)
    assert not np.array_equal(stamped, plain.render(0, 1_700_000_000.0))
    assert not np.array_equal(stamped, scene.render(0, 1_700_000_061.0))


def test_draw_text_clips_instead_of_raising() -> None:
    frame = np.zeros((20, 30), dtype=np.uint8)
    draw_text(frame, "12:34:56", (25, 15), scale=3)
    assert frame.shape == (20, 30)


def test_lores_is_the_configured_size_and_owns_its_memory() -> None:
    scene = SyntheticScene((64, 48), (32, 24), fps=10)
    frame = scene.render(0, 0.0)
    lores = scene.to_lores(frame)
    assert lores.shape == (24, 32)
    assert lores.dtype == np.uint8
    original = int(frame[0, 0])
    lores[0, 0] = 255 - original
    assert int(frame[0, 0]) == original, "to_lores() must not alias the source frame"


# ======================================================================
# SyntheticSource: lifecycle without any encoder
# ======================================================================
def analysis_only(config: Config) -> tuple[SyntheticSource, Collector]:
    """A source with only an analysis sink -- so it spawns no subprocess."""
    source = SyntheticSource(config.camera)
    collector = Collector()
    source.attach_analysis_sink(collector)
    return source, collector


def test_odd_frame_sizes_are_refused_with_an_explanation(config: Config) -> None:
    config.camera.main_size = (641, 480)
    source = SyntheticSource(config.camera)
    with pytest.raises(CameraError, match="even dimensions"):
        source.start()


def test_toggling_motion_changes_the_analysis_frames(config: Config) -> None:
    """The scripted intruder is what makes motion detection testable."""
    config.camera.timestamp_overlay = False  # so a still scene is bit-identical
    source, collector = analysis_only(config)
    source.set_motion(False)
    source.start()
    try:
        wait_for(lambda: len(collector.frames) >= 4, what="still frames")
        still = list(collector.frames)
        source.set_motion(True)
        assert source.motion_active is True
        before = len(collector.frames)
        wait_for(lambda: len(collector.frames) >= before + 4, what="moving frames")
        moving = collector.frames[before:]
    finally:
        source.stop()

    assert mean_step(still) == 0.0
    assert mean_step(moving) > 1.0


def mean_step(frames: list[AnalysisFrame]) -> float:
    """Average per-pixel change between consecutive analysis frames."""
    deltas = [
        float(np.abs(b.data.astype(np.int16) - a.data.astype(np.int16)).mean())
        for a, b in zip(frames, frames[1:], strict=False)
    ]
    return max(deltas) if deltas else 0.0


def test_analysis_frames_carry_the_lores_geometry(config: Config) -> None:
    source, collector = analysis_only(config)
    source.start()
    try:
        wait_for(lambda: len(collector.frames) >= 3, what="analysis frames")
    finally:
        source.stop()
    frame = collector.frames[0]
    assert frame.data.shape == (config.camera.lores_size[1], config.camera.lores_size[0])
    assert frame.data.dtype == np.uint8
    assert (frame.width, frame.height) == tuple(config.camera.lores_size)
    assert [f.sequence for f in collector.frames[:3]] == [0, 1, 2]


def test_start_and_stop_are_idempotent(config: Config) -> None:
    source, collector = analysis_only(config)
    source.stop()  # before ever starting
    source.start()
    source.start()  # second start must not spawn a second capture thread
    try:
        wait_for(lambda: len(collector.frames) >= 2, what="analysis frames")
    finally:
        source.stop()
        source.stop()
    assert source.status().running is False
    assert not [t for t in threading.enumerate() if t.name.startswith("pisentry-synthetic")]


def test_without_ffmpeg_the_source_degrades_instead_of_failing(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No ffmpeg means no recording and no preview -- but still analysis."""
    source = SyntheticSource(config.camera)
    collector = Collector()
    source.attach_recording_sink(collector)
    source.attach_frame_sink(collector)
    source.attach_analysis_sink(collector)
    monkeypatch.setattr(source, "_ffmpeg", None)
    source.start()
    try:
        wait_for(lambda: len(collector.frames) >= 2, what="analysis frames")
    finally:
        source.stop()
    status = source.status()
    assert status.last_error is not None and "ffmpeg" in status.last_error
    assert collector.chunks == [] and collector.jpegs == []
    with pytest.raises(CameraError, match="ffmpeg"):
        source.capture_snapshot_jpeg()


def test_create_camera_builds_the_configured_backend(config: Config) -> None:
    assert isinstance(create_camera(config.camera), SyntheticSource)


# ======================================================================
# SyntheticSource end to end (needs ffmpeg)
# ======================================================================
@pytest.fixture
def running_source(config: Config, ffmpeg_path: str) -> Any:
    """A fully wired source, started, and guaranteed to be stopped."""
    source = SyntheticSource(config.camera)
    collector = Collector()
    source.attach_recording_sink(collector)
    source.attach_frame_sink(collector)
    source.attach_analysis_sink(collector)
    source.start()
    try:
        yield source, collector
    finally:
        source.stop()


def test_the_synthetic_backend_feeds_all_three_sinks_with_real_h264(
    running_source: tuple[SyntheticSource, Collector], ffmpeg_path: str
) -> None:
    """The one integration assertion that matters: what comes out is real.

    Bundled into a single test because each ``start()`` costs two ffmpeg
    launches, and the point of the synthetic backend is that the whole suite
    stays fast enough to run on every save.
    """
    source, collector = running_source
    processes = [pipe._process for pipe in (source._video, source._preview) if pipe]

    wait_for(
        lambda: sum(chunk.keyframe for chunk in collector.chunks) >= 2
        and len(collector.jpegs) >= 3
        and len(collector.frames) >= 3,
        what="chunks, JPEGs and analysis frames",
    )

    # -- the recording sink got a decodable elementary stream ------------
    chunks = list(collector.chunks)
    assert chunks[0].keyframe is True, "a segment can only open on a keyframe"
    assert all(chunk.data.startswith(START_CODE) for chunk in chunks)
    assert 7 in types_in(chunks[0].data) and 5 in types_in(chunks[0].data)
    # Every keyframe carries its own parameter sets, which is what lets
    # SegmentRecorder start a new file on any of them and still have it decode.
    for chunk in (c for c in chunks if c.keyframe):
        kinds = set(types_in(chunk.data))
        assert 5 in kinds, "a chunk flagged keyframe must carry an IDR"
        assert {7, 8} <= kinds, "inline SPS/PPS is missing from a keyframe"
    assert all(chunk.timestamp > 0 for chunk in chunks)

    decoded = probe_h264(b"".join(chunk.data for chunk in chunks), ffmpeg_path)
    assert decoded["codec_name"] == "h264"
    assert (int(decoded["width"]), int(decoded["height"])) == tuple(source.config.main_size)
    assert int(decoded["nb_read_frames"]) >= 3

    # -- the frame sink got real JPEGs at the lores size ------------------
    jpeg, timestamp = collector.jpegs[0]
    assert jpeg.startswith(b"\xff\xd8") and jpeg.endswith(b"\xff\xd9")
    assert timestamp > 0
    assert probe_jpeg_size(jpeg, ffmpeg_path) == tuple(source.config.lores_size)

    # -- the analysis sink got luma at the lores size ---------------------
    frame = collector.frames[0]
    assert frame.data.shape == (source.config.lores_size[1], source.config.lores_size[0])

    # -- snapshots reuse the preview encoder's most recent frame ----------
    snapshot = source.capture_snapshot_jpeg()
    assert snapshot.startswith(b"\xff\xd8")

    status = source.status()
    assert status.running is True
    assert status.backend == "synthetic"
    assert status.frames_captured >= len(collector.frames)
    assert status.last_error is None, status.last_error
    assert status.extra["video_encoder"] == "running"
    assert status.extra["preview_encoder"] == "running"

    # -- and nothing survives stop() --------------------------------------
    source.stop()
    assert all(process.poll() is not None for process in processes), "an ffmpeg was orphaned"
    assert not [t for t in threading.enumerate() if t.name.startswith("pisentry-synthetic")]


def probe_h264(payload: bytes, ffmpeg_path: str) -> dict[str, str]:
    """Ask ffprobe to actually decode the stream we produced."""
    ffprobe = ffmpeg_path.replace("ffmpeg", "ffprobe")
    result = subprocess.run(
        [
            ffprobe, "-hide_banner", "-v", "error", "-f", "h264",
            "-count_frames", "-select_streams", "v:0", "-show_entries",
            "stream=codec_name,width,height,nb_read_frames", "-of", "default=nw=1", "pipe:0",
        ],  # fmt: skip
        input=payload,
        capture_output=True,
        timeout=TIMEOUT,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")
    fields = dict(
        line.split("=", 1) for line in result.stdout.decode().splitlines() if "=" in line
    )
    assert fields, "ffprobe found no video stream in the concatenated chunks"
    return fields


def probe_jpeg_size(payload: bytes, ffmpeg_path: str) -> tuple[int, int]:
    ffprobe = ffmpeg_path.replace("ffmpeg", "ffprobe")
    result = subprocess.run(
        [
            ffprobe, "-hide_banner", "-v", "error", "-show_entries", "stream=width,height",
            "-of", "csv=p=0", "pipe:0",
        ],  # fmt: skip
        input=payload,
        capture_output=True,
        timeout=TIMEOUT,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")
    width, height = result.stdout.decode().strip().split(",")[:2]
    return (int(width), int(height))


# ======================================================================
# PiCamera2Source -- helpers only; the hardware cannot be tested here
# ======================================================================
def test_the_picamera2_backend_says_how_to_install_itself(config: Config) -> None:
    """No picamera2 on this machine, so start() must explain, not traceback."""
    config.camera.backend = "picamera2"
    source = create_camera(config.camera)
    assert isinstance(source, PiCamera2Source)
    with pytest.raises(CameraError) as excinfo:
        source.start()
    message = str(excinfo.value)
    assert INSTALL_HINT in message
    assert "synthetic" in message
    # A backend that could not start still has to answer status().
    assert source.status().running is False


def test_frame_duration_limits_pin_the_sensor_to_a_fixed_rate() -> None:
    assert frame_duration_limits(30) == (33333, 33333)
    assert frame_duration_limits(15) == (66667, 66667)


def test_iperiod_is_the_keyframe_interval_in_frames() -> None:
    assert iperiod_for(15, 2.0) == 30
    assert iperiod_for(10, 1.0) == 10
    # Never zero: an iperiod of 0 means "no periodic IDR", and the recorder
    # would then wait forever for somewhere to start a segment.
    assert iperiod_for(1, 0.01) == 1


def test_rotation_folds_into_flips_or_is_refused() -> None:
    assert transform_flags(False, False, 0) == (False, False)
    assert transform_flags(True, False, 0) == (True, False)
    assert transform_flags(False, False, 180) == (True, True)
    assert transform_flags(True, True, 180) == (False, False)
    for unsupported in (90, 270):
        with pytest.raises(CameraError, match="transpose"):
            transform_flags(False, False, unsupported)


def test_luma_view_slices_yuv420_without_converting() -> None:
    width, height = 8, 4
    buffer = np.arange(width * height * 3 // 2, dtype=np.uint8).reshape(height * 3 // 2, width)
    luma = luma_view(buffer, width, height)
    assert luma.shape == (height, width)
    # A view, not a copy: no per-frame allocation on the capture path.
    assert luma.base is not None
    assert np.array_equal(luma, buffer[:height])


def test_luma_view_trims_the_row_stride() -> None:
    padded = np.zeros((6, 16), dtype=np.uint8)
    assert luma_view(padded, 10, 4).shape == (4, 10)
