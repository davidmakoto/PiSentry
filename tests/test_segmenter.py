"""Tests for :mod:`pisentry.recording.segmenter`.

These drive the recorder with *real* H.264: a short clip is encoded once per
session with ffmpeg, split into access units, and pushed through
``write_chunk`` exactly the way a camera backend would. Assertions go all the
way to the file -- ffprobe has to decode every frame back out of the MP4,
because "the file is non-empty" is true of plenty of unplayable files.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest

from pisentry.camera.base import EncodedChunk, RecordingSink
from pisentry.config import Config
from pisentry.recording.index import Index
from pisentry.recording.segmenter import SegmentRecorder

# Test clip: 3 seconds at 10 fps with a keyframe every 10 frames, no B-frames,
# so the access-unit split below is unambiguous and rotation points are known.
CLIP_SECONDS = 3
CLIP_FPS = 10
CLIP_GOP = 10
#: Wall-clock gap between chunks. ffmpeg stamps packets with arrival time
#: (``-use_wallclock_as_timestamps``), so feeding instantly would collapse the
#: whole clip onto one timestamp. Small enough to keep the suite quick.
FEED_INTERVAL = 0.008
#: Spacing of the synthetic capture timestamps we put on each chunk. Rotation
#: is driven by these, not by wall clock, so a 3s clip covers 3 "seconds" of
#: recording in ~0.3s of test runtime.
CHUNK_INTERVAL = 1.0 / CLIP_FPS


# -- helpers ---------------------------------------------------------------
def _split_nal_units(stream: bytes) -> list[bytes]:
    """Split an Annex-B stream into NAL units, start codes included."""
    starts: list[int] = []
    cursor = 0
    while True:
        found = stream.find(b"\x00\x00\x01", cursor)
        if found < 0:
            break
        starts.append(found - 1 if found > 0 and stream[found - 1] == 0 else found)
        cursor = found + 3
    return [
        stream[start : (starts[i + 1] if i + 1 < len(starts) else len(stream))]
        for i, start in enumerate(starts)
    ]


def _nal_type(nal: bytes) -> int:
    return nal[nal.index(b"\x00\x00\x01") + 3] & 0x1F


def _access_units(stream: bytes) -> list[tuple[bytes, bool]]:
    """Group NAL units into ``(access_unit, is_keyframe)`` pairs.

    An access unit ends when a new VCL slice or a new parameter set/SEI/AUD
    arrives after one. Getting this boundary right matters: the repeated
    SPS/PPS belong to the keyframe that *follows* them, and attaching them to
    the previous frame instead is exactly how a segment ends up undecodable.
    """
    units: list[tuple[bytes, bool]] = []
    current = b""
    keyframe = False
    have_vcl = False
    for nal in _split_nal_units(stream):
        kind = _nal_type(nal)
        if have_vcl and kind in (1, 5, 6, 7, 8, 9):
            units.append((current, keyframe))
            current, keyframe, have_vcl = b"", False, False
        current += nal
        if kind in (1, 5):
            have_vcl = True
        if kind == 5:
            keyframe = True
    if current:
        units.append((current, keyframe))
    return units


@pytest.fixture(scope="session")
def h264_clip(ffmpeg_path: str, tmp_path_factory: pytest.TempPathFactory) -> bytes:
    """A real H.264 elementary stream, encoded once for the whole session."""
    out = tmp_path_factory.mktemp("clip") / "clip.h264"
    subprocess.run(
        [
            ffmpeg_path, "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc2=size=320x240:rate={CLIP_FPS}",
            "-t", str(CLIP_SECONDS), "-c:v", "libx264", "-preset", "ultrafast",
            "-g", str(CLIP_GOP), "-bf", "0", "-pix_fmt", "yuv420p",
            "-f", "h264", "-y", str(out),
        ],
        check=True,
        capture_output=True,
        timeout=60,
    )
    return out.read_bytes()


@pytest.fixture(scope="session")
def clip_units(h264_clip: bytes) -> list[tuple[bytes, bool]]:
    units = _access_units(h264_clip)
    assert len(units) == CLIP_SECONDS * CLIP_FPS
    assert units[0][1], "the clip must start with a keyframe"
    assert sum(1 for _, key in units if key) == CLIP_SECONDS * CLIP_FPS // CLIP_GOP
    return units


@pytest.fixture(scope="session")
def ffprobe_path() -> str:
    path = shutil.which("ffprobe")
    if path is None:  # pragma: no cover - ffprobe ships with ffmpeg
        pytest.skip("ffprobe is not installed")
    return path


def _chunks(
    units: list[tuple[bytes, bool]], *, start: float, interval: float = CHUNK_INTERVAL
) -> list[EncodedChunk]:
    return [
        EncodedChunk(data=data, timestamp=start + i * interval, keyframe=key)
        for i, (data, key) in enumerate(units)
    ]


def _feed(recorder: SegmentRecorder, chunks: list[EncodedChunk]) -> None:
    for chunk in chunks:
        recorder.write_chunk(chunk)
        time.sleep(FEED_INTERVAL)


def _probe(ffprobe_path: str, path: Path) -> dict[str, object]:
    """Decode every frame of ``path`` and return the stream description.

    ``-count_frames`` actually decodes, so a file whose parameter sets are
    missing reports errors on stderr and a short frame count -- which is the
    failure mode we care about after a rotation.
    """
    result = subprocess.run(
        [
            ffprobe_path, "-v", "error", "-count_frames",
            "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,width,height,nb_read_frames",
            "-of", "json", str(path),
        ],
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr.decode()
    assert not result.stderr.strip(), f"{path.name} decoded with errors: {result.stderr.decode()}"
    streams = json.loads(result.stdout)["streams"]
    assert streams, f"{path.name} has no video stream"
    return streams[0]


def _first_frame_is_keyframe(ffprobe_path: str, path: Path) -> bool:
    result = subprocess.run(
        [
            ffprobe_path, "-v", "error", "-select_streams", "v:0",
            "-read_intervals", "%+#1", "-show_entries", "frame=key_frame",
            "-of", "csv=p=0", str(path),
        ],
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr.decode()
    return result.stdout.decode().strip().startswith("1")


def _wait_for(predicate, timeout: float = 5.0, interval: float = 0.02) -> bool:
    """Poll ``predicate`` until true or ``timeout``. Nothing here ever hangs."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


# -- tests -----------------------------------------------------------------
def test_implements_recording_sink(config: Config, index: Index) -> None:
    assert isinstance(SegmentRecorder(config, index), RecordingSink)


def test_records_one_playable_indexed_segment(
    config: Config,
    index: Index,
    ffmpeg_path: str,
    ffprobe_path: str,
    clip_units: list[tuple[bytes, bool]],
) -> None:
    """The happy path: one segment, decodable, indexed with size and times."""
    start = time.time()
    recorder = SegmentRecorder(config, index)
    recorder.start()
    try:
        assert recorder.current_segment_id is None
        _feed(recorder, _chunks(clip_units, start=start))
        assert _wait_for(lambda: recorder.current_segment_id is not None)
    finally:
        recorder.stop()

    segments = index.list_segments()
    assert len(segments) == 1
    segment = segments[0]
    assert segment.complete
    assert segment.camera_id == config.camera_id
    assert segment.path.exists()
    assert segment.size_bytes == segment.path.stat().st_size > 0
    assert segment.started_at == pytest.approx(start, abs=0.5)
    assert segment.ended_at is not None and segment.ended_at >= segment.started_at
    assert segment.duration == pytest.approx(CLIP_SECONDS - CHUNK_INTERVAL, abs=0.2)
    # Date-sharded layout: <recordings>/YYYY-MM-DD/<camera>_YYYYmmdd-HHMMSS.mp4
    assert segment.path.parent.parent == Path(config.recording.directory)
    assert len(segment.path.parent.name) == len("2026-01-01")
    assert segment.path.name.startswith(f"{config.camera_id}_")

    stream = _probe(ffprobe_path, segment.path)
    assert stream["codec_name"] == "h264"
    assert (stream["width"], stream["height"]) == (320, 240)
    assert int(stream["nb_read_frames"]) == len(clip_units)
    assert _first_frame_is_keyframe(ffprobe_path, segment.path)

    status = recorder.status()
    assert status["segments_written"] == 1
    assert status["dropped_chunks"] == 0
    assert status["chunks_written"] == len(clip_units)
    assert status["last_error"] is None
    assert recorder.current_segment_id is None


def test_rotates_on_keyframe_and_each_segment_plays_standalone(
    config: Config,
    index: Index,
    ffmpeg_path: str,
    ffprobe_path: str,
    clip_units: list[tuple[bytes, bool]],
) -> None:
    """Short segments: several files, each starting on its own IDR."""
    # ``segment_seconds`` has a 10s floor in the schema (sane for a real
    # deployment, useless for a fast test); pydantic does not validate on
    # assignment, so the recorder still sees a plain float.
    config.recording.segment_seconds = 1
    start = time.time()
    recorder = SegmentRecorder(config, index)
    recorder.start()
    seen_ids: list[int] = []
    try:
        for chunk in _chunks(clip_units, start=start):
            recorder.write_chunk(chunk)
            current = recorder.current_segment_id
            if current is not None and current not in seen_ids:
                seen_ids.append(current)
            time.sleep(FEED_INTERVAL)
    finally:
        recorder.stop()

    segments = sorted(index.list_segments(), key=lambda s: s.started_at)
    assert len(segments) >= 2, "a 3s clip with 1s segments must rotate"
    assert [s.id for s in segments] == sorted(seen_ids)[: len(segments)]

    total_frames = 0
    for segment in segments:
        assert segment.complete
        assert segment.size_bytes == segment.path.stat().st_size > 0
        stream = _probe(ffprobe_path, segment.path)
        assert stream["codec_name"] == "h264"
        total_frames += int(stream["nb_read_frames"])
        assert _first_frame_is_keyframe(
            ffprobe_path, segment.path
        ), f"{segment.path.name} does not start on a keyframe"
    # Rotation is loss-free: every access unit ends up in exactly one file.
    assert total_frames == len(clip_units)

    # Rotation happened at a keyframe timestamp, i.e. at or after the nominal
    # segment length, never mid-GOP.
    keyframe_times = [
        start + i * CHUNK_INTERVAL for i, (_, key) in enumerate(clip_units) if key
    ]
    for segment in segments[1:]:
        assert segment.started_at in keyframe_times
    for previous, current in zip(segments, segments[1:], strict=False):
        assert current.started_at - previous.started_at >= 1.0


def test_stop_closes_and_indexes_the_final_segment(
    config: Config,
    index: Index,
    ffmpeg_path: str,
    ffprobe_path: str,
    clip_units: list[tuple[bytes, bool]],
) -> None:
    """A half-length final segment must still be finalised, not truncated."""
    recorder = SegmentRecorder(config, index)
    recorder.start()
    _feed(recorder, _chunks(clip_units[:12], start=time.time()))
    open_id = recorder.current_segment_id
    assert open_id is not None
    open_row = index.get_segment(open_id)
    assert open_row is not None and not open_row.complete

    started = time.monotonic()
    recorder.stop()
    assert time.monotonic() - started < 10.0, "stop() must be bounded"

    closed = index.get_segment(open_id)
    assert closed is not None
    assert closed.complete and closed.ended_at is not None
    assert closed.size_bytes == closed.path.stat().st_size > 0
    assert int(_probe(ffprobe_path, closed.path)["nb_read_frames"]) == 12
    # Idempotent, and does not open or close anything a second time.
    recorder.stop()
    assert len(index.list_segments()) == 1


def test_queue_overflow_drops_instead_of_blocking(config: Config, index: Index) -> None:
    """The capture thread is never allowed to wait on us.

    The recorder is deliberately not started, so nothing drains the queue --
    the same situation as a writer thread stuck on a slow disk.
    """
    recorder = SegmentRecorder(config, index)
    capacity = recorder.status()["queue_capacity"]
    payload = EncodedChunk(data=b"\x00" * 64, timestamp=time.time(), keyframe=False)

    started = time.monotonic()
    for _ in range(capacity * 3):
        recorder.write_chunk(payload)
    elapsed = time.monotonic() - started

    assert elapsed < 1.0, "write_chunk blocked the capture thread"
    status = recorder.status()
    assert status["queue_depth"] == capacity
    assert status["dropped_chunks"] == capacity * 2
    assert status["dropped_keyframes"] == 0

    # A keyframe evicts queued frames to get in: losing an inter-frame costs a
    # smear, losing the IDR costs the whole GOP and maybe the file's headers.
    recorder.write_chunk(EncodedChunk(data=b"\x01" * 64, timestamp=time.time(), keyframe=True))
    assert recorder.status()["dropped_keyframes"] == 0
    assert recorder.status()["queue_depth"] == capacity


def test_survives_ffmpeg_dying_mid_segment(
    config: Config,
    index: Index,
    ffmpeg_path: str,
    ffprobe_path: str,
    clip_units: list[tuple[bytes, bool]],
) -> None:
    """Killing ffmpeg must cost one segment, not the rest of the recording."""
    start = time.time()
    recorder = SegmentRecorder(config, index)
    recorder.start()
    try:
        _feed(recorder, _chunks(clip_units[:8], start=start))
        assert _wait_for(lambda: recorder.status()["ffmpeg_pid"] is not None)
        victim_id = recorder.current_segment_id
        pid = recorder.status()["ffmpeg_pid"]
        assert isinstance(pid, int)
        os.kill(pid, signal.SIGKILL)

        # Feed the rest of the clip; the recorder should notice the dead pipe
        # and open a fresh segment at the next keyframe (index 10).
        _feed(recorder, _chunks(clip_units[8:], start=start + 8 * CHUNK_INTERVAL))
        assert _wait_for(lambda: recorder.status()["ffmpeg_failures"] >= 1)
        assert _wait_for(
            lambda: recorder.current_segment_id not in (None, victim_id), timeout=5.0
        )
        survivor_id = recorder.current_segment_id
    finally:
        recorder.stop()

    assert survivor_id is not None and survivor_id != victim_id
    # The killed segment is still indexed (retention has to be able to reclaim
    # it) even though a SIGKILLed ffmpeg never wrote its moov atom.
    victim = index.get_segment(victim_id or 0)
    assert victim is not None and victim.complete

    survivor = index.get_segment(survivor_id)
    assert survivor is not None and survivor.complete
    assert survivor.size_bytes == survivor.path.stat().st_size > 0
    stream = _probe(ffprobe_path, survivor.path)
    assert int(stream["nb_read_frames"]) > 0
    assert _first_frame_is_keyframe(ffprobe_path, survivor.path)

    status = recorder.status()
    assert status["ffmpeg_failures"] >= 1
    assert status["last_error"]
    assert not status["running"]


def test_waits_for_a_keyframe_before_opening_a_segment(
    config: Config, index: Index, ffmpeg_path: str, clip_units: list[tuple[bytes, bool]]
) -> None:
    """Leading inter-frames are discarded: a segment must begin on an IDR."""
    recorder = SegmentRecorder(config, index)
    recorder.start()
    try:
        tail = [(data, key) for data, key in clip_units[1:10]]
        assert not any(key for _, key in tail)
        _feed(recorder, _chunks(tail, start=time.time()))
        assert _wait_for(lambda: recorder.status()["skipped_awaiting_keyframe"] == len(tail))
        assert recorder.current_segment_id is None
        assert index.list_segments(include_incomplete=True) == []
    finally:
        recorder.stop()
    assert index.list_segments(include_incomplete=True) == []
