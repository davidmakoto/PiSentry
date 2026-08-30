"""Tests for stills mode -- the Raspberry Pi Zero W variant.

Grouped by the question each section answers:

* **config** -- does ``mode: stills`` actually reconfigure the app, and does it
  refuse the combinations that would silently store nothing?
* **jpeg** -- can this machine encode an image at all, and does it respect the
  colour order it is told (the picamera2 ``RGB888``-is-BGR trap)?
* **camera** -- does the still source keep its cadence, feed the detectors, and
  hand back the *full-size* image rather than the preview?
* **writer** -- the policy object: keep, burst cap, rate limit, heartbeat, and
  the atomic write.
* **pipeline** -- do detections turn into saved files attached to the event?
* **retention** -- does the janitor prune images, and never the newest one?
* **web** -- do the gallery, the JSON routes and the mode-aware navigation work?

The whole path runs on the synthetic still backend, which needs no camera and
no ffmpeg, so everything here is exercised for real rather than mocked --
except the sensor itself, which does not exist on a CI box.

Every wait is bounded: a capture loop that never ticks must fail the test, not
hang the suite.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from pisentry.camera.base import AnalysisFrame, CameraError, create_camera
from pisentry.camera.jpeg import JpegEncodeError, encode_jpeg, encoder_name
from pisentry.camera.still_source import SyntheticStillSource
from pisentry.config import Config
from pisentry.context import AppContext, build_context
from pisentry.events.detector import Detection
from pisentry.events.pipeline import EventPipeline
from pisentry.recording.index import Index
from pisentry.recording.retention import RetentionManager
from pisentry.stills.writer import StillWriter
from pisentry.web.app import create_app

TIMEOUT = 5.0

#: Small enough that a test finishes quickly, long enough that the loop is not
#: racing itself on a loaded CI box.
INTERVAL = 0.05


def wait_until(
    predicate: Callable[[], object], *, timeout: float = TIMEOUT, message: str = ""
) -> None:
    """Poll ``predicate`` until it is truthy, or fail. Never waits unbounded."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError(message or f"condition not met within {timeout}s")


@pytest.fixture(scope="session", autouse=True)
def _require_jpeg_encoder() -> None:
    """Skip the module on a machine with no imaging library at all.

    Same shape as the ffmpeg fixture in ``conftest``: the dependency is real,
    optional, and worth naming when it is missing rather than failing obscurely.
    """
    if encoder_name() is None:
        pytest.skip("no JPEG encoder available (install simplejpeg or Pillow)")


@pytest.fixture
def stills_config(tmp_path: Path) -> Config:
    """A stills-mode config rooted in a temp dir, with a fast cadence."""
    return Config.model_validate(
        {
            "mode": "stills",
            "camera": {
                "backend": "synthetic",
                "main_size": [320, 240],
                "lores_size": [160, 120],
                "timestamp_overlay": False,
            },
            "stills": {
                "directory": str(tmp_path / "stills"),
                "interval_seconds": INTERVAL,
                "keep": "motion",
                "min_interval_seconds": 0.0,
                "max_per_event": 3,
            },
            "recording": {
                "directory": str(tmp_path / "recordings"),
                "thumbnail_directory": str(tmp_path / "thumbnails"),
            },
            "retention": {"enabled": False},
            "events": {"motion": {"min_area_fraction": 0.001}},
            "database_path": str(tmp_path / "pisentry.db"),
            "log_level": "DEBUG",
        }
    )


@pytest.fixture
def stills_index(stills_config: Config) -> Iterator[Index]:
    stills_config.ensure_directories()
    index = Index(stills_config.database_path)
    yield index
    index.close()


# ======================================================================
# Config: does the mode switch actually reconfigure the app?
# ======================================================================
def test_stills_mode_derives_the_whole_variant(tmp_path: Path) -> None:
    """One setting has to be enough; an operator should not maintain five."""
    config = Config.model_validate(
        {
            "mode": "stills",
            "camera": {"backend": "picamera2"},
            "stills": {"directory": str(tmp_path / "s"), "interval_seconds": 4.0},
            "events": {"motion": {"analysis_fps": 0.05}},
        }
    )
    assert config.camera.backend == "picamera2-still"
    assert config.stills.enabled is True
    assert config.recording.enabled is False
    # A grab every 4s is 0.25 fps; a tighter analysis limit would throw away
    # frames the sensor was woken up for and detection would never run. The
    # limit is raised past the cadence, not onto it, so jitter costs nothing.
    assert config.events.motion.analysis_fps > 0.25
    assert config.events.motion.analysis_fps == pytest.approx(0.375)
    assert config.media_directory == config.stills.directory


def test_stills_mode_leaves_a_faster_analysis_limit_alone(tmp_path: Path) -> None:
    config = Config.model_validate(
        {
            "mode": "stills",
            "stills": {"directory": str(tmp_path / "s"), "interval_seconds": 4.0},
            "events": {"motion": {"analysis_fps": 5.0}},
        }
    )
    assert config.events.motion.analysis_fps == 5.0


def test_synthetic_backend_maps_to_its_still_counterpart() -> None:
    assert Config.model_validate({"mode": "stills"}).camera.backend == "picamera2-still"
    config = Config.model_validate({"mode": "stills", "camera": {"backend": "synthetic"}})
    assert config.camera.backend == "synthetic-still"


def test_video_mode_refuses_a_still_backend() -> None:
    with pytest.raises(ValueError, match="mode: stills"):
        Config.model_validate({"mode": "video", "camera": {"backend": "picamera2-still"}})


def test_video_mode_refuses_stills_enabled() -> None:
    """In video mode the full-resolution stream belongs to the encoder."""
    with pytest.raises(ValueError, match="mode: stills"):
        Config.model_validate({"mode": "video", "stills": {"enabled": True}})


def test_video_mode_is_untouched_by_default() -> None:
    config = Config()
    assert config.mode == "video"
    assert config.stills.enabled is False
    assert config.recording.enabled is True
    assert config.media_directory == config.recording.directory


# ======================================================================
# JPEG encoding
# ======================================================================
def test_encode_jpeg_handles_grey_and_colour() -> None:
    grey = np.full((32, 48), 120, dtype=np.uint8)
    colour = np.zeros((32, 48, 3), dtype=np.uint8)
    for image in (grey, colour):
        data = encode_jpeg(image, 80)
        assert data.startswith(b"\xff\xd8\xff") and data.endswith(b"\xff\xd9")


def test_encode_jpeg_respects_the_channel_order() -> None:
    """picamera2's ``RGB888`` hands back BGR; the wrong order is silent corruption."""
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    image[:, :, 0] = 255  # red as RGB, blue as BGR
    assert encode_jpeg(image, 90, order="RGB") != encode_jpeg(image, 90, order="BGR")


def test_encode_jpeg_rejects_an_image_it_cannot_read() -> None:
    with pytest.raises(JpegEncodeError, match="shape"):
        encode_jpeg(np.zeros((8, 8, 5), dtype=np.uint8))


# ======================================================================
# The still camera source
# ======================================================================
def test_still_source_grabs_on_a_cadence_and_feeds_the_sinks(stills_config: Config) -> None:
    frames: list[AnalysisFrame] = []
    previews: list[bytes] = []

    class Analysis:
        def submit_frame(self, frame: AnalysisFrame) -> None:
            frames.append(frame)

    class Preview:
        def publish_jpeg(self, jpeg: bytes, timestamp: float) -> None:
            previews.append(jpeg)

    camera = create_camera(stills_config.camera, stills_config.stills)
    assert isinstance(camera, SyntheticStillSource)
    camera.attach_analysis_sink(Analysis())
    camera.attach_frame_sink(Preview())
    camera.start()
    try:
        wait_until(lambda: len(frames) >= 3, message="no analysis frames arrived")
        wait_until(lambda: len(previews) >= 3, message="no preview frames arrived")
    finally:
        camera.stop()

    # The analysis plane is the lores luma: 2-D, at the configured size.
    frame = frames[0]
    assert frame.data.ndim == 2
    assert (frame.width, frame.height) == (160, 120)
    assert frame.data.shape == (120, 160)
    assert [f.sequence for f in frames[:3]] == [0, 1, 2]
    assert previews[0].startswith(b"\xff\xd8\xff")

    status = camera.status()
    assert status.backend == "synthetic-still"
    assert status.frames_captured >= 3
    assert status.dropped_frames == 0
    assert status.extra["mode"] == "stills"


def test_still_source_refuses_a_recording_sink(stills_config: Config) -> None:
    """A stills build must be structurally incapable of recording."""

    class Recorder:
        def write_chunk(self, chunk: object) -> None:  # pragma: no cover - never called
            raise AssertionError("a still source must never emit video")

    camera = create_camera(stills_config.camera, stills_config.stills)
    camera.attach_recording_sink(Recorder())
    camera.start()
    try:
        wait_until(lambda: camera.status().frames_captured >= 2)
    finally:
        camera.stop()


def test_still_jpeg_is_the_full_size_image_and_the_snapshot_is_not(
    stills_config: Config,
) -> None:
    """The saved picture is the main stream; the thumbnail may be the preview."""
    camera = create_camera(stills_config.camera, stills_config.stills)
    camera.start()
    try:
        wait_until(lambda: camera.status().frames_captured >= 1)
        still = camera.capture_still_jpeg()
        snapshot = camera.capture_snapshot_jpeg()
    finally:
        camera.stop()
    assert still.startswith(b"\xff\xd8\xff")
    assert snapshot.startswith(b"\xff\xd8\xff")
    # 320x240 against 160x120: the full-size encode is the bigger file.
    assert len(still) > len(snapshot)


def test_still_source_reports_it_has_no_frame_yet(stills_config: Config) -> None:
    camera = create_camera(stills_config.camera, stills_config.stills)
    with pytest.raises(CameraError, match="not captured a frame"):
        camera.capture_still_jpeg()


def test_still_source_survives_a_failing_grab(stills_config: Config) -> None:
    """One bad sensor read is counted and shrugged off, not fatal."""
    camera = create_camera(stills_config.camera, stills_config.stills)
    assert isinstance(camera, SyntheticStillSource)
    original = camera._grab
    calls = {"n": 0}

    def flaky() -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("sensor hiccup")
        return original()

    camera._grab = flaky  # type: ignore[method-assign]
    camera.start()
    try:
        wait_until(lambda: camera.status().frames_captured >= 2, message="loop did not recover")
    finally:
        camera.stop()
    status = camera.status()
    assert status.dropped_frames == 1
    assert status.last_error is not None and "hiccup" in status.last_error


# ======================================================================
# The still writer: policy first, files second
# ======================================================================
class FakeStillCamera:
    """Returns a distinguishable JPEG per call, or fails on demand."""

    def __init__(self, *, fail: bool = False) -> None:
        self.calls = 0
        self.fail = fail

    def capture_still_jpeg(self) -> bytes:
        self.calls += 1
        if self.fail:
            raise RuntimeError("sensor is gone")
        return b"\xff\xd8\xff" + bytes([self.calls % 256]) * 32 + b"\xff\xd9"


def _writer(config: Config, index: Index, **camera_kwargs: Any) -> StillWriter:
    return StillWriter(config, index, camera=FakeStillCamera(**camera_kwargs))


def test_writer_saves_and_indexes_a_still(stills_config: Config, stills_index: Index) -> None:
    event_id = stills_index.open_event(stills_config.camera_id, "motion", 1_700_000_000.0)
    writer = _writer(stills_config, stills_index)
    path = writer.capture("motion", event_id=event_id, score=0.9, box=(0.1, 0.2, 0.3, 0.4))

    assert path is not None and path.is_file()
    assert path.suffix == ".jpg" and "motion" in path.name
    # Day directories keep one directory from growing to tens of thousands.
    assert path.parent.parent == stills_config.stills.directory
    # And nothing half-written is left behind.
    assert not list(path.parent.glob("*.part"))

    rows = stills_index.list_stills()
    assert len(rows) == 1
    still = rows[0]
    assert still.path == path
    assert still.type == "motion"
    assert still.event_id == event_id
    assert still.score == pytest.approx(0.9)
    assert still.box == pytest.approx((0.1, 0.2, 0.3, 0.4))
    assert still.size_bytes == path.stat().st_size


def test_keep_human_discards_motion_only_frames(
    stills_config: Config, stills_index: Index
) -> None:
    """The policy that makes the variant viable on a 512 MB board."""
    stills_config.stills.keep = "human"
    writer = _writer(stills_config, stills_index)

    assert writer.capture("motion") is None
    assert writer.capture("human", score=0.8) is not None
    assert [s.type for s in stills_index.list_stills()] == ["human"]
    assert writer.status()["skipped_policy"] == 1


def test_heartbeat_is_kept_by_every_policy(stills_config: Config, stills_index: Index) -> None:
    """Its whole purpose is to appear when nothing else does."""
    stills_config.stills.keep = "human"
    stills_config.stills.heartbeat_seconds = 60.0
    writer = _writer(stills_config, stills_index)

    first = writer.maybe_heartbeat(1000.0)
    assert first is not None
    # Inside the period, nothing more.
    assert writer.maybe_heartbeat(1030.0) is None
    assert writer.maybe_heartbeat(1061.0) is not None
    assert [s.type for s in stills_index.list_stills()] == ["heartbeat", "heartbeat"]


def test_heartbeat_is_off_unless_configured(stills_config: Config, stills_index: Index) -> None:
    writer = _writer(stills_config, stills_index)
    assert writer.maybe_heartbeat(1000.0) is None
    assert stills_index.count_stills() == 0


def test_burst_cap_bounds_one_event(stills_config: Config, stills_index: Index) -> None:
    stills_config.stills.max_per_event = 2
    first = stills_index.open_event(stills_config.camera_id, "motion", 1_700_000_000.0)
    second = stills_index.open_event(stills_config.camera_id, "motion", 1_700_000_100.0)
    writer = _writer(stills_config, stills_index)

    for _ in range(5):
        writer.capture("motion", event_id=first)
    assert stills_index.count_stills() == 2
    assert writer.status()["skipped_burst_cap"] == 3

    # A new event starts a fresh burst.
    writer.capture("motion", event_id=second)
    assert stills_index.count_stills() == 3


def test_rate_limit_bounds_the_write_rate(stills_config: Config, stills_index: Index) -> None:
    stills_config.stills.min_interval_seconds = 10.0
    writer = _writer(stills_config, stills_index)

    assert writer.capture("motion", timestamp=1000.0) is not None
    assert writer.capture("motion", timestamp=1005.0) is None
    assert writer.capture("motion", timestamp=1011.0) is not None
    assert writer.status()["skipped_rate_limited"] == 1


def test_force_bypasses_policy_and_rate_limit(stills_config: Config, stills_index: Index) -> None:
    stills_config.stills.keep = "human"
    stills_config.stills.min_interval_seconds = 60.0
    writer = _writer(stills_config, stills_index)

    assert writer.capture("manual", timestamp=1000.0, force=True) is not None
    assert writer.capture("manual", timestamp=1001.0, force=True) is not None
    assert stills_index.count_stills() == 2


def test_two_stills_in_one_second_get_distinct_names(
    stills_config: Config, stills_index: Index
) -> None:
    """Names are second-resolution; the rate limit may legitimately be shorter."""
    writer = _writer(stills_config, stills_index)
    first = writer.capture("motion", timestamp=1000.0)
    second = writer.capture("motion", timestamp=1000.4)
    assert first is not None and second is not None and first != second
    assert stills_index.count_stills() == 2


def test_keep_all_saves_frames_with_nothing_happening(
    stills_config: Config, stills_index: Index
) -> None:
    """``all`` is a timelapse, and a static scene never opens an event."""
    stills_config.stills.keep = "all"
    writer = _writer(stills_config, stills_index)

    assert writer.capture("interval", timestamp=1000.0) is not None
    # ...and the tighter policies still turn the same frame down.
    for policy in ("human", "motion"):
        stills_config.stills.keep = policy
        assert writer.capture("interval", timestamp=2000.0) is None


def test_writer_degrades_when_the_camera_fails(
    stills_config: Config, stills_index: Index
) -> None:
    writer = _writer(stills_config, stills_index, fail=True)
    assert writer.capture("motion") is None
    assert stills_index.count_stills() == 0
    status = writer.status()
    assert status["errors"] == 1
    assert "sensor is gone" in (status["last_error"] or "")


def test_a_failed_capture_does_not_consume_the_next_one_s_slot(
    stills_config: Config, stills_index: Index
) -> None:
    """A failure is exactly when the next picture matters most."""
    stills_config.stills.min_interval_seconds = 30.0
    stills_config.stills.max_per_event = 1
    event_id = stills_index.open_event(stills_config.camera_id, "motion", 1_000.0)
    camera = FakeStillCamera(fail=True)
    writer = StillWriter(stills_config, stills_index, camera=camera)

    assert writer.capture("motion", event_id=event_id, timestamp=1000.0) is None
    camera.fail = False
    # A second later: inside the rate limit, and the burst cap is 1 -- but the
    # first attempt produced no file, so neither should have been spent.
    assert writer.capture("motion", event_id=event_id, timestamp=1001.0) is not None
    assert stills_index.count_stills() == 1


def test_a_failed_heartbeat_retries_on_the_next_frame(
    stills_config: Config, stills_index: Index
) -> None:
    """A heartbeat that skips an hour reads as a broken camera."""
    stills_config.stills.heartbeat_seconds = 3600.0
    camera = FakeStillCamera(fail=True)
    writer = StillWriter(stills_config, stills_index, camera=camera)

    assert writer.maybe_heartbeat(1000.0) is None
    camera.fail = False
    assert writer.maybe_heartbeat(1002.0) is not None


def test_writer_without_a_camera_is_not_fatal(
    stills_config: Config, stills_index: Index
) -> None:
    writer = StillWriter(stills_config, stills_index)
    assert writer.capture("human") is None
    assert writer.status()["errors"] == 1


# ======================================================================
# Pipeline integration
# ======================================================================
def test_pipeline_saves_stills_for_a_motion_event(
    stills_config: Config, stills_index: Index
) -> None:
    """The end-to-end path: grabs in, detections out, files on disk."""
    context = build_context(stills_config)
    context.start()
    try:
        wait_until(
            lambda: context.index.count_stills() >= 2,
            message="the synthetic intruder produced no stills",
        )
    finally:
        context.stop()

    stills = context.index.list_stills()
    assert stills, "expected stills for the scripted motion"
    assert all(still.path.is_file() for still in stills)
    assert all(still.type == "motion" for still in stills)
    # Every picture is attached to the event it illustrates.
    event_ids = {still.event_id for still in stills}
    assert None not in event_ids
    assert context.index.list_events(), "a motion event should have been opened"
    # And nothing recorded video: that is the whole point of the variant.
    assert context.recorder is None
    assert context.index.list_segments(include_incomplete=True) == []


def test_keep_all_is_a_timelapse_end_to_end(
    stills_config: Config, stills_index: Index
) -> None:
    """The pipeline has to offer quiet frames too, or ``all`` saves nothing."""
    stills_config.stills.keep = "all"
    stills_config.events.motion.enabled = True
    # Nothing moves, so no event ever opens and there is nothing to hang a
    # picture on -- which is exactly the case this policy exists for.
    stills_config.events.motion.min_area_fraction = 1.0
    context = build_context(stills_config)
    context.start()
    try:
        wait_until(
            lambda: context.index.count_stills() >= 2,
            message="keep: all saved nothing on a static scene",
        )
    finally:
        context.stop()
    assert context.index.list_events() == []
    assert all(still.type == "interval" for still in context.index.list_stills())


def test_pipeline_normalises_the_detection_box(
    stills_config: Config, stills_index: Index
) -> None:
    """Boxes are stored as fractions so the UI can draw them at any size."""

    class Detector:
        available = True

        def detect(self, frame: AnalysisFrame) -> list[Detection]:
            return [Detection(label="person", score=0.91, box=(16, 12, 80, 60))]

        def close(self) -> None: ...

        def reopen(self) -> None: ...

        def status(self) -> dict[str, Any]:
            return {"available": True}

    stills_config.stills.keep = "human"
    stills_config.events.human_detection.only_on_motion = False
    writer = StillWriter(stills_config, stills_index, camera=FakeStillCamera())
    pipeline = EventPipeline(
        stills_config, stills_index, stills=writer, detector=Detector()
    )
    pipeline.start()
    try:
        pipeline.submit_frame(
            AnalysisFrame(
                data=np.full((120, 160), 40, dtype=np.uint8),
                timestamp=time.time(),
                width=160,
                height=120,
                sequence=0,
            )
        )
        wait_until(lambda: stills_index.count_stills() >= 1, message="no still was saved")
    finally:
        pipeline.stop()

    still = stills_index.list_stills()[0]
    assert still.type == "human"
    assert still.score == pytest.approx(0.91)
    assert still.box == pytest.approx((16 / 160, 12 / 120, 80 / 160, 60 / 120))
    assert still.label == "person"


def test_pipeline_writes_no_thumbnails_in_stills_mode(
    stills_config: Config, stills_index: Index
) -> None:
    """The saved image is the event's picture; a second encode is wasted work."""
    context = build_context(stills_config)
    context.start()
    try:
        wait_until(lambda: context.index.count_stills() >= 1)
    finally:
        context.stop()
    events = context.index.list_events()
    assert events and all(event.thumbnail is None for event in events)
    assert not list(stills_config.recording.thumbnail_directory.glob("*.jpg"))


# ======================================================================
# Retention
# ======================================================================
def _seed_still(config: Config, index: Index, when: float, *, size: int = 1000) -> Path:
    day = config.stills.directory / time.strftime("%Y-%m-%d", time.localtime(when))
    day.mkdir(parents=True, exist_ok=True)
    path = day / f"still-{when:.3f}.jpg"
    path.write_bytes(b"\xff\xd8" + b"x" * (size - 4) + b"\xff\xd9")
    index.add_still(config.camera_id, path, when, size_bytes=size)
    return path


def test_retention_enforces_the_still_count_cap(
    stills_config: Config, stills_index: Index
) -> None:
    stills_config.retention.enabled = True
    stills_config.retention.max_stills = 3
    stills_config.retention.max_bytes = None
    stills_config.retention.max_age_days = None
    stills_config.retention.min_free_bytes = 0
    now = time.time()
    paths = [
        _seed_still(stills_config, stills_index, now - offset) for offset in (50, 40, 30, 20, 10)
    ]

    result = RetentionManager(stills_config, stills_index).run_once()

    assert result["stills_deleted"] == 2
    assert result["reasons"] == {"max_stills": 2}
    assert not paths[0].exists() and not paths[1].exists()
    assert all(path.exists() for path in paths[2:])
    assert stills_index.count_stills() == 3


def test_retention_never_deletes_the_newest_still(
    stills_config: Config, stills_index: Index
) -> None:
    """A camera that has just seen somebody must keep that picture."""
    stills_config.retention.enabled = True
    stills_config.retention.max_stills = 1
    stills_config.retention.max_age_days = 0.0000001  # everything is "old"
    stills_config.retention.max_bytes = None
    stills_config.retention.min_free_bytes = 0
    now = time.time()
    old = _seed_still(stills_config, stills_index, now - 100)
    newest = _seed_still(stills_config, stills_index, now)

    RetentionManager(stills_config, stills_index).run_once()

    assert not old.exists()
    assert newest.exists()
    assert stills_index.count_stills() == 1


def test_retention_sweeps_a_still_no_row_references(
    stills_config: Config, stills_index: Index, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The writer puts the file down before the row, so orphans are possible."""
    import pisentry.recording.retention as retention_module

    monkeypatch.setattr(retention_module, "ORPHAN_GRACE_SECONDS", 0.0)
    stills_config.retention.enabled = True
    now = time.time()
    kept = _seed_still(stills_config, stills_index, now)
    orphan = kept.parent / "still-orphaned.jpg"
    orphan.write_bytes(b"\xff\xd8\xff\xd9")

    result = RetentionManager(stills_config, stills_index).run_once()

    assert kept.exists()
    assert not orphan.exists()
    # Counted apart from pruned rows: no history was reclaimed here.
    assert result["orphan_stills_removed"] == 1
    assert result["stills_deleted"] == 0


def test_retention_leaves_stills_alone_in_video_mode(config: Config, index: Index) -> None:
    """The video-mode janitor must not go looking in a table it does not own."""
    config.retention.enabled = True
    config.retention.max_stills = 1
    index.add_still(config.camera_id, "/nowhere/a.jpg", time.time() - 100, size_bytes=10)
    index.add_still(config.camera_id, "/nowhere/b.jpg", time.time(), size_bytes=10)

    result = RetentionManager(config, index).run_once()

    assert result["stills_deleted"] == 0
    assert index.count_stills() == 2


# ======================================================================
# Web layer
# ======================================================================
@pytest.fixture
def stills_client(stills_config: Config, stills_index: Index) -> Iterator[TestClient]:
    """The app over a hand-built context: no camera, no threads, real index."""
    context = AppContext(config=stills_config, index=stills_index)
    with TestClient(create_app(context)) as client:
        yield client


def _seed_indexed_still(config: Config, index: Index, **kwargs: Any) -> int:
    day = config.stills.directory / "2026-01-02"
    day.mkdir(parents=True, exist_ok=True)
    path = day / f"still-{index.count_stills()}.jpg"
    path.write_bytes(b"\xff\xd8\xffimage-bytes\xff\xd9")
    return index.add_still(
        config.camera_id, path, size_bytes=path.stat().st_size, **kwargs
    )


def test_api_lists_and_serves_stills(
    stills_client: TestClient, stills_config: Config, stills_index: Index
) -> None:
    still_id = _seed_indexed_still(
        stills_config,
        stills_index,
        captured_at=1_700_000_000.0,
        type="human",
        score=0.75,
        box=(0.1, 0.2, 0.3, 0.4),
    )

    listed = stills_client.get("/api/stills").json()
    assert len(listed) == 1
    assert listed[0]["id"] == still_id
    assert listed[0]["type"] == "human"
    assert listed[0]["box"] == [0.1, 0.2, 0.3, 0.4]
    assert listed[0]["image_url"] == f"/api/stills/{still_id}/image"
    # The filesystem path is internal and must never reach the browser.
    assert "path" not in listed[0]

    image = stills_client.get(f"/api/stills/{still_id}/image")
    assert image.status_code == 200
    assert image.headers["content-type"] == "image/jpeg"
    assert image.content.startswith(b"\xff\xd8\xff")

    assert stills_client.get(f"/api/stills/{still_id}").json()["score"] == 0.75
    assert stills_client.get("/api/stills/999").status_code == 404
    assert stills_client.get("/api/stills/999/image").status_code == 404


def test_api_filters_stills_by_type_and_day(
    stills_client: TestClient, stills_config: Config, stills_index: Index
) -> None:
    _seed_indexed_still(stills_config, stills_index, captured_at=1_700_000_000.0, type="human")
    _seed_indexed_still(stills_config, stills_index, captured_at=1_700_000_100.0, type="motion")

    only_human = stills_client.get("/api/stills", params={"types": "human"}).json()
    assert [row["type"] for row in only_human] == ["human"]

    days = stills_client.get("/api/still-days").json()
    assert days and days[0]["segments"] == 2


def test_image_route_refuses_a_path_outside_the_stills_directory(
    stills_client: TestClient, stills_config: Config, stills_index: Index, tmp_path: Path
) -> None:
    """The path comes from SQLite, and a corrupt row must not read the disk."""
    outside = tmp_path / "secrets.jpg"
    outside.write_bytes(b"\xff\xd8\xffnot-yours\xff\xd9")
    still_id = stills_index.add_still(stills_config.camera_id, outside, time.time())

    assert stills_client.get(f"/api/stills/{still_id}/image").status_code == 404


def test_gallery_renders_the_detection_box(
    stills_client: TestClient, stills_config: Config, stills_index: Index
) -> None:
    _seed_indexed_still(
        stills_config, stills_index, captured_at=1_700_000_000.0, type="human",
        score=0.8, box=(0.25, 0.5, 0.125, 0.25),
    )

    body = stills_client.get("/stills").text
    assert "still-box" in body
    # Percentages, so the overlay tracks the image at whatever size it renders.
    assert "left: 25.0%" in body and "width: 12.5%" in body


def test_navigation_offers_stills_and_not_recordings(stills_client: TestClient) -> None:
    body = stills_client.get("/").text
    assert 'href="/stills"' in body
    assert 'href="/recordings"' not in body


def test_recordings_page_explains_itself_in_stills_mode(stills_client: TestClient) -> None:
    """Not "no footage yet" -- there will never be any."""
    response = stills_client.get("/recordings")
    assert response.status_code == 404
    assert "/stills" in response.text


def test_stills_page_explains_itself_in_video_mode(config: Config, index: Index) -> None:
    """And the mirror image, so neither page can show a permanently empty list."""
    with TestClient(create_app(AppContext(config=config, index=index))) as client:
        response = client.get("/stills")
        assert response.status_code == 404
        assert "/recordings" in response.text


def test_events_fall_back_to_their_stills_for_a_picture(
    stills_client: TestClient, stills_config: Config, stills_index: Index
) -> None:
    """A stills camera writes no thumbnails, so the saved image is the picture."""
    event_id = stills_index.open_event(stills_config.camera_id, "human", 1_700_000_000.0)
    still_id = _seed_indexed_still(
        stills_config, stills_index, captured_at=1_700_000_001.0, type="human",
        event_id=event_id,
    )

    event = stills_client.get("/api/events").json()[0]
    assert event["still_ids"] == [still_id]
    assert event["thumbnail_url"] == f"/api/stills/{still_id}/image"


def test_status_reports_the_mode(stills_client: TestClient) -> None:
    status = stills_client.get("/api/status").json()
    assert status["mode"] == "stills"
    assert status["recorder"] is None
    assert json.dumps(status)  # the whole payload stays JSON-serialisable
