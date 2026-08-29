"""End-to-end test of the assembled application.

Every other test module exercises one component against fakes. This one builds
the real :class:`AppContext` on the synthetic camera backend and asserts the
whole chain works: sensor frames are encoded, muxed to a playable MP4, indexed,
published to the live stream, and served over HTTP.

It is the test that would catch a wiring regression -- a sink attached to the
wrong component, a thread never started -- that no unit test can see.
"""

from __future__ import annotations

import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pisentry.config import Config
from pisentry.context import AppContext, build_context
from pisentry.web.app import create_app

#: Long enough for several segments' worth of frames without slowing the suite.
RUN_SECONDS = 4.0
POLL_INTERVAL = 0.05


def wait_for(predicate, timeout: float, message: str) -> None:
    """Poll until ``predicate`` holds, failing with ``message`` on timeout.

    Bounded polling rather than a fixed sleep keeps the test both fast on a
    quick machine and reliable on a loaded one.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(POLL_INTERVAL)
    pytest.fail(f"timed out after {timeout}s waiting for {message}")


@pytest.fixture
def live_config(config: Config) -> Config:
    """The shared config, pinned to the synthetic backend and a small frame."""
    config.camera.backend = "synthetic"
    config.camera.main_size = (320, 240)
    config.camera.lores_size = (160, 120)
    config.camera.fps = 10
    config.camera.keyframe_interval_seconds = 1.0
    config.retention.enabled = False  # the janitor has its own tests
    return config


@pytest.fixture
def running(live_config: Config, ffmpeg_path: str) -> Iterator[AppContext]:
    """A fully wired, running application, torn down after the test."""
    ctx = build_context(live_config)
    ctx.start()
    try:
        yield ctx
    finally:
        ctx.stop()


def test_the_whole_pipeline_records_streams_and_indexes(running: AppContext) -> None:
    """Frames reach all three consumers and land in the index."""
    assert running.degraded == [], f"started degraded: {running.degraded}"

    camera, recorder, broadcaster = running.camera, running.recorder, running.broadcaster
    assert camera is not None and recorder is not None and broadcaster is not None

    wait_for(lambda: camera.status().frames_captured > 0, 10.0, "the first captured frame")
    wait_for(lambda: recorder.current_segment_id is not None, 10.0, "a segment to open")
    wait_for(lambda: broadcaster.latest() is not None, 10.0, "a preview frame")

    time.sleep(RUN_SECONDS)

    status = camera.status()
    assert status.running is True
    assert status.last_error is None
    assert status.frames_captured > 10

    # The preview is a real JPEG, not a placeholder.
    latest = broadcaster.latest()
    assert latest is not None
    assert latest[0].startswith(b"\xff\xd8\xff")

    assert recorder.status()["chunks_written"] > 0


def test_stopping_finalises_the_open_segment(running: AppContext, tmp_path: Path) -> None:
    """A segment must be playable after shutdown, not left truncated.

    While recording, the MP4 on disk has no moov atom and no player can open it.
    ``stop()`` has to close ffmpeg cleanly and index the result -- otherwise
    every restart would cost the operator the footage since the last rotation.
    """
    recorder = running.recorder
    assert recorder is not None
    wait_for(lambda: recorder.current_segment_id is not None, 10.0, "a segment to open")
    wait_for(lambda: recorder.status()["chunks_written"] > 10, 10.0, "encoded video")

    running.stop()

    segments = running.index.list_segments()
    assert segments, "the segment should be indexed as complete after stop()"
    segment = segments[0]
    assert segment.complete is True
    assert segment.ended_at is not None
    assert segment.size_bytes > 0
    assert segment.path.is_file()

    probe = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "stream=codec_name,width,height",
            "-of", "csv=p=0", str(segment.path),
        ],
        capture_output=True, text=True, timeout=30,
    )
    assert probe.returncode == 0, f"recording is not decodable: {probe.stderr}"
    assert "h264" in probe.stdout


def test_http_api_serves_the_running_system(running: AppContext) -> None:
    """The web layer reports real state and serves a real frame."""
    recorder = running.recorder
    assert recorder is not None
    wait_for(lambda: recorder.current_segment_id is not None, 10.0, "a segment to open")

    with TestClient(create_app(running)) as client:
        status = client.get("/api/status").json()
        assert status["running"] is True
        assert status["camera"]["running"] is True
        assert status["degraded"] == []

        snapshot = client.get("/snapshot.jpg")
        assert snapshot.status_code == 200
        assert snapshot.headers["content-type"] == "image/jpeg"
        assert snapshot.content.startswith(b"\xff\xd8\xff")

        for path in ("/", "/recordings", "/events", "/settings"):
            assert client.get(path).status_code == 200, f"{path} did not render"


def test_a_recorded_segment_is_downloadable_over_http(running: AppContext) -> None:
    """The video route serves the bytes on disk, with range support."""
    recorder = running.recorder
    assert recorder is not None
    wait_for(lambda: recorder.current_segment_id is not None, 10.0, "a segment to open")
    wait_for(lambda: recorder.status()["chunks_written"] > 10, 10.0, "encoded video")
    running.stop()

    segment = running.index.list_segments()[0]
    with TestClient(create_app(running)) as client:
        whole = client.get(f"/api/segments/{segment.id}/video")
        assert whole.status_code == 200
        assert len(whole.content) == segment.path.stat().st_size

        partial = client.get(
            f"/api/segments/{segment.id}/video", headers={"Range": "bytes=0-99"}
        )
        assert partial.status_code == 206
        assert len(partial.content) == 100
