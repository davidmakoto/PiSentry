"""Tests for the FastAPI web layer.

The context is assembled by hand from the real :class:`Index` plus fake
camera/recorder/broadcaster objects rather than through ``build_context``: the
point of ``AppContext`` is that the routes cannot tell the difference, and
building it directly keeps this module from importing the camera, streaming and
recording components at all.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from pisentry.camera.base import CameraStatus
from pisentry.config import Config
from pisentry.context import AppContext
from pisentry.recording.index import Index
from pisentry.web.app import create_app

# A JPEG's first bytes; enough for the routes under test, which only move bytes.
JPEG_BYTES = b"\xff\xd8\xff\xe0" + b"thumbnail-pixels" * 8 + b"\xff\xd9"
#: 4 KiB of deterministic filler standing in for an MP4, so Range assertions can
#: name exact bytes.
MP4_BYTES = bytes(range(256)) * 16

BOUNDARY = "pisentrytestframe"
SECRET_TOKEN = "twilio-auth-token-do-not-leak-8f3a91"
SECRET_SID = "AC0123456789abcdef0123456789abcd"


# ======================================================================
# Fakes for the components other agents own
# ======================================================================
class TooManyClientsError(Exception):
    """Mirrors ``pisentry.streaming.mjpeg.TooManyClientsError``.

    The API recognises the refusal by class name, so a stand-in with the same
    name is enough; the tests never import the real streaming module.
    """


class FakeBroadcaster:
    """Finite MJPEG broadcaster.

    Real broadcasters stream forever; this one yields a fixed number of chunks
    and stops so ``TestClient.get`` can read the body to completion instead of
    hanging.
    """

    MULTIPART_BOUNDARY = BOUNDARY

    def __init__(self, *, frames: int = 3, refuse: bool = False, latest_jpeg: bytes | None = None):
        self.frames = frames
        self.refuse = refuse
        self.client_count = 0
        self._latest = latest_jpeg
        self.published: list[tuple[bytes, float]] = []

    def publish_jpeg(self, jpeg: bytes, timestamp: float) -> None:
        self._latest = jpeg
        self.published.append((jpeg, timestamp))

    def latest(self) -> tuple[bytes, float] | None:
        return (self._latest, time.time()) if self._latest else None

    async def stream(self) -> AsyncIterator[bytes]:
        if self.refuse:
            raise TooManyClientsError("max_clients=4 reached")
        self.client_count += 1
        try:
            for _number in range(self.frames):
                yield (
                    f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                    f"Content-Length: {len(JPEG_BYTES)}\r\n\r\n"
                ).encode() + JPEG_BYTES + b"\r\n"
                await asyncio.sleep(0)
        finally:
            self.client_count -= 1

    def status(self) -> dict[str, Any]:
        return {"clients": self.client_count, "boundary": BOUNDARY}


class FakeCamera:
    """Just enough ``CameraSource`` for ``snapshot()`` and ``/snapshot.jpg``."""

    def __init__(self, *, snapshot: bytes | None = JPEG_BYTES) -> None:
        self._snapshot = snapshot
        self.snapshot_calls = 0

    def status(self) -> CameraStatus:
        return CameraStatus(
            running=True,
            backend="fake",
            main_size=(640, 480),
            lores_size=(320, 240),
            fps=10.0,
            frames_captured=123,
            started_at=time.time() - 60,
            last_frame_at=time.time(),
        )

    def capture_snapshot_jpeg(self) -> bytes:
        self.snapshot_calls += 1
        if self._snapshot is None:
            raise RuntimeError("sensor is not available")
        return self._snapshot


class FakeRecorder:
    current_segment_id: int | None = 2

    def status(self) -> dict[str, Any]:
        return {"running": True, "current_segment_id": self.current_segment_id, "dropped": 0}


# ======================================================================
# Fixtures
# ======================================================================
@pytest.fixture
def seeded(config: Config, index: Index) -> dict[str, Any]:
    """Two segments and three events, with real files on disk to serve.

    Timestamps are pinned relative to ``now`` so day-bucketing and event offsets
    are deterministic without freezing the clock.
    """
    now = time.time()
    recordings = Path(config.recording.directory)
    thumbs = Path(config.recording.thumbnail_directory)

    first_path = recordings / "cam0-0001.mp4"
    first_path.write_bytes(MP4_BYTES)
    first = index.open_segment("cam0", first_path, now - 600, width=640, height=480)
    index.close_segment(first, ended_at=now - 300, size_bytes=len(MP4_BYTES))

    second_path = recordings / "cam0-0002.mp4"
    second_path.write_bytes(MP4_BYTES)
    second = index.open_segment("cam0", second_path, now - 300, width=640, height=480)

    thumb_path = thumbs / "event-1.jpg"
    thumb_path.write_bytes(JPEG_BYTES)
    motion = index.open_event(
        "cam0", "motion", now - 570, score=0.42, thumbnail=thumb_path, segment_id=first
    )
    index.update_event(motion, ended_at=now - 560)
    human = index.open_event(
        "cam0", "human", now - 480, score=0.91, label="person", segment_id=first
    )
    index.update_event(human, ended_at=now - 470)
    orphan = index.open_event("cam0", "motion", now - 120, score=0.2)

    index.record_alert(human, "twilio", "sent", "SM123")
    index.record_alert(motion, "twilio", "skipped", "rate limited")

    return {
        "now": now,
        "first": first,
        "second": second,
        "first_path": first_path,
        "second_path": second_path,
        "motion": motion,
        "human": human,
        "orphan": orphan,
        "thumb_path": thumb_path,
    }


@pytest.fixture
def ctx(config: Config, index: Index) -> AppContext:
    """A context whose secrets must never reach a rendered page."""
    config.alerts.twilio.account_sid = SECRET_SID
    config.alerts.twilio.auth_token = SECRET_TOKEN
    config.alerts.twilio.to_numbers = ["+15550001111"]
    return AppContext(
        config=config,
        index=index,
        camera=FakeCamera(),
        recorder=FakeRecorder(),
        broadcaster=FakeBroadcaster(),
        started_at=time.time() - 120,
        degraded=["human detection: model not found"],
    )


@pytest.fixture
def client(ctx: AppContext) -> TestClient:
    with TestClient(create_app(ctx)) as test_client:
        yield test_client


# ======================================================================
# Wiring
# ======================================================================
def test_create_app_is_pure_wiring(ctx: AppContext) -> None:
    """Building the app must not start components: the CLI owns lifecycle."""
    app = create_app(ctx)
    assert app.state.ctx is ctx
    assert ctx.running is False
    assert ctx.started_at is not None  # set by the fixture, not by create_app


def test_healthz(client: TestClient, ctx: AppContext) -> None:
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "running": False,
        "degraded": ["human detection: model not found"],
    }


# ======================================================================
# JSON API happy paths
# ======================================================================
def test_status(client: TestClient, seeded: dict[str, Any]) -> None:
    body = client.get("/api/status").json()
    assert body["camera_id"] == "cam0"
    assert body["camera"]["backend"] == "fake"
    assert body["recorder"]["current_segment_id"] == 2
    assert body["viewers"] == 0
    assert body["index"]["segments"] == 2
    assert body["index"]["events"] == 3
    assert body["degraded"] == ["human detection: model not found"]
    # Web-layer addition: AppContext knows nothing about filesystems.
    assert body["disk"]["total"] > 0


def test_days(client: TestClient, seeded: dict[str, Any]) -> None:
    days = client.get("/api/days").json()
    assert days, "seeded segments should produce at least one day"
    assert set(days[0]) == {"day", "segments", "bytes"}
    assert sum(day["segments"] for day in days) == 2


def test_segments_list(client: TestClient, seeded: dict[str, Any]) -> None:
    complete_only = client.get("/api/segments").json()
    assert [item["id"] for item in complete_only] == [seeded["first"]]
    assert complete_only[0]["video_url"] == f"/api/segments/{seeded['first']}/video"
    assert complete_only[0]["event_count"] == 2
    assert "path" not in complete_only[0], "the on-disk path must not leak into JSON"

    both = client.get("/api/segments", params={"include_incomplete": True}).json()
    assert {item["id"] for item in both} == {seeded["first"], seeded["second"]}


def test_segments_paging_and_window(client: TestClient, seeded: dict[str, Any]) -> None:
    now = seeded["now"]
    windowed = client.get(
        "/api/segments",
        params={"since": now - 700, "until": now - 400, "include_incomplete": True},
    ).json()
    assert [item["id"] for item in windowed] == [seeded["first"]]

    assert client.get("/api/segments", params={"limit": 1, "offset": 5}).json() == []
    assert client.get("/api/segments", params={"limit": 0}).status_code == 422
    assert client.get("/api/segments", params={"limit": 99999}).status_code == 422


def test_segment_detail_carries_event_marks(client: TestClient, seeded: dict[str, Any]) -> None:
    body = client.get(f"/api/segments/{seeded['first']}").json()
    assert body["id"] == seeded["first"]
    assert body["event_count"] == 2
    types = [event["type"] for event in body["events"]]
    assert types == ["motion", "human"]
    # 570s before now on a segment that started 600s before now.
    assert body["events"][0]["offset"] == pytest.approx(30.0, abs=1.0)
    assert body["events"][1]["offset"] == pytest.approx(120.0, abs=1.0)


def test_events_list_and_filters(client: TestClient, seeded: dict[str, Any]) -> None:
    everything = client.get("/api/events").json()
    assert len(everything) == 3

    humans = client.get("/api/events", params={"types": "human"}).json()
    assert [event["id"] for event in humans] == [seeded["human"]]
    assert humans[0]["offset"] == pytest.approx(120.0, abs=1.0)
    assert humans[0]["thumbnail_url"] is None

    both = client.get("/api/events", params=[("types", "human"), ("types", "motion")]).json()
    assert len(both) == 3

    windowed = client.get("/api/events", params={"since": seeded["now"] - 200}).json()
    assert [event["id"] for event in windowed] == [seeded["orphan"]]


def test_events_reject_unknown_type(client: TestClient) -> None:
    assert client.get("/api/events", params={"types": "alien"}).status_code == 422


def test_event_detail(client: TestClient, seeded: dict[str, Any]) -> None:
    body = client.get(f"/api/events/{seeded['motion']}").json()
    assert body["type"] == "motion"
    assert body["score"] == pytest.approx(0.42)
    assert body["thumbnail_url"] == f"/api/events/{seeded['motion']}/thumbnail"
    assert body["duration"] == pytest.approx(10.0, abs=1.0)


def test_alerts(client: TestClient, seeded: dict[str, Any]) -> None:
    alerts = client.get("/api/alerts").json()
    assert len(alerts) == 2
    assert {alert["status"] for alert in alerts} == {"sent", "skipped"}
    assert alerts[0]["channel"] == "twilio"


# ======================================================================
# Media: video, ranges, thumbnails
# ======================================================================
def test_video_whole_file(client: TestClient, seeded: dict[str, Any]) -> None:
    response = client.get(f"/api/segments/{seeded['first']}/video")
    assert response.status_code == 200
    assert response.headers["content-type"] == "video/mp4"
    assert response.headers["accept-ranges"] == "bytes"
    assert response.content == MP4_BYTES


def test_video_range_returns_206(client: TestClient, seeded: dict[str, Any]) -> None:
    """Browser scrubbing depends on this; Starlette's FileResponse provides it."""
    response = client.get(
        f"/api/segments/{seeded['first']}/video", headers={"Range": "bytes=100-199"}
    )
    assert response.status_code == 206
    assert response.headers["content-range"] == f"bytes 100-199/{len(MP4_BYTES)}"
    assert response.headers["content-length"] == "100"
    assert response.headers["accept-ranges"] == "bytes"
    assert response.content == MP4_BYTES[100:200]


def test_video_open_ended_range(client: TestClient, seeded: dict[str, Any]) -> None:
    last = len(MP4_BYTES) - 1
    response = client.get(
        f"/api/segments/{seeded['first']}/video", headers={"Range": f"bytes={last - 9}-"}
    )
    assert response.status_code == 206
    assert response.content == MP4_BYTES[-10:]


def test_video_unsatisfiable_range_returns_416(client: TestClient, seeded: dict[str, Any]) -> None:
    response = client.get(
        f"/api/segments/{seeded['first']}/video",
        headers={"Range": f"bytes={len(MP4_BYTES) + 10}-{len(MP4_BYTES) + 20}"},
    )
    assert response.status_code == 416
    assert response.headers["content-range"] == f"bytes */{len(MP4_BYTES)}"


def test_thumbnail(client: TestClient, seeded: dict[str, Any]) -> None:
    response = client.get(f"/api/events/{seeded['motion']}/thumbnail")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.content == JPEG_BYTES


# ======================================================================
# 404s
# ======================================================================
def test_unknown_ids_are_404(client: TestClient, seeded: dict[str, Any]) -> None:
    for path in (
        "/api/segments/999999",
        "/api/segments/999999/video",
        "/api/events/999999",
        "/api/events/999999/thumbnail",
    ):
        assert client.get(path).status_code == 404, path


def test_tombstoned_segment_is_404(
    client: TestClient, index: Index, seeded: dict[str, Any]
) -> None:
    index.mark_segment_deleted(seeded["first"])
    assert client.get(f"/api/segments/{seeded['first']}").status_code == 404
    assert client.get(f"/api/segments/{seeded['first']}/video").status_code == 404


def test_missing_file_on_disk_is_404(
    client: TestClient, seeded: dict[str, Any]
) -> None:
    """The retention janitor removes files; the row can lag behind by a moment."""
    seeded["first_path"].unlink()
    assert client.get(f"/api/segments/{seeded['first']}/video").status_code == 404
    seeded["thumb_path"].unlink()
    assert client.get(f"/api/events/{seeded['motion']}/thumbnail").status_code == 404


def test_event_without_thumbnail_is_404(client: TestClient, seeded: dict[str, Any]) -> None:
    assert client.get(f"/api/events/{seeded['orphan']}/thumbnail").status_code == 404


# ======================================================================
# Path traversal
# ======================================================================
@pytest.mark.parametrize(
    "stored_path",
    [
        "/etc/passwd",
        "../../../../etc/passwd",
        "data/recordings/../../../../etc/passwd",
    ],
)
def test_traversal_via_tampered_row_is_refused(
    client: TestClient, index: Index, config: Config, stored_path: str
) -> None:
    """A path outside the recordings root is never opened, whatever the row says."""
    segment_id = index.open_segment("cam0", stored_path, time.time())
    index.close_segment(segment_id, size_bytes=1)
    response = client.get(f"/api/segments/{segment_id}/video")
    assert response.status_code == 404
    assert b"root:" not in response.content


def test_traversal_out_of_thumbnail_root_is_refused(
    client: TestClient, index: Index, tmp_path: Path
) -> None:
    outside = tmp_path / "not-a-thumbnail.jpg"
    outside.write_bytes(b"secret")
    event_id = index.open_event("cam0", "motion", time.time(), thumbnail=outside)
    response = client.get(f"/api/events/{event_id}/thumbnail")
    assert response.status_code == 404
    assert b"secret" not in response.content


def test_symlink_escape_is_refused(
    client: TestClient, index: Index, config: Config, tmp_path: Path
) -> None:
    """Containment is checked after resolution, so a planted symlink loses."""
    target = tmp_path / "outside.mp4"
    target.write_bytes(b"outside data")
    link = Path(config.recording.directory) / "sneaky.mp4"
    link.symlink_to(target)
    segment_id = index.open_segment("cam0", link, time.time())
    index.close_segment(segment_id, size_bytes=target.stat().st_size)
    assert client.get(f"/api/segments/{segment_id}/video").status_code == 404


def test_path_in_url_cannot_reach_the_route(client: TestClient) -> None:
    """The route takes an int; a path where the id goes never validates."""
    assert client.get("/api/segments/..%2F..%2Fetc%2Fpasswd/video").status_code in (404, 422)
    assert client.get("/api/events/abc/thumbnail").status_code == 422


# ======================================================================
# Streaming
# ======================================================================
def test_stream_mjpg(client: TestClient, ctx: AppContext) -> None:
    response = client.get("/stream.mjpg")
    assert response.status_code == 200
    assert response.headers["content-type"] == (
        f"multipart/x-mixed-replace; boundary={BOUNDARY}"
    )
    assert response.headers["cache-control"] == "no-store"
    assert response.content.count(f"--{BOUNDARY}".encode()) == 3
    assert JPEG_BYTES in response.content
    # The generator was closed, so the broadcaster's client count came back down.
    assert ctx.broadcaster.client_count == 0


def test_stream_mjpg_too_many_clients_is_503(ctx: AppContext) -> None:
    ctx.broadcaster = FakeBroadcaster(refuse=True)
    with TestClient(create_app(ctx)) as client:
        response = client.get("/stream.mjpg")
    assert response.status_code == 503
    assert "too many" in response.json()["detail"].lower()


def test_stream_mjpg_without_broadcaster_is_503(ctx: AppContext) -> None:
    ctx.broadcaster = None
    with TestClient(create_app(ctx)) as client:
        assert client.get("/stream.mjpg").status_code == 503


def test_snapshot_prefers_the_broadcasters_latest_frame(ctx: AppContext) -> None:
    ctx.broadcaster.publish_jpeg(JPEG_BYTES, time.time())
    with TestClient(create_app(ctx)) as client:
        response = client.get("/snapshot.jpg")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.content == JPEG_BYTES
    assert ctx.camera.snapshot_calls == 0, "the sensor should not be disturbed"


def test_snapshot_falls_back_to_the_camera(ctx: AppContext) -> None:
    ctx.broadcaster = None
    with TestClient(create_app(ctx)) as client:
        response = client.get("/snapshot.jpg")
    assert response.status_code == 200
    assert response.content == JPEG_BYTES
    assert ctx.camera.snapshot_calls == 1


def test_snapshot_without_camera_is_503(ctx: AppContext) -> None:
    ctx.broadcaster = None
    ctx.camera = None
    with TestClient(create_app(ctx)) as client:
        assert client.get("/snapshot.jpg").status_code == 503


def test_snapshot_when_the_camera_raises_is_503(ctx: AppContext) -> None:
    ctx.broadcaster = None
    ctx.camera = FakeCamera(snapshot=None)
    with TestClient(create_app(ctx)) as client:
        response = client.get("/snapshot.jpg")
    assert response.status_code == 503


def test_status_without_components(config: Config, index: Index) -> None:
    """A context with nothing attached still serves; the UI shows why."""
    bare = AppContext(config=config, index=index, degraded=["camera: not found"])
    with TestClient(create_app(bare)) as client:
        body = client.get("/api/status").json()
        assert body["camera"] is None
        assert body["viewers"] == 0
        assert client.get("/").status_code == 200


# ======================================================================
# HTML pages
# ======================================================================
def test_dashboard_page(client: TestClient, seeded: dict[str, Any]) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    body = response.text
    assert 'src="/stream.mjpg"' in body
    assert "live-overlay" in body, "connection-lost indicator must be present"
    assert "Recent events" in body
    assert "human detection: model not found" in body, "degraded warnings are shown"
    assert "PiSentry" in body


def test_recordings_page_lists_days_and_marks(client: TestClient, seeded: dict[str, Any]) -> None:
    response = client.get("/recordings")
    assert response.status_code == 200
    body = response.text
    assert "<video" in body
    assert f'/api/segments/{seeded["first"]}/video' in body
    # Event marks are rendered server-side, positioned on the timeline.
    assert body.count('class="mark ') == 2
    assert 'data-offset=' in body
    assert "clips" in body


def test_recordings_page_opens_a_specific_segment(
    client: TestClient, seeded: dict[str, Any]
) -> None:
    response = client.get("/recordings", params={"segment": seeded["first"], "t": 42})
    assert response.status_code == 200
    assert f'data-segment-id="{seeded["first"]}"' in response.text
    assert 'data-seek="42' in response.text


def test_recordings_page_with_no_footage(ctx: AppContext) -> None:
    with TestClient(create_app(ctx)) as client:
        response = client.get("/recordings")
    assert response.status_code == 200
    assert "Nothing recorded yet." in response.text


def test_events_page_filters(client: TestClient, seeded: dict[str, Any]) -> None:
    response = client.get("/events")
    assert response.status_code == 200
    assert response.text.count('class="event-card"') == 3

    filtered = client.get("/events", params={"types": "human"})
    assert filtered.text.count('class="event-card"') == 1
    # Clicking through jumps to the segment at the event's offset.
    assert f'/recordings?segment={seeded["first"]}&amp;t=' in filtered.text


def test_events_page_rejects_bad_type(client: TestClient) -> None:
    assert client.get("/events", params={"types": "aliens"}).status_code == 422


def test_settings_page_redacts_secrets(client: TestClient) -> None:
    response = client.get("/settings")
    assert response.status_code == 200
    body = response.text
    assert SECRET_TOKEN not in body
    assert SECRET_SID not in body
    assert "auth_token" in body, "the field is shown, just not its value"
    assert "redacted" in body
    # The raw phone number is masked too.
    assert "+15550001111" not in body


def test_settings_page_shows_effective_config(client: TestClient) -> None:
    body = client.get("/settings").text
    assert "segment_seconds" in body
    assert "synthetic" in body


def test_html_404_is_a_page_and_api_404_is_json(client: TestClient) -> None:
    page = client.get("/nope")
    assert page.status_code == 404
    assert page.headers["content-type"].startswith("text/html")

    api = client.get("/api/segments/424242")
    assert api.status_code == 404
    assert api.headers["content-type"].startswith("application/json")
    assert "detail" in api.json()


def test_static_assets_are_served_from_the_package(client: TestClient) -> None:
    """Resolved relative to __file__, so this works from any working directory."""
    css = client.get("/static/app.css")
    assert css.status_code == 200
    assert "--bg" in css.text
    assert client.get("/static/app.js").status_code == 200
