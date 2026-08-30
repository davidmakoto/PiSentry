"""Tests for :mod:`pisentry.recording.retention`.

Retention deletes real files, so these tests build a real recordings tree
(day-sharded directories, thumbnails, index rows) in a temp dir and assert on
what is left on disk *and* in the index afterwards. No ffmpeg needed: the
janitor only cares about sizes, ages and paths.
"""

from __future__ import annotations

import shutil
import time
from collections import namedtuple
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from pisentry.config import Config
from pisentry.recording import retention as retention_module
from pisentry.recording.index import Index, Segment
from pisentry.recording.retention import RetentionManager

DAY = 86400.0
_Usage = namedtuple("_Usage", "total used free")


# -- helpers ---------------------------------------------------------------
def _make_segment(
    config: Config,
    index: Index,
    *,
    age_seconds: float,
    size: int = 100,
    complete: bool = True,
) -> Segment:
    """Create a fake segment file plus its index row, ``age_seconds`` old."""
    started = time.time() - age_seconds
    moment = datetime.fromtimestamp(started)
    day_dir = Path(config.recording.directory) / moment.strftime("%Y-%m-%d")
    day_dir.mkdir(parents=True, exist_ok=True)
    path = day_dir / f"{config.camera_id}_{moment.strftime('%Y%m%d-%H%M%S')}_{age_seconds}.mp4"
    path.write_bytes(b"\0" * size)
    segment_id = index.open_segment(config.camera_id, path, started_at=started)
    if complete:
        index.close_segment(segment_id, ended_at=started + 10.0, size_bytes=size)
    row = index.get_segment(segment_id)
    assert row is not None
    return row


def _make_thumbnail(config: Config, name: str, *, age_seconds: float = 0.0) -> Path:
    directory = Path(config.recording.thumbnail_directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_bytes(b"jpeg")
    if age_seconds:
        stamp = time.time() - age_seconds
        import os

        os.utime(path, (stamp, stamp))
    return path


def _limits(
    config: Config,
    *,
    max_bytes: int | None = None,
    max_age_days: float | None = None,
    min_free_bytes: int = 0,
) -> None:
    """Set the three limits directly.

    ``check_interval_seconds`` and friends carry deployment-sane floors in the
    schema; pydantic does not validate on assignment, so tests can pick values
    that keep the suite fast without touching the shared fixture.
    """
    config.retention.max_bytes = max_bytes
    config.retention.max_age_days = max_age_days
    config.retention.min_free_bytes = min_free_bytes


def _fake_disk_usage(monkeypatch: pytest.MonkeyPatch, config: Config, capacity: int) -> None:
    """Report free space as ``capacity`` minus the recordings actually on disk.

    Deleting a segment therefore really does free space, so the loop has to
    converge rather than just delete everything.
    """
    root = Path(config.recording.directory)

    def usage(_path: Any) -> _Usage:
        used = sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
        return _Usage(total=capacity, used=used, free=capacity - used)

    monkeypatch.setattr(shutil, "disk_usage", usage)


def _live_paths(index: Index) -> set[Path]:
    return {s.path for s in index.list_segments(limit=1000)}


# -- size cap --------------------------------------------------------------
def test_size_cap_deletes_oldest_first(config: Config, index: Index) -> None:
    _limits(config, max_bytes=250)
    segments = [_make_segment(config, index, age_seconds=age) for age in (500, 400, 300, 200, 100)]
    manager = RetentionManager(config, index)

    result = manager.run_once()

    assert result["segments_deleted"] == 3
    assert result["bytes_reclaimed"] == 300
    assert result["reasons"] == {"max_bytes": 3}
    assert index.total_recorded_bytes() == 200
    for gone in segments[:3]:
        assert not gone.path.exists()
        row = index.get_segment(gone.id)
        assert row is not None and row.deleted_at is not None
    for kept in segments[3:]:
        assert kept.path.exists()
    assert _live_paths(index) == {s.path for s in segments[3:]}


def test_size_cap_of_none_means_no_limit(config: Config, index: Index) -> None:
    _limits(config, max_bytes=None)
    segments = [_make_segment(config, index, age_seconds=age) for age in (900, 100)]

    result = RetentionManager(config, index).run_once()

    assert result["segments_deleted"] == 0
    assert all(s.path.exists() for s in segments)


# -- age cap ---------------------------------------------------------------
def test_age_cap_deletes_old_segments_and_events(config: Config, index: Index) -> None:
    _limits(config, max_age_days=1.0)
    old = [_make_segment(config, index, age_seconds=age) for age in (3 * DAY, 2 * DAY)]
    fresh = _make_segment(config, index, age_seconds=60)

    stale_thumb = _make_thumbnail(config, "stale.jpg")
    live_thumb = _make_thumbnail(config, "live.jpg")
    stale_event = index.open_event(
        config.camera_id, "motion", time.time() - 2 * DAY, thumbnail=stale_thumb
    )
    live_event = index.open_event(
        config.camera_id, "motion", time.time() - 60, thumbnail=live_thumb
    )

    result = RetentionManager(config, index).run_once()

    assert result["segments_deleted"] == 2
    assert result["reasons"] == {"max_age_days": 2}
    assert result["events_deleted"] == 1
    assert all(not s.path.exists() for s in old)
    assert fresh.path.exists()
    assert index.get_event(stale_event) is None
    assert index.get_event(live_event) is not None
    assert not stale_thumb.exists()
    assert live_thumb.exists()


# -- free space ------------------------------------------------------------
def test_free_space_cap_deletes_until_satisfied(
    config: Config, index: Index, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 5 * 100 bytes on a 1000-byte volume leaves 500 free; ask for 600 and
    # exactly one segment has to go.
    _limits(config, min_free_bytes=600)
    _fake_disk_usage(monkeypatch, config, capacity=1000)
    segments = [_make_segment(config, index, age_seconds=age) for age in (500, 400, 300, 200, 100)]

    result = RetentionManager(config, index).run_once()

    assert result["segments_deleted"] == 1
    assert result["reasons"] == {"min_free_bytes": 1}
    assert not segments[0].path.exists()
    assert all(s.path.exists() for s in segments[1:])
    assert result["free_bytes"] == 600


def test_free_space_pressure_never_eats_the_newest_segment(
    config: Config, index: Index, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unsatisfiable free-space target must still leave the latest footage."""
    _limits(config, min_free_bytes=10_000)
    _fake_disk_usage(monkeypatch, config, capacity=1000)
    segments = [_make_segment(config, index, age_seconds=age) for age in (300, 200, 100)]

    result = RetentionManager(config, index).run_once()

    assert result["segments_deleted"] == 2
    assert segments[-1].path.exists()
    assert _live_paths(index) == {segments[-1].path}


# -- safety ----------------------------------------------------------------
def test_never_deletes_the_open_or_newest_segment(config: Config, index: Index) -> None:
    """The segment ffmpeg holds open is not a candidate at any budget."""
    _limits(config, max_bytes=0, max_age_days=0.0)
    old = _make_segment(config, index, age_seconds=600)
    newest_complete = _make_segment(config, index, age_seconds=300)
    # An incomplete row is what the recorder leaves while it is writing.
    open_segment = _make_segment(config, index, age_seconds=1, complete=False)

    result = RetentionManager(config, index).run_once()

    assert not old.path.exists()
    assert open_segment.path.exists(), "the segment being written must survive"
    assert index.get_segment(open_segment.id) is not None
    # The newest *complete* segment is deletable only because the open one is
    # newer still; what matters is that nothing live was touched.
    assert result["segments_deleted"] == 2
    assert not newest_complete.path.exists()
    assert index.oldest_segments() == []


def test_a_file_that_cannot_be_removed_does_not_break_the_pass(
    config: Config, index: Index
) -> None:
    _limits(config, max_bytes=0)
    stuck = _make_segment(config, index, age_seconds=900)
    later = _make_segment(config, index, age_seconds=800)
    _make_segment(config, index, age_seconds=100)
    # Replace the file with a directory: unlink fails with an OSError even for
    # root, which is what a permissions or I/O error looks like from here.
    stuck.path.unlink()
    stuck.path.mkdir()

    result = RetentionManager(config, index).run_once()

    assert result["errors"], "the failure must be reported, not swallowed"
    assert stuck.path.is_dir()
    row = index.get_segment(stuck.id)
    assert row is not None and row.deleted_at is None, "row must survive its file"
    # The pass carried on past the stuck file.
    assert not later.path.exists()
    assert result["segments_deleted"] == 1


def test_a_failing_step_neither_raises_nor_skips_the_rest(
    config: Config, index: Index, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = RetentionManager(config, index)

    def boom(result: dict[str, Any], now: float) -> None:
        raise OSError("disk on fire")

    monkeypatch.setattr(manager, "_prune_segments", boom)
    result = manager.run_once()

    assert any("disk on fire" in error for error in result["errors"])
    assert "tombstones_purged" in result  # later steps still ran
    assert manager.status()["last_error"] == "disk on fire"


# -- housekeeping ----------------------------------------------------------
def test_cleans_orphan_thumbnails_and_empty_day_directories(
    config: Config, index: Index
) -> None:
    _limits(config)
    referenced = _make_thumbnail(config, "used.jpg", age_seconds=2 * 3600)
    orphan = _make_thumbnail(config, "orphan.jpg", age_seconds=2 * 3600)
    recent_orphan = _make_thumbnail(config, "recent.jpg")
    index.open_event(config.camera_id, "motion", time.time(), thumbnail=referenced)

    recordings = Path(config.recording.directory)
    stale_day = recordings / "2020-01-01"
    stale_day.mkdir(parents=True)
    old = time.time() - 2 * 3600
    import os

    os.utime(stale_day, (old, old))
    fresh_day = recordings / "2020-01-02"
    fresh_day.mkdir()
    populated = _make_segment(config, index, age_seconds=100).path.parent

    result = RetentionManager(config, index).run_once()

    assert result["thumbnails_deleted"] == 1
    assert not orphan.exists()
    assert referenced.exists()
    # Younger than the grace window: it may belong to an event row that has not
    # been written yet, so it stays.
    assert recent_orphan.exists()

    assert result["directories_removed"] == 1
    assert not stale_day.exists()
    assert fresh_day.exists()
    assert populated.exists()


def test_run_once_reports_accurately_and_purges_tombstones(
    config: Config, index: Index
) -> None:
    _limits(config, max_bytes=100)
    segments = [_make_segment(config, index, age_seconds=age, size=50) for age in (300, 200, 100)]

    result = RetentionManager(config, index).run_once()

    assert result["segments_deleted"] == 1
    assert result["bytes_reclaimed"] == 50
    assert result["total_bytes"] == index.total_recorded_bytes() == 100
    assert result["free_bytes"] == shutil.disk_usage(config.recording.directory).free
    assert result["duration_seconds"] >= 0.0
    assert result["errors"] == []
    # A fresh tombstone is kept around so the UI can explain the gap.
    assert result["tombstones_purged"] == 0
    assert index.get_segment(segments[0].id) is not None

    # Second pass: nothing left to do, and the tombstone is still too young.
    again = RetentionManager(config, index).run_once()
    assert again["segments_deleted"] == 0
    assert again["tombstones_purged"] == 0


def test_old_tombstones_are_purged(config: Config, index: Index) -> None:
    _limits(config, max_bytes=0)
    segment = _make_segment(config, index, age_seconds=600)
    _make_segment(config, index, age_seconds=100)
    manager = RetentionManager(config, index)
    manager.run_once()
    assert index.get_segment(segment.id) is not None

    # Age the tombstone past the retention window and sweep again.
    index._write(  # noqa: SLF001 - no public API for back-dating a tombstone
        "UPDATE segments SET deleted_at = ? WHERE id = ?",
        (time.time() - 2 * DAY, segment.id),
    )
    assert manager.run_once()["tombstones_purged"] == 1
    assert index.get_segment(segment.id) is None


# -- thread ----------------------------------------------------------------
def test_janitor_thread_runs_and_stops_promptly(config: Config, index: Index) -> None:
    _limits(config, max_bytes=100)
    config.retention.check_interval_seconds = 0.05
    old = _make_segment(config, index, age_seconds=600, size=100)
    _make_segment(config, index, age_seconds=100, size=100)

    manager = RetentionManager(config, index)
    manager.start()
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and manager.status()["passes"] < 2:
            time.sleep(0.02)
        status = manager.status()
        assert status["running"]
        assert status["passes"] >= 2, "the janitor should keep running on its interval"
        assert status["segments_deleted"] == 1
        assert not old.path.exists()
    finally:
        started = time.monotonic()
        manager.stop()
        elapsed = time.monotonic() - started
    # Waiting on an Event, not sleeping: stop returns immediately even though
    # the interval has not elapsed.
    assert elapsed < 1.0
    assert not manager.status()["running"]
    manager.stop()  # idempotent


def test_disabled_retention_does_not_start_a_thread(config: Config, index: Index) -> None:
    config.retention.enabled = False
    manager = RetentionManager(config, index)
    manager.start()
    try:
        assert not manager.status()["running"]
    finally:
        manager.stop()


def test_status_reports_limits_and_is_safe_before_any_pass(
    config: Config, index: Index
) -> None:
    _limits(config, max_bytes=1024, max_age_days=7.0, min_free_bytes=512)
    status = RetentionManager(config, index).status()

    assert status["limits"] == {
        "max_bytes": 1024,
        "max_age_days": 7.0,
        "min_free_bytes": 512,
        # The count cap only applies to stills, and this config is video mode.
        "max_stills": None,
    }
    assert status["passes"] == 0
    assert status["last_run_at"] is None
    assert status["last_result"] is None
    assert status["running"] is False


def test_grace_window_constant_is_honoured(
    config: Config, index: Index, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the grace window at zero, a brand-new orphan is collected."""
    _limits(config)
    monkeypatch.setattr(retention_module, "ORPHAN_GRACE_SECONDS", 0.0)
    orphan = _make_thumbnail(config, "brand-new.jpg")

    assert RetentionManager(config, index).run_once()["thumbnails_deleted"] == 1
    assert not orphan.exists()
