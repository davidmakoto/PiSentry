"""Disk janitor: keeps stored media inside its configured budget.

A camera that records continuously fills any disk given enough time, and a Pi
whose SD card is full stops recording, stops writing its index, and usually
stops booting cleanly. Retention is therefore not a nicety: it is what keeps the
appliance alive unattended.

Three independent limits are enforced on every pass, all by deleting the
*oldest* footage first (newest video is the video someone actually wants):

``max_bytes``       total size of live segments;
``max_age_days``    wall-clock age of a segment (also prunes old events);
``min_free_bytes``  free space on the volume the recordings live on -- the only
                    limit that notices other software filling the same disk.

In stills mode the same three limits apply to the ``stills`` table instead, plus
one that only makes sense for images: ``max_stills`` caps how many files there
are. Images are small enough that a byte budget lets a directory grow to tens of
thousands of entries before it bites, and a directory that size is slow to list
on an SD card long before it is large.

Two safety rules matter more than any of them:

* **The segment being written is never deleted.** The recorder is deliberately
  not wired into this class, so the protection is structural rather than a
  cross-thread check: only segments the index has marked ``complete`` are
  candidates (the open one is not), and the newest segment is skipped on top of
  that. Deleting the file out from under a running ffmpeg would leave it writing
  to an unlinked inode -- the space is never reclaimed and the segment is lost.
* **The file goes first, the index row second.** Unlink, then
  ``mark_segment_deleted``. If we crash in between, the row is a tombstone
  pointing at a missing file, which the UI and the next pass both tolerate. The
  other order would strand the file: no row, nothing to ever find it again.
"""

from __future__ import annotations

import logging
import os
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pisentry.config import Config
from pisentry.recording.index import Index, Segment, Still

log = logging.getLogger(__name__)

SECONDS_PER_DAY = 86400.0

#: Segments considered in one pass. A pass is bounded so the janitor can never
#: monopolise the CPU or hold the disk busy for minutes; whatever is left is
#: picked up on the next interval.
PRUNE_BATCH = 500

#: Tombstone rows are kept for a while after the file goes so the UI can still
#: explain why a recording vanished, then purged.
TOMBSTONE_SECONDS = SECONDS_PER_DAY

#: Nothing younger than this is treated as an orphan. Thumbnails are written
#: shortly *before* the event row that references them, and the recorder
#: creates a day directory a moment before ffmpeg puts a file in it; without a
#: grace window the janitor would race both and delete live data.
ORPHAN_GRACE_SECONDS = 3600.0

#: Ceiling on the event scan used to find orphaned thumbnails. If there are
#: more events than this we skip the sweep rather than delete thumbnails whose
#: events we simply did not look at.
EVENT_SCAN_LIMIT = 100_000

#: The same idea for the stills orphan sweep: above this many rows, walking the
#: tree and holding every referenced path in memory stops being something to do
#: on a 512 MB board every five minutes.
STILL_SCAN_LIMIT = 200_000


@dataclass(slots=True)
class _Budget:
    """Mutable view of the limits while a pass walks the candidate list."""

    total_bytes: int
    free_bytes: int
    max_bytes: int | None
    min_free_bytes: int
    age_cutoff: float | None

    def reason_to_delete(self, segment: Segment) -> str | None:
        """Which limit (if any) requires this segment to go. Order matters:
        age is a promise to the user, the other two are pressure."""
        return self._reason(segment.started_at)

    def reason_to_delete_still(self, still: Still) -> str | None:
        """The same three limits, applied to a saved image."""
        return self._reason(still.captured_at)

    def _reason(self, created_at: float) -> str | None:
        if self.age_cutoff is not None and created_at < self.age_cutoff:
            return "max_age_days"
        if self.max_bytes is not None and self.total_bytes > self.max_bytes:
            return "max_bytes"
        if self.min_free_bytes and self.free_bytes < self.min_free_bytes:
            return "min_free_bytes"
        return None


@dataclass(slots=True)
class _Totals:
    """Run-lifetime counters for :meth:`RetentionManager.status`."""

    passes: int = 0
    segments_deleted: int = 0
    stills_deleted: int = 0
    bytes_reclaimed: int = 0
    events_deleted: int = 0
    thumbnails_deleted: int = 0
    directories_removed: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


class RetentionManager:
    """Background janitor enforcing :class:`~pisentry.config.RetentionConfig`."""

    def __init__(self, config: Config, index: Index) -> None:
        self.config = config
        self.index = index
        self._retention = config.retention
        self._stills_mode = bool(config.stills.enabled)
        # The directory that actually fills up, which is a different one per
        # mode. Free space, the empty-directory sweep and the byte budget all
        # have to mean the same tree.
        self._directory = Path(config.media_directory)
        self._thumbnails = Path(config.recording.thumbnail_directory)
        self._totals = _Totals()
        self._lifecycle = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_run_at: float | None = None
        self._last_result: dict[str, Any] | None = None
        self._last_error: str | None = None

    # -- lifecycle --------------------------------------------------------
    def start(self) -> None:
        """Start the janitor thread and run one pass immediately.

        The immediate pass matters after downtime: the disk may already be over
        budget when the app comes back, and waiting a whole interval to notice
        is how a Pi fills up while "working".
        """
        with self._lifecycle:
            if self._thread is not None:
                return
            if not self._retention.enabled:
                log.info("retention is disabled; not starting the janitor")
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._loop, name="pisentry-retention", daemon=True
            )
            self._thread.start()
            log.info(
                "retention janitor started: interval=%ss max_bytes=%s max_age_days=%s "
                "min_free_bytes=%s",
                self._retention.check_interval_seconds,
                self._retention.max_bytes,
                self._retention.max_age_days,
                self._retention.min_free_bytes,
            )

    def stop(self) -> None:
        """Ask the janitor to finish and wait briefly for it. Idempotent."""
        with self._lifecycle:
            thread = self._thread
            self._thread = None
            self._stop_event.set()
        if thread is None:
            return
        # The loop waits on an Event rather than sleeping, so this returns in
        # milliseconds unless a pass is mid-delete.
        thread.join(timeout=30.0)
        if thread.is_alive():  # pragma: no cover - a wedged filesystem
            log.error("retention janitor did not stop within 30s")

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.run_once()
            except Exception as exc:  # noqa: BLE001 - the thread must survive
                # run_once already traps per-step failures; this is the last
                # line of defence. A janitor that dies silently means a disk
                # that fills silently.
                log.exception("retention pass failed")
                self._last_error = str(exc)
            if self._stop_event.wait(self._retention.check_interval_seconds):
                break

    # -- one pass ---------------------------------------------------------
    def run_once(self) -> dict[str, Any]:
        """Enforce every limit once and report what was reclaimed.

        Never raises: each step is trapped independently so a permissions
        problem in one place cannot skip the rest of the cleanup.
        """
        started = time.monotonic()
        now = time.time()
        result: dict[str, Any] = {
            "segments_deleted": 0,
            "stills_deleted": 0,
            "orphan_stills_removed": 0,
            "bytes_reclaimed": 0,
            "events_deleted": 0,
            "thumbnails_deleted": 0,
            "directories_removed": 0,
            "tombstones_purged": 0,
            "reasons": {},
            "errors": [],
        }
        for step in (
            self._prune_segments,
            self._prune_stills,
            self._prune_events,
            self._sweep_thumbnails,
            self._sweep_stills,
            self._sweep_empty_directories,
            self._purge_tombstones,
        ):
            try:
                step(result, now)
            except Exception as exc:  # noqa: BLE001 - one bad step, not the pass
                log.exception("retention step %s failed", step.__name__)
                result["errors"].append(f"{step.__name__}: {exc}")
                self._last_error = str(exc)
        result["total_bytes"] = self._total_bytes()
        result["free_bytes"] = self._free_bytes()
        result["duration_seconds"] = round(time.monotonic() - started, 4)
        with self._totals.lock:
            self._totals.passes += 1
            self._totals.segments_deleted += result["segments_deleted"]
            self._totals.stills_deleted += result["stills_deleted"]
            self._totals.bytes_reclaimed += result["bytes_reclaimed"]
            self._totals.events_deleted += result["events_deleted"]
            self._totals.thumbnails_deleted += result["thumbnails_deleted"]
            self._totals.directories_removed += result["directories_removed"]
        self._last_run_at = now
        self._last_result = result
        if result["segments_deleted"] or result["stills_deleted"]:
            log.info(
                "retention pruned %d segment(s), %d still(s), %d bytes (%s)",
                result["segments_deleted"],
                result["stills_deleted"],
                result["bytes_reclaimed"],
                result["reasons"],
            )
        return result

    def _prune_segments(self, result: dict[str, Any], now: float) -> None:
        """Delete oldest-first until all three limits are satisfied."""
        max_age = self._retention.max_age_days
        budget = _Budget(
            total_bytes=self._total_bytes(),
            free_bytes=self._free_bytes(),
            max_bytes=self._retention.max_bytes,
            min_free_bytes=self._retention.min_free_bytes,
            age_cutoff=now - max_age * SECONDS_PER_DAY if max_age is not None else None,
        )
        # ``oldest_segments`` only returns rows with ``complete = 1``, so the
        # segment ffmpeg currently holds open is structurally out of reach.
        candidates = self.index.oldest_segments(limit=PRUNE_BATCH)
        newest_id = self._newest_segment_id()
        reasons: dict[str, int] = {}
        exhausted = True
        for segment in candidates:
            if segment.id == newest_id:
                # Belt and braces on top of the ``complete`` filter: whatever
                # else happens, keep the most recent recording.
                break
            reason = budget.reason_to_delete(segment)
            if reason is None:
                exhausted = False
                break
            freed = self._delete_segment_file(segment, result)
            if freed is None:
                continue  # could not remove the file; leave the row alone
            try:
                self.index.mark_segment_deleted(segment.id)
            except Exception as exc:  # noqa: BLE001 - keep going, retry next pass
                result["errors"].append(f"mark_segment_deleted({segment.id}): {exc}")
                continue
            reasons[reason] = reasons.get(reason, 0) + 1
            result["segments_deleted"] += 1
            result["bytes_reclaimed"] += freed
            # Track the effect of the deletion so the loop converges without a
            # database round trip per file. Free space is re-read because other
            # processes share the volume.
            budget.total_bytes -= segment.size_bytes
            budget.free_bytes = self._free_bytes()
        over_size = budget.max_bytes is not None and budget.total_bytes > budget.max_bytes
        over_free = bool(budget.min_free_bytes) and budget.free_bytes < budget.min_free_bytes
        if exhausted and (over_size or over_free):
            # Out of things we are allowed to delete while still over budget:
            # something else is eating the disk, or one segment is simply huge.
            log.warning(
                "retention still over budget after %d deletion(s): total=%d free=%d",
                result["segments_deleted"],
                budget.total_bytes,
                budget.free_bytes,
            )
        result["reasons"] = reasons

    def _delete_segment_file(self, segment: Segment, result: dict[str, Any]) -> int | None:
        """Remove one segment file. Returns bytes freed, or ``None`` on failure.

        A file that has already vanished (manual cleanup, a wiped SD card) is
        not an error: the row still needs its tombstone.
        """
        try:
            size = segment.path.stat().st_size
        except OSError:
            size = segment.size_bytes
        try:
            segment.path.unlink()
        except FileNotFoundError:
            log.debug("segment %d file already gone: %s", segment.id, segment.path)
            return 0
        except OSError as exc:
            log.error("cannot delete %s: %s", segment.path, exc)
            result["errors"].append(f"unlink({segment.path}): {exc}")
            self._last_error = str(exc)
            return None
        return size

    def _prune_stills(self, result: dict[str, Any], now: float) -> None:
        """Delete oldest-first until size, age, free space and count all fit.

        Unlike segments there is nothing being written that a delete could pull
        the floor out from under: a still is created whole by a rename. The
        newest one is still protected, so a camera that has just seen somebody
        cannot have that picture reclaimed a moment later.
        """
        if not self._stills_mode:
            return
        max_age = self._retention.max_age_days
        budget = _Budget(
            total_bytes=self._total_bytes(),
            free_bytes=self._free_bytes(),
            max_bytes=self._retention.max_bytes,
            min_free_bytes=self._retention.min_free_bytes,
            age_cutoff=now - max_age * SECONDS_PER_DAY if max_age is not None else None,
        )
        max_stills = self._retention.max_stills
        remaining = self.index.count_stills() if max_stills is not None else 0
        candidates = self.index.oldest_stills(limit=PRUNE_BATCH)
        newest_id = self._newest_still_id()
        reasons: dict[str, int] = dict(result.get("reasons") or {})
        for still in candidates:
            if still.id == newest_id:
                break
            over_count = max_stills is not None and remaining > max_stills
            reason = "max_stills" if over_count else budget.reason_to_delete_still(still)
            if reason is None:
                break
            freed = self._delete_still_file(still, result)
            if freed is None:
                continue  # could not remove the file; leave the row alone
            try:
                self.index.delete_still(still.id)
            except Exception as exc:  # noqa: BLE001 - keep going, retry next pass
                result["errors"].append(f"delete_still({still.id}): {exc}")
                continue
            reasons[reason] = reasons.get(reason, 0) + 1
            result["stills_deleted"] += 1
            result["bytes_reclaimed"] += freed
            budget.total_bytes -= still.size_bytes
            budget.free_bytes = self._free_bytes()
            remaining -= 1
        result["reasons"] = reasons

    def _delete_still_file(self, still: Still, result: dict[str, Any]) -> int | None:
        """Remove one still. Returns bytes freed, or ``None`` on failure."""
        try:
            size = still.path.stat().st_size
        except OSError:
            size = still.size_bytes
        try:
            still.path.unlink()
        except FileNotFoundError:
            log.debug("still %d file already gone: %s", still.id, still.path)
            return 0
        except OSError as exc:
            log.error("cannot delete %s: %s", still.path, exc)
            result["errors"].append(f"unlink({still.path}): {exc}")
            self._last_error = str(exc)
            return None
        return size

    def _sweep_stills(self, result: dict[str, Any], now: float) -> None:
        """Delete image files no row references.

        The writer puts the file on disk before the index row on purpose, so a
        crash in between leaves a JPEG (or a ``.part``) nothing points at. Same
        grace window as the thumbnail sweep, for the same reason: a file that
        young may belong to a row about to be written.
        """
        if not self._stills_mode or not self._directory.is_dir():
            return
        count = self.index.count_stills()
        if count >= STILL_SCAN_LIMIT:
            log.warning("too many stills to sweep safely (%d); skipping", count)
            return
        referenced = {str(still.path) for still in self.index.iter_all_stills()}
        for day in sorted(self._directory.iterdir()):
            if not day.is_dir():
                continue
            for entry in day.iterdir():
                if not entry.is_file() or str(entry) in referenced:
                    continue
                try:
                    if now - entry.stat().st_mtime < ORPHAN_GRACE_SECONDS:
                        continue
                    entry.unlink()
                except FileNotFoundError:
                    continue
                except OSError as exc:
                    result["errors"].append(f"unlink({entry}): {exc}")
                    continue
                log.debug("removed orphaned still %s", entry)
                # Counted apart from stills_deleted: those are indexed images
                # the budget required us to drop, these are files nothing ever
                # pointed at. Merging them would make the pass claim it
                # reclaimed history it never had.
                result["orphan_stills_removed"] += 1

    def _prune_events(self, result: dict[str, Any], now: float) -> None:
        """Drop events past the age limit, taking their thumbnails with them."""
        max_age = self._retention.max_age_days
        if max_age is None:
            return
        cutoff = now - max_age * SECONDS_PER_DAY
        events = self.index.delete_events_before(cutoff)
        result["events_deleted"] += len(events)
        for event in events:
            if event.thumbnail and self._unlink_thumbnail(event.thumbnail, result):
                result["thumbnails_deleted"] += 1

    def _sweep_thumbnails(self, result: dict[str, Any], now: float) -> None:
        """Delete thumbnails no surviving event references.

        Events and their thumbnails are written by different code paths and a
        crash between the two leaves a file nothing points at. Anything younger
        than the grace window is left alone: it may belong to an event row that
        is about to be written.
        """
        if not self._thumbnails.is_dir():
            return
        events = self.index.list_events(limit=EVENT_SCAN_LIMIT)
        if len(events) >= EVENT_SCAN_LIMIT:
            log.warning("too many events to sweep thumbnails safely; skipping")
            return
        # Match on both the stored path and the bare filename: the index may
        # hold a relative path while we are walking absolute ones.
        referenced: set[str] = set()
        for event in events:
            if event.thumbnail:
                referenced.add(str(event.thumbnail))
                referenced.add(event.thumbnail.name)
        for entry in self._thumbnails.iterdir():
            if not entry.is_file():
                continue
            if str(entry) in referenced or entry.name in referenced:
                continue
            try:
                if now - entry.stat().st_mtime < ORPHAN_GRACE_SECONDS:
                    continue
                entry.unlink()
            except FileNotFoundError:
                continue
            except OSError as exc:
                result["errors"].append(f"unlink({entry}): {exc}")
                continue
            log.debug("removed orphaned thumbnail %s", entry)
            result["thumbnails_deleted"] += 1

    def _sweep_empty_directories(self, result: dict[str, Any], now: float) -> None:
        """Remove day directories left empty by pruning.

        Only empty ones, and only past the grace window, so the directory the
        recorder just created for today's first segment survives the race with
        ffmpeg opening the file inside it.
        """
        if not self._directory.is_dir():
            return
        for entry in sorted(self._directory.iterdir()):
            if not entry.is_dir():
                continue
            try:
                if any(entry.iterdir()):
                    continue
                if now - entry.stat().st_mtime < ORPHAN_GRACE_SECONDS:
                    continue
                entry.rmdir()
            except OSError as exc:
                # Raced with the recorder creating a file: fine, next pass.
                log.debug("cannot remove %s: %s", entry, exc)
                continue
            log.debug("removed empty day directory %s", entry)
            result["directories_removed"] += 1

    def _purge_tombstones(self, result: dict[str, Any], now: float) -> None:
        result["tombstones_purged"] = self.index.purge_deleted_segments(now - TOMBSTONE_SECONDS)

    # -- helpers ----------------------------------------------------------
    def _newest_segment_id(self) -> int | None:
        """Id of the most recent segment, complete or not."""
        newest = self.index.list_segments(limit=1, include_incomplete=True)
        return newest[0].id if newest else None

    def _newest_still_id(self) -> int | None:
        """Id of the most recent still, which is never a deletion candidate."""
        newest = self.index.list_stills(limit=1)
        return newest[0].id if newest else None

    def _total_bytes(self) -> int:
        """Bytes of media this camera is responsible for, in the mode it is in."""
        try:
            if self._stills_mode:
                return self.index.total_still_bytes()
            return self.index.total_recorded_bytes()
        except Exception:  # noqa: BLE001 - status must never raise
            return 0

    def _free_bytes(self) -> int:
        """Free space on the volume holding the recordings.

        Measured with ``statvfs`` rather than by summing our own files, because
        logs, the index and anything else sharing the card also matter.
        """
        try:
            return shutil.disk_usage(self._directory).free
        except OSError as exc:
            log.debug("cannot stat %s: %s", self._directory, exc)
            return 0

    def _unlink_thumbnail(self, path: Path, result: dict[str, Any]) -> bool:
        """Delete a thumbnail, refusing to touch anything outside its directory."""
        try:
            root = self._thumbnails.resolve()
            target = path if path.is_absolute() else root / path.name
            resolved = target.resolve()
            if not resolved.is_relative_to(root):
                log.warning("refusing to delete thumbnail outside %s: %s", root, path)
                return False
            os.unlink(resolved)
        except FileNotFoundError:
            return False
        except OSError as exc:
            result["errors"].append(f"unlink({path}): {exc}")
            return False
        return True

    # -- reporting --------------------------------------------------------
    def status(self) -> dict[str, Any]:
        """Snapshot for ``GET /api/status``. Never raises."""
        thread = self._thread
        totals = self._totals
        return {
            "enabled": self._retention.enabled,
            "running": thread is not None and thread.is_alive(),
            "check_interval_seconds": self._retention.check_interval_seconds,
            "directory": str(self._directory),
            "limits": {
                "max_bytes": self._retention.max_bytes,
                "max_age_days": self._retention.max_age_days,
                "min_free_bytes": self._retention.min_free_bytes,
                "max_stills": self._retention.max_stills if self._stills_mode else None,
            },
            "total_bytes": self._total_bytes(),
            "free_bytes": self._free_bytes(),
            "passes": totals.passes,
            "segments_deleted": totals.segments_deleted,
            "stills_deleted": totals.stills_deleted,
            "bytes_reclaimed": totals.bytes_reclaimed,
            "events_deleted": totals.events_deleted,
            "thumbnails_deleted": totals.thumbnails_deleted,
            "directories_removed": totals.directories_removed,
            "last_run_at": self._last_run_at,
            "last_result": self._last_result,
            "last_error": self._last_error,
        }
