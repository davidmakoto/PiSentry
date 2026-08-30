"""Deciding which grabs become files, and writing them.

:class:`StillWriter` is the stills-mode counterpart of
:class:`~pisentry.recording.segmenter.SegmentRecorder`, and it has the opposite
problem. The recorder's job is to lose nothing: video is continuous and every
byte belongs to the timeline. A stills camera on a 512 MB board with an SD card
is throwing almost everything away by design, and the writer is where that
choice is made -- so it is a policy object first and a file writer second.

The policy, in the order it is applied:

``keep``                which detections are worth a file at all. The default
                        ``human`` is what makes the variant viable: an empty
                        driveway costs one memcpy per grab and no disk.
``max_per_event``       a burst cap. One picture of a person is evidence; four
                        is a sequence you can read. Forty is a full SD card.
``min_interval_seconds`` a floor on the gap between two files, whatever asked
                        for them -- the backstop that bounds the write rate
                        even if a detector fires on every single grab.

Everything else follows the recorder's rules: never raise into the caller (this
runs on the analysis thread, and a full disk must not stop detection), write to
a temporary name and rename so a half-written JPEG is never served, and put the
file on disk *before* the index row, so a crash in between leaves an orphan the
janitor sweeps rather than a row pointing at nothing.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    from pisentry.camera.base import CameraSource
    from pisentry.config import Config
    from pisentry.recording.index import Index

log = logging.getLogger(__name__)

#: Which event types each ``keep`` setting admits. ``heartbeat`` is the
#: proof-of-life capture and is admitted by every policy: its whole purpose is
#: to appear when nothing else does.
_KEEP_POLICY: dict[str, frozenset[str]] = {
    "human": frozenset({"human", "heartbeat", "manual"}),
    "motion": frozenset({"human", "motion", "heartbeat", "manual"}),
    "all": frozenset({"human", "motion", "heartbeat", "manual", "interval"}),
}

#: Filenames are ``still-<local time>-<type>[-N].jpg``. Sortable, and readable
#: enough that ``ls`` on the Pi answers "what happened last night".
_NAME_FORMAT = "%Y%m%d-%H%M%S"


class StillWriter:
    """Saves JPEG stills to disk and indexes them.

    Called from the event pipeline's analysis thread, one call per grab at
    most. Not asynchronous: at one image every couple of seconds a synchronous
    write costs a few milliseconds and a queue would only add a way to lose the
    picture that mattered.
    """

    def __init__(self, config: Config, index: Index, *, camera: CameraSource | None = None) -> None:
        self.config = config
        self.index = index
        self._stills = config.stills
        self._directory = Path(config.stills.directory)
        self._camera = camera
        self._lock = threading.Lock()

        self._last_saved_at: float | None = None
        self._last_path: Path | None = None
        self._burst_event_id: int | None = None
        self._burst_count = 0
        self._last_heartbeat_at: float | None = None

        self._saved = 0
        self._skipped_policy = 0
        self._skipped_rate = 0
        self._skipped_burst = 0
        self._errors = 0
        self._last_error: str | None = None

    # -- wiring -----------------------------------------------------------
    def attach_camera(self, camera: CameraSource | None) -> None:
        """Give the writer something to take pictures from."""
        self._camera = camera

    # -- capture ----------------------------------------------------------
    def capture(
        self,
        kind: str,
        *,
        event_id: int | None = None,
        score: float | None = None,
        label: str | None = None,
        box: tuple[float, float, float, float] | None = None,
        timestamp: float | None = None,
        force: bool = False,
    ) -> Path | None:
        """Save the camera's current image if policy allows, else ``None``.

        ``kind`` is the event type this image illustrates (``human``,
        ``motion``, ``heartbeat``, ``manual``); ``box`` is the detection
        rectangle as fractions of the frame, kept so the UI can draw it over
        whatever size the browser rendered.

        ``force`` bypasses the policy and the rate limit but never the camera:
        it is for an operator pressing a button, not for a detector.
        """
        now = float(timestamp if timestamp is not None else time.time())
        with self._lock:
            if not force and not self._admits(kind, event_id, now):
                return None
            # Claim the slot before the slow part so two callers cannot both
            # pass the rate limit while the first one is still encoding. The
            # previous value is kept so a claim that produces no picture can be
            # given back: a failed grab must not cost the next caller its turn,
            # least of all when the failure is what made the picture urgent.
            previous_saved_at = self._last_saved_at
            self._last_saved_at = now
            if event_id is not None:
                if event_id != self._burst_event_id:
                    self._burst_event_id = event_id
                    self._burst_count = 0
                self._burst_count += 1

        jpeg = self._grab_jpeg()
        if not jpeg:
            self._release_claim(now, previous_saved_at, event_id)
            return None
        path = self._write_file(jpeg, now, kind)
        if path is None:
            self._release_claim(now, previous_saved_at, event_id)
            return None

        try:
            self.index.add_still(
                self.config.camera_id,
                path,
                now,
                type=kind,
                score=score,
                label=label,
                width=int(self.config.camera.main_size[0]),
                height=int(self.config.camera.main_size[1]),
                size_bytes=len(jpeg),
                event_id=event_id,
                box=box,
            )
        except Exception as exc:  # noqa: BLE001 - the picture is already safe
            # The file stays: it is the thing that matters, and the janitor's
            # orphan sweep will pick it up if the row never lands.
            self._fail(f"could not index {path}: {exc}")
            return path

        with self._lock:
            self._saved += 1
            self._last_path = path
        log.info("saved still %s (%s%s)", path.name, kind, f" {score:.2f}" if score else "")
        return path

    def _release_claim(
        self, claimed_at: float, previous: float | None, event_id: int | None
    ) -> None:
        """Undo the reservation made in :meth:`capture` when no file resulted.

        Only if nothing else has claimed the slot since -- a later caller that
        did succeed owns the rate limit now, and rolling it back would let two
        pictures through in a row.
        """
        with self._lock:
            if self._last_saved_at == claimed_at:
                self._last_saved_at = previous
            if event_id is not None and event_id == self._burst_event_id:
                self._burst_count = max(0, self._burst_count - 1)

    def maybe_heartbeat(self, timestamp: float | None = None) -> Path | None:
        """Save a proof-of-life image if ``heartbeat_seconds`` has elapsed.

        A camera whose ``keep`` policy is ``human`` writes nothing for days at a
        time, which looks exactly like a camera that has quietly stopped
        working. The heartbeat is how an operator tells those apart, and it is
        off by default because the SD card pays for it.

        The first call always fires, so a restart leaves a picture behind
        immediately -- "did it come back up, and is it pointed at the right
        thing?" is the question asked right after a restart, not an hour later.
        """
        period = self._stills.heartbeat_seconds
        if period is None:
            return None
        now = float(timestamp if timestamp is not None else time.time())
        with self._lock:
            last = self._last_heartbeat_at
            if last is not None and now - last < float(period):
                return None
            self._last_heartbeat_at = now
        path = self.capture("heartbeat", timestamp=now)
        if path is None:
            # Nothing was written -- the rate limit swallowed it, or the sensor
            # failed. Give the period back rather than waiting another full one:
            # a heartbeat that silently skips an hour is worse than no heartbeat,
            # because its absence is what an operator reads as a broken camera.
            with self._lock:
                if self._last_heartbeat_at == now:
                    self._last_heartbeat_at = last
        return path

    # -- policy -----------------------------------------------------------
    def _admits(self, kind: str, event_id: int | None, now: float) -> bool:
        """Whether this capture passes ``keep``, the burst cap and the rate limit.

        Called with :attr:`_lock` held.
        """
        allowed = _KEEP_POLICY.get(self._stills.keep, _KEEP_POLICY["human"])
        if kind not in allowed:
            self._skipped_policy += 1
            return False
        if (
            event_id is not None
            and event_id == self._burst_event_id
            and self._burst_count >= int(self._stills.max_per_event)
        ):
            self._skipped_burst += 1
            return False
        interval = float(self._stills.min_interval_seconds)
        if interval and self._last_saved_at is not None and now - self._last_saved_at < interval:
            self._skipped_rate += 1
            return False
        return True

    # -- filesystem -------------------------------------------------------
    def _grab_jpeg(self) -> bytes | None:
        camera = self._camera
        if camera is None:
            self._fail("no camera attached; cannot save a still")
            return None
        try:
            return camera.capture_still_jpeg()
        except Exception as exc:  # noqa: BLE001 - a failed grab is not fatal
            self._fail(f"could not capture a still: {exc}")
            return None

    def _write_file(self, jpeg: bytes, when: float, kind: str) -> Path | None:
        """Write ``jpeg`` into today's directory under a unique name.

        Rendered through a ``.part`` file and renamed, so the web layer can
        never serve a truncated image, and the day directory keeps a single
        directory from growing to tens of thousands of entries on a filesystem
        that lists them linearly.
        """
        moment = datetime.fromtimestamp(when)
        directory = self._directory / moment.strftime("%Y-%m-%d")
        stem = f"still-{moment.strftime(_NAME_FORMAT)}-{kind}"
        try:
            directory.mkdir(parents=True, exist_ok=True)
            path = _unique_path(directory, stem)
            partial = path.with_name(path.name + ".part")
            partial.write_bytes(jpeg)
            partial.replace(path)
        except OSError as exc:
            self._fail(f"could not write a still into {directory}: {exc}")
            return None
        return path

    def _fail(self, message: str) -> None:
        with self._lock:
            self._errors += 1
            self._last_error = message
        log.warning("%s", message)

    # -- introspection ----------------------------------------------------
    def status(self) -> dict[str, Any]:
        """Snapshot for ``GET /api/status``. Never raises."""
        with self._lock:
            return {
                "enabled": bool(self._stills.enabled),
                "directory": str(self._directory),
                "keep": self._stills.keep,
                "interval_seconds": float(self._stills.interval_seconds),
                "min_interval_seconds": float(self._stills.min_interval_seconds),
                "max_per_event": int(self._stills.max_per_event),
                "heartbeat_seconds": self._stills.heartbeat_seconds,
                "saved": self._saved,
                "skipped_policy": self._skipped_policy,
                "skipped_rate_limited": self._skipped_rate,
                "skipped_burst_cap": self._skipped_burst,
                "errors": self._errors,
                "last_saved_at": self._last_saved_at if self._saved else None,
                "last_path": str(self._last_path) if self._last_path else None,
                "last_error": self._last_error,
            }


def _unique_path(directory: Path, stem: str) -> Path:
    """``stem.jpg``, or ``stem-2.jpg`` if that exists, and so on.

    Names are second-resolution, and ``min_interval_seconds`` may legitimately
    be shorter than that, so two stills can land in the same second. The suffix
    is cheap and keeps the name readable; the index's UNIQUE constraint on the
    path is the thing that would otherwise reject the second one.
    """
    candidate = directory / f"{stem}.jpg"
    counter = 2
    while candidate.exists():
        candidate = directory / f"{stem}-{counter}.jpg"
        counter += 1
    return candidate
