"""The analysis thread: motion, then optionally a person check, then the index.

Contract with the capture thread
--------------------------------
:meth:`EventPipeline.submit_frame` is called from the camera's capture loop. It
does three cheap things -- a rate-limit check, a small array copy, and a slot
swap under a lock held for a handful of instructions -- and returns. It never
waits on a queue, a disk write or the database, because the sensor loop stalling
means dropped *recording* frames, and recording is the product.

Everything expensive (differencing, inference, thumbnails, SQLite, alerts) runs
on one worker thread fed by a single latest-wins slot. When analysis cannot keep
up, the oldest pending frame is discarded rather than queued: for motion
detection the newest frame is always the more useful one, and an unbounded
backlog would only turn CPU pressure into memory pressure. Drops are counted and
surfaced in ``status()`` so the operator can see it happening.

Event lifecycle
---------------
``motion start`` opens a row in the index, links the segment currently being
recorded, and writes a thumbnail. While the event is open, human detection (if
configured) may *promote* it from ``motion`` to ``human``, which is the moment
worth alerting on. ``motion end`` stamps ``ended_at``. A watchdog closes an event
whose frames stopped arriving, so a camera failure mid-event cannot leave a row
open forever.

Stills mode
-----------
With ``mode: stills`` there is no recording to mark, so the event *is* the
product and the pictures hang off it: a :class:`~pisentry.stills.writer.
StillWriter` is handed every frame worth keeping and applies its own policy to
decide which become files. The bookkeeping above is unchanged -- same rows,
same promotion, same alerts -- which is why one pipeline serves both modes.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from pisentry.camera.base import AnalysisFrame
from pisentry.events.detector import Detection, HumanDetector
from pisentry.events.motion import MotionDetector, MotionResult

if TYPE_CHECKING:  # pragma: no cover - typing only
    from pisentry.alerts.base import AlertDispatcher
    from pisentry.camera.base import CameraSource
    from pisentry.config import Config
    from pisentry.recording.index import Index
    from pisentry.stills.writer import StillWriter

log = logging.getLogger(__name__)

#: How long the worker sleeps waiting for a frame before it wakes up to run
#: housekeeping (the stale-event watchdog). Short enough to be responsive on
#: shutdown, long enough to be free when idle.
_IDLE_POLL_SECONDS = 0.25

#: Extra quiet time, on top of ``cooldown_seconds``, before the watchdog closes
#: an event the normal path did not close. Only reachable when frames stop.
_WATCHDOG_GRACE_SECONDS = 2.0

#: How long ``stop()`` waits for the worker to finish its current frame.
_JOIN_TIMEOUT_SECONDS = 5.0


class EventPipeline:
    """Implements :class:`~pisentry.camera.base.AnalysisSink`.

    ``recorder``, ``alerts`` and the camera are all optional: a build with
    recording disabled, alerts off and no snapshot support must still detect
    motion and mark the timeline.
    """

    def __init__(
        self,
        config: Config,
        index: Index,
        *,
        alerts: AlertDispatcher | None = None,
        recorder: Any | None = None,
        stills: StillWriter | None = None,
        motion: MotionDetector | None = None,
        detector: HumanDetector | None = None,
    ) -> None:
        self.config = config
        self.index = index
        self.alerts = alerts
        self.recorder = recorder
        self.stills = stills

        motion_config = config.events.motion
        human_config = config.events.human_detection
        self._motion_config = motion_config
        self._human_config = human_config
        self._motion = motion if motion is not None else MotionDetector(motion_config)
        # Constructing the detector is a no-op when it is disabled, and a single
        # logged warning when it is enabled but unusable. Never an exception.
        self._detector = detector if detector is not None else HumanDetector(human_config)

        self._camera: CameraSource | None = None
        self._thumbnail_dir = Path(config.recording.thumbnail_directory)
        #: In stills mode the pictures replace the recording, so the thumbnail
        #: an event carries is redundant with the still the writer just saved.
        #: Skipping it saves an encode per event on the board that has least to
        #: spare -- the UI falls back to the event's first still.
        self._write_thumbnails = not bool(config.stills.enabled)

        # -- capture-thread state (touched only by submit_frame) -----------
        self._enabled = bool(motion_config.enabled)
        self._min_frame_interval = 1.0 / float(motion_config.analysis_fps)
        self._last_accepted_ts = 0.0

        # -- handoff -------------------------------------------------------
        self._slot: AnalysisFrame | None = None
        self._slot_lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        # -- worker-thread state ------------------------------------------
        self._event_id: int | None = None
        self._event_type = "motion"
        self._event_started_at: float | None = None
        self._promoted = False
        self._dispatched = False
        self._last_activity = time.monotonic()
        self._last_result: MotionResult | None = None
        self._last_detection: Detection | None = None
        self._last_event_at: float | None = None

        # -- counters (plain ints; reads from other threads are fine) ------
        self._frames_received = 0
        self._frames_analysed = 0
        self._frames_dropped = 0
        self._frames_throttled = 0
        self._frames_invalid = 0
        self._events_opened = 0
        self._events_promoted = 0
        self._stills_saved = 0
        self._errors = 0

    # -- wiring -----------------------------------------------------------
    def attach_camera(self, camera: CameraSource | None) -> None:
        """Give the pipeline something to take thumbnails from.

        Optional and settable at any time: the pipeline works without a camera
        reference, it just cannot illustrate its events.
        """
        self._camera = camera

    # -- lifecycle --------------------------------------------------------
    def start(self) -> None:
        """Start the analysis thread. Idempotent."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._last_activity = time.monotonic()
        # stop() closes the detector; reload it so restarting the pipeline does
        # not silently degrade to motion-only. A no-op on a first start.
        self._detector.reopen()
        thread = threading.Thread(target=self._run, name="pisentry-events", daemon=True)
        self._thread = thread
        thread.start()
        log.info(
            "event pipeline started (motion=%s, analysis_fps=%.1f, human=%s)",
            self._enabled,
            self._motion_config.analysis_fps,
            "on" if self._detector.available else "off",
        )

    def stop(self) -> None:
        """Stop the worker and close any event still open. Idempotent.

        Called from :meth:`pisentry.context.AppContext.stop`, which treats every
        shutdown step as best-effort, so this must not raise.
        """
        thread = self._thread
        self._stop.set()
        self._wake.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=_JOIN_TIMEOUT_SECONDS)
            if thread.is_alive():  # pragma: no cover - only if a detector wedges
                log.warning("event worker did not stop within %.0fs", _JOIN_TIMEOUT_SECONDS)
        self._thread = None
        # The worker has stopped, so touching worker state here is safe.
        if self._event_id is not None:
            self._close_event(time.time(), reason="shutdown")
        with self._slot_lock:
            self._slot = None
        try:
            self._detector.close()
        except Exception:  # noqa: BLE001 - shutdown must not raise
            log.exception("error closing human detector")

    # -- capture thread ---------------------------------------------------
    def submit_frame(self, frame: AnalysisFrame) -> None:
        """Accept a frame from the capture thread. Never blocks, never raises.

        The frame's buffer belongs to the camera and may be overwritten as soon
        as this returns, so the luma plane is copied here. At 320x240 that is
        ~76 KB, tens of microseconds -- far cheaper than the alternative of
        analysing a buffer that mutates underneath us.
        """
        self._frames_received += 1
        if not self._enabled:
            return
        elapsed = frame.timestamp - self._last_accepted_ts
        if 0.0 <= elapsed < self._min_frame_interval:
            self._frames_throttled += 1
            return
        self._last_accepted_ts = frame.timestamp
        try:
            copied = _copy_frame(frame)
        except Exception:  # noqa: BLE001 - a bad frame must not reach the sensor loop
            self._frames_invalid += 1
            return
        with self._slot_lock:
            if self._slot is not None:
                self._frames_dropped += 1
            self._slot = copied
        self._wake.set()

    # -- worker thread ----------------------------------------------------
    def _run(self) -> None:
        while not self._stop.is_set():
            if not self._wake.wait(_IDLE_POLL_SECONDS):
                self._check_watchdog()
                continue
            self._wake.clear()
            with self._slot_lock:
                frame, self._slot = self._slot, None
            if frame is None:
                self._check_watchdog()
                continue
            try:
                self._process(frame)
            except Exception:  # noqa: BLE001 - one bad frame never kills the loop
                self._errors += 1
                log.exception("event pipeline failed on frame %s", frame.sequence)

    def _process(self, frame: AnalysisFrame) -> None:
        result = self._motion.update(frame)
        self._frames_analysed += 1
        self._last_result = result

        if result.started:
            self._open_event(frame, result)
        if result.motion:
            self._last_activity = time.monotonic()

        detection = self._maybe_detect(frame)
        if detection is not None:
            self._last_activity = time.monotonic()
            self._handle_person(frame, result, detection)

        # One still decision per analysed frame, taken here rather than at the
        # moments an event opens or is promoted: every frame someone is still
        # in deserves the offer, and a sequence of four pictures is worth far
        # more than one lucky frame. How many actually become files is the
        # writer's burst cap and rate limit, not this loop's business.
        #
        # Every frame is offered, including the ones where nothing happened --
        # as ``interval``, which only ``keep: all`` admits. Without that a
        # timelapse of a static scene would save nothing at all, since a scene
        # nobody walks through never opens an event to hang a picture on.
        if detection is not None:
            self._capture_still(
                "human", frame, score=detection.score, label=detection.label, box=detection.box
            )
        elif self._event_id is not None:
            self._capture_still(self._event_type, frame)
        else:
            self._capture_still("interval", frame)

        if result.ended:
            self._close_event(float(frame.timestamp), reason="cooldown")

        if self.stills is not None:
            # Last, so a heartbeat can never consume the rate-limit slot that a
            # real detection on the same frame needed.
            try:
                self.stills.maybe_heartbeat(float(frame.timestamp))
            except Exception:  # noqa: BLE001 - a still is never worth the loop
                log.exception("heartbeat still failed")

    def _check_watchdog(self) -> None:
        """Close an event whose frames stopped arriving.

        Without this, a camera that dies mid-event leaves an open row that the
        UI renders as "happening now" forever.
        """
        if self._event_id is None:
            return
        quiet = time.monotonic() - self._last_activity
        if quiet < float(self._motion_config.cooldown_seconds) + _WATCHDOG_GRACE_SECONDS:
            return
        log.info("closing event %s: no analysis frames for %.1fs", self._event_id, quiet)
        self._close_event(time.time(), reason="watchdog")
        # The scene we were comparing against is stale after a gap in frames.
        self._motion.reset()

    # -- event bookkeeping ------------------------------------------------
    def _open_event(
        self,
        frame: AnalysisFrame,
        result: MotionResult | None,
        *,
        event_type: str = "motion",
        score: float | None = None,
        label: str | None = None,
    ) -> None:
        """Insert the event row, link the segment, and grab a thumbnail."""
        if self._event_id is not None:
            return
        started_at = float(frame.timestamp)
        meta: dict[str, Any] = {}
        if result is not None:
            meta["changed_fraction"] = round(result.changed_fraction, 5)
            if result.regions:
                meta["regions"] = [list(box) for box in result.regions]
        event_id = self.index.open_event(
            self.config.camera_id,
            event_type,
            started_at,
            score=score,
            label=label,
            segment_id=self._current_segment_id(),
            meta=meta,
        )
        self._event_id = event_id
        self._event_type = event_type
        self._event_started_at = started_at
        self._promoted = event_type != "motion"
        self._dispatched = False
        self._events_opened += 1
        self._last_event_at = started_at
        self._last_activity = time.monotonic()
        log.info("event %s opened (%s) at %.3f", event_id, event_type, started_at)
        self._write_thumbnail(event_id)

    def _close_event(self, ended_at: float, *, reason: str) -> None:
        """Stamp ``ended_at`` and, for an un-alerted event, hand it to alerts."""
        event_id = self._event_id
        if event_id is None:
            return
        self._event_id = None
        try:
            self.index.update_event(event_id, ended_at=ended_at)
        except Exception:  # noqa: BLE001 - a DB hiccup must not stop analysis
            log.exception("could not close event %s", event_id)
        log.info("event %s closed (%s)", event_id, reason)
        if not self._dispatched:
            self._dispatch(event_id)
        self._promoted = False
        self._dispatched = False
        self._event_type = "motion"
        self._event_started_at = None

    def _current_segment_id(self) -> int | None:
        """Which recording file this event lands in, if anything is recording."""
        recorder = self.recorder
        if recorder is None:
            return None
        try:
            segment_id = recorder.current_segment_id
        except Exception:  # noqa: BLE001 - never trust a collaborator on this path
            log.exception("could not read current segment id")
            return None
        return int(segment_id) if segment_id is not None else None

    def _write_thumbnail(self, event_id: int) -> None:
        """Save a JPEG for the event, best effort.

        Written to a temporary name and renamed so the web UI can never serve a
        half-written file. Any failure here is logged and forgotten: an event
        without a picture is still a useful event.
        """
        camera = self._camera
        if camera is None or not self._write_thumbnails:
            return
        try:
            jpeg = camera.capture_snapshot_jpeg()
        except Exception:  # noqa: BLE001 - snapshots are optional
            log.warning("thumbnail capture failed for event %s", event_id, exc_info=True)
            return
        if not jpeg:
            return
        path = self._thumbnail_dir / f"event-{event_id:06d}.jpg"
        try:
            self._thumbnail_dir.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(path.name + ".part")
            partial.write_bytes(jpeg)
            partial.replace(path)
        except OSError:
            log.warning("could not write thumbnail %s", path, exc_info=True)
            return
        try:
            self.index.update_event(event_id, thumbnail=path)
        except Exception:  # noqa: BLE001
            log.exception("could not record thumbnail for event %s", event_id)

    # -- stills -----------------------------------------------------------
    def _capture_still(
        self,
        kind: str,
        frame: AnalysisFrame,
        *,
        score: float | None = None,
        label: str | None = None,
        box: tuple[int, int, int, int] | None = None,
    ) -> None:
        """Offer this moment to the still writer. A no-op outside stills mode.

        The writer decides whether it becomes a file -- the ``keep`` policy, the
        burst cap and the rate limit all live there, because they are one
        decision and splitting it across two modules is how the two halves
        drift apart.
        """
        writer = self.stills
        if writer is None:
            return
        try:
            path = writer.capture(
                kind,
                event_id=self._event_id,
                score=score,
                label=label,
                box=_normalise_box(box, frame),
                timestamp=float(frame.timestamp),
            )
        except Exception:  # noqa: BLE001 - saving a picture never stops analysis
            log.exception("could not save a still for a %s event", kind)
            return
        if path is not None:
            self._stills_saved += 1

    # -- human detection --------------------------------------------------
    def _maybe_detect(self, frame: AnalysisFrame) -> Detection | None:
        """Run the person model if it is worth running on this frame.

        With ``only_on_motion`` (the default) the model is invoked exclusively
        while an event is open, which is what keeps the feature affordable on a
        Pi: an idle scene costs nothing.
        """
        detector = self._detector
        if not detector.available:
            return None
        if self._human_config.only_on_motion and self._event_id is None:
            return None
        detections = detector.detect(frame)
        if not detections:
            return None
        best = detections[0]
        self._last_detection = best
        return best

    def _handle_person(
        self, frame: AnalysisFrame, result: MotionResult, detection: Detection
    ) -> None:
        """Promote the open event to ``human`` and alert on it once."""
        if self._event_id is None:
            # Only reachable with only_on_motion = False: a person seen without
            # enough pixel change to count as motion still deserves an event.
            self._open_event(
                frame, result, event_type="human", score=detection.score, label=detection.label
            )
            if self._event_id is not None and not self._dispatched:
                self._dispatch(self._event_id)
            return
        if self._promoted:
            return
        event_id = self._event_id
        self.index.update_event(
            event_id, type="human", score=float(detection.score), label=detection.label
        )
        self._promoted = True
        self._event_type = "human"
        self._events_promoted += 1
        log.info("event %s promoted to human (score %.2f)", event_id, detection.score)
        self._dispatch(event_id)

    # -- alerts -----------------------------------------------------------
    def _dispatch(self, event_id: int) -> None:
        """Hand the event to the dispatcher. Alerts are strictly best effort."""
        dispatcher = self.alerts
        if dispatcher is None:
            return
        try:
            event = self.index.get_event(event_id)
            if event is None:  # pragma: no cover - the row was just written
                return
            dispatcher.dispatch(event)
        except Exception:  # noqa: BLE001 - alerting can never break detection
            log.exception("could not dispatch alert for event %s", event_id)
            return
        self._dispatched = True

    # -- introspection ----------------------------------------------------
    def status(self) -> dict[str, Any]:
        """Health snapshot for ``GET /api/status``. Must never raise."""
        result = self._last_result
        thread = self._thread
        return {
            "running": bool(thread is not None and thread.is_alive()),
            "motion_enabled": self._enabled,
            "analysis_fps": float(self._motion_config.analysis_fps),
            "frames_received": self._frames_received,
            "frames_analysed": self._frames_analysed,
            "frames_dropped": self._frames_dropped,
            "frames_rate_limited": self._frames_throttled,
            "frames_invalid": self._frames_invalid,
            "errors": self._errors,
            "warmed_up": self._motion.warmed_up,
            "motion_active": bool(result.motion) if result else False,
            "changed_fraction": round(result.changed_fraction, 5) if result else 0.0,
            "regions": [list(box) for box in result.regions] if result else [],
            "open_event_id": self._event_id,
            "open_event_type": self._event_type if self._event_id is not None else None,
            "events_opened": self._events_opened,
            "events_promoted": self._events_promoted,
            "stills_saved": self._stills_saved,
            "last_event_at": self._last_event_at,
            "human_detection": self._detector.status(),
        }


def _normalise_box(
    box: tuple[int, int, int, int] | None, frame: AnalysisFrame
) -> tuple[float, float, float, float] | None:
    """Analysis-frame pixels -> fractions of the frame.

    A detection box is measured on the small analysis image, but it is drawn
    over a full-resolution still in a browser window of unknown size. Fractions
    survive both rescalings; pixels would need the UI to know which image the
    number came from.
    """
    if box is None:
        return None
    width = float(frame.width or 0) or float(np.asarray(frame.data).shape[1])
    height = float(frame.height or 0) or float(np.asarray(frame.data).shape[0])
    if width <= 0 or height <= 0:  # pragma: no cover - defensive
        return None
    x, y, w, h = (float(v) for v in box)
    return (
        max(0.0, min(1.0, x / width)),
        max(0.0, min(1.0, y / height)),
        max(0.0, min(1.0, w / width)),
        max(0.0, min(1.0, h / height)),
    )


def _copy_frame(frame: AnalysisFrame) -> AnalysisFrame:
    """Detach a frame from the camera's reusable buffer.

    Only the luma rows are copied: picamera2's YUV420 lores buffer carries the
    chroma planes after them and no detector here looks at colour.
    """
    data = np.asarray(frame.data)
    if data.ndim == 2 and frame.height and data.shape[0] > frame.height:
        data = data[: frame.height]
    return AnalysisFrame(
        data=np.array(data, copy=True),
        timestamp=frame.timestamp,
        width=frame.width,
        height=frame.height,
        sequence=frame.sequence,
    )
