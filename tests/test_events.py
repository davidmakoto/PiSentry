"""Tests for :mod:`pisentry.events.pipeline`.

The pipeline is the one place where the capture thread, a worker thread, SQLite
and the filesystem meet, so these tests exercise the real :class:`Index` (from
the shared ``index`` fixture) and fake everything the pipeline merely *calls*:
the camera, the recorder, the human detector and the alert dispatcher.

Motion itself is scripted through a :class:`ScriptedMotion` stand-in. What is
under test here is the bookkeeping around a motion verdict -- rows, thumbnails,
segment links, promotion, alerts, thread lifecycle -- and driving that through
the real differencing detector would only make these tests slower and vaguer.
:mod:`tests.test_motion` covers the verdicts themselves.

Nothing here sleeps for longer than it takes a worker to notice a frame: every
wait goes through :func:`wait_until`, which is bounded and fails loudly.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pisentry.camera.base import AnalysisFrame
from pisentry.config import Config
from pisentry.events.detector import Detection
from pisentry.events.motion import MotionResult
from pisentry.events.pipeline import EventPipeline
from pisentry.recording.index import Event, Index

JPEG_BYTES = b"\xff\xd8\xff\xe0" + b"thumbnail-pixels" * 8 + b"\xff\xd9"

#: How long a bounded wait may take before the test gives up. Generous enough
#: for a loaded CI box, short enough that a wedged worker fails fast.
TIMEOUT = 2.0

#: ``analysis_fps`` these tests configure. Frame timestamps below are always
#: powers of two apart so the "is this frame inside the rate limit?" arithmetic
#: is exact in binary floating point and never lands on the boundary.
ANALYSIS_FPS = 5.0
MIN_INTERVAL = 1.0 / ANALYSIS_FPS

#: A base timestamp small enough that adding fractions to it stays exact, and
#: recognisably not wall-clock so a leaked ``time.time()`` shows up immediately.
BASE_TS = 1000.0

#: Fixed measurements every scripted motion frame reports, so an assertion on
#: ``status()`` cannot depend on which frame the worker finished last.
CHANGED_FRACTION = 0.05
REGIONS = [(10, 20, 30, 40)]


# ======================================================================
# Helpers
# ======================================================================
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


def make_frame(timestamp: float, sequence: int = 0, level: int = 100) -> AnalysisFrame:
    """A cheap 320x240 analysis frame; the scripted detector ignores the pixels."""
    return AnalysisFrame(
        data=np.full((240, 320), level, dtype=np.uint8),
        timestamp=timestamp,
        width=320,
        height=240,
        sequence=sequence,
    )


def motion_frames(count: int) -> list[MotionResult]:
    """``started`` on the first frame, then sustained motion for the rest."""
    return [
        MotionResult(
            motion=True,
            changed_fraction=CHANGED_FRACTION,
            regions=list(REGIONS),
            started=(index == 0),
        )
        for index in range(count)
    ]


#: The falling edge: the frame on which the cooldown expired.
ENDED = MotionResult(motion=False, changed_fraction=0.0, ended=True)
QUIET = MotionResult(motion=False, changed_fraction=0.0)


# ======================================================================
# Fakes for the collaborators the pipeline only calls into
# ======================================================================
class ScriptedMotion:
    """A :class:`~pisentry.events.motion.MotionDetector` whose verdicts are given.

    Results are consumed one per frame; once the script runs out the scene is
    quiet. ``update`` can also be parked on a gate, which is how the "submit_frame
    never waits" test keeps the worker busy on demand.
    """

    def __init__(self, script: list[MotionResult] | None = None) -> None:
        self.script = list(script or [])
        self.seen: list[AnalysisFrame] = []
        self.calls = 0
        self.reset_calls = 0
        self.warmed_up = True
        self.gate: threading.Event | None = None
        self.entered = threading.Event()

    def update(self, frame: AnalysisFrame) -> MotionResult:
        self.calls += 1
        self.seen.append(frame)
        self.entered.set()
        if self.gate is not None:
            self.gate.wait(TIMEOUT)
        return self.script.pop(0) if self.script else QUIET

    def reset(self) -> None:
        self.reset_calls += 1


class FakeDetector:
    """Stands in for :class:`~pisentry.events.detector.HumanDetector`.

    Returns a scripted list of detections (or raises), and records that it was
    closed so the shutdown path can be asserted.
    """

    def __init__(
        self,
        *,
        available: bool = False,
        detections: list[Detection] | None = None,
        raises: Exception | None = None,
    ) -> None:
        self.available = available
        self.detections = detections or []
        self.raises = raises
        self.calls = 0
        self.closed = False
        self.reopened = 0

    def detect(self, frame: AnalysisFrame) -> list[Detection]:
        self.calls += 1
        if self.raises is not None:
            raise self.raises
        return list(self.detections)

    def close(self) -> None:
        self.closed = True

    def reopen(self) -> None:
        """The pipeline reloads the detector on start, undoing a previous stop."""
        self.reopened += 1
        self.closed = False

    def status(self) -> dict[str, Any]:
        return {"enabled": self.available, "available": self.available, "invocations": self.calls}


class FakeRecorder:
    """Only the one attribute the pipeline reads off the recorder."""

    def __init__(self, segment_id: int | None = 7, *, raises: bool = False) -> None:
        self._segment_id = segment_id
        self._raises = raises

    @property
    def current_segment_id(self) -> int | None:
        if self._raises:
            raise RuntimeError("recorder is wedged")
        return self._segment_id


class FakeCamera:
    """Just enough ``CameraSource`` for the thumbnail path."""

    def __init__(self, *, snapshot: bytes | None = JPEG_BYTES) -> None:
        self._snapshot = snapshot
        self.calls = 0

    def capture_snapshot_jpeg(self) -> bytes:
        self.calls += 1
        if self._snapshot is None:
            raise RuntimeError("sensor is not available")
        return self._snapshot


class FakeDispatcher:
    """Collects the events handed over for alerting."""

    def __init__(self, *, raises: bool = False) -> None:
        self.events: list[Event] = []
        self._raises = raises

    def dispatch(self, event: Event) -> None:
        if self._raises:
            raise RuntimeError("dispatcher exploded")
        self.events.append(event)


# ======================================================================
# Fixtures
# ======================================================================
@pytest.fixture
def tuned(config: Config) -> Config:
    """The shared config with the analysis knobs these tests reason about."""
    config.events.motion.analysis_fps = ANALYSIS_FPS
    config.events.motion.cooldown_seconds = 1.0
    return config


@pytest.fixture
def pipelines() -> Iterator[Callable[..., EventPipeline]]:
    """Factory that guarantees every pipeline it builds is stopped again.

    A test that fails mid-way must not leave an analysis thread running into the
    next one, so teardown owns ``stop()`` rather than each test body.
    """
    built: list[EventPipeline] = []

    def build(*args: Any, **kwargs: Any) -> EventPipeline:
        pipeline = EventPipeline(*args, **kwargs)
        built.append(pipeline)
        return pipeline

    yield build
    for pipeline in built:
        pipeline.stop()


@pytest.fixture
def segment(config: Config, index: Index) -> int:
    """A real segment row, so an event may reference it.

    The index enforces the foreign key, which is the point: an event linked to a
    segment that was never recorded would break every "jump to this moment" link
    in the UI.
    """
    return index.open_segment(
        config.camera_id, Path(config.recording.directory) / "cam0-0001.mp4", BASE_TS
    )


def submit_frames(
    pipeline: EventPipeline, count: int, *, start: float = BASE_TS, step: float = 1.0
) -> None:
    """Submit ``count`` frames spaced far enough apart to clear the rate limit."""
    for sequence in range(count):
        pipeline.submit_frame(make_frame(start + sequence * step, sequence))


def pump(
    pipeline: EventPipeline,
    motion: ScriptedMotion,
    count: int,
    *,
    start: float = BASE_TS,
    step: float = 1.0,
) -> None:
    """Submit frames one at a time, waiting for the worker to take each one.

    The handoff slot is latest-wins by design, so a tight submit loop legitimately
    drops frames. Tests that care about *what the worker did with each frame* have
    to hand them over at the worker's pace; the drop behaviour itself is asserted
    separately in :func:`test_submit_frame_does_not_block_on_a_busy_worker`.
    """
    analysed = pipeline.status()["frames_analysed"]
    for sequence in range(count):
        taken = motion.calls + 1
        pipeline.submit_frame(make_frame(start + sequence * step, sequence))
        wait_until(
            lambda expected=taken: motion.calls >= expected,
            message=f"the worker never took frame {sequence}",
        )
    wait_until(
        lambda: pipeline.status()["frames_analysed"] >= analysed + count,
        message="the worker did not finish every frame",
    )


def only_event(index: Index) -> Event:
    """The single event these tests expect, asserted rather than assumed."""
    events = index.list_events()
    assert len(events) == 1, f"expected exactly one event, got {len(events)}"
    return events[0]


# ======================================================================
# submit_frame: the capture thread's contract
# ======================================================================
def test_submit_frame_does_not_block_on_a_busy_worker(
    tuned: Config, index: Index, pipelines: Callable[..., EventPipeline]
) -> None:
    """The sensor loop must never wait on analysis. This is the whole design.

    The worker is parked inside ``motion.update`` while a burst of frames is
    submitted; every one of those calls has to return in microseconds, dropping
    frames rather than queueing behind the stall.
    """
    motion = ScriptedMotion()
    motion.gate = threading.Event()
    pipeline = pipelines(tuned, index, motion=motion, detector=FakeDetector())
    pipeline.start()

    pipeline.submit_frame(make_frame(BASE_TS))
    wait_until(motion.entered.is_set, message="worker never picked up the first frame")

    started = time.perf_counter()
    for sequence in range(1, 201):
        pipeline.submit_frame(make_frame(BASE_TS + sequence * 0.25, sequence))
    elapsed = time.perf_counter() - started
    motion.gate.set()

    assert elapsed < 0.5, f"200 submits took {elapsed:.3f}s while the worker was busy"
    status = pipeline.status()
    assert status["frames_received"] == 201
    assert status["frames_rate_limited"] == 0, "0.25s apart clears the 0.2s budget"
    assert status["frames_dropped"] >= 190, "a full slot must drop, not queue"


def test_frames_faster_than_analysis_fps_are_rate_limited(
    tuned: Config, index: Index, pipelines: Callable[..., EventPipeline]
) -> None:
    """``analysis_fps`` is enforced on the capture side, before any copying.

    A 16 fps sensor feeding a 5 fps analysis budget should hand over one frame
    in four; the other three are counted so an operator can see the ratio in
    ``/api/status`` rather than guessing at it.
    """
    motion = ScriptedMotion()
    pipeline = pipelines(tuned, index, motion=motion, detector=FakeDetector())

    for sequence in range(32):  # 2 seconds of a 16 fps sensor
        pipeline.submit_frame(make_frame(BASE_TS + sequence * 0.0625, sequence))

    status = pipeline.status()
    assert status["frames_received"] == 32
    assert status["frames_rate_limited"] == 24
    assert status["frames_received"] - status["frames_rate_limited"] == 32 // 4
    assert MIN_INTERVAL == 0.2


def test_submit_frame_copies_the_cameras_buffer(
    tuned: Config, index: Index, pipelines: Callable[..., EventPipeline]
) -> None:
    """The backend reuses its buffer, so the worker must not analyse a live view.

    Without the copy, a frame overwritten between submission and analysis would
    be differenced against itself and motion would silently stop working.
    """
    motion = ScriptedMotion()
    pipeline = pipelines(tuned, index, motion=motion, detector=FakeDetector())

    buffer = np.full((240, 320), 100, dtype=np.uint8)
    pipeline.submit_frame(
        AnalysisFrame(data=buffer, timestamp=BASE_TS, width=320, height=240, sequence=1)
    )
    buffer[:] = 0  # the camera reuses its buffer for the next frame

    pipeline.start()
    wait_until(lambda: motion.calls == 1, message="the frame never reached the worker")
    analysed = np.asarray(motion.seen[0].data)
    assert analysed.shape == (240, 320)
    assert int(analysed.min()) == 100 and int(analysed.max()) == 100
    assert analysed is not buffer


def test_submit_frame_is_a_no_op_when_motion_is_disabled(
    tuned: Config, index: Index, pipelines: Callable[..., EventPipeline]
) -> None:
    """Turning motion off must cost the capture thread one counter increment."""
    tuned.events.motion.enabled = False
    motion = ScriptedMotion()
    pipeline = pipelines(tuned, index, motion=motion, detector=FakeDetector())
    pipeline.start()

    submit_frames(pipeline, 5)
    status = pipeline.status()
    assert status["frames_received"] == 5
    assert status["frames_analysed"] == 0
    assert status["motion_enabled"] is False
    assert motion.calls == 0


def test_an_unusable_frame_is_counted_not_raised(
    tuned: Config, index: Index, pipelines: Callable[..., EventPipeline]
) -> None:
    """A malformed frame must be swallowed: raising here would stall the sensor."""

    class Released:
        """Copying this raises, exactly as a freed camera buffer would."""

        def __array__(self, *args: Any, **kwargs: Any) -> np.ndarray:
            raise ValueError("buffer was released")

    pipeline = pipelines(tuned, index, motion=ScriptedMotion(), detector=FakeDetector())
    pipeline.submit_frame(
        AnalysisFrame(data=Released(), timestamp=BASE_TS, width=320, height=240, sequence=1)
    )

    status = pipeline.status()
    assert status["frames_invalid"] == 1
    assert status["frames_received"] == 1
    assert status["errors"] == 0, "the worker never saw it"


# ======================================================================
# The event lifecycle
# ======================================================================
def test_motion_opens_an_event_with_a_thumbnail_and_segment(
    tuned: Config, index: Index, segment: int, pipelines: Callable[..., EventPipeline]
) -> None:
    """The full happy path: a row, a linked segment, and a JPEG on disk.

    ``segment_id`` is what makes "jump to this moment in the recording" work, so
    it is read off the recorder when the event opens rather than reconstructed
    from timestamps later.
    """
    motion = ScriptedMotion(motion_frames(3))
    camera = FakeCamera()
    pipeline = pipelines(
        tuned,
        index,
        recorder=FakeRecorder(segment_id=segment),
        motion=motion,
        detector=FakeDetector(),
    )
    pipeline.attach_camera(camera)
    pipeline.start()

    pump(pipeline, motion, 3)
    wait_until(lambda: index.list_events(), message="no event was opened")

    event = only_event(index)
    assert event.type == "motion"
    assert event.camera_id == tuned.camera_id
    assert event.started_at == pytest.approx(BASE_TS)
    assert event.segment_id == segment
    assert event.ended_at is None, "the event is still open"
    assert event.meta["changed_fraction"] == pytest.approx(CHANGED_FRACTION)
    assert event.meta["regions"] == [list(REGIONS[0])]

    thumbnails = Path(tuned.recording.thumbnail_directory)
    wait_until(
        lambda: index.get_event(event.id).thumbnail is not None,
        message="the thumbnail was never recorded in the index",
    )
    thumbnail = Path(index.get_event(event.id).thumbnail)  # type: ignore[arg-type]
    assert thumbnail.parent == thumbnails
    assert thumbnail.read_bytes() == JPEG_BYTES
    assert camera.calls == 1, "one snapshot per event, not per frame"
    assert list(thumbnails.glob("*.part")) == [], "no half-written file left behind"


def test_event_closes_with_ended_at_when_motion_stops(
    tuned: Config, index: Index, pipelines: Callable[..., EventPipeline]
) -> None:
    """``ended_at`` comes from the frame timestamp, never from the wall clock.

    A slow analysis loop must not stretch an event's recorded duration, because
    that duration is what the UI puts on the timeline.
    """
    motion = ScriptedMotion([*motion_frames(2), ENDED])
    pipeline = pipelines(tuned, index, motion=motion, detector=FakeDetector())
    pipeline.start()

    pump(pipeline, motion, 3)
    wait_until(
        lambda: index.list_events() and index.list_events()[0].ended_at is not None,
        message="the event never closed",
    )

    event = only_event(index)
    assert event.started_at == pytest.approx(BASE_TS)
    assert event.ended_at == pytest.approx(BASE_TS + 2.0)
    status = pipeline.status()
    assert status["open_event_id"] is None
    assert status["open_event_type"] is None
    assert status["events_opened"] == 1


def test_only_one_event_is_open_at_a_time(
    tuned: Config, index: Index, pipelines: Callable[..., EventPipeline]
) -> None:
    """A second rising edge while an event is open must not fork a second row."""
    motion = ScriptedMotion(motion_frames(1) * 3)
    pipeline = pipelines(tuned, index, motion=motion, detector=FakeDetector())
    pipeline.start()

    pump(pipeline, motion, 3)
    wait_until(lambda: motion.calls == 3, message="not every frame was analysed")
    assert len(index.list_events()) == 1


def test_stop_closes_the_event_still_open(
    tuned: Config, index: Index, pipelines: Callable[..., EventPipeline]
) -> None:
    """Shutting down mid-event must not leave a row the UI renders as "now"."""
    motion = ScriptedMotion(motion_frames(2))
    pipeline = pipelines(tuned, index, motion=motion, detector=FakeDetector())
    pipeline.start()
    pump(pipeline, motion, 2)
    wait_until(lambda: index.list_events(), message="no event was opened")

    pipeline.stop()

    event = only_event(index)
    assert event.ended_at is not None
    assert event.ended_at >= event.started_at


# ======================================================================
# Human detection
# ======================================================================
def test_a_confident_person_promotes_the_event_and_alerts(
    tuned: Config, index: Index, pipelines: Callable[..., EventPipeline]
) -> None:
    """Promotion is the moment worth telling someone about.

    The row is patched in place -- same id, type becomes ``human``, score and
    label filled in -- and handed to the dispatcher exactly once even though the
    detector keeps seeing the person on every later frame.
    """
    detection = Detection(label="person", score=0.87, box=(40, 30, 60, 120))
    detector = FakeDetector(available=True, detections=[detection])
    dispatcher = FakeDispatcher()
    motion = ScriptedMotion(motion_frames(4))
    pipeline = pipelines(tuned, index, alerts=dispatcher, motion=motion, detector=detector)
    pipeline.start()

    pump(pipeline, motion, 4)
    wait_until(lambda: dispatcher.events, message="the event was never dispatched")
    wait_until(lambda: motion.calls == 4, message="not every frame was analysed")

    event = only_event(index)
    assert event.type == "human", "promotion patches the row, it does not add one"
    assert event.score == pytest.approx(0.87)
    assert event.label == "person"

    assert len(dispatcher.events) == 1, "one alert per event, not one per detected frame"
    assert dispatcher.events[0].id == event.id
    assert dispatcher.events[0].type == "human"
    assert pipeline.status()["events_promoted"] == 1


def test_the_detector_is_only_asked_while_an_event_is_open(
    tuned: Config, index: Index, pipelines: Callable[..., EventPipeline]
) -> None:
    """``only_on_motion`` is what makes the feature affordable on a Pi: an idle
    scene must cost zero inferences."""
    detector = FakeDetector(available=True)
    motion = ScriptedMotion([QUIET, QUIET, QUIET])
    pipeline = pipelines(tuned, index, motion=motion, detector=detector)
    pipeline.start()

    pump(pipeline, motion, 3)
    wait_until(lambda: motion.calls == 3, message="not every frame was analysed")
    assert detector.calls == 0
    assert index.list_events() == []


def test_an_unavailable_detector_is_never_called(
    tuned: Config, index: Index, pipelines: Callable[..., EventPipeline]
) -> None:
    """A missing model degrades to motion-only, silently and cheaply."""
    detector = FakeDetector(available=False)
    motion = ScriptedMotion(motion_frames(3))
    pipeline = pipelines(tuned, index, motion=motion, detector=detector)
    pipeline.start()

    pump(pipeline, motion, 3)
    wait_until(lambda: index.list_events(), message="no event was opened")
    wait_until(lambda: motion.calls == 3, message="not every frame was analysed")
    assert detector.calls == 0
    assert only_event(index).type == "motion"


def test_a_detector_exception_does_not_kill_the_worker(
    tuned: Config, index: Index, pipelines: Callable[..., EventPipeline]
) -> None:
    """One broken inference costs one frame, not the whole analysis thread.

    A dead worker means no motion detection until the next restart and nothing
    in the UI would say so, which is exactly why the loop catches here and
    counts the failure into ``status()``.
    """
    detector = FakeDetector(available=True, raises=RuntimeError("tensor arena exhausted"))
    motion = ScriptedMotion(motion_frames(4))
    pipeline = pipelines(tuned, index, motion=motion, detector=detector)
    pipeline.start()

    pump(pipeline, motion, 4)
    wait_until(lambda: pipeline.status()["errors"] >= 2, message="errors were not counted")
    wait_until(lambda: motion.calls == 4, message="the worker stopped analysing frames")

    status = pipeline.status()
    assert status["running"] is True, "the worker thread survived"
    assert status["frames_analysed"] == 4
    assert detector.calls == 4, "every frame was still offered to the detector"
    # Motion does not depend on the optional model, so the event still opened.
    assert only_event(index).type == "motion"


def test_a_dispatcher_exception_does_not_break_detection(
    tuned: Config, index: Index, pipelines: Callable[..., EventPipeline]
) -> None:
    """Alerting is the least important link in the chain and behaves like it."""
    detector = FakeDetector(
        available=True, detections=[Detection(label="person", score=0.9, box=(0, 0, 10, 10))]
    )
    motion = ScriptedMotion([*motion_frames(2), ENDED])
    pipeline = pipelines(
        tuned, index, alerts=FakeDispatcher(raises=True), motion=motion, detector=detector
    )
    pipeline.start()

    pump(pipeline, motion, 3)
    wait_until(
        lambda: index.list_events() and index.list_events()[0].ended_at is not None,
        message="the event never closed",
    )
    assert only_event(index).type == "human"
    assert pipeline.status()["running"] is True


# ======================================================================
# Optional collaborators
# ======================================================================
def test_everything_optional_may_be_absent(
    tuned: Config, index: Index, pipelines: Callable[..., EventPipeline]
) -> None:
    """No recorder, no alerts, no camera: the timeline is still marked.

    This is the "recording disabled, alerts off" build, and it must work without
    a single ``if`` at any call site.
    """
    motion = ScriptedMotion([*motion_frames(2), ENDED])
    pipeline = pipelines(
        tuned, index, alerts=None, recorder=None, motion=motion, detector=FakeDetector()
    )
    pipeline.start()

    pump(pipeline, motion, 3)
    wait_until(
        lambda: index.list_events() and index.list_events()[0].ended_at is not None,
        message="the event never opened and closed",
    )

    event = only_event(index)
    assert event.segment_id is None
    assert event.thumbnail is None
    assert event.type == "motion"
    assert pipeline.status()["errors"] == 0


def test_a_broken_recorder_does_not_break_the_event(
    tuned: Config, index: Index, pipelines: Callable[..., EventPipeline]
) -> None:
    """A collaborator that raises on attribute access costs the segment link only."""
    motion = ScriptedMotion(motion_frames(1))
    pipeline = pipelines(
        tuned, index, recorder=FakeRecorder(raises=True), motion=motion, detector=FakeDetector()
    )
    pipeline.start()

    pump(pipeline, motion, 1)
    wait_until(lambda: index.list_events(), message="no event was opened")
    assert only_event(index).segment_id is None


def test_a_recorder_between_segments_links_nothing(
    tuned: Config, index: Index, pipelines: Callable[..., EventPipeline]
) -> None:
    """``current_segment_id`` is ``None`` while ffmpeg rotates; that is not an error."""
    motion = ScriptedMotion(motion_frames(1))
    pipeline = pipelines(
        tuned, index, recorder=FakeRecorder(segment_id=None), motion=motion,
        detector=FakeDetector(),
    )
    pipeline.start()

    pump(pipeline, motion, 1)
    wait_until(lambda: index.list_events(), message="no event was opened")
    assert only_event(index).segment_id is None


def test_a_failing_snapshot_still_leaves_a_usable_event(
    tuned: Config, index: Index, pipelines: Callable[..., EventPipeline]
) -> None:
    """An event without a picture is still a useful event."""
    motion = ScriptedMotion(motion_frames(1))
    pipeline = pipelines(tuned, index, motion=motion, detector=FakeDetector())
    pipeline.attach_camera(FakeCamera(snapshot=None))
    pipeline.start()

    pump(pipeline, motion, 1)
    wait_until(lambda: index.list_events(), message="no event was opened")
    assert only_event(index).thumbnail is None
    assert list(Path(tuned.recording.thumbnail_directory).iterdir()) == []


def test_attach_camera_accepts_none(
    tuned: Config, index: Index, pipelines: Callable[..., EventPipeline]
) -> None:
    """Detaching is legal: a camera may be replaced while the pipeline runs."""
    motion = ScriptedMotion(motion_frames(1))
    pipeline = pipelines(tuned, index, motion=motion, detector=FakeDetector())
    pipeline.attach_camera(FakeCamera())
    pipeline.attach_camera(None)
    pipeline.start()

    pump(pipeline, motion, 1)
    wait_until(lambda: index.list_events(), message="no event was opened")
    assert only_event(index).thumbnail is None
    assert pipeline.status()["running"] is True


# ======================================================================
# Thread lifecycle
# ======================================================================
def test_start_and_stop_leave_no_threads_behind(
    tuned: Config, index: Index, pipelines: Callable[..., EventPipeline]
) -> None:
    """A leaked worker would keep a stopped camera's detector alive forever."""
    before = set(threading.enumerate())
    pipeline = pipelines(tuned, index, motion=ScriptedMotion(), detector=FakeDetector())

    pipeline.start()
    assert pipeline.status()["running"] is True
    workers = [t for t in threading.enumerate() if t.name == "pisentry-events"]
    assert len(workers) == 1
    assert workers[0].daemon is True, "a stuck worker must not block interpreter exit"

    pipeline.stop()

    wait_until(
        lambda: set(threading.enumerate()) <= before,
        message="the analysis thread outlived stop()",
    )
    assert pipeline.status()["running"] is False


def test_stop_is_idempotent_and_so_is_start(
    tuned: Config, index: Index, pipelines: Callable[..., EventPipeline]
) -> None:
    """``AppContext.stop`` is best-effort and may run twice; so may a restart."""
    detector = FakeDetector()
    pipeline = pipelines(tuned, index, motion=ScriptedMotion(), detector=detector)

    pipeline.stop()  # never started
    pipeline.start()
    pipeline.start()  # must not spawn a second worker
    assert len([t for t in threading.enumerate() if t.name == "pisentry-events"]) == 1

    pipeline.stop()
    pipeline.stop()
    assert detector.closed is True
    assert pipeline.status()["running"] is False
    assert [t for t in threading.enumerate() if t.name == "pisentry-events"] == []


def test_stop_survives_a_detector_that_raises_on_close(
    tuned: Config, index: Index, pipelines: Callable[..., EventPipeline]
) -> None:
    """Shutdown is best-effort all the way down."""

    class RudeDetector(FakeDetector):
        def close(self) -> None:
            raise RuntimeError("close failed")

    pipeline = pipelines(tuned, index, motion=ScriptedMotion(), detector=RudeDetector())
    pipeline.start()
    pipeline.stop()
    assert pipeline.status()["running"] is False


# ======================================================================
# status()
# ======================================================================
def test_status_reports_honestly(
    tuned: Config, index: Index, segment: int, pipelines: Callable[..., EventPipeline]
) -> None:
    """``/api/status`` is how an operator sees the pipeline struggling.

    Every counter it exposes has to be real: a pipeline that dropped half its
    frames and reports ``frames_dropped: 0`` is worse than no status at all.
    """
    motion = ScriptedMotion(motion_frames(2))
    pipeline = pipelines(
        tuned,
        index,
        recorder=FakeRecorder(segment_id=segment),
        motion=motion,
        detector=FakeDetector(available=True),
    )

    idle = pipeline.status()
    assert idle["running"] is False
    assert idle["motion_enabled"] is True
    assert idle["analysis_fps"] == ANALYSIS_FPS
    assert idle["open_event_id"] is None
    assert idle["open_event_type"] is None
    assert idle["human_detection"]["available"] is True
    assert set(idle) >= {
        "frames_received",
        "frames_analysed",
        "frames_dropped",
        "frames_rate_limited",
        "frames_invalid",
        "errors",
        "warmed_up",
        "motion_active",
        "changed_fraction",
        "regions",
        "events_opened",
        "events_promoted",
        "last_event_at",
    }

    pipeline.start()
    pump(pipeline, motion, 2)
    wait_until(lambda: pipeline.status()["events_opened"] == 1, message="no event was opened")
    wait_until(lambda: motion.calls == 2, message="not every frame was analysed")

    live = pipeline.status()
    assert live["running"] is True
    assert live["frames_received"] == 2
    assert live["frames_analysed"] == 2
    assert live["motion_active"] is True
    assert live["changed_fraction"] == pytest.approx(CHANGED_FRACTION)
    assert live["regions"] == [list(REGIONS[0])]
    assert live["open_event_id"] == only_event(index).id
    assert live["open_event_type"] == "motion"
    assert live["last_event_at"] == pytest.approx(BASE_TS)


def test_status_never_raises_before_any_frame(
    tuned: Config, index: Index, pipelines: Callable[..., EventPipeline]
) -> None:
    """The dashboard polls status from the first second the process is up."""
    pipeline = pipelines(tuned, index, motion=ScriptedMotion(), detector=FakeDetector())

    status = pipeline.status()
    assert status["changed_fraction"] == 0.0
    assert status["regions"] == []
    assert status["motion_active"] is False
    assert status["warmed_up"] is True  # the scripted stand-in reports warm
    assert status["human_detection"]["available"] is False
