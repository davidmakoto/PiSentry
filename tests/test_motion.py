"""Tests for :mod:`pisentry.events.motion`.

:class:`MotionDetector` is the one component in the pipeline that is pure and
synchronous, so it is tested the way it is written: synthetic ``uint8`` luma
arrays in, a :class:`MotionResult` out, with time supplied entirely through the
frame timestamps. Nothing here sleeps, touches a clock or starts a thread --
every debounce and cooldown assertion is driven by the numbers on the frames.

The scenes are deliberately noise-free. A false negative in a clean scene is a
bug in the detector; tuning against sensor noise is the operator's job (see the
``min_area_fraction`` note in ``config.example.yaml``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pisentry.camera.base import AnalysisFrame
from pisentry.config import MotionConfig
from pisentry.events.motion import DEFAULT_BLOCK_SIZE, MotionDetector, MotionResult

#: Matches ``camera.lores_size`` in the shared ``config`` fixture. At 320 wide
#: the detector's downscale is a no-op (stride 1), so region coordinates come
#: back in source pixels one-to-one and the assertions can be exact.
WIDTH, HEIGHT = 320, 240
PIXELS = WIDTH * HEIGHT

#: Background luma of an untroubled scene, and the luma of the intruder. The gap
#: is far above the default ``pixel_threshold`` of 25 so the tests never hinge on
#: a borderline pixel.
BACKGROUND_LEVEL = 100
OBJECT_LEVEL = 220

#: Analysis frame spacing, i.e. ``1 / analysis_fps`` at the default 5 fps.
FRAME_INTERVAL = 0.2


# ======================================================================
# Frame helpers
# ======================================================================
def scene(level: int = BACKGROUND_LEVEL) -> np.ndarray:
    """A flat, featureless luma plane."""
    return np.full((HEIGHT, WIDTH), level, dtype=np.uint8)


def with_block(
    image: np.ndarray, x: int, y: int, w: int, h: int, level: int = OBJECT_LEVEL
) -> np.ndarray:
    """Copy of ``image`` with a bright rectangle painted into it."""
    out = image.copy()
    out[y : y + h, x : x + w] = level
    return out


def make_frame(image: np.ndarray, timestamp: float, sequence: int = 0) -> AnalysisFrame:
    """Wrap a luma array the way a camera backend would."""
    return AnalysisFrame(
        data=image,
        timestamp=timestamp,
        width=WIDTH,
        height=HEIGHT,
        sequence=sequence,
    )


class Clock:
    """Monotonic frame timestamps. The only source of time in this module."""

    def __init__(self, start: float = 1_700_000_000.0, step: float = FRAME_INTERVAL) -> None:
        self.now = start
        self.step = step
        self.sequence = 0

    def tick(self) -> float:
        value = self.now
        self.now += self.step
        self.sequence += 1
        return value


def feed(
    detector: MotionDetector, clock: Clock, image: np.ndarray, count: int = 1
) -> list[MotionResult]:
    """Push ``count`` copies of one image through the detector."""
    return [
        detector.update(make_frame(image, clock.tick(), clock.sequence)) for _ in range(count)
    ]


def warm_up(detector: MotionDetector, clock: Clock, count: int = 12) -> None:
    """Settle the background on an empty scene so events may open."""
    feed(detector, clock, scene(), count)
    assert detector.warmed_up, "the detector should be warm after the warm-up frames"


def build(**overrides: Any) -> MotionDetector:
    """A detector with a single-frame debounce unless a test asks otherwise."""
    settings: dict[str, Any] = {"consecutive_frames": 1, "cooldown_seconds": 2.0}
    settings.update(overrides)
    return MotionDetector(MotionConfig(**settings))


@pytest.fixture
def clock() -> Clock:
    return Clock()


# ======================================================================
# Quiet scenes and warm-up
# ======================================================================
def test_static_scene_never_triggers(clock: Clock) -> None:
    """The base case: an empty room must produce no events and no marks."""
    detector = build()
    results = feed(detector, clock, scene(), count=40)

    assert not any(r.motion for r in results)
    assert not any(r.started for r in results)
    assert not any(r.ended for r in results)
    assert all(r.changed_fraction == 0.0 for r in results)
    assert all(r.regions == [] for r in results)
    assert detector.in_event is False


def test_first_frame_only_seeds_the_background(clock: Clock) -> None:
    """There is nothing to difference against yet, so the verdict is empty."""
    detector = build()
    result = detector.update(make_frame(scene(), clock.tick()))

    assert result == MotionResult(motion=False, changed_fraction=0.0)
    assert detector.frames_seen == 1
    assert detector.warmed_up is False


def test_warmup_frames_never_open_an_event(clock: Clock) -> None:
    """Auto-exposure settles over the first frames; that must not read as motion.

    The frames below change by ~12% of the image -- fifteen times the trigger
    threshold -- and are still refused because the background is not trusted yet.
    """
    detector = MotionDetector(MotionConfig(consecutive_frames=1), warmup_frames=8)
    detector.update(make_frame(scene(), clock.tick()))

    intruder = with_block(scene(), 100, 60, 96, 96)
    results = feed(detector, clock, intruder, count=6)

    assert results[0].changed_fraction > 0.1, "the scene really did change"
    assert not any(r.started for r in results)
    assert not any(r.motion for r in results)
    assert detector.warmed_up is False, "six frames is short of the eight-frame warm-up"


# ======================================================================
# Opening and closing an event
# ======================================================================
def test_moving_object_starts_and_ends_exactly_once(clock: Clock) -> None:
    """One intrusion is one event: a single rising edge and a single falling one.

    A detector that re-fires ``started`` while the subject is still in frame
    would spam the index (and the operator's phone) with duplicate events, so
    the counts are asserted rather than just the flags.
    """
    detector = build(cooldown_seconds=2.0)
    warm_up(detector, clock)

    moving = [
        detector.update(make_frame(with_block(scene(), 96 + step * 8, 60, 64, 48), clock.tick()))
        for step in range(8)
    ]
    quiet = feed(detector, clock, scene(), count=20)
    results = moving + quiet

    assert sum(r.started for r in results) == 1
    assert sum(r.ended for r in results) == 1
    assert moving[0].started is True, "a one-frame debounce opens on the first frame"
    assert all(r.motion for r in moving)
    assert detector.in_event is False, "the event closed again"
    # The falling edge belongs to a frame that is itself quiet.
    ending = next(r for r in quiet if r.ended)
    assert ending.motion is False
    assert ending.changed_fraction == 0.0


def test_consecutive_frames_delays_the_open(clock: Clock) -> None:
    """``consecutive_frames`` is a real debounce, not a rounding detail.

    A bird crossing one frame should not open an event; three frames of change
    in a row should. The single-frame case is asserted alongside so the test
    fails if the knob silently stops being read.
    """
    detector = build(consecutive_frames=3)
    warm_up(detector, clock)

    results = [
        detector.update(make_frame(with_block(scene(), 96 + step * 4, 60, 64, 48), clock.tick()))
        for step in range(4)
    ]

    assert [r.started for r in results] == [False, False, True, False]
    assert [r.motion for r in results] == [False, False, True, True]
    assert results[0].changed_fraction > 0.008, "the frames were triggering all along"


def test_a_broken_debounce_run_restarts_the_count(clock: Clock) -> None:
    """Two triggers, a quiet frame, then two more must not add up to three."""
    detector = build(consecutive_frames=3)
    warm_up(detector, clock)

    started: list[bool] = []
    for image in (
        with_block(scene(), 96, 60, 64, 48),
        with_block(scene(), 104, 60, 64, 48),
        scene(),
        with_block(scene(), 112, 60, 64, 48),
        with_block(scene(), 120, 60, 64, 48),
    ):
        started.append(detector.update(make_frame(image, clock.tick())).started)

    assert started == [False, False, False, False, False]
    assert detector.in_event is False


def test_cooldown_seconds_keeps_the_event_open_then_closes_it(clock: Clock) -> None:
    """The event survives a lull shorter than the cooldown and closes after it.

    Cooldown is measured off the frame timestamps, so a slow analysis loop
    cannot make an event linger for the wrong number of *seconds*.
    """
    detector = build(cooldown_seconds=2.0)
    warm_up(detector, clock)
    assert detector.update(make_frame(with_block(scene(), 96, 60, 64, 48), clock.tick())).started

    # Nine quiet frames at 0.2 s apart is 1.8 s since the last triggering one.
    early = feed(detector, clock, scene(), count=9)
    assert not any(r.ended for r in early), "1.8s is inside the 2.0s cooldown"
    assert detector.in_event is True

    closing = detector.update(make_frame(scene(), clock.tick()))
    assert closing.ended is True
    assert closing.motion is False
    assert detector.in_event is False


def test_cooldown_follows_the_timestamps_not_the_frame_count(clock: Clock) -> None:
    """One quiet frame is enough when it arrives a long time later."""
    detector = build(cooldown_seconds=5.0)
    warm_up(detector, clock)
    assert detector.update(make_frame(with_block(scene(), 96, 60, 64, 48), clock.tick())).started

    late = detector.update(make_frame(scene(), clock.now + 60.0))
    assert late.ended is True
    assert detector.in_event is False


# ======================================================================
# Exclusion zones
# ======================================================================
def test_exclude_zone_suppresses_motion_inside_it(clock: Clock) -> None:
    """A masked road must not trigger while the doorway beside it still does.

    Zones are *fractions* of the frame, so this also pins the fraction-to-pixel
    conversion: ``(0, 0, 0.5, 1.0)`` is the left half at any resolution.
    """
    detector = build(exclude_zones=[(0.0, 0.0, 0.5, 1.0)])
    warm_up(detector, clock)

    inside = detector.update(make_frame(with_block(scene(), 20, 60, 64, 48), clock.tick()))
    assert inside.changed_fraction == 0.0
    assert inside.started is False
    assert inside.motion is False

    outside = detector.update(make_frame(with_block(scene(), 200, 60, 64, 48), clock.tick()))
    assert outside.started is True
    assert outside.motion is True
    # The denominator is the *kept* area, so the same object reads twice as big.
    assert outside.changed_fraction == pytest.approx(64 * 48 / (PIXELS / 2), rel=0.05)


def test_object_straddling_a_zone_counts_only_its_visible_part(clock: Clock) -> None:
    """Half in, half out: the excluded pixels are removed from the numerator."""
    detector = build(exclude_zones=[(0.0, 0.0, 0.5, 1.0)])
    warm_up(detector, clock)

    # 128 px wide, centred on the x = 160 boundary: 64 px of it are masked away.
    result = detector.update(make_frame(with_block(scene(), 96, 60, 128, 48), clock.tick()))
    assert result.changed_fraction == pytest.approx(64 * 48 / (PIXELS / 2), rel=0.05)


def test_multiple_zones_can_mask_the_whole_frame(clock: Clock) -> None:
    """Two zones covering everything make the detector permanently quiet."""
    detector = build(exclude_zones=[(0.0, 0.0, 0.5, 1.0), (0.5, 0.0, 0.5, 1.0)])
    warm_up(detector, clock)

    results = feed(detector, clock, with_block(scene(), 100, 60, 96, 96), count=5)
    assert all(r.changed_fraction == 0.0 for r in results)
    assert not any(r.started for r in results)


# ======================================================================
# The decaying background
# ======================================================================
def test_gradual_brightness_ramp_does_not_trigger(clock: Clock) -> None:
    """Dusk is not an intruder.

    This is the entire reason the background is an exponential moving average
    rather than a fixed reference frame: a scene brightening steadily by half a
    level per frame (100 -> 140 over 80 frames, i.e. ~16 s at 5 fps) is absorbed
    faster than it accumulates, so nothing ever crosses the pixel threshold.
    """
    detector = build()
    clock_start = clock.now
    results = [
        detector.update(make_frame(scene(BACKGROUND_LEVEL + i // 2), clock.tick()))
        for i in range(80)
    ]

    assert not any(r.started for r in results)
    assert max(r.changed_fraction for r in results) == 0.0
    assert clock.now - clock_start == pytest.approx(16.0), "the ramp really was gradual"


def test_a_sudden_brightness_step_does_trigger(clock: Clock) -> None:
    """The counterpart to the ramp: a light switch is a change, and is reported.

    Without this, the ramp test above would pass just as happily against a
    detector that never triggers at all.
    """
    detector = build()
    warm_up(detector, clock)

    result = detector.update(make_frame(scene(BACKGROUND_LEVEL + 60), clock.tick()))
    assert result.started is True
    assert result.changed_fraction == pytest.approx(1.0)


def test_a_stationary_object_is_absorbed_only_slowly(clock: Clock) -> None:
    """Someone standing still must not vanish and then "arrive" again.

    Changed pixels adapt at 5% of the normal rate, so a subject who stops moving
    keeps the event open for many seconds rather than being written into the
    reference within one cooldown.
    """
    detector = build(cooldown_seconds=2.0)
    warm_up(detector, clock)

    still = with_block(scene(), 96, 60, 64, 48)
    results = feed(detector, clock, still, count=50)  # 10 s of standing around

    assert sum(r.started for r in results) == 1
    assert not any(r.ended for r in results)
    assert detector.in_event is True


# ======================================================================
# Reported measurements
# ======================================================================
@pytest.mark.parametrize(
    ("width", "height"),
    [(32, 32), (64, 48), (96, 96), (160, 120)],
)
def test_changed_fraction_tracks_the_object_size(clock: Clock, width: int, height: int) -> None:
    """``changed_fraction`` is a real area fraction, not an arbitrary score.

    The operator tunes ``min_area_fraction`` against this number, so it has to
    mean what the config comment says it means.
    """
    detector = build()
    warm_up(detector, clock)

    result = detector.update(make_frame(with_block(scene(), 64, 48, width, height), clock.tick()))
    assert result.changed_fraction == pytest.approx(width * height / PIXELS, rel=0.05)
    assert detector.last_changed_fraction == result.changed_fraction


def test_changed_fraction_grows_with_the_object(clock: Clock) -> None:
    """Two objects, one bigger: the bigger one must report the bigger fraction."""
    detector = build()
    warm_up(detector, clock)

    small = detector.update(make_frame(with_block(scene(), 64, 48, 32, 32), clock.tick()))
    detector.reset()
    warm_up(detector, clock)
    large = detector.update(make_frame(with_block(scene(), 64, 48, 96, 96), clock.tick()))

    assert large.changed_fraction > small.changed_fraction


def test_regions_bound_the_moving_object(clock: Clock) -> None:
    """The box has to actually contain the subject, to within one block.

    Regions are quantised to a 16 px block grid on purpose (they illustrate a
    thumbnail, they do not track), so the assertion allows exactly that slack in
    each direction and nothing more.
    """
    detector = build()
    warm_up(detector, clock)
    x, y, w, h = 100, 60, 64, 48

    result = detector.update(make_frame(with_block(scene(), x, y, w, h), clock.tick()))

    assert len(result.regions) == 1
    box_x, box_y, box_w, box_h = result.regions[0]
    block = DEFAULT_BLOCK_SIZE
    assert box_x <= x and box_x >= x - block
    assert box_y <= y and box_y >= y - block
    assert box_x + box_w >= x + w
    assert box_x + box_w <= x + w + block
    assert box_y + box_h >= y + h
    assert box_y + box_h <= y + h + block
    # Never outside the frame: the UI draws these straight onto the image.
    assert 0 <= box_x and box_x + box_w <= WIDTH
    assert 0 <= box_y and box_y + box_h <= HEIGHT


def test_two_separated_objects_produce_two_regions(clock: Clock) -> None:
    """Connected components, not one box around everything that moved."""
    detector = build()
    warm_up(detector, clock)

    image = with_block(with_block(scene(), 16, 32, 48, 48), 240, 150, 48, 48)
    result = detector.update(make_frame(image, clock.tick()))

    assert len(result.regions) == 2
    xs = sorted(box[0] for box in result.regions)
    assert xs[0] < 64 and xs[1] > 200


def test_quiet_frames_report_no_regions(clock: Clock) -> None:
    """Boxes are only meaningful on a frame that triggered."""
    detector = build()
    warm_up(detector, clock)
    assert detector.update(make_frame(with_block(scene(), 96, 60, 64, 48), clock.tick())).regions

    quiet = detector.update(make_frame(scene(), clock.tick()))
    assert quiet.motion is True, "still inside the cooldown"
    assert quiet.regions == []


# ======================================================================
# Frame shapes the real camera sends
# ======================================================================
def test_yuv420_buffer_uses_only_the_luma_rows(clock: Clock) -> None:
    """picamera2's lores buffer is ``(h * 3 // 2, w)``; chroma must be ignored.

    If the chroma planes leaked into the difference, every frame would show a
    large constant delta and the detector would either never settle or never
    trigger.
    """
    detector = build()
    buffer = np.full((HEIGHT * 3 // 2, WIDTH), 128, dtype=np.uint8)
    buffer[:HEIGHT] = BACKGROUND_LEVEL
    warm_up_frames = [make_frame(buffer, clock.tick()) for _ in range(12)]
    for frame in warm_up_frames:
        detector.update(frame)

    moved = buffer.copy()
    moved[60:108, 100:164] = OBJECT_LEVEL
    result = detector.update(make_frame(moved, clock.tick()))

    assert result.started is True
    assert result.changed_fraction == pytest.approx(64 * 48 / PIXELS, rel=0.05)


def test_three_channel_frame_is_accepted(clock: Clock) -> None:
    """Some backends hand over ``(h, w, 3)``; the first channel is the luma."""
    detector = build()
    rgb = np.repeat(scene()[:, :, np.newaxis], 3, axis=2)
    for _ in range(12):
        detector.update(make_frame(rgb, clock.tick()))

    moved = rgb.copy()
    moved[60:108, 100:164, :] = OBJECT_LEVEL
    assert detector.update(make_frame(moved, clock.tick())).started is True


def test_empty_frame_is_survivable(clock: Clock) -> None:
    """A degenerate frame reports nothing rather than raising into the worker."""
    detector = build()
    warm_up(detector, clock)

    result = detector.update(
        AnalysisFrame(data=np.zeros((0, 0), dtype=np.uint8), timestamp=clock.tick(),
                      width=0, height=0, sequence=99)
    )
    assert result.changed_fraction == 0.0
    assert result.started is False
    # The good frames that follow still work.
    assert detector.update(
        make_frame(with_block(scene(), 96, 60, 64, 48), clock.tick())
    ).started is True


def test_resized_stream_restarts_the_background(clock: Clock) -> None:
    """A mid-run reconfiguration re-seeds rather than differencing two geometries."""
    detector = build()
    warm_up(detector, clock)
    assert detector.frames_seen > 1

    smaller = np.full((120, 160), BACKGROUND_LEVEL, dtype=np.uint8)
    result = detector.update(
        AnalysisFrame(data=smaller, timestamp=clock.tick(), width=160, height=120, sequence=0)
    )
    assert result == MotionResult(motion=False, changed_fraction=0.0)
    assert detector.frames_seen == 1
    assert detector.warmed_up is False


def test_resizing_during_an_event_reports_the_falling_edge(clock: Clock) -> None:
    """Re-seeding clears an open event, so the caller must be told it ended.

    Without this the pipeline holds the event open until its watchdog fires and
    records an ``ended_at`` seconds later than the motion actually stopped.
    """
    detector = build()
    warm_up(detector, clock)
    opened = feed(detector, clock, with_block(scene(), 100, 60, 96, 96), count=3)
    assert opened[-1].motion is True

    smaller = np.full((120, 160), BACKGROUND_LEVEL, dtype=np.uint8)
    result = detector.update(
        AnalysisFrame(data=smaller, timestamp=clock.tick(), width=160, height=120, sequence=0)
    )
    assert result.ended is True
    assert result.motion is False


# ======================================================================
# reset()
# ======================================================================
def test_reset_returns_the_detector_to_warm_up(clock: Clock) -> None:
    """After a gap in the stream the old scene is not a fair reference.

    ``EventPipeline`` calls this when its watchdog fires, so the state it clears
    has to include the open event -- otherwise the pipeline and the detector
    would disagree about whether something is happening.
    """
    detector = build()
    warm_up(detector, clock)
    assert detector.update(make_frame(with_block(scene(), 96, 60, 64, 48), clock.tick())).started
    assert detector.in_event is True

    detector.reset()

    assert detector.in_event is False
    assert detector.warmed_up is False
    assert detector.frames_seen == 0
    assert detector.last_changed_fraction == 0.0

    # The very next frame seeds a new background instead of differencing.
    first = detector.update(make_frame(with_block(scene(), 96, 60, 64, 48), clock.tick()))
    assert first == MotionResult(motion=False, changed_fraction=0.0)
    assert detector.frames_seen == 1


def test_reset_is_idempotent_on_a_fresh_detector() -> None:
    """Constructing already calls it, so calling it again must be harmless."""
    detector = build()
    detector.reset()
    detector.reset()
    assert detector.frames_seen == 0
    assert detector.in_event is False
