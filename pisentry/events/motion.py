"""Frame-differencing motion detection on the lores luma plane.

Why it is written this way:

* **Pure and synchronous.** :meth:`MotionDetector.update` takes a frame and
  returns a verdict. No threads, no clock reads, no disk. Everything that could
  stall the capture path lives in :mod:`pisentry.events.pipeline` instead, and
  this class is testable with a handful of numpy arrays.
* **Running-average background, not "previous frame".** Comparing against the
  previous frame only sees fast movement and misses someone walking slowly;
  comparing against a fixed reference drifts out of date the moment a cloud
  passes. An exponential moving average splits the difference: gradual light
  changes are absorbed into the background within a few seconds, while anything
  moving faster than the EMA time constant stands out.
* **numpy only.** OpenCV is a large dependency and a long build on a Pi. Every
  step here is a whole-array operation; there is no per-pixel Python anywhere.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from pisentry.camera.base import AnalysisFrame
    from pisentry.config import MotionConfig

#: Pixels are averaged down to at most this width before differencing. A 640px
#: lores frame becomes 320px, which cuts the work per frame by 4x and, because
#: the reduction is a box mean rather than a subsample, also averages away most
#: of the sensor noise that otherwise trips the threshold at night.
DEFAULT_MAX_ANALYSIS_WIDTH = 320

#: Block edge (in downscaled pixels) used to turn the changed-pixel mask into
#: bounding boxes. Coarse on purpose: the boxes are for a human looking at a
#: thumbnail, not for tracking.
DEFAULT_BLOCK_SIZE = 16

#: A block counts as "moving" once this fraction of its pixels changed. Keeps
#: isolated noise speckles from growing a box around themselves.
DEFAULT_BLOCK_FILL = 0.12

#: Background adaptation per analysed frame. At the default 5 analysis fps this
#: is a ~5 s time constant: slow enough that a person crossing the frame stays
#: visible, fast enough that dusk does not read as permanent motion.
DEFAULT_BACKGROUND_ALPHA = 0.04

#: Changed pixels adapt at ``alpha * this`` so an object that stops moving is
#: absorbed slowly instead of instantly. Without it, someone standing still for
#: two seconds would vanish and then "reappear" as new motion when they move on.
DEFAULT_MOTION_ALPHA_SCALE = 0.05

#: Frames the background is allowed to settle before any event may open. The
#: first frames after a camera start are dominated by auto-exposure and
#: auto-white-balance settling, which would otherwise open an event instantly.
DEFAULT_WARMUP_FRAMES = 8

#: Adaptation rate used *during* warm-up so the background locks on quickly.
_WARMUP_ALPHA = 0.5


@dataclass(frozen=True)
class MotionResult:
    """The verdict for one analysed frame."""

    #: Debounced state: an event is currently open.
    motion: bool
    #: Fraction of non-excluded pixels that differ from the background.
    changed_fraction: float
    #: Bounding boxes ``(x, y, w, h)`` in *source frame* pixels. May be empty.
    regions: list[tuple[int, int, int, int]] = field(default_factory=list)
    #: This frame opened an event (rising edge, after debounce).
    started: bool = False
    #: This frame closed an event (falling edge, after cooldown).
    ended: bool = False


class MotionDetector:
    """Debounced frame-differencing motion detector.

    The knobs come from :class:`~pisentry.config.MotionConfig`; the constructor
    keywords are implementation details that tests (and a future auto-tuner)
    can override without touching the user-facing config schema.
    """

    def __init__(
        self,
        config: MotionConfig,
        *,
        warmup_frames: int = DEFAULT_WARMUP_FRAMES,
        background_alpha: float = DEFAULT_BACKGROUND_ALPHA,
        motion_alpha_scale: float = DEFAULT_MOTION_ALPHA_SCALE,
        max_analysis_width: int = DEFAULT_MAX_ANALYSIS_WIDTH,
        block_size: int = DEFAULT_BLOCK_SIZE,
        block_fill: float = DEFAULT_BLOCK_FILL,
        max_regions: int = 8,
    ) -> None:
        self.config = config
        self.warmup_frames = max(1, int(warmup_frames))
        self.background_alpha = float(background_alpha)
        self.motion_alpha_scale = float(motion_alpha_scale)
        self.max_analysis_width = max(16, int(max_analysis_width))
        self.block_size = max(2, int(block_size))
        self.block_fill = float(block_fill)
        self.max_regions = max(1, int(max_regions))

        # -- state (all reset together so reset() is the single source of truth)
        self._background: np.ndarray | None = None
        self._keep_mask: np.ndarray | None = None
        self._keep_count: int = 0
        self._stride: int = 1
        self._source_size: tuple[int, int] = (0, 0)
        self._frames_seen: int = 0
        self._consecutive: int = 0
        self._in_event: bool = False
        self._last_trigger_ts: float = 0.0
        self._last_changed_fraction: float = 0.0
        self.reset()

    # -- introspection ----------------------------------------------------
    @property
    def in_event(self) -> bool:
        """True while a debounced motion event is open."""
        return self._in_event

    @property
    def warmed_up(self) -> bool:
        """True once the background has seen enough frames to be trusted."""
        return self._frames_seen >= self.warmup_frames

    @property
    def frames_seen(self) -> int:
        return self._frames_seen

    @property
    def last_changed_fraction(self) -> float:
        return self._last_changed_fraction

    def reset(self) -> None:
        """Forget the background and any open event.

        Called after a gap in the frame stream: whatever the scene looked like
        before the camera stalled is no longer a fair reference, and re-warming
        is cheaper than a burst of false positives.
        """
        self._background = None
        self._keep_mask = None
        self._keep_count = 0
        self._stride = 1
        self._source_size = (0, 0)
        self._frames_seen = 0
        self._consecutive = 0
        self._in_event = False
        self._last_trigger_ts = 0.0
        self._last_changed_fraction = 0.0

    # -- main entry point -------------------------------------------------
    def update(self, frame: AnalysisFrame) -> MotionResult:
        """Fold one frame into the background and return the verdict.

        Never raises for a plausible frame: an unusable frame (empty, or a
        different geometry) restarts the background instead of propagating an
        error into the analysis thread.
        """
        small = self._downscale(self._luma(frame))
        timestamp = float(frame.timestamp)

        if small.size == 0:
            # Degenerate frame; keep whatever state we had and report nothing.
            return MotionResult(motion=self._in_event, changed_fraction=0.0)

        if self._background is None or self._background.shape != small.shape:
            # First frame, or the camera was reconfigured mid-run. Re-seeding
            # clears any open event, so report the falling edge here -- otherwise
            # the caller keeps an event open until its watchdog expires and the
            # recorded ended_at is seconds late.
            was_in_event = self._in_event
            self._begin(small)
            self._frames_seen = 1
            self._last_changed_fraction = 0.0
            return MotionResult(motion=False, changed_fraction=0.0, ended=was_in_event)

        self._frames_seen += 1
        background = self._background

        # Absolute luma delta against the running average.
        diff = np.abs(small - background)
        mask = diff >= float(self.config.pixel_threshold)
        if self._keep_mask is not None:
            mask &= self._keep_mask

        changed = int(np.count_nonzero(mask))
        fraction = changed / self._keep_count if self._keep_count else 0.0
        self._last_changed_fraction = fraction

        self._adapt(small, background, mask)

        # -- debounce / cooldown state machine -----------------------------
        # Warm-up frames can never trigger, which also keeps ``_consecutive``
        # pinned at zero until the background is trustworthy.
        triggered = self.warmed_up and fraction >= float(self.config.min_area_fraction)
        started = False
        ended = False

        if triggered:
            self._consecutive += 1
            self._last_trigger_ts = timestamp
            if not self._in_event and self._consecutive >= int(self.config.consecutive_frames):
                self._in_event = True
                started = True
        else:
            self._consecutive = 0
            if self._in_event:
                quiet = max(0.0, timestamp - self._last_trigger_ts)
                if quiet >= float(self.config.cooldown_seconds):
                    self._in_event = False
                    ended = True

        regions = self._regions(mask) if (triggered or started) else []
        return MotionResult(
            motion=self._in_event,
            changed_fraction=fraction,
            regions=regions,
            started=started,
            ended=ended,
        )

    # -- internals --------------------------------------------------------
    @staticmethod
    def _luma(frame: AnalysisFrame) -> np.ndarray:
        """Extract the 2-D luma plane, tolerating the shapes cameras really send.

        picamera2's ``lores`` YUV420 buffer arrives as ``(h * 3 // 2, w)``: the
        luma plane is the first ``h`` rows and the chroma planes follow. Some
        backends hand over a 3-channel array instead. Both are accepted so a
        backend swap cannot take detection down.
        """
        data = np.asarray(frame.data)
        if data.ndim == 3:
            data = data[..., 0]
        height = int(frame.height) or data.shape[0]
        width = int(frame.width) or data.shape[1]
        return data[: min(height, data.shape[0]), : min(width, data.shape[1])]

    def _downscale(self, luma: np.ndarray) -> np.ndarray:
        """Box-average down to ``max_analysis_width`` and promote to float32.

        The reshape/mean pair is a single vectorised pass; the crop to a whole
        multiple of the stride costs at most ``stride - 1`` rows and columns.
        """
        if luma.ndim != 2 or luma.size == 0:
            return np.zeros((0, 0), dtype=np.float32)
        height, width = luma.shape
        stride = max(1, math.ceil(width / self.max_analysis_width))
        self._stride = stride
        self._source_size = (width, height)
        if stride == 1:
            return luma.astype(np.float32)
        rows = height // stride
        cols = width // stride
        if rows == 0 or cols == 0:
            return luma.astype(np.float32)
        cropped = luma[: rows * stride, : cols * stride]
        return cropped.reshape(rows, stride, cols, stride).mean(axis=(1, 3), dtype=np.float32)

    def _begin(self, small: np.ndarray) -> None:
        """Seed the background and rebuild the exclusion mask for this geometry."""
        self._background = small.astype(np.float32, copy=True)
        self._keep_mask = self._build_keep_mask(small.shape)
        if self._keep_mask is None:
            self._keep_count = int(small.size)
        else:
            self._keep_count = int(np.count_nonzero(self._keep_mask))
        self._consecutive = 0
        self._in_event = False

    def _build_keep_mask(self, shape: tuple[int, ...]) -> np.ndarray | None:
        """Turn ``exclude_zones`` fractions into a boolean keep mask.

        Returns ``None`` when nothing is excluded so the hot path can skip the
        extra ``&=`` entirely.
        """
        zones = list(self.config.exclude_zones or ())
        if not zones:
            return None
        rows, cols = int(shape[0]), int(shape[1])
        keep = np.ones((rows, cols), dtype=bool)
        for zone in zones:
            try:
                zx, zy, zw, zh = (float(v) for v in zone)
            except (TypeError, ValueError):  # pragma: no cover - defensive
                continue
            x0 = int(math.floor(max(0.0, zx) * cols))
            y0 = int(math.floor(max(0.0, zy) * rows))
            x1 = int(math.ceil(min(1.0, zx + zw) * cols))
            y1 = int(math.ceil(min(1.0, zy + zh) * rows))
            if x1 > x0 and y1 > y0:
                keep[y0:y1, x0:x1] = False
        return keep

    def _adapt(self, small: np.ndarray, background: np.ndarray, mask: np.ndarray) -> None:
        """Fold the new frame into the background in place.

        Two rates: unchanged pixels track the scene quickly (so light drift is
        absorbed), changed pixels track it very slowly (so a moving subject is
        not written into its own reference).
        """
        if not self.warmed_up:
            background += _WARMUP_ALPHA * (small - background)
            return
        alpha = np.where(
            mask,
            np.float32(self.background_alpha * self.motion_alpha_scale),
            np.float32(self.background_alpha),
        )
        background += alpha * (small - background)

    def _regions(self, mask: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Bounding boxes for the changed area, in source-frame pixels.

        The mask is reduced to a coarse block grid (a few hundred cells), then
        8-connected components are grouped with a flood fill over that grid.
        The Python loop is over *blocks*, never pixels, so it stays negligible.
        """
        block = self.block_size
        rows, cols = mask.shape
        brows = max(1, math.ceil(rows / block))
        bcols = max(1, math.ceil(cols / block))
        padded = np.zeros((brows * block, bcols * block), dtype=np.uint8)
        padded[:rows, :cols] = mask
        counts = padded.reshape(brows, block, bcols, block).sum(axis=(1, 3))
        threshold = max(1, int(self.block_fill * block * block))
        active = counts >= threshold
        if not active.any():
            return []

        seen = np.zeros_like(active)
        boxes: list[tuple[int, int, int, int, int]] = []  # (area, x, y, w, h)
        stride = self._stride
        src_w, src_h = self._source_size
        for start_r in range(brows):
            for start_c in range(bcols):
                if not active[start_r, start_c] or seen[start_r, start_c]:
                    continue
                seen[start_r, start_c] = True
                stack = [(start_r, start_c)]
                r0 = r1 = start_r
                c0 = c1 = start_c
                cells = 0
                while stack:
                    r, c = stack.pop()
                    cells += 1
                    r0, r1 = min(r0, r), max(r1, r)
                    c0, c1 = min(c0, c), max(c1, c)
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < brows and 0 <= nc < bcols:
                                if active[nr, nc] and not seen[nr, nc]:
                                    seen[nr, nc] = True
                                    stack.append((nr, nc))
                x = c0 * block * stride
                y = r0 * block * stride
                w = (c1 - c0 + 1) * block * stride
                h = (r1 - r0 + 1) * block * stride
                if src_w:
                    x = min(x, src_w - 1)
                    w = min(w, src_w - x)
                if src_h:
                    y = min(y, src_h - 1)
                    h = min(h, src_h - y)
                boxes.append((cells, int(x), int(y), int(w), int(h)))

        boxes.sort(key=lambda item: item[0], reverse=True)
        return [(x, y, w, h) for _, x, y, w, h in boxes[: self.max_regions]]
