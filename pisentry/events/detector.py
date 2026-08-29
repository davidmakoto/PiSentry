"""Optional TFLite person detection.

This whole module is a *secondary* feature: recording and streaming must keep
working when the model, the labels or the TFLite runtime are missing. So every
failure path here ends in "log one line, set ``available`` to ``False``, return
an empty list" -- never in an exception reaching the analysis thread.

Getting a model
---------------
Neither the runtime nor the model ships with PiSentry. On a Raspberry Pi::

    # 1. runtime (a few MB; the full tensorflow package is NOT needed)
    /opt/pisentry/venv/bin/pip install tflite-runtime

    # 2. model + labels: the standard COCO SSD MobileNet v1 (quantised)
    sudo mkdir -p /var/lib/pisentry/models && cd /var/lib/pisentry/models
    curl -fsSLO https://storage.googleapis.com/download.tensorflow.org/models/tflite/\
coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip
    unzip coco_ssd_mobilenet_v1_1.0_quant_2018_06_29.zip   # -> detect.tflite, labelmap.txt

That archive gives ``detect.tflite`` (300x300 uint8 input, ~4 MB, roughly
60-90 ms per frame on a Pi 4 CPU with two threads) and ``labelmap.txt``. Point
the config at them::

    events:
      human_detection:
        enabled: true
        model_path: /var/lib/pisentry/models/detect.tflite
        labels_path: /var/lib/pisentry/models/labelmap.txt

A slightly more accurate alternative, same output layout, also free to
download: ``https://github.com/google-coral/test_data/raw/master/\
ssd_mobilenet_v2_coco_quant_postprocess.tflite`` with
``https://raw.githubusercontent.com/google-coral/test_data/master/coco_labels.txt``.

Accuracy caveat: the analysis stream is the camera's *luma* plane, so the model
sees a greyscale image replicated across three channels. COCO SSD copes, but
expect a lower score than the same scene in colour -- hence a person threshold
that is worth tuning down (0.4-0.5) rather than up.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from pisentry.camera.base import AnalysisFrame
    from pisentry.config import HumanDetectionConfig

log = logging.getLogger(__name__)

#: Class index used when no labels file is available. Every COCO SSD TFLite
#: export in circulation puts "person" first in its label map.
DEFAULT_PERSON_CLASS_ID = 0

#: Consecutive ``invoke()`` failures before the detector switches itself off.
#: A model that fails once will almost certainly fail again, and burning Pi CPU
#: on a broken interpreter is worse than losing an optional feature.
_MAX_CONSECUTIVE_ERRORS = 3

#: Letterbox padding value. Mid-grey rather than black so the padding does not
#: read as a hard edge to the first convolution.
_PAD_VALUE = 114


@dataclass(frozen=True, slots=True)
class Detection:
    """One object the model is confident about."""

    label: str
    score: float
    #: ``(x, y, w, h)`` in source-frame pixels.
    box: tuple[int, int, int, int]


InterpreterFactory = Callable[[str, int], Any]


def _default_interpreter_factory(model_path: str, num_threads: int) -> Any:
    """Import a TFLite interpreter as late as possible.

    ``tflite_runtime`` is the small standalone wheel we recommend; full
    TensorFlow is accepted as a fallback because that is what a developer
    machine is likely to already have. Neither is a dependency of PiSentry.
    """
    try:
        from tflite_runtime.interpreter import Interpreter  # type: ignore[import-not-found]
    except ImportError:
        from tensorflow.lite import Interpreter  # type: ignore[import-not-found]
    return Interpreter(model_path=model_path, num_threads=num_threads)


class HumanDetector:
    """Person detection over a COCO SSD MobileNet-style TFLite model.

    Loading happens in the constructor so :attr:`available` is meaningful
    immediately (the pipeline reports it in ``/api/status``, and an operator who
    turned the feature on deserves to learn at startup that it did not take).
    Loading is also the only slow part; ``detect`` afterwards is bounded by
    ``config.max_fps``.
    """

    def __init__(
        self,
        config: HumanDetectionConfig,
        *,
        interpreter_factory: InterpreterFactory | None = None,
    ) -> None:
        self.config = config
        self._factory = interpreter_factory or _default_interpreter_factory
        self._lock = threading.Lock()
        self._interpreter: Any | None = None
        self._available = False
        self._unavailable_reason: str | None = None
        self._labels: dict[int, str] = {}
        self._person_ids: set[int] = {DEFAULT_PERSON_CLASS_ID}
        self._input_index = 0
        self._input_size = (0, 0)  # (width, height)
        self._input_dtype: Any = np.uint8
        self._input_quant: tuple[float, int] = (0.0, 0)
        self._output_roles: dict[str, int] = {}
        self._output_details: list[dict[str, Any]] = []
        self._min_interval = 1.0 / max(0.1, float(getattr(config, "max_fps", 1.0) or 1.0))
        self._last_invoke = 0.0
        self._invocations = 0
        self._throttled = 0
        self._errors = 0

        if not config.enabled:
            self._unavailable_reason = "disabled in config"
            return
        self._load()

    # -- introspection ----------------------------------------------------
    @property
    def available(self) -> bool:
        """True only when a model is loaded and has not failed repeatedly."""
        return self._available

    @property
    def unavailable_reason(self) -> str | None:
        return self._unavailable_reason

    def status(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.config.enabled),
            "available": self._available,
            "reason": self._unavailable_reason,
            "model_path": str(self.config.model_path) if self.config.model_path else None,
            "input_size": list(self._input_size),
            "invocations": self._invocations,
            "throttled": self._throttled,
            "errors": self._errors,
        }

    # -- loading ----------------------------------------------------------
    def _disable(self, reason: str, *, exc: BaseException | None = None) -> None:
        """Record why detection is off, exactly once, and stay off."""
        self._available = False
        self._interpreter = None
        if self._unavailable_reason == reason:
            return
        self._unavailable_reason = reason
        if exc is not None:
            log.warning("human detection disabled: %s (%s: %s)", reason, type(exc).__name__, exc)
        else:
            log.warning("human detection disabled: %s", reason)

    def _load(self) -> None:
        model_path = self.config.model_path
        if model_path is None:
            self._disable("no model_path configured")
            return
        model_path = Path(model_path)
        if not model_path.is_file():
            self._disable(f"model file not found: {model_path}")
            return
        try:
            interpreter = self._factory(str(model_path), int(self.config.num_threads))
            interpreter.allocate_tensors()
            inputs = interpreter.get_input_details()
            outputs = interpreter.get_output_details()
            self._configure(inputs, outputs)
        except ImportError as exc:
            self._disable("tflite runtime not installed (pip install tflite-runtime)", exc=exc)
            return
        except Exception as exc:  # noqa: BLE001 - any load failure degrades, never crashes
            self._disable(f"could not load {model_path}", exc=exc)
            return

        self._interpreter = interpreter
        self._labels = self._load_labels()
        self._person_ids = self._resolve_person_ids(self._labels)
        self._available = True
        self._unavailable_reason = None
        log.info(
            "human detection ready: %s (%dx%d, %s input, person class %s)",
            model_path.name,
            self._input_size[0],
            self._input_size[1],
            np.dtype(self._input_dtype).name,
            sorted(self._person_ids),
        )

    def _configure(self, inputs: list[dict[str, Any]], outputs: list[dict[str, Any]]) -> None:
        """Read geometry and tensor roles off the model instead of hardcoding.

        Exports differ: the input may be uint8, int8 or float32, and the four
        post-process outputs come out in at least two different orders. Both are
        discoverable from the tensor details, so we discover them.
        """
        detail = inputs[0]
        shape = [int(v) for v in detail["shape"]]
        if len(shape) != 4:
            raise ValueError(f"unexpected input shape {shape}, want [1, h, w, 3]")
        self._input_index = int(detail["index"])
        self._input_size = (shape[2], shape[1])
        self._input_dtype = detail["dtype"]
        self._input_quant = _quantization(detail)
        self._output_details = list(outputs)
        self._output_roles = _classify_outputs(outputs)

    def _load_labels(self) -> dict[int, str]:
        """Parse ``labelmap.txt``. Accepts both plain and ``"0  person"`` forms."""
        path = self.config.labels_path
        if path is None:
            return {}
        path = Path(path)
        if not path.is_file():
            log.warning("labels file not found: %s (falling back to class index)", path)
            return {}
        labels: dict[int, str] = {}
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as exc:  # pragma: no cover - defensive
            log.warning("could not read labels file %s: %s", path, exc)
            return {}
        for position, raw in enumerate(lines):
            text = raw.strip()
            if not text:
                continue
            head, _, tail = text.partition(" ")
            if tail and head.isdigit():
                labels[int(head)] = tail.strip()
            else:
                labels[position] = text
        return labels

    @staticmethod
    def _resolve_person_ids(labels: dict[int, str]) -> set[int]:
        """Find the "person" class id, tolerating label maps with a background row."""
        found = {index for index, name in labels.items() if name.strip().lower() == "person"}
        return found or {DEFAULT_PERSON_CLASS_ID}

    def close(self) -> None:
        """Release the interpreter. Idempotent; safe from any thread."""
        with self._lock:
            self._interpreter = None
            self._available = False
            if self._unavailable_reason is None:
                self._unavailable_reason = "closed"

    def reopen(self) -> None:
        """Reload after :meth:`close`, so a restarted pipeline detects again.

        ``EventPipeline.stop()`` closes the detector; without this, starting the
        same pipeline back up would silently degrade to motion-only and report
        ``reason: closed`` forever. Only a detector we ourselves closed is
        reloaded -- one disabled for a missing model or runtime stays disabled
        rather than retrying a load that already failed.
        """
        with self._lock:
            if self._interpreter is not None or self._unavailable_reason != "closed":
                return
            self._unavailable_reason = None
            self._load()

    # -- inference --------------------------------------------------------
    def detect(self, frame: AnalysisFrame) -> list[Detection]:
        """Return confident person detections for ``frame``.

        Returns ``[]`` -- never raises -- when the detector is unavailable, when
        the call is rate-limited, or when inference fails. Callers must read an
        empty list as "no evidence", not as "definitely nobody there".
        """
        if not self._available:
            return []
        now = time.monotonic()
        if now - self._last_invoke < self._min_interval:
            self._throttled += 1
            return []
        with self._lock:
            interpreter = self._interpreter
            if interpreter is None or not self._available:
                return []
            self._last_invoke = now
            try:
                detections = self._invoke(interpreter, frame)
            except Exception as exc:  # noqa: BLE001 - inference must not kill the pipeline
                self._errors += 1
                if self._errors >= _MAX_CONSECUTIVE_ERRORS:
                    self._disable(f"inference failed {self._errors} times", exc=exc)
                else:
                    log.warning("human detection inference failed: %s", exc)
                return []
            self._errors = 0
            self._invocations += 1
            return detections

    def _invoke(self, interpreter: Any, frame: AnalysisFrame) -> list[Detection]:
        luma = np.asarray(frame.data)
        if luma.ndim == 3:
            luma = luma[..., 0]
        height = min(int(frame.height) or luma.shape[0], luma.shape[0])
        width = min(int(frame.width) or luma.shape[1], luma.shape[1])
        luma = luma[:height, :width]
        if luma.size == 0:
            return []

        padded, transform = _letterbox(luma, self._input_size)
        tensor = self._to_input_tensor(padded)
        interpreter.set_tensor(self._input_index, tensor)
        interpreter.invoke()

        values = {
            role: _dequantize(interpreter.get_tensor(self._output_details[position]["index"]),
                              self._output_details[position])
            for role, position in self._output_roles.items()
        }
        boxes = values.get("boxes")
        scores = values.get("scores")
        classes = values.get("classes")
        if boxes is None or scores is None or classes is None:
            raise ValueError(f"model outputs not recognised: {self._output_roles}")

        boxes = np.asarray(boxes).reshape(-1, 4)
        scores = np.asarray(scores).reshape(-1)
        classes = np.asarray(classes).reshape(-1)
        count = values.get("count")
        limit = len(scores)
        if count is not None and np.size(count):
            limit = min(limit, int(np.asarray(count).reshape(-1)[0]))

        threshold = float(self.config.confidence)
        results: list[Detection] = []
        for i in range(limit):
            score = float(scores[i])
            if score < threshold:
                continue
            class_id = int(round(float(classes[i])))
            if class_id not in self._person_ids:
                continue
            box = _unletterbox(boxes[i], transform, width, height)
            if box is None:
                continue
            results.append(
                Detection(label=self._labels.get(class_id, "person"), score=score, box=box)
            )
        results.sort(key=lambda d: d.score, reverse=True)
        return results

    def _to_input_tensor(self, padded: np.ndarray) -> np.ndarray:
        """Grey letterboxed image -> the batch tensor the model actually wants."""
        rgb = np.repeat(padded[:, :, np.newaxis], 3, axis=2)
        dtype = np.dtype(self._input_dtype)
        if dtype == np.uint8:
            return rgb[np.newaxis, ...].astype(np.uint8, copy=False)
        scale, zero_point = self._input_quant
        if dtype == np.int8:
            # Quantised int8 export: normalise to [-1, 1] then requantise.
            normalised = (rgb.astype(np.float32) - 127.5) / 127.5
            if scale:
                quantised = np.round(normalised / scale + zero_point)
            else:  # pragma: no cover - malformed model metadata
                quantised = rgb.astype(np.float32) - 128.0
            return np.clip(quantised, -128, 127)[np.newaxis, ...].astype(np.int8)
        # Float export: the SSD MobileNet family is trained on [-1, 1].
        normalised = (rgb.astype(np.float32) - 127.5) / 127.5
        return normalised[np.newaxis, ...].astype(np.float32)


# -- helpers --------------------------------------------------------------
def _quantization(detail: dict[str, Any]) -> tuple[float, int]:
    """Read ``(scale, zero_point)`` from either details layout."""
    params = detail.get("quantization_parameters") or {}
    scales = list(params.get("scales") or [])
    zeros = list(params.get("zero_points") or [])
    if scales:
        return float(scales[0]), int(zeros[0] if zeros else 0)
    quant = detail.get("quantization") or (0.0, 0)
    return float(quant[0]), int(quant[1])


def _dequantize(array: np.ndarray, detail: dict[str, Any]) -> np.ndarray:
    """Undo output quantisation when the export produced integer tensors."""
    array = np.asarray(array)
    if array.dtype.kind not in "iu":
        return array
    scale, zero_point = _quantization(detail)
    if not scale:
        return array.astype(np.float32)
    return (array.astype(np.float32) - zero_point) * scale


def _classify_outputs(outputs: list[dict[str, Any]]) -> dict[str, int]:
    """Map ``boxes``/``classes``/``scores``/``count`` to positions in ``outputs``.

    Shape settles boxes (``[1, N, 4]``) and count (a single scalar). The two
    remaining ``[1, N]`` tensors are told apart by name where the export bothered
    to provide one, and otherwise by the convention that the TFLite detection
    post-processor emits classes before scores.
    """
    roles: dict[str, int] = {}
    leftovers: list[int] = []
    for position, detail in enumerate(outputs):
        shape = [int(v) for v in detail.get("shape", [])]
        if len(shape) >= 2 and shape[-1] == 4 and "boxes" not in roles:
            roles["boxes"] = position
        elif int(np.prod(shape or [0])) == 1:
            roles["count"] = position
        else:
            leftovers.append(position)

    for position in list(leftovers):
        name = str(outputs[position].get("name", "")).lower()
        if ("score" in name or "confidence" in name) and "scores" not in roles:
            roles["scores"] = position
            leftovers.remove(position)
        elif ("class" in name or "categor" in name or "label" in name) and "classes" not in roles:
            roles["classes"] = position
            leftovers.remove(position)

    # Default order emitted by TFLite_Detection_PostProcess: boxes, classes,
    # scores, count -- so the lower remaining index is classes.
    for role in ("classes", "scores"):
        if role not in roles and leftovers:
            roles[role] = leftovers.pop(0)
    return roles


def _letterbox(
    luma: np.ndarray, size: tuple[int, int]
) -> tuple[np.ndarray, tuple[float, int, int, int, int]]:
    """Resize preserving aspect ratio and pad to ``size`` (width, height).

    Returns the padded image plus the transform needed to map model boxes back:
    ``(scale, offset_x, offset_y, scaled_w, scaled_h)``. Nearest-neighbour
    sampling via index arrays keeps this to two numpy gathers -- the detector
    budget on a Pi is better spent inside the model than on resampling.
    """
    target_w, target_h = int(size[0]), int(size[1])
    src_h, src_w = luma.shape
    if target_w <= 0 or target_h <= 0:
        raise ValueError(f"invalid model input size {size}")
    scale = min(target_w / src_w, target_h / src_h)
    new_w = max(1, min(target_w, int(round(src_w * scale))))
    new_h = max(1, min(target_h, int(round(src_h * scale))))
    ys = np.minimum((np.arange(new_h) * (src_h / new_h)).astype(np.int32), src_h - 1)
    xs = np.minimum((np.arange(new_w) * (src_w / new_w)).astype(np.int32), src_w - 1)
    resized = luma[ys][:, xs]
    canvas = np.full((target_h, target_w), _PAD_VALUE, dtype=np.uint8)
    offset_x = (target_w - new_w) // 2
    offset_y = (target_h - new_h) // 2
    canvas[offset_y : offset_y + new_h, offset_x : offset_x + new_w] = resized
    return canvas, (scale, offset_x, offset_y, new_w, new_h)


def _unletterbox(
    box: np.ndarray,
    transform: tuple[float, int, int, int, int],
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    """Map a normalised ``[ymin, xmin, ymax, xmax]`` box back to source pixels."""
    _, offset_x, offset_y, new_w, new_h = transform
    ymin, xmin, ymax, xmax = (float(v) for v in np.asarray(box).reshape(-1)[:4])
    target_h = new_h + 2 * offset_y
    target_w = new_w + 2 * offset_x
    x0 = (xmin * target_w - offset_x) * (width / new_w)
    x1 = (xmax * target_w - offset_x) * (width / new_w)
    y0 = (ymin * target_h - offset_y) * (height / new_h)
    y1 = (ymax * target_h - offset_y) * (height / new_h)
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    x0 = max(0.0, min(float(width), x0))
    x1 = max(0.0, min(float(width), x1))
    y0 = max(0.0, min(float(height), y0))
    y1 = max(0.0, min(float(height), y1))
    box_w = int(math.floor(x1 - x0))
    box_h = int(math.floor(y1 - y0))
    if box_w <= 0 or box_h <= 0:
        return None
    return int(x0), int(y0), box_w, box_h
