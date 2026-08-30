"""Tests for :mod:`pisentry.events.detector`.

There is no TFLite runtime and no model here -- neither is a dependency of
PiSentry, and CI must not need a 4 MB download to check the code that *drives*
a model. So the interpreter is faked at the one seam the detector was given for
it (``interpreter_factory``), and the fake reproduces the parts of the TFLite
Python API that the detector actually reads: tensor details with shapes, dtypes
and quantisation parameters, and outputs in the layout a real export uses.

What that buys is coverage of the things that genuinely differ between models
and break in the field: which tensor is which, uint8 versus int8 versus float
inputs, one channel versus three, and -- the reason this file exists -- the
choice between a COCO SSD detector and the tiny whole-frame classifier that is
the only thing a Pi Zero W can run at a useful rate.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pisentry.camera.base import AnalysisFrame
from pisentry.config import HumanDetectionConfig
from pisentry.events.detector import HumanDetector

#: The luma plane the analysis stream hands over.
FRAME_SIZE = (160, 120)  # (width, height)


def make_frame(level: int = 90) -> AnalysisFrame:
    width, height = FRAME_SIZE
    return AnalysisFrame(
        data=np.full((height, width), level, dtype=np.uint8),
        timestamp=1_700_000_000.0,
        width=width,
        height=height,
        sequence=0,
    )


class FakeInterpreter:
    """The slice of the TFLite interpreter API the detector uses.

    Constructed from an input spec and a list of output specs; ``invoke`` is a
    no-op and ``get_tensor`` returns whatever the spec was seeded with, so a
    test states a model's *shape* and its *answer* and nothing else.
    """

    def __init__(
        self,
        input_detail: dict[str, Any],
        outputs: list[dict[str, Any]],
        values: dict[int, np.ndarray],
    ) -> None:
        self.input_detail = input_detail
        self.outputs = outputs
        self.values = values
        self.allocated = False
        self.invocations = 0
        self.fed: np.ndarray | None = None

    def allocate_tensors(self) -> None:
        self.allocated = True

    def get_input_details(self) -> list[dict[str, Any]]:
        return [self.input_detail]

    def get_output_details(self) -> list[dict[str, Any]]:
        return list(self.outputs)

    def set_tensor(self, index: int, tensor: np.ndarray) -> None:
        assert index == self.input_detail["index"]
        self.fed = tensor

    def invoke(self) -> None:
        self.invocations += 1

    def get_tensor(self, index: int) -> np.ndarray:
        return self.values[index]


def _input(shape: list[int], dtype: Any = np.uint8) -> dict[str, Any]:
    return {"index": 0, "shape": np.array(shape), "dtype": dtype, "quantization": (0.0, 0)}


def _detector(
    interpreter: FakeInterpreter, tmp_path: Path, **overrides: Any
) -> HumanDetector:
    """A detector wired to ``interpreter``, with a model file that exists."""
    model = tmp_path / "model.tflite"
    model.write_bytes(b"not really a model; the factory is faked")
    config = HumanDetectionConfig(
        enabled=True, model_path=model, confidence=0.5, **overrides
    )
    return HumanDetector(config, interpreter_factory=lambda path, threads: interpreter)


# ======================================================================
# COCO SSD detector models
# ======================================================================
#: Detection slots a real TFLite_Detection_PostProcess export emits. It is
#: fixed at model build time (10 is the stock value), not "however many were
#: found", and the tensors are zero-padded to it -- which is also what keeps
#: the classes tensor distinguishable from the scalar count by shape alone.
SSD_SLOTS = 10


def _ssd_interpreter(
    *,
    boxes: list[list[float]],
    classes: list[float],
    scores: list[float],
) -> FakeInterpreter:
    """A TFLite_Detection_PostProcess export: boxes, classes, scores, count."""
    outputs = [
        {"index": 1, "shape": np.array([1, SSD_SLOTS, 4]), "name": "location"},
        {"index": 2, "shape": np.array([1, SSD_SLOTS]), "name": "category"},
        {"index": 3, "shape": np.array([1, SSD_SLOTS]), "name": "score"},
        {"index": 4, "shape": np.array([1]), "name": "count"},
    ]

    def pad(values: list[Any], fill: Any) -> list[Any]:
        return list(values) + [fill] * (SSD_SLOTS - len(values))

    values = {
        1: np.array([pad(boxes, [0.0, 0.0, 0.0, 0.0])], dtype=np.float32),
        2: np.array([pad(classes, 0.0)], dtype=np.float32),
        3: np.array([pad(scores, 0.0)], dtype=np.float32),
        4: np.array([float(len(scores))], dtype=np.float32),
    }
    return FakeInterpreter(_input([1, 300, 300, 3]), outputs, values)


def test_ssd_model_returns_a_person_box(tmp_path: Path) -> None:
    interpreter = _ssd_interpreter(
        # Normalised [ymin, xmin, ymax, xmax] covering the middle of the frame.
        boxes=[[0.25, 0.25, 0.75, 0.75]],
        classes=[0.0],
        scores=[0.9],
    )
    detector = _detector(interpreter, tmp_path)

    assert detector.available
    assert detector.status()["layout"] == "detector"

    detections = detector.detect(make_frame())
    assert len(detections) == 1
    assert detections[0].score == pytest.approx(0.9)
    x, y, w, h = detections[0].box
    # The letterbox is square and the frame is 4:3, so only x survives exactly;
    # what matters is that the box lands inside the frame and is not degenerate.
    assert 0 <= x < x + w <= FRAME_SIZE[0]
    assert 0 <= y < y + h <= FRAME_SIZE[1]
    assert w > 0 and h > 0


def test_ssd_model_ignores_other_classes_and_low_scores(tmp_path: Path) -> None:
    interpreter = _ssd_interpreter(
        boxes=[[0.1, 0.1, 0.4, 0.4], [0.5, 0.5, 0.9, 0.9]],
        classes=[2.0, 0.0],  # a car, then a person
        scores=[0.99, 0.2],  # confident car, unconvincing person
    )
    assert _detector(interpreter, tmp_path).detect(make_frame()) == []


def test_three_channel_model_gets_the_luma_replicated(tmp_path: Path) -> None:
    interpreter = _ssd_interpreter(boxes=[[0.0, 0.0, 1.0, 1.0]], classes=[0.0], scores=[0.9])
    _detector(interpreter, tmp_path).detect(make_frame())

    assert interpreter.fed is not None
    assert interpreter.fed.shape == (1, 300, 300, 3)
    # Grey in, grey out: every channel identical.
    assert np.array_equal(interpreter.fed[0, :, :, 0], interpreter.fed[0, :, :, 2])


# ======================================================================
# Whole-frame classifier models -- the Pi Zero W path
# ======================================================================
def _classifier_interpreter(
    probabilities: list[float],
    *,
    channels: int = 1,
    size: int = 96,
    dtype: Any = np.float32,
    quantization: tuple[float, int] = (0.0, 0),
) -> FakeInterpreter:
    """A two-class person/no-person export: one output tensor, nothing else."""
    outputs = [{"index": 1, "shape": np.array([1, len(probabilities)]), "name": "output"}]
    values = {1: np.array([probabilities], dtype=dtype)}
    interpreter = FakeInterpreter(_input([1, size, size, channels]), outputs, values)
    outputs[0]["quantization"] = quantization
    return interpreter


def test_classifier_model_is_recognised_by_its_single_output(tmp_path: Path) -> None:
    detector = _detector(_classifier_interpreter([0.1, 0.9]), tmp_path)

    assert detector.available
    status = detector.status()
    assert status["layout"] == "classifier"
    assert status["input_size"] == [96, 96]


def test_classifier_reports_a_person_over_the_whole_frame(tmp_path: Path) -> None:
    """It was never asked where the person was, so the box is everything."""
    detector = _detector(_classifier_interpreter([0.12, 0.88]), tmp_path)

    detections = detector.detect(make_frame())
    assert len(detections) == 1
    assert detections[0].label == "person"
    assert detections[0].score == pytest.approx(0.88)
    assert detections[0].box == (0, 0, FRAME_SIZE[0], FRAME_SIZE[1])


def test_classifier_below_the_threshold_says_nothing(tmp_path: Path) -> None:
    detector = _detector(_classifier_interpreter([0.7, 0.3]), tmp_path)
    assert detector.detect(make_frame()) == []


def test_classifier_softmaxes_raw_logits(tmp_path: Path) -> None:
    """Float exports often stop at the last dense layer and emit logits."""
    detector = _detector(_classifier_interpreter([-3.0, 4.0]), tmp_path)

    detections = detector.detect(make_frame())
    assert len(detections) == 1
    # softmax([-3, 4])[1] is ~0.999, comfortably over the threshold.
    assert detections[0].score > 0.99


def test_quantised_classifier_output_is_not_softmaxed_again(tmp_path: Path) -> None:
    """A dequantised distribution already sums to one; flattening it would
    silently move everyone's threshold."""
    interpreter = _classifier_interpreter(
        [51, 204], dtype=np.uint8, quantization=(1.0 / 255.0, 0)
    )
    detections = _detector(interpreter, tmp_path).detect(make_frame())

    assert len(detections) == 1
    assert detections[0].score == pytest.approx(204 / 255, abs=1e-3)


def test_single_channel_model_gets_the_luma_untouched(tmp_path: Path) -> None:
    """The analysis stream is already grey, so nothing is replicated."""
    interpreter = _classifier_interpreter([0.1, 0.9], channels=1)
    _detector(interpreter, tmp_path).detect(make_frame(level=90))

    assert interpreter.fed is not None
    assert interpreter.fed.shape == (1, 96, 96, 1)


def test_person_class_id_can_be_overridden(tmp_path: Path) -> None:
    """For a retrained model whose classes are in another order."""
    interpreter = _classifier_interpreter([0.9, 0.1])
    detector = _detector(interpreter, tmp_path, person_class_id=0)

    detections = detector.detect(make_frame())
    assert len(detections) == 1
    assert detections[0].score == pytest.approx(0.9)


def test_a_person_class_outside_the_model_is_an_error_not_a_crash(tmp_path: Path) -> None:
    """Inference failures degrade: an empty list, a counter, never an exception."""
    interpreter = _classifier_interpreter([0.1, 0.9])
    detector = _detector(interpreter, tmp_path, person_class_id=7)

    assert detector.detect(make_frame()) == []
    assert detector.status()["errors"] == 1


# ======================================================================
# Loading failures
# ======================================================================
def test_a_missing_model_disables_detection_without_raising(tmp_path: Path) -> None:
    config = HumanDetectionConfig(enabled=True, model_path=tmp_path / "absent.tflite")
    detector = HumanDetector(config)

    assert detector.available is False
    assert "not found" in (detector.unavailable_reason or "")
    assert detector.detect(make_frame()) == []


def test_an_unusable_model_disables_detection_without_raising(tmp_path: Path) -> None:
    model = tmp_path / "model.tflite"
    model.write_bytes(b"garbage")

    def factory(path: str, threads: int) -> Any:
        raise ValueError("could not parse the flatbuffer")

    detector = HumanDetector(
        HumanDetectionConfig(enabled=True, model_path=model), interpreter_factory=factory
    )
    assert detector.available is False
    assert detector.detect(make_frame()) == []


def test_an_unsupported_channel_count_is_refused_at_load(tmp_path: Path) -> None:
    interpreter = FakeInterpreter(
        _input([1, 96, 96, 4]),
        [{"index": 1, "shape": np.array([1, 2]), "name": "output"}],
        {1: np.array([[0.1, 0.9]], dtype=np.float32)},
    )
    assert _detector(interpreter, tmp_path).available is False
