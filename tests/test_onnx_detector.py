from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from app.core.errors import ModelLoadError
from app.core.onnx_detector import OnnxDetector, labels_from_metadata


class FakeSession:
    def __init__(self, predictions, names=None, output_format="yolo_raw"):
        self.predictions = predictions
        self.names = names or {0: "LOGIC", 1: "Class 0"}
        self.output_format = output_format
        self.inputs = [SimpleNamespace(name="images", shape=[1, 3, 640, 640])]
        self.received = None

    def get_inputs(self):
        return self.inputs

    def get_modelmeta(self):
        return SimpleNamespace(
            custom_metadata_map={
                "names": json.dumps(self.names),
                "logic_output_format": self.output_format,
            }
        )

    def run(self, _outputs, inputs):
        self.received = inputs["images"]
        return [self.predictions]


def _session_rows(rows):
    return np.asarray(rows, dtype=np.float32).T[None, ...]


def test_onnx_detector_parses_names_filters_and_suppresses_duplicate_boxes():
    predictions = _session_rows(
        [
            [320, 320, 100, 100, 0.90, 0.10],
            [322, 320, 100, 100, 0.80, 0.20],
            [500, 300, 50, 80, 0.05, 0.88],
        ]
    )
    session = FakeSession(predictions)
    detector = OnnxDetector(
        session,
        declared_labels=("fallback",),
        label_aliases={"LOGIC": "logic"},
    )

    result = detector.predict(
        Image.new("RGB", (320, 240), "white"),
        confidence=0.25,
        iou=0.45,
        model_id="logic-face-v1",
    )

    assert session.received.shape == (1, 3, 640, 640)
    assert result.count == 2
    assert [item.label for item in result.detections] == ["logic", "Class 0"]
    assert result.detections[0].box_xyxy == pytest.approx((135, 95, 185, 145))
    assert result.detections[0].confidence == pytest.approx(0.9)
    assert result.image_width == 320
    assert result.image_height == 240


def test_onnx_detector_supports_yolov5_objectness_scores():
    predictions = _session_rows(
        [
            [320, 320, 100, 100, 0.9, 0.8, 0.1],
            [100, 100, 20, 20, 0.1, 0.8, 0.2],
        ]
    )
    detector = OnnxDetector(FakeSession(predictions))

    result = detector.predict(
        Image.new("RGB", (640, 640), "white"),
        confidence=0.5,
        iou=0.45,
        model_id="model",
    )

    assert result.count == 1
    assert result.detections[0].confidence == pytest.approx(0.72)


def test_onnx_detector_decodes_end_to_end_xyxy_confidence_class_rows():
    predictions = np.asarray(
        [
            [
                [270, 270, 370, 370, 0.9, 0],
                [272, 270, 372, 370, 0.8, 0],
                [475, 260, 525, 340, 0.88, 1],
            ]
        ],
        dtype=np.float32,
    )
    detector = OnnxDetector(
        FakeSession(predictions, output_format="xyxy_conf_class"),
        label_aliases={"LOGIC": "logic"},
    )

    result = detector.predict(
        Image.new("RGB", (320, 240), "white"),
        confidence=0.25,
        iou=0.45,
        model_id="logic-face-v1",
    )

    assert result.count == 2
    assert [item.label for item in result.detections] == ["logic", "Class 0"]
    assert result.detections[0].box_xyxy == pytest.approx((135, 95, 185, 145))


def test_onnx_detector_reports_unexpected_output_shape():
    detector = OnnxDetector(FakeSession(np.zeros((1, 4, 10), dtype=np.float32)))

    with pytest.raises(ModelLoadError, match="Unexpected ONNX prediction shape"):
        detector.predict(
            Image.new("RGB", (32, 32), "white"),
            confidence=0.25,
            iou=0.45,
            model_id="model",
        )


def test_labels_from_metadata_accepts_json_and_python_mapping():
    assert labels_from_metadata({"names": '{"0":"logic","1":"other"}'}) == (
        "logic",
        "other",
    )
    assert labels_from_metadata({"names": "{0: 'logic', 1: 'other'}"}) == (
        "logic",
        "other",
    )
    assert labels_from_metadata({"names": "not labels"}) == ()
