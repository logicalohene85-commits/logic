"""Small ONNX Runtime backend for serverless image inference."""

from __future__ import annotations

import ast
import json
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from PIL import Image

from app.core.detector import Detection, DetectionResult
from app.core.errors import ModelLoadError

__all__ = ["OnnxDetector", "labels_from_metadata"]


class OnnxDetector:
    """Run a fixed-size YOLO ONNX model without importing PyTorch."""

    def __init__(
        self,
        session: Any,
        *,
        declared_labels: Sequence[str] = (),
        label_aliases: Mapping[str, str] | None = None,
        max_detections: int = 300,
    ) -> None:
        self._session = session
        self._aliases = dict(label_aliases or {})
        self._input = session.get_inputs()[0]
        shape = self._input.shape
        self._input_height = _positive_dimension(shape[-2], default=640)
        self._input_width = _positive_dimension(shape[-1], default=640)
        self._max_detections = max_detections
        metadata = session.get_modelmeta().custom_metadata_map
        source_labels = labels_from_metadata(metadata) or tuple(declared_labels)
        self.labels = tuple(self._aliases.get(label, label) for label in source_labels)
        self._output_format = metadata.get(
            "logic_output_format",
            "xyxy_conf_class" if metadata.get("end2end", "").lower() == "true" else "yolo_raw",
        )

    def predict(
        self,
        image: Image.Image,
        *,
        confidence: float,
        iou: float,
        model_id: str,
    ) -> DetectionResult:
        """Return detections mapped back to the input image's pixel coordinates."""
        started = time.perf_counter()
        tensor, scale, pad_x, pad_y = _prepare_input(
            image, width=self._input_width, height=self._input_height
        )
        try:
            outputs = self._session.run(None, {self._input.name: tensor})
        except Exception as exc:  # noqa: BLE001 - translate runtime errors to a domain error
            raise ModelLoadError(f"ONNX inference failed: {exc}") from exc
        if not outputs:
            raise ModelLoadError("The ONNX model returned no output tensors.")

        candidates = _prediction_rows(
            np.asarray(outputs[0]),
            len(self.labels),
            output_format=self._output_format,
        )
        detections = _decode_predictions(
            candidates,
            output_format=self._output_format,
            labels=self.labels,
            image_width=image.width,
            image_height=image.height,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            confidence=confidence,
            iou=iou,
            max_detections=self._max_detections,
        )
        return DetectionResult(
            detections=tuple(detections),
            model_id=model_id,
            image_width=image.width,
            image_height=image.height,
            confidence_threshold=confidence,
            iou_threshold=iou,
            inference_ms=(time.perf_counter() - started) * 1000.0,
        )


def labels_from_metadata(metadata: Mapping[str, str]) -> tuple[str, ...]:
    """Read Ultralytics class names saved in ONNX metadata, if present."""
    raw = metadata.get("names")
    if not raw:
        return ()
    try:
        names = json.loads(raw)
    except json.JSONDecodeError:
        try:
            names = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return ()

    if isinstance(names, dict):
        try:
            ordered = sorted(names.items(), key=lambda item: int(item[0]))
        except (TypeError, ValueError):
            return ()
        return tuple(str(label) for _, label in ordered)
    if isinstance(names, list):
        return tuple(str(label) for label in names)
    return ()


def _positive_dimension(value: Any, *, default: int) -> int:
    return value if isinstance(value, int) and value > 0 else default


def _prepare_input(
    image: Image.Image, *, width: int, height: int
) -> tuple[np.ndarray, float, int, int]:
    scale = min(width / image.width, height / image.height)
    resized_width = max(1, int(round(image.width * scale)))
    resized_height = max(1, int(round(image.height * scale)))
    resized = image.convert("RGB").resize(
        (resized_width, resized_height), Image.Resampling.BILINEAR
    )
    pad_x = (width - resized_width) // 2
    pad_y = (height - resized_height) // 2
    canvas = Image.new("RGB", (width, height), (114, 114, 114))
    canvas.paste(resized, (pad_x, pad_y))
    array = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = np.transpose(array, (2, 0, 1))[None, ...]
    return tensor, scale, pad_x, pad_y


def _prediction_rows(
    output: np.ndarray, label_count: int, *, output_format: str
) -> np.ndarray:
    predictions = output
    if predictions.ndim == 3:
        if predictions.shape[0] != 1:
            raise ModelLoadError(
                f"Unexpected ONNX batch size {predictions.shape[0]}; expected 1."
            )
        predictions = predictions[0]
    elif predictions.ndim == 1:
        predictions = predictions.reshape(1, -1)
    if predictions.ndim != 2:
        raise ModelLoadError(
            f"Unexpected ONNX output rank {predictions.ndim}; expected a 2D prediction tensor."
        )
    if output_format == "xyxy_conf_class":
        if predictions.shape[1] != 6:
            raise ModelLoadError(
                f"Unexpected end-to-end ONNX prediction shape {tuple(predictions.shape)}."
            )
        return predictions.astype(np.float32, copy=False)
    expected_features = {label_count + 4, label_count + 5}
    if predictions.shape[0] in expected_features and predictions.shape[1] not in expected_features:
        predictions = predictions.T
    if predictions.shape[1] not in expected_features:
        raise ModelLoadError(
            f"Unexpected ONNX prediction shape {tuple(predictions.shape)} for "
            f"{label_count} model labels."
        )
    return predictions.astype(np.float32, copy=False)


def _decode_predictions(
    rows: np.ndarray,
    *,
    output_format: str,
    labels: Sequence[str],
    image_width: int,
    image_height: int,
    scale: float,
    pad_x: int,
    pad_y: int,
    confidence: float,
    iou: float,
    max_detections: int,
) -> list[Detection]:
    if output_format == "xyxy_conf_class":
        return _decode_end_to_end_predictions(
            rows,
            labels=labels,
            image_width=image_width,
            image_height=image_height,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            confidence=confidence,
            iou=iou,
            max_detections=max_detections,
        )

    class_count = len(labels)
    feature_count = rows.shape[1]
    if feature_count == class_count + 4:
        boxes = rows[:, :4]
        scores = rows[:, 4:]
    else:
        boxes = rows[:, :4]
        scores = rows[:, 5:] * rows[:, 4:5]

    finite = np.isfinite(boxes).all(axis=1) & np.isfinite(scores).all(axis=1)
    boxes = boxes[finite]
    scores = scores[finite]
    if not len(boxes):
        return []

    class_ids = np.argmax(scores, axis=1)
    confidences = scores[np.arange(len(scores)), class_ids]
    candidates = np.flatnonzero(confidences >= confidence)
    if not len(candidates):
        return []

    xyxy = np.empty_like(boxes, dtype=np.float32)
    xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
    xyxy[:, (0, 2)] = (xyxy[:, (0, 2)] - pad_x) / scale
    xyxy[:, (1, 3)] = (xyxy[:, (1, 3)] - pad_y) / scale
    xyxy[:, (0, 2)] = np.clip(xyxy[:, (0, 2)], 0, image_width)
    xyxy[:, (1, 3)] = np.clip(xyxy[:, (1, 3)], 0, image_height)

    selected: list[int] = []
    for class_id in np.unique(class_ids[candidates]):
        class_candidates = candidates[class_ids[candidates] == class_id]
        order = class_candidates[np.argsort(confidences[class_candidates])[::-1]]
        order = order[:3000]
        while len(order) and len(selected) < max_detections:
            current = int(order[0])
            selected.append(current)
            remaining = order[1:]
            if not len(remaining):
                break
            overlap = _intersection_over_union(xyxy[current], xyxy[remaining])
            order = remaining[overlap <= iou]
        if len(selected) >= max_detections:
            break

    selected.sort(key=lambda index: float(confidences[index]), reverse=True)
    return [
        Detection(
            box_xyxy=tuple(float(value) for value in xyxy[index]),
            confidence=float(confidences[index]),
            label=(
                labels[int(class_ids[index])]
                if 0 <= int(class_ids[index]) < len(labels)
                else f"class_{int(class_ids[index])}"
            ),
        )
        for index in selected
    ]


def _decode_end_to_end_predictions(
    rows: np.ndarray,
    *,
    labels: Sequence[str],
    image_width: int,
    image_height: int,
    scale: float,
    pad_x: int,
    pad_y: int,
    confidence: float,
    iou: float,
    max_detections: int,
) -> list[Detection]:
    finite = np.isfinite(rows).all(axis=1)
    rows = rows[finite]
    rows = rows[rows[:, 4] >= confidence]
    if not len(rows):
        return []

    boxes = rows[:, :4].copy()
    boxes[:, (0, 2)] = (boxes[:, (0, 2)] - pad_x) / scale
    boxes[:, (1, 3)] = (boxes[:, (1, 3)] - pad_y) / scale
    boxes[:, (0, 2)] = np.clip(boxes[:, (0, 2)], 0, image_width)
    boxes[:, (1, 3)] = np.clip(boxes[:, (1, 3)], 0, image_height)
    confidences = rows[:, 4]
    class_ids = rows[:, 5].astype(np.int64)

    selected: list[int] = []
    for class_id in np.unique(class_ids):
        candidates = np.flatnonzero(class_ids == class_id)
        order = candidates[np.argsort(confidences[candidates])[::-1]]
        while len(order) and len(selected) < max_detections:
            current = int(order[0])
            selected.append(current)
            remaining = order[1:]
            if not len(remaining):
                break
            order = remaining[
                _intersection_over_union(boxes[current], boxes[remaining]) <= iou
            ]
        if len(selected) >= max_detections:
            break

    selected.sort(key=lambda index: float(confidences[index]), reverse=True)
    return [
        Detection(
            box_xyxy=tuple(float(value) for value in boxes[index]),
            confidence=float(confidences[index]),
            label=(
                labels[int(class_ids[index])]
                if 0 <= int(class_ids[index]) < len(labels)
                else f"class_{int(class_ids[index])}"
            ),
        )
        for index in selected
    ]


def _intersection_over_union(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    left_top = np.maximum(box[:2], others[:, :2])
    right_bottom = np.minimum(box[2:], others[:, 2:])
    intersection_size = np.maximum(right_bottom - left_top, 0)
    intersection = intersection_size[:, 0] * intersection_size[:, 1]
    box_area = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
    other_size = np.maximum(others[:, 2:] - others[:, :2], 0)
    other_area = other_size[:, 0] * other_size[:, 1]
    union = box_area + other_area - intersection
    return intersection / np.maximum(union, np.finfo(np.float32).eps)
