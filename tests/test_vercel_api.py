from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import server
from app.core.detector import Detection, DetectionResult


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("BLOB_STORE_ID", raising=False)
    monkeypatch.delenv("LOGIC_MODEL_BLOB_PATH", raising=False)
    monkeypatch.delenv("LOGIC_ONNX_PATH", raising=False)
    monkeypatch.setattr(server, "_detector", None)
    return TestClient(server.app)


def _png_bytes(size=(32, 24)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, "white").save(buffer, format="PNG")
    return buffer.getvalue()


class FixedDetector:
    def predict(self, image, *, confidence, iou, model_id):
        return DetectionResult(
            detections=(Detection((2, 3, 12, 14), 0.9, "logic"),),
            model_id=model_id,
            image_width=image.width,
            image_height=image.height,
            confidence_threshold=confidence,
            iou_threshold=iou,
            inference_ms=2.5,
        )


def test_health_reports_missing_model_without_claiming_availability(client, monkeypatch, tmp_path):
    missing = tmp_path / "missing.onnx"
    monkeypatch.setenv("LOGIC_ONNX_PATH", str(missing))

    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["model_available"] is False


def test_predict_returns_real_detection_records(client, monkeypatch):
    monkeypatch.setattr(server, "_detector", FixedDetector())

    response = client.post(
        "/api/predict",
        files={"file": ("sample.png", _png_bytes(), "image/png")},
        data={"confidence": "0.3", "iou": "0.5"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["count"] == 1
    assert payload["detections"] == [
        {"label": "logic", "confidence": 0.9, "x1": 2.0, "y1": 3.0, "width": 10.0, "height": 11.0}
    ]
    assert payload["boxes"] == [
        {"label": "logic", "confidence": 0.9, "x1": 2, "y1": 3, "x2": 12, "y2": 14}
    ]
    assert payload["confidence_threshold"] == 0.3
    assert payload["iou_threshold"] == 0.5


def test_predict_without_model_returns_unavailable_not_fake_results(client, monkeypatch, tmp_path):
    monkeypatch.setenv("LOGIC_ONNX_PATH", str(tmp_path / "missing.onnx"))

    response = client.post(
        "/api/predict",
        files={"file": ("sample.png", _png_bytes(), "image/png")},
    )

    assert response.status_code == 503
    assert "model is not ready" in response.json()["detail"]


def test_predict_rejects_images_above_vercel_request_budget(client):
    oversized = b"x" * (server.MAX_UPLOAD_BYTES + 1)

    response = client.post(
        "/api/predict",
        files={"file": ("large.png", oversized, "image/png")},
    )

    assert response.status_code == 413
    assert "4 MB" in response.json()["detail"]


def test_home_and_static_assets_are_served(client):
    home = client.get("/")
    script = client.get("/app.js")

    assert home.status_code == 200
    assert "LOGIC" in home.text
    assert script.status_code == 200
    assert "api/predict" in script.text


def test_static_asset_route_rejects_paths_outside_public(client):
    response = client.get("/%2e%2e/server.py")

    assert response.status_code == 404
