"""Vercel-compatible FastAPI application for the LOGIC web interface."""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from time import perf_counter
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.core import config
from app.core.errors import InvalidImageError, ModelLoadError, ModelUnavailableError
from app.core.image_io import downscale, load_image
from app.core.onnx_detector import OnnxDetector, labels_from_metadata
from app.core.registry import ModelSpec, load_registry

__all__ = ["app"]

LOGGER = logging.getLogger("logic.api")
PROJECT_ROOT = Path(__file__).resolve().parent
PUBLIC_DIR = PROJECT_ROOT / "public"
MAX_UPLOAD_BYTES = 4 * 1024 * 1024
DEFAULT_BLOB_PATH = "models/logic-face-v1.onnx"

app = FastAPI(title="LOGIC", docs_url=None, redoc_url=None)

_detector: OnnxDetector | None = None
_detector_lock = asyncio.Lock()


def _default_spec() -> ModelSpec:
    return load_registry().default()


def _local_model_path() -> Path | None:
    raw = os.environ.get("LOGIC_ONNX_PATH", "").strip()
    return Path(raw).expanduser() if raw else None


def _blob_path() -> str:
    return os.environ.get("LOGIC_MODEL_BLOB_PATH", DEFAULT_BLOB_PATH).strip()


async def _model_bytes() -> bytes:
    local_path = _local_model_path()
    if local_path is not None:
        if not local_path.is_file():
            raise ModelUnavailableError("The configured ONNX model file is missing.")
        return local_path.read_bytes()

    pathname = _blob_path()
    if not pathname or not (
        os.environ.get("BLOB_STORE_ID")
        or os.environ.get("BLOB_READ_WRITE_TOKEN")
        or os.environ.get("VERCEL_BLOB_READ_WRITE_TOKEN")
        or os.environ.get("VERCEL_OIDC_TOKEN")
    ):
        raise ModelUnavailableError("The private model store is not configured.")
    try:
        from vercel import blob
    except ImportError as exc:
        raise ModelUnavailableError("The Vercel Blob SDK is not installed.") from exc

    try:
        result = await blob.get_blob(pathname, access="private")
    except blob.BlobNotFoundError as exc:
        raise ModelUnavailableError("The private ONNX model was not found in Blob storage.") from exc
    except blob.BlobCredentialsError as exc:
        raise ModelUnavailableError("Private Blob credentials are unavailable or expired.") from exc
    return result.body


def _create_detector(model_bytes: bytes) -> OnnxDetector:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ModelUnavailableError("ONNX Runtime is not installed.") from exc

    try:
        session = ort.InferenceSession(
            model_bytes,
            providers=["CPUExecutionProvider"],
        )
    except Exception as exc:  # noqa: BLE001 - model parse errors need a domain message
        raise ModelLoadError(f"Unable to load the ONNX model: {exc}") from exc

    spec = _default_spec()
    metadata = session.get_modelmeta().custom_metadata_map
    labels = labels_from_metadata(metadata) or spec.declared_labels
    if not labels:
        raise ModelLoadError("The ONNX model does not declare any class labels.")
    return OnnxDetector(
        session,
        declared_labels=labels,
        label_aliases=dict(spec.label_aliases),
    )


async def _get_detector() -> OnnxDetector:
    global _detector
    if _detector is not None:
        return _detector
    async with _detector_lock:
        if _detector is None:
            model_bytes = await _model_bytes()
            _detector = await asyncio.to_thread(_create_detector, model_bytes)
    return _detector


@app.get("/api/health")
async def health() -> dict[str, Any]:
    """Report real model availability without loading inference into memory."""
    local_path = _local_model_path()
    if local_path is not None:
        available = local_path.is_file()
    elif _blob_path() and (
        os.environ.get("BLOB_STORE_ID")
        or os.environ.get("BLOB_READ_WRITE_TOKEN")
        or os.environ.get("VERCEL_BLOB_READ_WRITE_TOKEN")
    ):
        from vercel import blob

        try:
            await blob.head_blob(_blob_path())
        except blob.BlobNotFoundError:
            available = False
        except blob.BlobCredentialsError as exc:
            LOGGER.warning("Private Blob credentials are unavailable: %s", exc)
            available = False
        else:
            available = True
    else:
        available = False

    return {
        "status": "ok",
        "model_available": available,
        "model_name": "LOGIC detector (v1)",
        "max_upload_bytes": MAX_UPLOAD_BYTES,
    }


@app.post("/api/predict")
async def predict(
    file: Annotated[UploadFile, File()],
    confidence: Annotated[float, Form(ge=config.CONFIDENCE_RANGE[0], le=config.CONFIDENCE_RANGE[1])] = config.DEFAULT_CONFIDENCE,
    iou: Annotated[float, Form(ge=config.IOU_RANGE[0], le=config.IOU_RANGE[1])] = config.DEFAULT_IOU,
) -> dict[str, Any]:
    """Run one in-memory image analysis and return measured detections."""
    started = perf_counter()
    try:
        contents = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Images must be 4 MB or smaller on this deployment.",
            )
        try:
            image = load_image(contents)
        except InvalidImageError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        image, _ = downscale(image)
        try:
            detector = await _get_detector()
            result = await asyncio.to_thread(
                detector.predict,
                image,
                confidence=confidence,
                iou=iou,
                model_id=_default_spec().id,
            )
        except ModelUnavailableError as exc:
            LOGGER.warning("Model unavailable: %s", exc)
            raise HTTPException(
                status_code=503,
                detail="Image analysis is temporarily unavailable because the model is not ready.",
            ) from exc
        except ModelLoadError as exc:
            LOGGER.exception("Model inference failed")
            raise HTTPException(
                status_code=503,
                detail="Image analysis is temporarily unavailable because the model could not run.",
            ) from exc

        return {
            "file": file.filename or "image",
            "model": _default_spec().display_name,
            "image_width": result.image_width,
            "image_height": result.image_height,
            "count": result.count,
            "mean_confidence": result.mean_confidence,
            "min_confidence": result.min_confidence,
            "max_confidence": result.max_confidence,
            "confidence_threshold": result.confidence_threshold,
            "iou_threshold": result.iou_threshold,
            "inference_ms": result.inference_ms,
            "total_ms": (perf_counter() - started) * 1000.0,
            "detections": result.records(),
            "boxes": [
                {
                    "label": item.label,
                    "confidence": item.confidence,
                    "x1": item.box_xyxy[0],
                    "y1": item.box_xyxy[1],
                    "x2": item.box_xyxy[2],
                    "y2": item.box_xyxy[3],
                }
                for item in result.detections
            ],
        }
    finally:
        await file.close()


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(PUBLIC_DIR / "index.html")


@app.get("/{asset_path:path}", include_in_schema=False)
def static_asset(asset_path: str) -> FileResponse:
    target = (PUBLIC_DIR / asset_path).resolve()
    if PUBLIC_DIR.resolve() not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="Not found.")
    return FileResponse(target)
