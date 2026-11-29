"""Export the local Ultralytics checkpoint for lightweight Vercel inference."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("LOGIC_MODEL_PATH", ROOT / "models" / "best.pt")).expanduser()
DESTINATION = ROOT / "models" / "logic-face-v1.onnx"
IMAGE_SIZE = 640


def main() -> None:
    if not SOURCE.is_file():
        raise SystemExit(
            f"Model checkpoint not found at {SOURCE}. Set LOGIC_MODEL_PATH to your .pt file."
        )

    try:
        import onnx
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Model export dependencies are missing. Run "
            "`pip install -r requirements-model.txt` first."
        ) from exc

    model = YOLO(str(SOURCE))
    exported = Path(
        model.export(
            format="onnx",
            imgsz=IMAGE_SIZE,
            dynamic=False,
            simplify=False,
            nms=False,
        )
    )
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    if exported.resolve() != DESTINATION.resolve():
        shutil.copyfile(exported, DESTINATION)

    onnx_model = onnx.load(str(DESTINATION))
    onnx.checker.check_model(onnx_model)
    properties = {item.key: item.value for item in onnx_model.metadata_props}
    output_dimensions = [
        dimension.dim_value
        for dimension in onnx_model.graph.output[0].type.tensor_type.shape.dim
    ]
    is_end_to_end = properties.get("end2end", "").lower() == "true"
    output_format = (
        "xyxy_conf_class"
        if is_end_to_end
        and len(output_dimensions) == 3
        and output_dimensions[-1] == 6
        and 1 < output_dimensions[-2] <= 1000
        else "yolo_raw"
    )
    names = getattr(model, "names", {})
    if isinstance(names, dict):
        serializable_names = {str(key): str(value) for key, value in names.items()}
    else:
        serializable_names = {
            str(index): str(value) for index, value in enumerate(names)
        }
    properties.update(
        {
            "names": json.dumps(serializable_names, ensure_ascii=True),
            "task": "detect",
            "imgsz": str(IMAGE_SIZE),
            "logic_output_format": output_format,
        }
    )
    onnx.helper.set_model_props(onnx_model, properties)
    onnx.save(onnx_model, str(DESTINATION))
    onnx.checker.check_model(onnx_model)
    print(f"Exported {DESTINATION} ({DESTINATION.stat().st_size:,} bytes)")
    print(f"Class names: {serializable_names}; output format: {output_format}")


if __name__ == "__main__":
    main()
