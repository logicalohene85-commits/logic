# Connecting a model to LOGIC

The application is built around a `Detector` interface, so connecting a model is a
**configuration change**, not a code change.

---

## 1. Supply the weights

Copy your trained Ultralytics checkpoint to:

```
models/best.pt
```

…or keep it anywhere else and point the app at it:

```bash
export LOGIC_MODEL_PATH=/absolute/path/to/best.pt
```

The override applies to the **default** model in the registry.

## 2. Install the local Streamlit and ML stacks

The Vercel API uses ONNX Runtime from `requirements.txt`. To run the original
Streamlit interface locally, install its dependencies and the optional PyTorch
model stack:

```bash
pip install -r requirements-streamlit.txt
pip install -r requirements-model.txt
```

## 3. Restart and verify

```bash
streamlit run app/main.py
```

The sidebar changes from **⚠️ weights missing** to **✅ weights found**. On the
first detection the model loads once and stays in memory. Class labels are read
from the model file (`labels_source: model`). If the checkpoint uses a different
class name, configure an explicit `label_aliases` mapping to display it as `logic`.

---

## Registry reference — `config/models.json`

```json
{
  "schema_version": 1,
  "default_model_id": "logic-face-v1",
  "models": [
    {
      "id": "logic-face-v1",
      "display_name": "LOGIC detector (v1)",
      "enabled": true,
      "kind": "subject_specific",
      "is_general_purpose": false,
      "weights": "models/best.pt",
      "declared_labels": ["logic"],
      "label_aliases": {"LOGIC": "logic"},
      "task": "detect",
      "description": "…",
      "provenance": { "dataset_name": "judy-face-detection", "…": "…" },
      "dataset": {
        "total_images": 711,
        "annotated_images": 675,
        "unannotated_reserved": 36,
        "classes": ["logic"],
        "split": { "train": 368, "val": 203, "test": 140 }
      },
      "metrics_file": "metrics/logic-face-v1.json"
    }
  ]
}
```

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | Unique identifier used in URLs, metrics filenames and stats |
| `display_name` | no | Human-readable name shown in the UI |
| `weights` | yes | Path to `.pt` (relative to repo root, or absolute) |
| `enabled` | no | `false` hides the model from the selector (default `true`) |
| `kind` | no | `subject_specific` or `general_purpose` |
| `is_general_purpose` | no | `false` marks the model subject-specific in Help and the developer page |
| `declared_labels` | no | Fallback labels, shown as *unverified* until the model loads |
| `label_aliases` | no | Explicit source-label to displayed-label mapping |
| `dataset` | no | Declared dataset facts, shown on the developer page |
| `provenance` | no | Free-form facts (dataset platform, training status, …) |
| `metrics_file` | no | Evaluation record shown verbatim on the developer page |

Relative paths resolve against the repository root. Override the whole file with
`LOGIC_REGISTRY=/path/to/models.json`.

---

## Swapping in a general-purpose face detector later

The current model is **subject-specific**. Its checkpoint reports `LOGIC` and
`Class 0`; the app displays `LOGIC` as `logic`. To add a real face detector:

1. Train or obtain a face model with a single `face` class.
2. Put the weights at `models/general-face-v1/best.pt`.
3. In `config/models.json`, edit the `general-face-v1` entry and set
   `"enabled": true`. Optionally make it the default by changing
   `default_model_id`.
4. Restart. The model selector appears automatically because more than one model
   is enabled, and the scope warning disappears for that model because
   `is_general_purpose` is `true`.

**No view code changes.** The views only ever see `spec.id`, `spec.display_name`,
`spec.declared_labels`, `spec.label_aliases` and a `Detector`.

### Adding a non-Ultralytics backend

Implement the `Detector` interface in `app/core/detector.py`
(`is_available`, `is_ready`, `load`, `predict`, `labels`, `labels_source`) and
return it from `build_detector()` in `app/core/registry.py`. ONNX Runtime, RT-DETR
or a hosted API would all plug in the same way.

---

## Recording evaluation metrics

See [`metrics/README.md`](../metrics/README.md). Short version: copy the numbers
from your own run into `metrics/logic-face-v1.json` and the developer page (`/developer`)
shows them verbatim. Until then it explicitly reports that no metrics are recorded.

## Vercel deployment

The Vercel API uses ONNX Runtime rather than PyTorch so the function remains within
Vercel's Python bundle limits. Keep both `best.pt` and the generated ONNX export out
of Git. Export with `python scripts/export_model_onnx.py`, then upload it to the
private Vercel Blob store with `python scripts/upload_model_blob.py`. The complete
store setup, environment requirements and deploy steps are in the
[Vercel deployment section](../README.md#deploy-on-vercel).

The exporter preserves the checkpoint's class names and records its ONNX output
format. This matters for end-to-end YOLO models: their output rows are already
`x1, y1, x2, y2, confidence, class`, not raw YOLO logits. The API handles that
format and the common raw YOLOv5/v8 formats without loading PyTorch.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| *weights missing* despite the file existing | relative path resolved elsewhere | use an absolute path or `LOGIC_MODEL_PATH` |
| *The 'ultralytics' package is not installed* | ML stack missing | `pip install -r requirements-model.txt` |
| *Failed to load weights …* | corrupt/incompatible checkpoint | re-export `best.pt`; check the Ultralytics version |
| Sidebar still shows an old model | cached detector | click **Clear cached model** in the sidebar |
| Labels look wrong | model file defines source labels; configured aliases change display labels | check `model.names` and `label_aliases` |
| Metrics record rejected | values outside `[0, 1]` | use ratios, not percentages |
