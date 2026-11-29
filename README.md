# LOGIC

**An AI-powered object-detection web application** — a Vercel-compatible
FastAPI frontend and inference API, with a local Streamlit interface and a
modular ONNX/Ultralytics detector.

| | |
|---|---|
| **Student** | Henry Asomani |
| **Student ID** | PUIT/22110011 |
| **Programme** | BSc Information Technology |
| **Institution** | Pentecost University |

The app has a Vercel-native interface and Python inference endpoint. The original
Streamlit interface remains available for local use. Model files are excluded
from Git; Vercel inference uses an ONNX export kept in a private Vercel Blob store.

---

## What it does

LOGIC runs a trained YOLO detector over an uploaded image or a browser camera
snapshot and reports:

- bounding boxes drawn on the image, with class label and confidence per box;
- the number of detections and the confidence scores for each one;
- the original and processed images side by side;
- a downloadable annotated PNG;
- an honest performance dashboard and session statistics.

It is **general-purpose by architecture**: the UI talks to a `Detector` interface
and a model registry, never to a specific model, so a different detector can be
registered by editing `config/models.json`.

## What it deliberately does not do

- **No invented results.** With no weights, no model and no evaluation record, the
  app says so and shows nothing. There is no placeholder number, no guessed box and
  no fallback metric anywhere in the codebase — and the test suite enforces that.
- **No general-purpose claims.** The only registered model is subject-specific.
  Its checkpoint exposes `LOGIC` and `Class 0`; the app displays `LOGIC` as `logic`.
  Every working page carries the scope warning.
- **No face recognition.** This system detects; it does not identify people.
- **No committed data.** Datasets, private images and model weights are git-ignored.

---

## Quickstart

```bash
git clone https://github.com/logicalohene85-commits/logic.git
cd logic

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m uvicorn server:app --reload
```

Open <http://localhost:8000>. Without an ONNX model, the interface still opens
and honestly reports that analysis is unavailable. To run the original local
Streamlit interface instead, install `requirements-streamlit.txt` and run
`streamlit run app/main.py`.

## Deploy on Vercel

The Vercel deployment uses `server.py` (FastAPI) and the static interface in
`public/`. It does not try to run Streamlit as a serverless function. Python
3.13 is selected in `.python-version`; Vercel installs the application
dependencies from `requirements.txt`.

### Prepare the private model artifact

The `.pt` checkpoint and `.onnx` export stay out of Git. Export the local
checkpoint with the optional Ultralytics stack:

```bash
pip install -r requirements-model.txt
python scripts/export_model_onnx.py
```

Create and connect a **private** Vercel Blob store, then upload the export:

```bash
npm install --global vercel
vercel link
vercel blob create-store logic-model --access private --yes
vercel env pull .env.local
python scripts/upload_model_blob.py
```

The Blob store is private so the weights are not exposed in the public repository
or at a public model URL. Connect the store to the Vercel project in all relevant
environments. Vercel supplies `BLOB_STORE_ID` and OIDC credentials to the
deployment. The app reads the model from `LOGIC_MODEL_BLOB_PATH`, which defaults
to `models/logic-face-v1.onnx`. Do not put Blob tokens in source control.

Import this repository into Vercel and deploy. The app is also runnable locally
with the same API by exporting the model and setting a local path:

```powershell
$env:LOGIC_ONNX_PATH = (Resolve-Path .\models\logic-face-v1.onnx).Path
python -m uvicorn server:app --reload
```

Verify the deployment at `/api/health`; `model_available` must be `true` before
image analysis can run. Vercel deployments limit images to 4 MB to stay within
the serverless request payload budget. Images are sent to the inference function
for one request, processed in memory and not saved.

### Enable detection

For the original Streamlit interface:

```bash
pip install -r requirements-streamlit.txt
pip install -r requirements-model.txt      # ultralytics + torch
cp /path/to/your/best.pt models/best.pt
# ...or leave the file where it is and:
export LOGIC_MODEL_PATH=/absolute/path/to/best.pt

streamlit run app/main.py
```

For the Vercel ONNX export and private upload, use the steps above. Full model
integration notes for the Streamlit app:
[`docs/MODEL_INTEGRATION.md`](docs/MODEL_INTEGRATION.md).

---

## Application sections

The application opens on **Home**, an entry point built around one real control:
choosing a file stages it for Detect. It does not run the model. Analysis only ever
starts from the explicit *Analyse image* action.

| Page | Purpose |
|---|---|
| **Home** (default) | One dominant surface: the native uploader, whose own control is the page's primary action (selecting a file opens Detect with it ready, without analysing it), with the camera link directly beneath it. Beside it, an unboxed session panel: real counts plus the annotated output of your latest analysis, which reopens that exact result on Detect. Below both, the workflow as one understated line |
| **Detect** | Image on the left (upload, preview, file facts, *Analyse image*), results on the right (*Results* / *Details* / *JSON*), thresholds behind one **Params** popover |
| **Camera** | Browser snapshot → the same pipeline and the same two-panel workspace, one still frame per capture (no live video) |
| **Help** | How it works, what the numbers mean, privacy, honest limitations |
| **Developer** (`/developer`, hidden) | Model resolution, runtime availability, setup commands, dataset composition, recorded evaluation metrics and session activity; this page is only in the local Streamlit interface |

### Interface

The interface is an **application frame**, not a dashboard: a dark navigation rail
around a light analysis workspace, with work happening in bordered cards.

- `app/ui/theme.py` — design tokens and one stylesheet. Canvas `#F4F2ED`, cards
  `#FFFFFF`, rail `#1E2122`, ink `#16181A`, secondary ink `#52585C`, rules `#D0CBC1`,
  and one marking colour, ochre `#8A5A00`, which may fill a primary action, draw the
  active rule in the rail, draw a focus ring or outline a detection — never a panel,
  badge or tinted section. Radii are two steps (8px cards, 6px controls), spacing is a
  4px scale, type is seven steps from 12px captions to the 24px page title, and effects
  are limited to focus rings. Rail destinations are set in `#CBD0CC` (≈10:1) with a 3px
  ochre rule and a 10% white wash on the active item.
- `app/ui/components.py` — the primitives: page header, card and card header, unboxed
  panel, fact strip, detection list, empty state, note, steps, flow line, bullets and
  readout. Home uses exactly one bordered surface; supporting content is separated by
  rules and space instead of more cards. Monospace is reserved for data (counts,
  confidences, timings, thresholds, coordinates); prose is never set in it.
- `.streamlit/config.toml` — the same tokens where Streamlit can apply them itself
  (colours, radii, 14px base size, the graphite sidebar), so native cards, buttons,
  tabs and inputs inherit the language instead of being repainted.
- `app/ui/nav.py` — Home, plus grouped *Workspace* (Detect, Camera) and *Guidance*
  (Help) destinations via Streamlit's own `st.navigation`.
- `public/` — Vercel interface, with the same task-oriented pages and design
  tokens implemented as static HTML, CSS and JavaScript.

The Vercel interface uses no third-party frontend assets or tracking scripts.

The rail carries the wordmark, the destinations, genuine model state (read from the
registry; it never loads weights) and one privacy line. There is no account, avatar or
workspace switcher, because the application has none.

The interface is split by audience. End users only ever see the workflow: no weights
paths, dependency names, registry vocabulary, dataset statistics or evaluation
configuration appear on Home, Detect, Camera or Help. The hidden developer page is
available only in the local Streamlit interface.

When inference is unavailable, the user sees a plain explanation and no detections or
scores are shown.

---

## Project structure

```
logic/
├── app/
│   ├── main.py                  # local Streamlit entry point
│   ├── views/                   # Home, Detect, Camera, Help, Developer
│   ├── components/              # shared UI: pipeline, workflow, results, settings
│   ├── ui/                      # design system: theme, components, navigation
│   └── core/                    # reusable inference and image logic
│       ├── config.py            # paths, defaults, env overrides
│       ├── detector.py          # Detector interface + UltralyticsDetector
│       ├── onnx_detector.py     # lightweight ONNX Runtime backend
│       ├── registry.py          # model registry (multi-model)
│       ├── metrics.py           # evaluation-record loading (never fabricates)
│       ├── stats.py             # session statistics
│       ├── rendering.py         # bounding boxes, side-by-side
│       ├── image_io.py          # decode, guard, encode
│       ├── errors.py            # domain errors
│       └── runtime.py           # Streamlit-cached wiring
├── public/                      # Vercel frontend (HTML, CSS, JavaScript)
├── server.py                    # FastAPI/Vercel entry point and inference API
├── scripts/                     # local ONNX export and private Blob upload
├── assets/                      # Streamlit brand marks
├── config/models.json           # model registry (the swap point)
├── metrics/                     # evaluation records (none yet — by design)
├── models/                      # local weights and ONNX export (git-ignored)
├── tests/                       # automated tests
└── docs/                        # proposal, integration guide, testing
```

### Design in one paragraph

Views render; `components/pipeline.py` orchestrates; `core/detector.py` performs
inference; `core/registry.py` decides *which* detector. Model loading is lazy and
cached per process, threshold handling is validated at the boundary, and every
failure mode returns a plain outcome object that the UI displays honestly. The
Vercel API uses `core/onnx_detector.py` and caches its ONNX session per function
instance; the model itself is loaded from the private Blob store.

---

## Configuration

| Setting | Default | Override |
|---|---|---|
| Model registry | `config/models.json` | `LOGIC_REGISTRY` |
| Streamlit `.pt` weights | `models/best.pt` | `LOGIC_MODEL_PATH` |
| Local Vercel ONNX model | none | `LOGIC_ONNX_PATH` |
| Vercel private model | `models/logic-face-v1.onnx` | `LOGIC_MODEL_BLOB_PATH` |
| Metrics directory | `metrics/` | `LOGIC_METRICS_DIR` |
| Confidence threshold | 0.25 | Params control |
| IoU threshold | 0.45 | Params control |
| Max upload | 25 MB Streamlit; 4 MB Vercel | platform constraint |
| Max image dimension | 4000 px | `app/core/config.py` |

---

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest        # 144 passed
ruff check .            # clean
```

Coverage includes the detector contract, ONNX post-processing, registry validation,
metrics honesty rules, image guards, session statistics, repository hygiene,
Streamlit `AppTest` interface tests and the Vercel API's upload/error paths. Details:
[`docs/TESTING.md`](docs/TESTING.md).

---

## Model and data

**Model (`logic-face-v1`)** — an Ultralytics detector whose checkpoint exposes
`LOGIC` and `Class 0`; the app displays `LOGIC` as `logic`. It is subject-specific,
not a validated general-purpose face detector. `.pt` and `.onnx` artifacts are not
committed; Vercel reads its ONNX export from private Blob storage. No metrics are
recorded in this repository yet.

**Dataset (`judy-face-detection`, declared by the author)** — 711 images
(675 annotated, 36 reserved for later annotation), one class `logic`,
split 368 train / 203 val / 140 test. The dataset itself is not stored here.

Evaluation numbers belong in `metrics/<model-id>.json` — see
[`metrics/README.md`](metrics/README.md).

## Ethics

Detection is not recognition: LOGIC locates objects, it does not identify
people. Images should only be processed with the knowledge and consent of the
people in them. Uploads are processed in memory and are not written to disk.
Vercel session statistics live only in browser memory and contain counts and
confidence values, not image content. See the Help page in the running app for the
full statement.

## Roadmap

- [x] **Milestone 1** — foundation, interface, modular detector integration, tests
- [ ] **Milestone 2** — connect the trained model; verify the displayed `logic` label and latency
- [ ] **Milestone 3** — record real evaluation metrics; surface them on the developer page
- [ ] **Milestone 4** — register a general-purpose face detector; compare models
- [ ] **Milestone 5** — deployment, demo script and report evidence

## Licence note

This repository contains application code only and intentionally publishes no
dataset, no images and no weights. **Ultralytics YOLO is AGPL-3.0** — keep that in
mind if this code is ever used in a closed-source or commercial context, where an
Ultralytics Enterprise licence would be required. Any dataset used for training must
be cited and used within the terms of its own licence.
