# `models/` — where trained weights go

**Model weights are never committed to this repository.** `*.pt`, `*.onnx`,
`*.pth` and `*.engine` are blocked by `.gitignore`.

## Expected layout

```
models/
├── README.md                          # this file
└── best.pt                             # active Ultralytics weights
```

The active model's path is declared in [`config/models.json`](../config/models.json)
under the `weights` key, and can be overridden at runtime:

```bash
export LOGIC_MODEL_PATH=/absolute/path/to/best.pt
```

## Which model is currently registered?

| id | path | kind | labels | present? |
|---|---|---|---|---|
| `logic-face-v1` | `models/best.pt` | subject-specific | `logic`, `Class 0` | yes |

The checkpoint class `LOGIC` is displayed as `logic`. Its second class is `Class 0`.
The weights are present locally but must not be committed to GitHub.

On a fresh clone, weights are absent, so the application starts normally and
reports *"weights missing"* until a compatible checkpoint is provided. It will
not display detections it cannot produce.

See [`docs/MODEL_INTEGRATION.md`](../docs/MODEL_INTEGRATION.md) for the full procedure.
Model weights are excluded from GitHub; a public deployment must provision them
separately rather than committing them to the repository.
