"""Upload the exported ONNX model to the linked private Vercel Blob store."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "logic-face-v1.onnx"
BLOB_PATH = "models/logic-face-v1.onnx"


async def upload() -> None:
    try:
        from dotenv import load_dotenv
        from vercel import blob
    except ImportError as exc:
        raise SystemExit(
            "Upload dependencies are missing. Run `pip install -r requirements.txt`."
        ) from exc

    load_dotenv(ROOT / ".env.local")
    if not MODEL_PATH.is_file():
        raise SystemExit(
            f"Exported model not found at {MODEL_PATH}. "
            "Run `python scripts/export_model_onnx.py` first."
        )
    if not any(
        os.environ.get(name)
        for name in (
            "BLOB_STORE_ID",
            "BLOB_READ_WRITE_TOKEN",
            "VERCEL_BLOB_READ_WRITE_TOKEN",
            "VERCEL_OIDC_TOKEN",
        )
    ):
        raise SystemExit(
            "No Vercel Blob credentials were found. Link the Vercel project and run "
            "`vercel env pull .env.local`, or set BLOB_READ_WRITE_TOKEN."
        )

    result = await blob.put_blob(
        BLOB_PATH,
        MODEL_PATH.read_bytes(),
        access="private",
        content_type="application/octet-stream",
        allow_overwrite=True,
    )
    print(f"Uploaded private model: {result.pathname}")


if __name__ == "__main__":
    asyncio.run(upload())
