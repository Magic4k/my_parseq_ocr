"""
Offline demo showing input normalization, 9-filter PIL preprocessing,
and consensus voting without requiring GPU or PyTorch weights.
"""

from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import parseq_ocr_engine as ocr


def main() -> None:
    # Create an in-memory PNG and encode as a data URI
    buf = io.BytesIO()
    Image.new("RGB", (128, 32), color=(240, 240, 240)).save(buf, format="PNG")
    data_uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    # Simulated model that returns a noisy prediction on 2 of 9 filters
    call_idx = {"n": 0}

    def fake_infer(_model, _img: Image.Image) -> str:
        call_idx["n"] += 1
        return "ab12x" if call_idx["n"] in (3, 7) else "AB12Z"

    engine = ocr.ParseqOcrEngine(infer_fn=fake_infer)
    assert engine.warmup() is True

    result = ocr.predict_with_consensus(engine, data_uri)
    print(
        f"Offline OCR demo passed: prediction={result.text!r}, "
        f"votes={result.votes}/{result.total_valid} ({result.agreement_ratio*100:.1f}%)"
    )


if __name__ == "__main__":
    main()
