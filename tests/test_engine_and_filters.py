"""Unit tests for ParseqOcrEngine, input normalization, PIL filters, and consensus voting."""

from __future__ import annotations

import base64
import io
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

import parseq_ocr_engine as ocr


def _make_png_bytes(size=(128, 32), color=(200, 210, 220)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


class TestEngineAndFilters(unittest.TestCase):
    def test_normalize_image_input_all_formats(self):
        raw_bytes = _make_png_bytes()
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        data_uri = f"data:image/png;base64,{b64}"

        self.assertEqual(ocr.normalize_image_input(Image.new("L", (64, 16))).mode, "RGB")
        self.assertEqual(ocr.normalize_image_input(raw_bytes).size, (128, 32))
        self.assertEqual(ocr.normalize_image_input(b64).size, (128, 32))
        self.assertEqual(ocr.normalize_image_input(data_uri).size, (128, 32))

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample.png"
            p.write_bytes(raw_bytes)
            self.assertEqual(ocr.normalize_image_input(str(p)).size, (128, 32))
            self.assertEqual(ocr.normalize_image_input(p).size, (128, 32))

        with self.assertRaises(ValueError):
            ocr.normalize_image_input("not-a-file-and-not-valid-base64!!!")

    def test_all_preprocessing_filters_return_rgb(self):
        img = Image.new("RGB", (128, 32), color=(120, 140, 160))
        for mode in (*ocr.FILTER_MODES, "threshold"):
            out = ocr.preprocess_image(img, mode=mode)
            self.assertEqual(out.mode, "RGB")
            self.assertEqual(out.size, (128, 32))

        with self.assertRaises(ValueError):
            ocr.preprocess_image(img, mode="unknown_filter")

    def test_consensus_voting_and_fallback(self):
        # 5 modes return "XK92A", 2 modes return noisy "XK928", 2 modes return invalid short "X"
        answers = iter(["XK92A", "XK928", "XK92A", "X", "XK92A", "XK928", "XK92A", "X", "XK92A"])
        engine = ocr.ParseqOcrEngine(infer_fn=lambda _m, _img: next(answers))

        res = ocr.predict_with_consensus(engine, _make_png_bytes(), min_length=4, max_length=6)
        self.assertEqual(res.text, "xk92a")
        self.assertEqual(res.votes, 5)
        self.assertEqual(res.total_valid, 7)
        self.assertGreater(res.agreement_ratio, 0.7)

        # Fallback when no mode meets length bounds
        short_engine = ocr.ParseqOcrEngine(infer_fn=lambda _m, _img: "AB")
        fb = ocr.predict_with_consensus(short_engine, _make_png_bytes(), modes=["default", "contrast"], min_length=4)
        self.assertEqual(fb.text, "ab")
        self.assertEqual(fb.votes, 1)

    def test_thread_safe_warmup_and_weights_resolution(self):
        calls = {"count": 0}
        lock = threading.Lock()

        def fake_infer(_m, _img):
            with lock:
                calls["count"] += 1
            return "  A1-B2! "

        engine = ocr.ParseqOcrEngine(infer_fn=fake_infer)
        self.assertTrue(engine.warmup())

        results = []

        def worker():
            results.append(engine.predict(_make_png_bytes()).text)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(results, ["a1b2"] * 8)
        self.assertEqual(calls["count"], 9)  # 1 warmup + 8 concurrent calls

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "custom.pth"
            ckpt.write_bytes(b"weights")
            with mock.patch.dict(os.environ, {"PARSEQ_MODEL_PATH": str(ckpt)}):
                self.assertEqual(ocr.resolve_weights_path(), ckpt)


if __name__ == "__main__":
    unittest.main()
