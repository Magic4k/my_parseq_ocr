"""Unit tests for dataset ground-truth parsing and SHA-1 deduplication pipeline."""

from __future__ import annotations

import base64
import io
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

import parseq_ocr_engine as ocr

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.prepare_dataset import prepare_dataset


def _png_b64(color: tuple[int, int, int]) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (64, 24), color=color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class TestDatasetHelpers(unittest.TestCase):
    def test_parse_gt_file_skips_comments_and_malformed_lines(self):
        content = (
            "# Ground truth labels\n"
            "img_0001.png\tAB12C\n"
            "\n"
            "malformed_line_without_tab\n"
            "img_0002.png\t99XYZ\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            gt = Path(tmp) / "train_gt.txt"
            gt.write_text(content, encoding="utf-8")
            samples = ocr.parse_gt_file(gt)
            self.assertEqual(samples, [("img_0001.png", "AB12C"), ("img_0002.png", "99XYZ")])

    def test_prepare_dataset_deduplicates_sha1_and_skips_corrupted(self):
        img_a = _png_b64((10, 20, 30))
        img_b = _png_b64((40, 50, 60))
        img_c = _png_b64((70, 80, 90))
        master_lines = [
            f"data:image/png;base64,{img_a} | ab12c",
            f"{img_a} | AB12C",  # exact duplicate -> must be dropped
            "not-valid-base64!!! | BAD1",  # corrupted -> must be dropped
            f"{img_b} | xy99z",
            f"{img_c} | mn45k",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "master.txt"
            out = Path(tmp) / "dataset"
            src.write_text("\n".join(master_lines), encoding="utf-8")

            stats = prepare_dataset(src, out, train_ratio=0.7, seed=42)
            self.assertEqual(stats.total_lines, 5)
            self.assertEqual(stats.used_samples, 3)
            self.assertEqual(stats.skipped_duplicates, 1)
            self.assertEqual(stats.skipped_invalid, 1)
            self.assertEqual(stats.train_count + stats.val_count, 3)
            self.assertEqual(len(list((out / "images").glob("img_*.jpg"))), 3)


if __name__ == "__main__":
    unittest.main()
