"""
Dataset Preparation Pipeline (Base64/Master Log -> Deduplicated Train/Val Split).

Converts a master labeled file (`<base64_image> | <LABEL>` per line) into a
clean, leak-free PARSeq training dataset:
  1. Decodes base64 (with or without `data:image/...;base64,` URI prefix)
  2. Verifies image integrity with `PIL.Image.verify()` (drops corrupted rows)
  3. Deduplicates exact images using SHA-1 hashing (prevents train/val leakage)
  4. Normalizes labels and performs a deterministic seeded shuffle before 90/10 split
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

from PIL import Image


@dataclass(frozen=True)
class PrepareStats:
    total_lines: int
    used_samples: int
    skipped_invalid: int
    skipped_duplicates: int
    train_count: int
    val_count: int


def prepare_dataset(
    source_file: Path,
    output_dir: Path,
    *,
    train_ratio: float = 0.9,
    seed: int = 42,
    clean_existing: bool = True,
) -> PrepareStats:
    img_dir = output_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    if clean_existing:
        for old in img_dir.glob("img_*.jpg"):
            old.unlink()

    lines = [
        line.strip()
        for line in source_file.read_text(encoding="utf-8", errors="ignore").splitlines()
        if "|" in line
    ]

    samples: List[Tuple[bytes, str]] = []
    seen_hashes = set()
    skipped_invalid = 0
    skipped_duplicates = 0

    for line in lines:
        b64, label = line.split("|", 1)
        b64 = b64.strip()
        if "," in b64:
            b64 = b64.split(",", 1)[1]
        label = label.strip().upper()
        if not b64 or not label:
            skipped_invalid += 1
            continue

        try:
            raw = base64.b64decode(b64)
            with Image.open(io.BytesIO(raw)) as img:
                img.verify()
        except Exception:
            skipped_invalid += 1
            continue

        digest = hashlib.sha1(raw).hexdigest()
        if digest in seen_hashes:
            skipped_duplicates += 1
            continue
        seen_hashes.add(digest)
        samples.append((raw, label))

    rng = random.Random(seed)
    rng.shuffle(samples)

    split_idx = int(len(samples) * train_ratio)
    train_part = samples[:split_idx]
    val_part = samples[split_idx:]

    cursor = 0
    for gt_name, subset in (("train_gt.txt", train_part), ("val_gt.txt", val_part)):
        entries: List[str] = []
        for idx, (raw, label) in enumerate(subset):
            filename = f"img_{cursor + idx:04d}.jpg"
            (img_dir / filename).write_bytes(raw)
            entries.append(f"{filename}\t{label}\n")
        (output_dir / gt_name).write_text("".join(entries), encoding="utf-8")
        cursor += len(subset)

    return PrepareStats(
        total_lines=len(lines),
        used_samples=len(samples),
        skipped_invalid=skipped_invalid,
        skipped_duplicates=skipped_duplicates,
        train_count=len(train_part),
        val_count=len(val_part),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deduplicated train/val dataset for PARSeq fine-tuning.")
    parser.add_argument("--source", type=Path, required=True, help="Master labeled file (<base64> | <LABEL>)")
    parser.add_argument("--output-dir", type=Path, default=Path("dataset"), help="Output dataset directory")
    parser.add_argument("--train-ratio", type=float, default=0.9, help="Train split ratio (default: 0.9)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible shuffling")
    args = parser.parse_args()

    stats = prepare_dataset(args.source, args.output_dir, train_ratio=args.train_ratio, seed=args.seed)
    print(
        f"Prepared {stats.used_samples}/{stats.total_lines} samples "
        f"(train={stats.train_count}, val={stats.val_count}, "
        f"duplicates={stats.skipped_duplicates}, invalid={stats.skipped_invalid})"
    )


if __name__ == "__main__":
    main()
