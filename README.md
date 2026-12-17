# my_parseq_ocr (`parseq_ocr_engine`)

[![CI](https://github.com/Magic4k/my_parseq_ocr/actions/workflows/ci.yml/badge.svg)](https://github.com/Magic4k/my_parseq_ocr/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

<p align="center">
  <img src="./assets/architecture.gif" alt="my_parseq_ocr Bird's-Eye Architecture" width="100%" />
</p>

This repo is an extension built on top of [`baudm/parseq`](https://github.com/baudm/parseq). It adds a clean dataset builder, a warm-start fine-tuning script, a thread-safe inference wrapper, and multi-filter voting for reading noisy, distorted text fast (~30-50ms on GPU, ~80ms on CPU).

> [!NOTE]
> **Research & Benchmarking Scope:** This project was built to practice PyTorch fine-tuning, dataset deduplication, and low-latency OCR inference on hard distorted alphanumeric text (similar to public distorted-text/CAPTCHA OCR benchmarks). It is intended strictly for computer vision research, OCR robustness testing, and authorized QA environments, not for bypassing security controls on live websites.

## What I Added on Top of `baudm/parseq`

The original `baudm/parseq` model works well out of the box on normal scene text, but when I used it on distorted alphanumeric images inside multithreaded Python scripts, I ran into a few practical issues. Here is what I built to fix them:

1. **Clean Dataset Builder (`training/prepare_dataset.py`):** Reads a master `<base64> | <LABEL>` file, checks every image with `PIL.Image.verify()` to drop broken files, removes exact duplicates with **SHA-1 hashing** (so the same image never ends up in both train and val), normalizes labels, and shuffles with a fixed seed (`seed=42`) before the 90/10 split.
2. **Warm-Start Fine-Tuning (`training/train_parseq.py`):** Starts a new training run from the previous best `.pth` checkpoint instead of starting over from scratch. Uses `AdamW` (`lr=1e-4`, `weight_decay=1e-4`), checks exact-match accuracy after every epoch, and saves only the best checkpoint.
3. **Thread-Safe Inference Wrapper (`parseq_ocr_engine/engine.py`):** Loads the model once using a double-checked Singleton lock (`_model_lock`), guards forward passes with `_inference_lock` and `torch.inference_mode()`, runs a dummy `warmup()` pass to avoid slow first requests, and accepts `bytes`, `base64`, `data:image/...` URIs, file paths, or `PIL.Image`.
4. **Multi-Filter Voting (`parseq_ocr_engine/filters.py`):** Runs up to 9+ PIL filters (`default`, `contrast`, `sharpen`, `edge_enhance`, `unsharp_mask`, `high_contrast`, `grayscale`, `median_blur`, `invert`, `threshold`) on the same image and picks the most common answer using `Counter`.

## How Accuracy Improved (79.91% -> 99.54%)

| Version | Data Used | What Changed | Val Accuracy | Why It Helped |
| :--- | :--- | :--- | :---: | :--- |
| **Pretrained (`baudm/parseq`)** | Default public weights | Tested as-is with no fine-tuning | Baseline | Often missed or mixed up warped characters (like `3` vs `B`, or dropping `D`). |
| **v1 (`best`)** | ~523 raw images, no shuffle | First fine-tune from PyTorch Hub `baudm/parseq` | **79.91%** | Taught the model the general font style and distortion pattern. |
| **v2 (`v2`)** | 2,237 clean images (`2,013 train / 224 val`) | Added SHA-1 dedup, `PIL.verify()`, seeded shuffle (`seed=42`), and `AdamW` | **92.41%** (+12.50%) | 4x more clean data, plus removing broken and duplicate images stopped overfitting and train/val leaks. |
| **v3 (`v3`)** | Larger dataset + ~2,104 pseudo-labeled images + manual review of hard cases | **Warm-start fine-tuning** from `v2` (`92.41%`) + multi-filter voting at runtime | **99.54%** (+7.13%) | Adding corrected hard examples (`3/B`, `D/J`, `0/O`) and starting from `v2` pushed accuracy to 99.54% while keeping inference at ~30-50ms GPU / ~80ms CPU. |

## Before vs. After: Real Validation Samples

Here are 4 real validation images showing what the original pretrained `baudm/parseq` predicted vs. `v1` (79.91%) and `v3` (99.54%):

| Sample Image | Ground Truth | Pretrained `baudm/parseq` (Before) | `v1` (79.91%) | `v3` (99.54%) | What Got Fixed |
| :---: | :---: | :---: | :---: | :---: | :--- |
| <img src="./assets/samples/sample_01.jpg" alt="Sample 01" width="120" /> | `7E3UY` | `7EW` (Wrong) | `7E3UY` (Exact) | **`7E3UY` (Exact)** | Stopped dropping the middle and last characters (`3`, `U`, `Y`). |
| <img src="./assets/samples/sample_02.jpg" alt="Sample 02" width="120" /> | `UW3YM` | `UMBYM` (Wrong) | `UWBYM` (Wrong) | **`UW3YM` (Exact)** | Fixed the `3` vs `B` mix-up that still failed in `v1`. |
| <img src="./assets/samples/sample_03.jpg" alt="Sample 03" width="120" /> | `BQDRG` | `BQRG` (Wrong) | `BQJRG` (Wrong) | **`BQDRG` (Exact)** | Fixed the dropped `D` (pretrained) and `D` -> `J` mistake (`v1`). |
| <img src="./assets/samples/sample_04.jpg" alt="Sample 04" width="120" /> | `GSFP9` | `GSF9` (Wrong) | `GSFP9` (Exact) | **`GSFP9` (Exact)** | Caught the overlapping `P` right before `9`. |

## How the Data Was Collected, Cleaned, and Trained

1. **Collecting Data and Fixing Hard Cases:**
   - Verified samples were saved line by line in a master `<base64_image> | <LABEL>` file (`2,237` samples for `v2`, then expanded for `v3`).
   - I also collected `~2,104` unlabeled images for **pseudo-labeling** with `v2`, and sent tricky or low-confidence images to a manual `review/` folder. Fixing those hard cases by hand and feeding them into `v3` made the biggest difference at the top end.
2. **Cleaning the Dataset (`training/prepare_dataset.py`):**
   - Decodes every base64 line and runs `PIL.Image.verify()` to throw out corrupted images.
   - Hashes each image with **SHA-1** to remove exact duplicates so train and validation splits stay strictly separate.
   - Normalizes labels (`.strip().upper()`) and shuffles with `seed=42` before splitting `90%` train / `10%` val.
3. **Warm-Start Fine-Tuning (`training/train_parseq.py`):**
   - Uses the same input transform as PARSeq: `Resize((32, 128)) -> ToTensor() -> Normalize(0.5, 0.5)`.
   - Trains with `AdamW(lr=1e-4, weight_decay=1e-4)` using PARSeq's built-in `training_step`.
   - For `v3`, training started from the `v2` checkpoint (`92.41%`) instead of cold weights, checking exact-match validation accuracy every epoch and saving only when accuracy beat the previous best.
4. **Multi-Filter Voting at Runtime (`parseq_ocr_engine/filters.py`):**
   - For noisy images, `predict_with_consensus()` runs up to 9 PIL filters and picks the majority answer with `Counter`, which catches random single-pass mistakes.

## Pipeline Overview

```mermaid
flowchart LR
    RAW["Master Labeled File + Manual Review / Pseudo-Labels"] --> PREP["prepare_dataset.py (PIL.verify + SHA-1 Dedup + 90/10 Split)"]
    PREP --> TRAIN["train_parseq.py (Warm-Start baudm/parseq + AdamW)"]
    TRAIN --> CKPT["Best .pth Checkpoint (99.54% Val Acc)"]
    IN["Input (bytes / base64 / URI / Path / PIL)"] --> NORM["normalize_image_input"]
    NORM --> FILT["10 PIL Filters (contrast, sharpen, unsharp, invert, ...)"]
    FILT --> ENG["ParseqOcrEngine (Singleton + Inference Lock + Warmup)"]
    CKPT --> ENG
    ENG --> VOTE["Majority Voting (Counter + Length Check)"]
    VOTE --> OUT["ConsensusResult (text, votes, agreement_ratio, latency_ms)"]
```

## Installation

```bash
git clone https://github.com/Magic4k/my_parseq_ocr.git
cd my_parseq_ocr
pip install -e .
```

Install PyTorch and torchvision for live inference and training:

```bash
pip install -e ".[ml]"
```

Install `pytest` for running tests:

```bash
pip install -e ".[dev]"
```

## Quickstart

### 1. Build a Clean Dataset

```bash
python training/prepare_dataset.py \
  --source ./master_labels.txt \
  --output-dir ./dataset \
  --train-ratio 0.9 \
  --seed 42
```

### 2. Run Warm-Start Fine-Tuning

```bash
python training/train_parseq.py \
  --dataset-dir ./dataset \
  --warm-start ./weights/parseq_v2.pth \
  --output ./weights/parseq_v3.pth \
  --epochs 25 \
  --batch-size 16 \
  --lr 1e-4
```

### 3. Run Inference & Multi-Filter Voting

```python
import parseq_ocr_engine as ocr

engine = ocr.ParseqOcrEngine(weights_path="weights/parseq_v3.pth")
engine.warmup()

# Fast single pass (~30-50ms GPU / ~80ms CPU)
single = engine.predict("sample.png")
print(single.text, f"{single.latency_ms}ms")

# Majority voting across 9 PIL filters for noisy images
consensus = ocr.predict_with_consensus(engine, "noisy_sample.png")
print(consensus.text, f"votes={consensus.votes}/{consensus.total_valid}")
```

## Offline Demo & Tests

The unit tests and offline demo check input handling, all 10 PIL filters, consensus voting, thread-safe warmup, and SHA-1 deduplication without needing a GPU:

```bash
python examples/offline_demo.py
pytest -v
# or using unittest:
python -m unittest discover -s tests -v
```

## Credits & License

- Base model: [`baudm/parseq`](https://github.com/baudm/parseq) (Apache-2.0)
- This repo's wrapper, filters, dataset script, and training script: MIT License
