# my_parseq_ocr (`parseq_ocr_engine`)

[![CI](https://github.com/Magic4k/my_parseq_ocr/actions/workflows/ci.yml/badge.svg)](https://github.com/Magic4k/my_parseq_ocr/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A production inference wrapper, dataset preparation pipeline, and iterative warm-start fine-tuning extension built on top of the upstream [**PARSeq**](https://github.com/baudm/parseq) (Permuted Autoregressive Sequence Models for Scene Text Recognition) architecture.

## What This Extension Adds on Top of Upstream `baudm/parseq`

Upstream `baudm/parseq` provides an excellent pretrained Scene Text Recognition (STR) backbone, but deploying it on domain-specific noisy/distorted alphanumeric text in concurrent Python workflows requires extra engineering around data hygiene, iterative fine-tuning, and inference stability:

1. **Leak-Free Dataset Pipeline (`training/prepare_dataset.py`):** Decodes master `<base64> | <LABEL>` logs, validates every image with `PIL.Image.verify()`, removes exact duplicates via **SHA-1 hashing** (eliminating train/val leakage), normalizes labels, and applies a deterministic seeded shuffle (`seed=42`) before the 90/10 split.
2. **Warm-Start Fine-Tuning (`training/train_parseq.py`):** Resumes training from the best prior `.pth` checkpoint using `AdamW` (`lr=1e-4`, `weight_decay=1e-4`), tracks exact-match validation accuracy per epoch, and automatically persists the highest-scoring checkpoint.
3. **Thread-Safe Production Inference (`parseq_ocr_engine/engine.py`):** Double-checked locking Singleton model loader (`_model_lock`), serialized GPU/CPU inference lock (`_inference_lock`), `torch.inference_mode()`, cold-start `warmup()`, and universal input normalization (`bytes`, `base64`, `data:image/...` URI, `Path`, `PIL.Image`).
4. **Multi-Filter Consensus Voting (`parseq_ocr_engine/filters.py`):** Runs up to 9+ PIL enhancement filters (`default`, `contrast`, `sharpen`, `edge_enhance`, `unsharp_mask`, `high_contrast`, `grayscale`, `median_blur`, `invert`, `threshold`) and selects the majority-vote prediction (`Counter`) with an `agreement_ratio` confidence score.

## Iterative Training & Accuracy Improvements (79.91% -> 99.54%)

| Iteration | Dataset & Hygiene | Training Strategy | Validation Accuracy | Key Driver of Gain |
| :--- | :--- | :--- | :---: | :--- |
| **Pretrained (`baudm/parseq`)** | Generic Scene Text benchmarks (MJSynth / SynthText) | Zero-shot evaluation on distorted alphanumeric text | Baseline | Frequently drops or misreads overlapping/warped characters (e.g., `3` -> `B`, `D` -> dropped). |
| **v1 (`best`)** | ~523 raw samples, sequential split | Cold fine-tune from PyTorch Hub `baudm/parseq` | **79.91%** | First domain adaptation to distorted alphanumeric fonts. |
| **v2 (`v2`)** | 2,237 verified samples (`2,013 train / 224 val`) | Added SHA-1 deduplication, `PIL.verify()`, seeded shuffle (`seed=42`), and `AdamW` | **92.41%** (+12.50%) | 4x clean data volume + removing corrupted/duplicate samples stopped overfitting and train/val leakage. |
| **v3 (`v3`)** | Expanded master set + pseudo-labeled (~2,104 harvested) & manually reviewed hard cases | **Warm-start fine-tuning** from `v2` (`92.41%`) + multi-filter consensus voting at inference | **99.54%** (+7.13%) | Focusing extra samples on hard character confusions (`3/B`, `D/J`, `0/O`) + warm-starting from `v2` converged cleanly at ~30-50ms GPU / ~80ms CPU. |

## Before vs. After: Real Validation Samples

Real predictions captured on held-out validation samples comparing upstream pretrained `baudm/parseq` (before fine-tuning), `v1` (523 samples, 79.91%), and `v3` (warm-start fine-tuned, 99.54%):

| Sample Image | Ground Truth | Pretrained `baudm/parseq` (Before) | `v1` Fine-Tune (79.91%) | `v3` Fine-Tune (99.54%) | Improvement Observed |
| :---: | :---: | :---: | :---: | :---: | :--- |
| <img src="./assets/samples/sample_01.jpg" alt="Sample 01" width="120" /> | `7E3UY` | `7EW` (Miss) | `7E3UY` (Exact) | **`7E3UY` (Exact)** | Recovered missed middle/trailing characters (`3`, `U`, `Y`). |
| <img src="./assets/samples/sample_02.jpg" alt="Sample 02" width="120" /> | `UW3YM` | `UMBYM` (Miss) | `UWBYM` (Miss) | **`UW3YM` (Exact)** | Resolved `3` vs `B` distortion confusion that persisted in `v1`. |
| <img src="./assets/samples/sample_03.jpg" alt="Sample 03" width="120" /> | `BQDRG` | `BQRG` (Miss) | `BQJRG` (Miss) | **`BQDRG` (Exact)** | Fixed dropped `D` (pretrained) and `D` -> `J` misread (`v1`). |
| <img src="./assets/samples/sample_04.jpg" alt="Sample 04" width="120" /> | `GSFP9` | `GSF9` (Miss) | `GSFP9` (Exact) | **`GSFP9` (Exact)** | Recovered overlapping `P` character before `9`. |

## How the Data Was Collected, Cleaned & Fine-Tuned

1. **Master Data Collection & Active Review Loop:**
   - Verified samples were logged incrementally in a master `<base64_image> | <LABEL>` file (`2,237` verified entries in `v2`, expanded further in `v3`).
   - An additional pool of `~2,104` unlabeled distorted images was harvested for **pseudo-labeling** with `v2`, while low-confidence or ambiguous cases were routed to a manual `review/` queue so human-corrected hard examples fed directly into `v3`.
2. **Leak-Free Dataset Hygiene (`training/prepare_dataset.py`):**
   - Every base64 entry is decoded and validated with `PIL.Image.verify()` so truncated/corrupted images are dropped before training.
   - Exact binary duplicates are removed using **SHA-1 hashing**, preventing identical images from leaking across train and validation splits.
   - Labels are normalized (`.strip().upper()`) and shuffled with a fixed seed (`seed=42`) before the `90% / 10%` train/val split.
3. **Warm-Start PyTorch Fine-Tuning (`training/train_parseq.py`):**
   - Input preprocessing matches upstream PARSeq: `Resize((32, 128)) -> ToTensor() -> Normalize(0.5, 0.5)`.
   - Trained with `AdamW(lr=1e-4, weight_decay=1e-4)` using PARSeq's native `training_step` permutation language modeling loss.
   - `v3` warm-started directly from the `v2` checkpoint (`92.41%`) instead of cold pretrained weights, evaluating exact-match validation accuracy every epoch and saving only when a new best validation score is achieved.
4. **Inference-Time Consensus Boost (`parseq_ocr_engine/filters.py`):**
   - On noisy runtime inputs, `predict_with_consensus()` runs up to 9 PIL image enhancements and aggregates valid predictions via majority voting (`Counter`), eliminating isolated single-pass misreads.

## Architecture

```mermaid
flowchart LR
    RAW["Master Labeled Log + Human Review / Pseudo-Labels"] --> PREP["prepare_dataset.py (PIL.verify + SHA-1 Dedup + Seeded 90/10 Split)"]
    PREP --> TRAIN["train_parseq.py (Warm-Start baudm/parseq + AdamW)"]
    TRAIN --> CKPT["Best .pth Checkpoint (99.54% Val Acc)"]
    IN["Runtime Input (bytes / base64 / URI / Path / PIL)"] --> NORM["normalize_image_input"]
    NORM --> FILT["10 PIL Filters (contrast, sharpen, unsharp, invert, ...)"]
    FILT --> ENG["ParseqOcrEngine (Singleton + Inference Lock + Warmup)"]
    CKPT --> ENG
    ENG --> VOTE["Consensus Voting (Counter + Length Filter)"]
    VOTE --> OUT["ConsensusResult (text, votes, agreement_ratio, latency_ms)"]
```

## Installation

```bash
git clone https://github.com/Magic4k/my_parseq_ocr.git
cd my_parseq_ocr
pip install -e .
```

Install PyTorch + torchvision for live inference and training:

```bash
pip install -e ".[ml]"
```

Install `pytest` for development:

```bash
pip install -e ".[dev]"
```

## Quickstart

### 1. Prepare a Deduplicated Dataset

```bash
python training/prepare_dataset.py \
  --source ./master_labels.txt \
  --output-dir ./dataset \
  --train-ratio 0.9 \
  --seed 42
```

### 2. Warm-Start Fine-Tuning

```bash
python training/train_parseq.py \
  --dataset-dir ./dataset \
  --warm-start ./weights/parseq_v2.pth \
  --output ./weights/parseq_v3.pth \
  --epochs 25 \
  --batch-size 16 \
  --lr 1e-4
```

### 3. Production Inference & Multi-Filter Consensus

```python
import parseq_ocr_engine as ocr

engine = ocr.ParseqOcrEngine(weights_path="weights/parseq_v3.pth")
engine.warmup()

# Fast single pass (~30-50ms GPU / ~80ms CPU)
single = engine.predict("sample.png")
print(single.text, f"{single.latency_ms}ms")

# Consensus voting across 9 PIL filters for noisy images
consensus = ocr.predict_with_consensus(engine, "noisy_sample.png")
print(consensus.text, f"votes={consensus.votes}/{consensus.total_valid}")
```

## Offline Demo & Tests

Unit tests and the offline demo verify input normalization, all 10 PIL filters, consensus voting, thread-safe warmup, and SHA-1 dataset deduplication without needing GPU hardware:

```bash
python examples/offline_demo.py
pytest -v
# or using unittest:
python -m unittest discover -s tests -v
```

## Credits & License

- Upstream model architecture: [`baudm/parseq`](https://github.com/baudm/parseq) (Apache-2.0)
- This repository's wrapper, preprocessing, dataset tools, and training scripts: MIT License
