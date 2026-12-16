"""
Multi-Filter Image Preprocessing & Consensus Voting.

Applies configurable PIL image enhancement pipelines (contrast, sharpen,
edge enhance, unsharp mask, grayscale, median blur, invert, threshold) and
aggregates predictions via majority voting to boost accuracy on noisy text.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from .engine import ImageInput, ParseqOcrEngine, normalize_image_input

FILTER_MODES: Tuple[str, ...] = (
    "default",
    "contrast",
    "sharpen",
    "edge_enhance",
    "unsharp_mask",
    "high_contrast",
    "grayscale",
    "median_blur",
    "invert",
)


@dataclass(frozen=True)
class ConsensusResult:
    """Aggregated multi-filter OCR prediction with vote confidence."""

    text: str
    votes: int
    total_valid: int
    total_latency_ms: float
    per_mode: Dict[str, str]

    @property
    def agreement_ratio(self) -> float:
        return round(self.votes / self.total_valid, 4) if self.total_valid > 0 else 0.0


def preprocess_image(image: Image.Image, mode: str = "default") -> Image.Image:
    """Apply a named PIL preprocessing filter and return an RGB PIL.Image."""
    img = image.convert("RGB")

    if mode == "default":
        return img
    if mode == "grayscale":
        return ImageOps.grayscale(img).convert("RGB")
    if mode == "contrast":
        g = ImageOps.grayscale(img)
        return ImageEnhance.Contrast(g).enhance(2.0).convert("RGB")
    if mode == "threshold":
        g = ImageOps.grayscale(img)
        return g.point(lambda x: 0 if x < 128 else 255, "1").convert("RGB")
    if mode == "invert":
        g = ImageOps.grayscale(img)
        inv = ImageOps.invert(g)
        return ImageEnhance.Contrast(inv).enhance(1.5).convert("RGB")
    if mode == "sharpen":
        return img.filter(ImageFilter.SHARPEN)
    if mode == "edge_enhance":
        return img.filter(ImageFilter.EDGE_ENHANCE_MORE)
    if mode == "unsharp_mask":
        return img.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
    if mode == "high_contrast":
        return ImageEnhance.Contrast(img).enhance(2.5)
    if mode == "median_blur":
        return img.filter(ImageFilter.MedianFilter(size=3))

    raise ValueError(f"Unsupported filter mode: {mode!r}")


def predict_with_consensus(
    engine: ParseqOcrEngine,
    image_input: ImageInput,
    *,
    modes: Optional[Sequence[str]] = None,
    min_length: int = 4,
    max_length: int = 8,
    lowercase: bool = True,
) -> ConsensusResult:
    """
    Run OCR across multiple filtered views of the same image and return the
    majority-vote prediction.
    """
    base_img = normalize_image_input(image_input)
    selected = tuple(modes) if modes is not None else FILTER_MODES

    valid_answers = []
    per_mode: Dict[str, str] = {}
    total_latency = 0.0

    for mode in selected:
        try:
            filtered = preprocess_image(base_img, mode=mode)
            res = engine.predict_image(filtered, lowercase=lowercase)
            total_latency += res.latency_ms
            per_mode[mode] = res.text
            if res.text and min_length <= len(res.text) <= max_length:
                valid_answers.append(res.text)
        except Exception:
            continue

    if not valid_answers:
        direct = engine.predict_image(base_img, lowercase=lowercase)
        return ConsensusResult(
            text=direct.text,
            votes=1 if direct.text else 0,
            total_valid=1 if direct.text else 0,
            total_latency_ms=round(total_latency + direct.latency_ms, 3),
            per_mode=per_mode,
        )

    best_answer, best_votes = Counter(valid_answers).most_common(1)[0]
    return ConsensusResult(
        text=best_answer,
        votes=best_votes,
        total_valid=len(valid_answers),
        total_latency_ms=round(total_latency, 3),
        per_mode=per_mode,
    )
