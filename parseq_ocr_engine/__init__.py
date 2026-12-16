"""
parseq_ocr_engine — Thread-Safe PARSeq Distorted-Text OCR & Multi-Filter Consensus Engine.
"""

from __future__ import annotations

from .dataset import parse_gt_file
from .engine import (
    TORCH_AVAILABLE,
    ImageInput,
    OcrResult,
    ParseqOcrEngine,
    build_parseq_transform,
    clean_alnum,
    normalize_image_input,
    resolve_weights_path,
)
from .filters import (
    FILTER_MODES,
    ConsensusResult,
    predict_with_consensus,
    preprocess_image,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "TORCH_AVAILABLE",
    "ImageInput",
    "OcrResult",
    "ParseqOcrEngine",
    "build_parseq_transform",
    "clean_alnum",
    "normalize_image_input",
    "resolve_weights_path",
    "FILTER_MODES",
    "ConsensusResult",
    "preprocess_image",
    "predict_with_consensus",
    "parse_gt_file",
]
