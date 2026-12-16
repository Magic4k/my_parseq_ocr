"""
PARSeq Thread-Safe OCR Inference Engine.

Provides input normalization (bytes, base64/data-URI, file path, PIL.Image),
double-checked locking Singleton model loading, serialized GPU/CPU inference
under `torch.inference_mode()`, and cold-start warmup.
"""

from __future__ import annotations

import base64
import io
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Tuple, Union

from PIL import Image

try:
    import torch  # type: ignore
    from torchvision import transforms  # type: ignore

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - optional ML runtime dependency
    TORCH_AVAILABLE = False
    torch = None
    transforms = None

ImageInput = Union[bytes, str, Path, Image.Image]


@dataclass(frozen=True)
class OcrResult:
    """Structured OCR prediction output."""

    text: str
    raw_text: str
    latency_ms: float


def build_parseq_transform(height: int = 32, width: int = 128) -> Any:
    """Build the standard PARSeq preprocessing transform (`Resize -> ToTensor -> Normalize`)."""
    if not TORCH_AVAILABLE or transforms is None:
        raise RuntimeError("torchvision is not installed. Install with: pip install -e '.[ml]'")
    return transforms.Compose(
        [
            transforms.Resize((height, width)),
            transforms.ToTensor(),
            transforms.Normalize(0.5, 0.5),
        ]
    )


def normalize_image_input(image_input: ImageInput) -> Image.Image:
    """Normalize bytes, file path, base64 (or data URI), or PIL.Image into an RGB PIL.Image."""
    if isinstance(image_input, Image.Image):
        return image_input.convert("RGB")

    if isinstance(image_input, bytes):
        return Image.open(io.BytesIO(image_input)).convert("RGB")

    if isinstance(image_input, Path):
        if not image_input.exists():
            raise FileNotFoundError(f"Image file not found: {image_input}")
        return Image.open(image_input).convert("RGB")

    if isinstance(image_input, str):
        if os.path.exists(image_input):
            return Image.open(image_input).convert("RGB")
        b64_str = image_input.strip()
        if "," in b64_str and b64_str.lower().startswith("data:"):
            b64_str = b64_str.split(",", 1)[1]
        b64_str = b64_str.replace("\n", "").replace("\r", "").replace(" ", "")
        try:
            raw_bytes = base64.b64decode(b64_str, validate=True)
            return Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        except Exception as exc:
            raise ValueError(f"String is neither an existing file path nor valid base64 image data: {exc}") from exc

    raise ValueError(f"Unsupported image input type: {type(image_input).__name__}")


def clean_alnum(raw_text: str, *, lowercase: bool = True) -> str:
    """Keep only alphanumeric characters from raw OCR predictions."""
    text = raw_text.lower() if lowercase else raw_text
    return "".join(ch for ch in text if ch.isalnum())


def resolve_weights_path(
    weights_path: Optional[Union[str, Path]] = None,
    *,
    candidates: Sequence[Union[str, Path]] = (),
    env_var: str = "PARSEQ_MODEL_PATH",
) -> Optional[Path]:
    """Resolve checkpoint path from explicit arg -> env var -> ordered candidates."""
    if weights_path:
        p = Path(weights_path)
        if p.exists():
            return p

    env_val = os.environ.get(env_var)
    if env_val:
        p = Path(env_val)
        if p.exists():
            return p

    for cand in candidates:
        p = Path(cand)
        if p.exists():
            return p
    return None


class ParseqOcrEngine:
    """
    Thread-safe PARSeq OCR inference wrapper with lazy Singleton loading,
    serialized inference lock, warmup, and injectable model/transform hooks
    for offline testing.
    """

    def __init__(
        self,
        weights_path: Optional[Union[str, Path]] = None,
        *,
        device: Optional[str] = None,
        model: Optional[Any] = None,
        transform: Optional[Any] = None,
        infer_fn: Optional[Callable[[Any, Image.Image], str]] = None,
    ) -> None:
        self.weights_path = Path(weights_path) if weights_path else None
        self._device_name = device
        self._model = model
        self._transform = transform
        self._infer_fn = infer_fn
        self._model_lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self.last_error: Optional[str] = None

    def _get_device(self) -> Any:
        if not TORCH_AVAILABLE or torch is None:
            return "cpu"
        if self._device_name:
            return torch.device(self._device_name)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def load_model(self, weights_path: Optional[Union[str, Path]] = None) -> Any:
        """Load the PARSeq architecture from PyTorch Hub and apply checkpoint weights."""
        if not TORCH_AVAILABLE or torch is None:
            raise RuntimeError("PyTorch is not installed. Install with: pip install -e '.[ml]'")

        resolved = resolve_weights_path(weights_path or self.weights_path)
        device = self._get_device()

        parseq = torch.hub.load(
            "baudm/parseq",
            "parseq",
            pretrained=(resolved is None),
            trust_repo=True,
        ).to(device)

        if resolved is not None:
            checkpoint = torch.load(str(resolved), map_location=device, weights_only=False)
            state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
            parseq.load_state_dict(state_dict)

        parseq.eval()
        return parseq

    def get_model(self) -> Any:
        """Double-checked locking thread-safe lazy model loader."""
        if self._model is not None:
            return self._model
        with self._model_lock:
            if self._model is None:
                try:
                    self._model = self.load_model()
                    self.last_error = None
                except Exception as exc:
                    self.last_error = str(exc)
                    raise
        return self._model

    def predict_image(self, image: Image.Image, *, lowercase: bool = True) -> OcrResult:
        """Run thread-safe inference on a single PIL.Image."""
        t0 = time.perf_counter()

        if self._infer_fn is not None:
            with self._inference_lock:
                raw = str(self._infer_fn(self._model, image))
        else:
            if not TORCH_AVAILABLE or torch is None:
                raise RuntimeError("PyTorch is not installed. Install with: pip install -e '.[ml]'")
            model = self.get_model()
            tfm = self._transform or build_parseq_transform()
            device = self._get_device()
            tensor = tfm(image).unsqueeze(0).to(device)

            with self._inference_lock:
                with torch.inference_mode():
                    logits = model(tensor)
                    preds = logits.softmax(-1)
                    label_preds, _ = model.tokenizer.decode(preds)
            raw = str(label_preds[0]) if label_preds else ""

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return OcrResult(
            text=clean_alnum(raw, lowercase=lowercase),
            raw_text=raw,
            latency_ms=latency_ms,
        )

    def predict(self, image_input: ImageInput, *, lowercase: bool = True) -> OcrResult:
        """Universal entrypoint accepting bytes, base64/data-URI, file path, or PIL.Image."""
        img = normalize_image_input(image_input)
        return self.predict_image(img, lowercase=lowercase)

    def warmup(self, width: int = 128, height: int = 32) -> bool:
        """Run a dummy inference pass to eliminate initial cold-start latency spikes."""
        try:
            dummy = Image.new("RGB", (width, height), color=(255, 255, 255))
            self.predict_image(dummy)
            return True
        except Exception as exc:
            self.last_error = str(exc)
            return False
