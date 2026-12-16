"""
PARSeq Warm-Start Fine-Tuning Script (PyTorch).

Fine-tunes `baudm/parseq` on a custom tab-separated scene-text dataset:
  dataset/
    images/
    train_gt.txt   (image_name<TAB>label)
    val_gt.txt     (image_name<TAB>label)

Supports warm-starting from an existing `.pth` checkpoint and automatically
saves the checkpoint achieving the highest validation accuracy.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Optional

from PIL import Image

from parseq_ocr_engine import build_parseq_transform, parse_gt_file


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fine-tune PARSeq on a custom alphanumeric OCR dataset.")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Directory with images/, train_gt.txt, val_gt.txt")
    parser.add_argument("--warm-start", type=Path, default=None, help="Optional existing .pth checkpoint for warm-start")
    parser.add_argument("--output", type=Path, default=Path("weights/parseq_best.pth"), help="Output checkpoint path")
    parser.add_argument("--epochs", type=int, default=25, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="AdamW learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay")
    return parser


def train(
    dataset_dir: Path,
    *,
    warm_start: Optional[Path] = None,
    output_path: Path = Path("weights/parseq_best.pth"),
    epochs: int = 25,
    batch_size: int = 16,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
) -> float:
    import torch
    from torch.utils.data import DataLoader, Dataset
    from tqdm import tqdm

    class SceneTextDataset(Dataset):
        def __init__(self, gt_file: Path, img_dir: Path, transform=None):
            self.img_dir = img_dir
            self.transform = transform
            self.samples = parse_gt_file(gt_file)

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, idx: int):
            img_name, label = self.samples[idx]
            image = Image.open(self.img_dir / img_name).convert("RGB")
            if self.transform:
                image = self.transform(image)
            return image, label

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    parseq = torch.hub.load("baudm/parseq", "parseq", pretrained=True, trust_repo=True).to(device)
    if warm_start and warm_start.exists():
        ckpt = torch.load(str(warm_start), map_location=device, weights_only=False)
        state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        parseq.load_state_dict(state_dict)
        print(f"Warm-started from checkpoint: {warm_start}")

    tfm = build_parseq_transform()
    train_ds = SceneTextDataset(dataset_dir / "train_gt.txt", dataset_dir / "images", transform=tfm)
    val_ds = SceneTextDataset(dataset_dir / "val_gt.txt", dataset_dir / "images", transform=tfm)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    parseq._device = device
    parseq.log = lambda *args, **kwargs: None
    optimizer = torch.optim.AdamW(parseq.parameters(), lr=lr, weight_decay=weight_decay)

    os.makedirs(output_path.parent, exist_ok=True)
    best_val_acc = 0.0

    for epoch in range(1, epochs + 1):
        parseq.train()
        total_loss = 0.0
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch:02d}/{epochs:02d} [Train]", leave=False):
            images = images.to(device)
            optimizer.zero_grad()
            loss = parseq.training_step((images, labels), 0)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())

        avg_loss = total_loss / max(1, len(train_loader))

        parseq.eval()
        correct = 0
        total = 0
        with torch.inference_mode():
            for images, labels in tqdm(val_loader, desc=f"Epoch {epoch:02d}/{epochs:02d} [Val]", leave=False):
                images = images.to(device)
                logits = parseq(images)
                preds = logits.softmax(-1)
                label_preds, _ = parseq.tokenizer.decode(preds)
                for pred, truth in zip(label_preds, labels):
                    if pred.strip().upper() == truth.strip().upper():
                        correct += 1
                    total += 1

        val_acc = (correct / total) * 100.0 if total else 0.0
        print(f"Epoch [{epoch:02d}/{epochs:02d}] Loss: {avg_loss:.4f} | Val Acc: {val_acc:.2f}% ({correct}/{total})")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(parseq.state_dict(), str(output_path))
            print(f"  Saved new best checkpoint ({val_acc:.2f}%) -> {output_path}")

    return best_val_acc


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    train(
        dataset_dir=args.dataset_dir,
        warm_start=args.warm_start,
        output_path=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
