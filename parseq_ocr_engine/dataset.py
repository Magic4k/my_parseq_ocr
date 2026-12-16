"""
Dataset label parsing helpers shared between training scripts and evaluation tools.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Union


def parse_gt_file(gt_file: Union[str, Path]) -> List[Tuple[str, str]]:
    """
    Parse a tab-separated ground-truth file (`filename<TAB>label`) into
    `(filename, label)` tuples, skipping blank or malformed lines.
    """
    samples: List[Tuple[str, str]] = []
    path = Path(gt_file)
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) == 2 and parts[0].strip() and parts[1].strip():
                samples.append((parts[0].strip(), parts[1].strip()))
    return samples
