"""Image similarity screening for dataset review."""

import numpy as np
from PIL import Image


def thumbnail(path: str) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)


def correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    """Pearson correlation of unaligned grayscale thumbnails."""
    a, b = left - left.mean(), right - right.mean()
    denominator = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    return float(np.sum(a * b) / denominator) if denominator else None
