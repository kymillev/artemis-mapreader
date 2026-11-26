"""Resize an RGB image to 1024 and run the spotter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from maptext_torch.architecture import INPUT_SIZE, SCORE_THRESHOLD
from maptext_torch.model import MapTextSpotter, load_checkpoint


def resize_to_input(image: np.ndarray, size: int = INPUT_SIZE) -> np.ndarray:
    """Scale so the short side is ``size`` and the long side is at most ``size``.

    A 1024×1024 patch is unchanged. Sampling is PIL bilinear.
    """
    height, width = image.shape[:2]
    scale = size * 1.0 / min(height, width)
    if height < width:
        new_h, new_w = size, scale * width
    else:
        new_h, new_w = scale * height, size
    if max(new_h, new_w) > size:
        fitted = size * 1.0 / max(new_h, new_w)
        new_h *= fitted
        new_w *= fitted
    new_w = int(new_w + 0.5)
    new_h = int(new_h + 0.5)
    if new_h == height and new_w == width:
        return image
    resized = Image.fromarray(image).resize((new_w, new_h), Image.BILINEAR)
    return np.asarray(resized)


def pad_divisible(image: np.ndarray, divisible: int = 32) -> np.ndarray:
    """Pad the bottom and right so both sides are multiples of ``divisible``."""
    height, width = image.shape[:2]
    pad_h = (divisible - height % divisible) % divisible
    pad_w = (divisible - width % divisible) % divisible
    if pad_h == 0 and pad_w == 0:
        return image
    padded = np.zeros((height + pad_h, width + pad_w, image.shape[2]), dtype=image.dtype)
    padded[:height, :width] = image
    return padded


class MapTextPredictor:
    """Run one RGB image through a MapText checkpoint.

    ``original_image`` is HWC uint8 in RGB order, which is what MapReader's
    runner produces with PIL. The network always sees a 1024 input.
    """

    def __init__(
        self,
        weights_file: str | Path,
        device: str = "default",
        score_threshold: float = SCORE_THRESHOLD,
    ):
        if device == "default":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.input_size = INPUT_SIZE
        self.model = MapTextSpotter(score_threshold=score_threshold)
        load_checkpoint(self.model, str(weights_file))
        self.model.to(self.device)
        self.model.eval()

    def __call__(self, original_image: np.ndarray) -> dict:
        if original_image.ndim != 3 or original_image.shape[2] != 3:
            raise ValueError(f"Expected an HWC RGB image with 3 channels, got {original_image.shape}")
        image = np.ascontiguousarray(original_image)
        height, width = image.shape[:2]
        image = resize_to_input(image, self.input_size)
        image = pad_divisible(image, 32)
        tensor = torch.as_tensor(image.astype("float32").transpose(2, 0, 1))
        inputs = {"image": tensor, "height": height, "width": width}
        with torch.inference_mode():
            return self.model([inputs])[0]
