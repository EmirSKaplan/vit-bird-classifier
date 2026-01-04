"""Inference helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import torch
from PIL import Image

from .data import build_transforms


def _load_image(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


@torch.no_grad()
def predict_batch(
    model: torch.nn.Module,
    image_paths: List[Path],
    class_map: Dict[str, int],
    image_size: int,
    device: torch.device,
) -> List[Tuple[Path, str, float]]:
    model.eval()
    transform = build_transforms(image_size=image_size, train=False)

    idx_to_class = {v: k for k, v in class_map.items()}
    results: List[Tuple[Path, str, float]] = []

    for path in image_paths:
        image = _load_image(path)
        tensor = transform(image).unsqueeze(0).to(device)
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()
        confidence = probs[0, pred_idx].item()
        results.append((path, idx_to_class[pred_idx], confidence))

    return results
