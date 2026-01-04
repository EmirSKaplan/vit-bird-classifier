"""Model construction helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
from timm import create_model


def build_model(model_name: str, num_classes: int, pretrained: bool = True) -> torch.nn.Module:
    return create_model(model_name, pretrained=pretrained, num_classes=num_classes)


def freeze_backbone(model: torch.nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = False
    if hasattr(model, "head") and hasattr(model.head, "weight"):
        for param in model.head.parameters():
            param.requires_grad = True


def load_weights(model: torch.nn.Module, checkpoint_path: Path) -> None:
    state = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state)
