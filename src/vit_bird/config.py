"""Configuration helpers for the ViT bird project."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass
class Config:
    project_name: str = "vit-bird-classifier"
    data_dir: Path = Path("dataset")
    train_dir: Path = Path("dataset/train")
    val_dir: Path = Path("dataset/val")
    output_dir: Path = Path("outputs")
    checkpoint_dir: Path = Path("outputs/checkpoints")
    metrics_dir: Path = Path("outputs/metrics")
    class_map_path: Path = Path("outputs/class_indices.json")

    model_name: str = "vit_small_patch16_224"
    image_size: int = 224
    batch_size: int = 16
    epochs: int = 20
    lr: float = 3e-4
    weight_decay: float = 1e-4
    num_workers: int = 2
    seed: int = 42
    freeze_backbone: bool = False

    device: str = "auto"
    use_amp: bool = True
    log_interval: int = 20
    save_best_only: bool = True

    def ensure_dirs(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_dir.mkdir(parents=True, exist_ok=True)


def _resolve_paths(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Convert known path fields to Path objects."""
    path_fields = {
        "data_dir",
        "train_dir",
        "val_dir",
        "output_dir",
        "checkpoint_dir",
        "metrics_dir",
        "class_map_path",
    }
    resolved: Dict[str, Any] = {}
    for key, value in raw.items():
        if key in path_fields:
            resolved[key] = Path(value)
        else:
            resolved[key] = value
    return resolved


def load_config(path: Path | str) -> Config:
    """Load configuration from a YAML file."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    resolved = _resolve_paths(raw)
    return Config(**resolved)
