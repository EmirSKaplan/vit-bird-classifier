from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from vit_bird.config import Config, load_config
from vit_bird.train import train_model
from vit_bird.utils import configure_logging


def apply_overrides(config: Config, args: argparse.Namespace) -> Config:
    if args.device:
        config.device = args.device
    if args.epochs is not None:
        config.epochs = args.epochs
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.lr is not None:
        config.lr = args.lr
    if args.freeze_backbone:
        config.freeze_backbone = True
    if args.no_amp:
        config.use_amp = False
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ViT bird classifier")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    configure_logging()
    config = load_config(args.config)
    config = apply_overrides(config, args)
    checkpoint_path, best_acc = train_model(config)
    print(f"Best checkpoint: {checkpoint_path} (acc={best_acc:.4f})")


if __name__ == "__main__":
    main()
