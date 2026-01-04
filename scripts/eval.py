from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from vit_bird.config import Config, load_config
from vit_bird.data import create_dataloaders
from vit_bird.evaluate import run_full_evaluation
from vit_bird.model import build_model, load_weights
from vit_bird.utils import configure_logging, get_device, load_json


def apply_overrides(config: Config, args: argparse.Namespace) -> Config:
    if args.device:
        config.device = args.device
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ViT bird classifier")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()

    configure_logging()
    config = load_config(args.config)
    config = apply_overrides(config, args)
    config.ensure_dirs()

    device = get_device(config.device)
    class_map = load_json(config.class_map_path)
    class_names = [name for name, _ in sorted(class_map.items(), key=lambda x: x[1])]

    _, val_loader, _ = create_dataloaders(
        train_dir=config.train_dir,
        val_dir=config.val_dir,
        image_size=config.image_size,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = build_model(config.model_name, num_classes=len(class_names), pretrained=False)
    checkpoint = args.checkpoint or (config.checkpoint_dir / "best.pt")
    load_weights(model, checkpoint)
    model.to(device)

    acc = run_full_evaluation(
        model=model,
        loader=val_loader,
        device=device,
        class_names=class_names,
        metrics_dir=config.metrics_dir,
    )
    print(f"Validation accuracy: {acc:.4f}")


if __name__ == "__main__":
    main()
