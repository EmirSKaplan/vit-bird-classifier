from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from vit_bird.config import Config, load_config
from vit_bird.model import build_model, load_weights
from vit_bird.predict import predict_batch
from vit_bird.utils import configure_logging, get_device, load_json


def collect_images(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Input path not found: {path}")
    exts = {".jpg", ".jpeg", ".png"}
    return [p for p in path.iterdir() if p.suffix.lower() in exts]


def apply_overrides(config: Config, args: argparse.Namespace) -> Config:
    if args.device:
        config.device = args.device
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict bird species with ViT")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    configure_logging()
    config = load_config(args.config)
    config = apply_overrides(config, args)
    config.ensure_dirs()

    device = get_device(config.device)
    class_map = load_json(config.class_map_path)
    class_names = [name for name, _ in sorted(class_map.items(), key=lambda x: x[1])]

    model = build_model(config.model_name, num_classes=len(class_names), pretrained=False)
    checkpoint = args.checkpoint or (config.checkpoint_dir / "best.pt")
    load_weights(model, checkpoint)
    model.to(device)

    image_paths = collect_images(args.input)
    results = predict_batch(
        model=model,
        image_paths=image_paths,
        class_map=class_map,
        image_size=config.image_size,
        device=device,
    )
    for path, label, confidence in results:
        print(f"{path.name} -> {label} ({confidence:.4f})")


if __name__ == "__main__":
    main()
