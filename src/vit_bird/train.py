"""Training routines."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import torch
from torch import nn, optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from .config import Config
from .data import create_dataloaders
from .evaluate import evaluate_loader
from .model import build_model, freeze_backbone
from .utils import get_device, save_json, set_seed


def _train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler | None,
    use_amp: bool,
    log_interval: int,
) -> float:
    model.train()
    running_loss = 0.0
    for step, (images, labels) in enumerate(loader, start=1):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        if use_amp and scaler is not None:
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        running_loss += loss.item()
        if log_interval and step % log_interval == 0:
            logging.info("Step %s/%s - loss: %.4f", step, len(loader), loss.item())

    return running_loss / max(len(loader), 1)


def train_model(config: Config) -> Tuple[Path, float]:
    config.ensure_dirs()
    set_seed(config.seed)
    device = get_device(config.device)
    logging.info("Using device: %s", device)

    train_loader, val_loader, class_to_idx = create_dataloaders(
        train_dir=config.train_dir,
        val_dir=config.val_dir,
        image_size=config.image_size,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
    )
    save_json(class_to_idx, config.class_map_path)
    class_names = [name for name, _ in sorted(class_to_idx.items(), key=lambda x: x[1])]

    model = build_model(config.model_name, num_classes=len(class_names), pretrained=True)
    if config.freeze_backbone:
        freeze_backbone(model)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(params, lr=config.lr, weight_decay=config.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=config.epochs)

    scaler = torch.cuda.amp.GradScaler() if config.use_amp and device.type == "cuda" else None
    use_amp = scaler is not None

    best_acc = 0.0
    best_path = config.checkpoint_dir / "best.pt"
    last_path = config.checkpoint_dir / "last.pt"

    for epoch in range(1, config.epochs + 1):
        avg_loss = _train_one_epoch(
            model=model,
            loader=train_loader,
            device=device,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            use_amp=use_amp,
            log_interval=config.log_interval,
        )
        scheduler.step()
        val_acc, _, _ = evaluate_loader(model, val_loader, device)
        logging.info(
            "Epoch %s/%s - loss: %.4f - val_acc: %.4f",
            epoch,
            config.epochs,
            avg_loss,
            val_acc,
        )

        torch.save(model.state_dict(), last_path)
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), best_path)
            logging.info("New best checkpoint saved: %.4f", best_acc)

    return best_path, best_acc
