"""Evaluation routines."""

from __future__ import annotations

from typing import List, Tuple

import torch
from torch.utils.data import DataLoader

from .metrics import compute_metrics, save_metrics


@torch.no_grad()
def evaluate_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[float, List[int], List[int]]:
    model.eval()
    correct = 0
    total = 0
    y_true: List[int] = []
    y_pred: List[int] = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        preds = torch.argmax(outputs, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())

    accuracy = correct / total if total else 0.0
    return accuracy, y_true, y_pred


def run_full_evaluation(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: List[str],
    metrics_dir,
) -> float:
    accuracy, y_true, y_pred = evaluate_loader(model, loader, device)
    report, cm_df = compute_metrics(y_true, y_pred, class_names)
    save_metrics(report, cm_df, metrics_dir)
    return accuracy
