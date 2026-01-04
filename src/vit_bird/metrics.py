"""Metrics helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix


def compute_metrics(
    y_true: List[int],
    y_pred: List[int],
    class_names: List[str],
) -> Tuple[Dict[str, Dict[str, float]], pd.DataFrame]:
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred)
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    return report, cm_df


def save_metrics(
    report: Dict[str, Dict[str, float]],
    cm_df: pd.DataFrame,
    metrics_dir: Path,
) -> None:
    metrics_dir.mkdir(parents=True, exist_ok=True)
    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(metrics_dir / "classification_report.csv")
    cm_df.to_csv(metrics_dir / "confusion_matrix.csv")

    plt.figure(figsize=(12, 9))
    sns.heatmap(cm_df, annot=False, cmap="Blues")
    plt.title("Confusion Matrix - ViT")
    plt.tight_layout()
    plt.savefig(metrics_dir / "confusion_matrix.png")
    plt.close()
