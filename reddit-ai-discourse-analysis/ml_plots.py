#!/usr/bin/env python3
"""
Generate ML results plots from local CSV outputs (mimics nlp_plots.py style).
Inputs (expected):
  data/csv/ml/results/comments/metrics/*.csv
  data/csv/ml/results/comments/confusion/*.csv
Outputs:
  ml_insights.png  (top-level)
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import pandas as pd
import matplotlib.pyplot as plt


def _latest_csv(dir_path: Path) -> Path:
    files = sorted(dir_path.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found under: {dir_path}")
    return files[-1]


def load_metrics_and_confusion(base_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load the most recent metrics CSV and confusion CSV.
    Metrics CSV expected columns: metric, value
    Confusion CSV expected columns: label, prediction, count
    """
    metrics_csv = _latest_csv(base_dir / "metrics")
    confusion_csv = _latest_csv(base_dir / "confusion")

    m = pd.read_csv(metrics_csv)
    m.columns = [c.strip() for c in m.columns]

    cm = pd.read_csv(confusion_csv)
    cm.columns = [c.strip() for c in cm.columns]
    return m, cm


def make_plots(metrics: pd.DataFrame, confusion: pd.DataFrame, out_path: Path) -> None:
    """
    Left: bar chart of metrics (AUC/Accuracy/F1)
    Right: confusion matrix heatmap
    """
    # Normalize metrics for display order
    display_order = ["auc", "accuracy", "f1", "train_seconds"]
    metrics["metric"] = metrics["metric"].astype(str)
    metrics["metric_lower"] = metrics["metric"].str.lower()
    metrics_sorted = (
        metrics.assign(order=metrics["metric_lower"].apply(lambda x: display_order.index(x) if x in display_order else 999))
        .sort_values(["order", "metric_lower"])
    )

    # Build confusion pivot
    if {"label", "prediction", "count"}.issubset(confusion.columns):
        pivot = confusion.pivot_table(index="label", columns="prediction", values="count", fill_value=0)
    else:
        raise ValueError("Confusion CSV must have columns: label, prediction, count")

    # Plot
    plt.figure(figsize=(12, 5))

    # Left: Metrics
    ax1 = plt.subplot(1, 2, 1)
    # Separate time from scores so we can scale y-axis properly
    scores = metrics_sorted[~metrics_sorted["metric_lower"].eq("train_seconds")]
    times = metrics_sorted[metrics_sorted["metric_lower"].eq("train_seconds")]

    if not scores.empty:
        ax1.bar(scores["metric"], scores["value"], color="#1b9e77")
        ax1.set_ylim(0, 1)
    if not times.empty:
        for i, row in times.iterrows():
            ax1.text(
                x=len(scores) - 0.5 if not scores.empty else 0.0,
                y=0.02,
                s=f"train_seconds ≈ {row['value']:.1f}",
                fontsize=9,
                bbox=dict(facecolor="white", alpha=0.6, edgecolor="none"),
            )
    ax1.set_title("Model Metrics (comments)")
    ax1.set_ylabel("Score")
    ax1.set_xlabel("Metric")

    # Right: Confusion matrix
    ax2 = plt.subplot(1, 2, 2)
    im = ax2.imshow(pivot.values, cmap="Blues")
    ax2.set_title("Confusion Matrix (comments)")
    ax2.set_xlabel("prediction")
    ax2.set_ylabel("label")
    ax2.set_xticks(range(pivot.shape[1]))
    ax2.set_yticks(range(pivot.shape[0]))
    ax2.set_xticklabels(pivot.columns.astype(str), rotation=0)
    ax2.set_yticklabels(pivot.index.astype(str))
    # annotate cells
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax2.text(j, i, f"{pivot.values[i, j]:,}", ha="center", va="center", color="black", fontsize=9)
    plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main() -> int:
    base = Path("data/csv/ml/results/comments")
    out_path = Path("ml_insights.png")
    metrics, confusion = load_metrics_and_confusion(base)
    make_plots(metrics, confusion, out_path)
    print(f"Wrote plot to {out_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


