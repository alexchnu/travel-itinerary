"""Full evaluation: run all models and produce comparison report."""

import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.config import REPORTS_DIR

logger = logging.getLogger(__name__)


def run_all_evaluations():
    from src.baselines import matrix_factorization, tfidf_content
    from src.config import DATA_PROCESSED, ATTRACTIONS_PARQUET

    logger.info("=== Running ALS baseline ===")
    als_metrics = matrix_factorization.run()

    logger.info("=== Running TF-IDF baseline ===")
    tfidf_metrics = tfidf_content.run()

    # Two-tower metrics should already be in the file from training
    metrics_path = REPORTS_DIR / "baseline_metrics.json"
    all_metrics = {}
    if metrics_path.exists():
        with open(metrics_path) as f:
            all_metrics = json.load(f)

    return all_metrics


def plot_comparison(metrics: dict, save_path: Path = None):
    if save_path is None:
        save_path = REPORTS_DIR / "model_comparison.png"

    models = list(metrics.keys())
    metric_names = ["ndcg_5", "ndcg_10", "recall_10"]
    labels = ["NDCG@5", "NDCG@10", "Recall@10"]
    colors = ["#A75D2C", "#1F4068", "#4A7C59"]

    x = np.arange(len(models))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, (metric, label, color) in enumerate(zip(metric_names, labels, colors)):
        values = [metrics[m].get(metric, 0) for m in models]
        bars = ax.bar(x + i * width, values, width, label=label, color=color, alpha=0.85)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Comparison: Recommendation Quality", fontsize=14)
    ax.set_xticks(x + width)
    ax.set_xticklabels([m.replace("_", " ").title() for m in models])
    ax.legend()
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    logger.info(f"Saved comparison plot to {save_path}")
    plt.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    metrics = run_all_evaluations()
    print(json.dumps(metrics, indent=2))
    plot_comparison(metrics)
