"""Implicit ALS matrix factorization baseline."""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.config import REPORTS_DIR

logger = logging.getLogger(__name__)


def _build_interaction_matrix(
    train: pd.DataFrame,
) -> tuple[sp.csr_matrix, dict, dict]:
    """Build sparse user-item matrix from training pairs."""
    profile_ids = train["profile_id"].unique().tolist()
    attraction_ids = train["attraction_id"].unique().tolist()

    profile_idx = {pid: i for i, pid in enumerate(profile_ids)}
    attraction_idx = {aid: i for i, aid in enumerate(attraction_ids)}

    positives = train[train["label"] == 1]
    rows = positives["profile_id"].map(profile_idx).values
    cols = positives["attraction_id"].map(attraction_idx).values
    data = np.ones(len(rows))

    matrix = sp.csr_matrix(
        (data, (rows, cols)),
        shape=(len(profile_ids), len(attraction_ids)),
    )
    return matrix, profile_idx, attraction_idx


def _ndcg_at_k(relevances: list[int], k: int) -> float:
    relevances = relevances[:k]
    dcg = sum((2**r - 1) / np.log2(i + 2) for i, r in enumerate(relevances))
    ideal = sorted(relevances, reverse=True)
    idcg = sum((2**r - 1) / np.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def _recall_at_k(retrieved: list, relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def evaluate_als(
    train: pd.DataFrame,
    test: pd.DataFrame,
    factors: int = 64,
    iterations: int = 15,
) -> dict:
    try:
        import implicit
    except ImportError:
        logger.warning("implicit not installed; skipping ALS baseline")
        return {"ndcg_5": 0.0, "ndcg_10": 0.0, "recall_10": 0.0}

    matrix, profile_idx, attraction_idx = _build_interaction_matrix(train)
    idx_to_attraction = {v: k for k, v in attraction_idx.items()}

    model = implicit.als.AlternatingLeastSquares(
        factors=factors, iterations=iterations, use_gpu=False
    )
    model.fit(matrix.T)  # item-user matrix

    ndcg_5_scores, ndcg_10_scores, recall_10_scores = [], [], []
    test_profiles = test["profile_id"].unique()

    for pid in test_profiles:
        if pid not in profile_idx:
            continue
        user_idx = profile_idx[pid]
        profile_test = test[test["profile_id"] == pid]
        relevant_ids = set(profile_test[profile_test["label"] == 1]["attraction_id"].tolist())
        if not relevant_ids:
            continue

        # Get recommendations
        n_items = len(attraction_idx)
        scores, items = model.recommend(
            user_idx, matrix[user_idx], N=min(n_items, 50), filter_already_liked_items=False
        )
        recommended_ids = [idx_to_attraction[i] for i in items if i in idx_to_attraction]

        # Compute binary relevance
        relevances = [1 if aid in relevant_ids else 0 for aid in recommended_ids]
        ndcg_5_scores.append(_ndcg_at_k(relevances, 5))
        ndcg_10_scores.append(_ndcg_at_k(relevances, 10))
        recall_10_scores.append(_recall_at_k(recommended_ids, relevant_ids, 10))

    metrics = {
        "ndcg_5": float(np.mean(ndcg_5_scores)) if ndcg_5_scores else 0.0,
        "ndcg_10": float(np.mean(ndcg_10_scores)) if ndcg_10_scores else 0.0,
        "recall_10": float(np.mean(recall_10_scores)) if recall_10_scores else 0.0,
        "n_profiles_evaluated": len(ndcg_5_scores),
    }
    logger.info(f"ALS baseline metrics: {metrics}")
    return metrics


def run(train_path: Path = None, test_path: Path = None) -> dict:
    from src.config import DATA_PROCESSED
    if train_path is None:
        train_path = DATA_PROCESSED / "train_pairs.parquet"
    if test_path is None:
        test_path = DATA_PROCESSED / "test_pairs.parquet"

    train = pd.read_parquet(train_path)
    test = pd.read_parquet(test_path)
    metrics = evaluate_als(train, test)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    existing = {}
    metrics_path = REPORTS_DIR / "baseline_metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            existing = json.load(f)
    existing["als"] = metrics
    with open(metrics_path, "w") as f:
        json.dump(existing, f, indent=2)

    return metrics
