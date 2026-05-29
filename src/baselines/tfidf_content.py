"""TF-IDF cosine similarity content-based baseline."""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import REPORTS_DIR

logger = logging.getLogger(__name__)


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


def evaluate_tfidf(
    attractions: pd.DataFrame,
    test: pd.DataFrame,
) -> dict:
    # Fit TF-IDF on attraction descriptions
    vectorizer = TfidfVectorizer(max_features=10000, stop_words="english", ngram_range=(1, 2))
    attraction_texts = attractions["description"].fillna("").tolist()
    attraction_ids = attractions["attraction_id"].tolist()

    logger.info("Fitting TF-IDF on attractions...")
    item_matrix = vectorizer.fit_transform(attraction_texts)
    id_to_idx = {aid: i for i, aid in enumerate(attraction_ids)}

    ndcg_5_scores, ndcg_10_scores, recall_10_scores = [], [], []
    test_profiles = test["profile_id"].unique()

    logger.info(f"Evaluating {len(test_profiles)} profiles...")
    for pid in test_profiles:
        profile_test = test[test["profile_id"] == pid]
        profile_text = profile_test["profile_text"].iloc[0]
        relevant_ids = set(profile_test[profile_test["label"] == 1]["attraction_id"].tolist())
        if not relevant_ids:
            continue

        # Transform profile and compute cosine similarity
        profile_vec = vectorizer.transform([profile_text])
        sims = cosine_similarity(profile_vec, item_matrix).flatten()

        # Rank attractions by similarity
        ranked_indices = np.argsort(sims)[::-1]
        ranked_ids = [attraction_ids[i] for i in ranked_indices[:50]]

        relevances = [1 if aid in relevant_ids else 0 for aid in ranked_ids]
        ndcg_5_scores.append(_ndcg_at_k(relevances, 5))
        ndcg_10_scores.append(_ndcg_at_k(relevances, 10))
        recall_10_scores.append(_recall_at_k(ranked_ids, relevant_ids, 10))

    metrics = {
        "ndcg_5": float(np.mean(ndcg_5_scores)) if ndcg_5_scores else 0.0,
        "ndcg_10": float(np.mean(ndcg_10_scores)) if ndcg_10_scores else 0.0,
        "recall_10": float(np.mean(recall_10_scores)) if recall_10_scores else 0.0,
        "n_profiles_evaluated": len(ndcg_5_scores),
    }
    logger.info(f"TF-IDF baseline metrics: {metrics}")
    return metrics


def run(attractions_path: Path = None, test_path: Path = None) -> dict:
    from src.config import DATA_PROCESSED, ATTRACTIONS_PARQUET
    if attractions_path is None:
        attractions_path = ATTRACTIONS_PARQUET
    if test_path is None:
        test_path = DATA_PROCESSED / "test_pairs.parquet"

    attractions = pd.read_parquet(attractions_path)
    test = pd.read_parquet(test_path)
    metrics = evaluate_tfidf(attractions, test)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    existing = {}
    metrics_path = REPORTS_DIR / "baseline_metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            existing = json.load(f)
    existing["tfidf"] = metrics
    with open(metrics_path, "w") as f:
        json.dump(existing, f, indent=2)

    return metrics
