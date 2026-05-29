#!/usr/bin/env python
"""Robustness analysis: noise sensitivity, data size impact, edge cases.
Covers Thesis Section 4.2 — Визначення стійкості."""

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from src.config import (
    DATA_PROCESSED, ATTRACTIONS_PARQUET, MODEL_SAVE_PATH, REPORTS_DIR,
    ATTRACTION_EMBEDDINGS, ATTRACTION_IDS,
)
from src.model import TwoTowerRecommender
from src.profile_generator import generate_profiles, BUDGET_MAP

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _get_types(attr):
    t = attr.get("interest_types", [])
    return set(list(t)) if t is not None else set()


def _all_matching(profile, attraction_dicts):
    pi = set(profile["interests"])
    pb = BUDGET_MAP.get(profile["budget"], 2)
    return set(
        str(a["attraction_id"]) for a in attraction_dicts
        if _get_types(a).intersection(pi)
        and a.get("price_level", 2) <= pb + 1
        and a.get("avg_rating", 0) >= 3.5
    )


def _ndcg_at_k(relevances, k):
    relevances = relevances[:k]
    dcg = sum((2 ** r - 1) / np.log2(i + 2) for i, r in enumerate(relevances))
    ideal = sorted(relevances, reverse=True)
    idcg = sum((2 ** r - 1) / np.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def eval_profiles(model, profiles, attraction_dicts):
    ndcg5s = []
    for p in profiles:
        relevant = _all_matching(p, attraction_dicts)
        if not relevant:
            continue
        ranked = model.rank_attractions(p["profile_text"], top_k=50)
        ranked_ids = [r["attraction_id"] for r in ranked]
        relevances = [1 if aid in relevant else 0 for aid in ranked_ids]
        ndcg5s.append(_ndcg_at_k(relevances, 5))
    return float(np.mean(ndcg5s)) if ndcg5s else 0.0


def load_model_and_data():
    attractions = pd.read_parquet(ATTRACTIONS_PARQUET)
    attraction_dicts = attractions.to_dict("records")
    model = TwoTowerRecommender(model_path=MODEL_SAVE_PATH)
    embeddings = np.load(ATTRACTION_EMBEDDINGS)
    with open(ATTRACTION_IDS) as f:
        ids = json.load(f)
    model.load_precomputed_embeddings(embeddings, ids)
    return model, attractions, attraction_dicts


# === Test 1: Input noise sensitivity ===
def test_noise_sensitivity(model, attraction_dicts):
    """Inject typos, truncation, and irrelevant text into profile queries."""
    import random
    rng = random.Random(42)
    profiles = generate_profiles(n=50, seed=42)
    results = {}

    # Baseline (clean)
    results["clean"] = eval_profiles(model, profiles, attraction_dicts)

    # Typo injection: swap 10% of characters
    noisy_profiles = []
    for p in profiles:
        text = list(p["profile_text"])
        n_swap = max(1, int(len(text) * 0.10))
        for _ in range(n_swap):
            i = rng.randrange(len(text))
            text[i] = chr(rng.randint(ord("a"), ord("z")))
        noisy_profiles.append({**p, "profile_text": "".join(text)})
    results["typos_10pct"] = eval_profiles(model, noisy_profiles, attraction_dicts)

    # Typo injection: swap 20% of characters
    noisy_profiles = []
    for p in profiles:
        text = list(p["profile_text"])
        n_swap = max(1, int(len(text) * 0.20))
        for _ in range(n_swap):
            i = rng.randrange(len(text))
            text[i] = chr(rng.randint(ord("a"), ord("z")))
        noisy_profiles.append({**p, "profile_text": "".join(text)})
    results["typos_20pct"] = eval_profiles(model, noisy_profiles, attraction_dicts)

    # Truncation: use only first 30% of text
    truncated = [{**p, "profile_text": p["profile_text"][:int(len(p["profile_text"]) * 0.3)]} for p in profiles]
    results["truncated_30pct"] = eval_profiles(model, truncated, attraction_dicts)

    # Irrelevant prefix
    noisy_profiles = [{**p, "profile_text": "The weather is nice today. I like pizza. " + p["profile_text"]} for p in profiles]
    results["irrelevant_prefix"] = eval_profiles(model, noisy_profiles, attraction_dicts)

    # Empty-ish input
    minimal = [{**p, "profile_text": " ".join(p["interests"])} for p in profiles]
    results["minimal_keywords_only"] = eval_profiles(model, minimal, attraction_dicts)

    return results


# === Test 2: Data size sensitivity ===
def test_data_size_sensitivity(model, attraction_dicts):
    """Evaluate with varying numbers of profiles to test consistency."""
    results = {}
    for n in [10, 25, 50, 100, 200, 500]:
        profiles = generate_profiles(n=n, seed=42)
        ndcg = eval_profiles(model, profiles, attraction_dicts)
        results[f"n={n}"] = ndcg
    return results


# === Test 3: Edge case profiles ===
def test_edge_cases(model, attraction_dicts):
    """Test with adversarial/unusual profile descriptions."""
    edge_cases = [
        {
            "name": "empty_string",
            "profile_text": "",
            "interests": ["food"],
            "budget": "medium",
        },
        {
            "name": "single_word",
            "profile_text": "museums",
            "interests": ["culture"],
            "budget": "medium",
        },
        {
            "name": "very_long",
            "profile_text": ("I love museums and history. " * 100),
            "interests": ["culture", "history"],
            "budget": "medium",
        },
        {
            "name": "foreign_language",
            "profile_text": "Я люблю музеї та історичні пам'ятки. Хочу відвідати парки.",
            "interests": ["culture", "history", "nature"],
            "budget": "medium",
        },
        {
            "name": "contradictory",
            "profile_text": "I hate restaurants and food. I only want museums but I also want nightlife bars and clubs.",
            "interests": ["culture", "nightlife"],
            "budget": "medium",
        },
        {
            "name": "numeric_gibberish",
            "profile_text": "12345 67890 @#$%^ &*() food museum",
            "interests": ["food", "culture"],
            "budget": "medium",
        },
    ]

    results = {}
    for case in edge_cases:
        p = {**case, "profile_id": 0, "pace": "moderate"}
        relevant = _all_matching(p, attraction_dicts)
        ranked = model.rank_attractions(p["profile_text"], top_k=10)
        ranked_ids = [r["attraction_id"] for r in ranked]
        top_types = []
        for aid in ranked_ids[:5]:
            for a in attraction_dicts:
                if str(a["attraction_id"]) == aid:
                    top_types.append(list(_get_types(a)))
                    break
        relevances = [1 if aid in relevant else 0 for aid in ranked_ids]
        results[case["name"]] = {
            "ndcg_5": _ndcg_at_k(relevances, 5),
            "top_5_types": top_types,
            "score_range": [round(ranked[0]["relevance_score"], 4), round(ranked[-1]["relevance_score"], 4)] if ranked else [],
        }
    return results


def main():
    model, attractions, attraction_dicts = load_model_and_data()

    logger.info("=== Test 1: Noise sensitivity ===")
    noise_results = test_noise_sensitivity(model, attraction_dicts)
    for k, v in noise_results.items():
        logger.info(f"  {k}: NDCG@5 = {v:.4f}")

    logger.info("=== Test 2: Data size sensitivity ===")
    size_results = test_data_size_sensitivity(model, attraction_dicts)
    for k, v in size_results.items():
        logger.info(f"  {k}: NDCG@5 = {v:.4f}")

    logger.info("=== Test 3: Edge cases ===")
    edge_results = test_edge_cases(model, attraction_dicts)
    for name, res in edge_results.items():
        logger.info(f"  {name}: NDCG@5 = {res['ndcg_5']:.4f}, score_range = {res['score_range']}")

    all_results = {
        "noise_sensitivity": noise_results,
        "data_size_sensitivity": size_results,
        "edge_cases": edge_results,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / "robustness_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"Saved to {REPORTS_DIR / 'robustness_results.json'}")


if __name__ == "__main__":
    main()
