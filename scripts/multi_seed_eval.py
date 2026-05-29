#!/usr/bin/env python
"""Train + evaluate the model across multiple seeds for stability analysis."""

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from src.config import (
    DATA_PROCESSED, ATTRACTIONS_PARQUET, ATTRACTION_EMBEDDINGS,
    ATTRACTION_IDS, MODEL_SAVE_PATH, REPORTS_DIR,
)
from src.profile_generator import (
    generate_profiles, generate_training_pairs, stratified_split, BUDGET_MAP,
)
from src.model import TwoTowerRecommender
from src.train import train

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


def evaluate_retrieval(model, profiles, attraction_dicts):
    ndcg5s, ndcg10s = [], []
    for p in profiles:
        relevant = _all_matching(p, attraction_dicts)
        if not relevant:
            continue
        ranked = model.rank_attractions(p["profile_text"], top_k=50)
        ranked_ids = [r["attraction_id"] for r in ranked]
        relevances = [1 if aid in relevant else 0 for aid in ranked_ids]
        ndcg5s.append(_ndcg_at_k(relevances, 5))
        ndcg10s.append(_ndcg_at_k(relevances, 10))
    return float(np.mean(ndcg5s)), float(np.mean(ndcg10s))


def run_one_seed(seed: int) -> dict:
    logger.info(f"=== Seed {seed} ===")
    attractions = pd.read_parquet(ATTRACTIONS_PARQUET)

    # Generate profiles + pairs with this seed
    profiles = generate_profiles(n=500, seed=seed)
    pairs = generate_training_pairs(profiles, attractions, seed=seed)
    train_df, val_df, test_df = stratified_split(pairs, profiles, seed=seed)

    seed_dir = DATA_PROCESSED / f"seed_{seed}"
    seed_dir.mkdir(exist_ok=True)
    train_df.to_parquet(seed_dir / "train_pairs.parquet", index=False)
    val_df.to_parquet(seed_dir / "val_pairs.parquet", index=False)
    test_df.to_parquet(seed_dir / "test_pairs.parquet", index=False)

    model_path = MODEL_SAVE_PATH.parent / f"seed_{seed}"
    metrics_subsample = train(
        train_path=seed_dir / "train_pairs.parquet",
        val_path=seed_dir / "val_pairs.parquet",
        test_path=seed_dir / "test_pairs.parquet",
        save_path=model_path,
    )

    # Retrieval-style eval
    model = TwoTowerRecommender(model_path=model_path)
    # Precompute embeddings
    texts = attractions["description"].fillna("").tolist()
    ids = attractions["attraction_id"].tolist()
    embeddings = model.encode_batch(texts)
    model.load_precomputed_embeddings(embeddings, ids)

    attraction_dicts = attractions.to_dict("records")
    test_profile_ids = set(test_df["profile_id"].unique())
    test_profiles = [p for p in profiles if p["profile_id"] in test_profile_ids]
    n5_ret, n10_ret = evaluate_retrieval(model, test_profiles, attraction_dicts)

    return {
        "seed": seed,
        "subsample": metrics_subsample,
        "retrieval": {"ndcg_5": n5_ret, "ndcg_10": n10_ret},
    }


def main():
    seeds = [42, 123, 7]
    results = []
    for s in seeds:
        results.append(run_one_seed(s))

    # Aggregate
    sub_n5 = [r["subsample"]["ndcg_5"] for r in results]
    sub_n10 = [r["subsample"]["ndcg_10"] for r in results]
    ret_n5 = [r["retrieval"]["ndcg_5"] for r in results]
    ret_n10 = [r["retrieval"]["ndcg_10"] for r in results]

    summary = {
        "seeds": seeds,
        "subsample_ndcg_5": {"mean": float(np.mean(sub_n5)), "std": float(np.std(sub_n5)), "values": sub_n5},
        "subsample_ndcg_10": {"mean": float(np.mean(sub_n10)), "std": float(np.std(sub_n10)), "values": sub_n10},
        "retrieval_ndcg_5": {"mean": float(np.mean(ret_n5)), "std": float(np.std(ret_n5)), "values": ret_n5},
        "retrieval_ndcg_10": {"mean": float(np.mean(ret_n10)), "std": float(np.std(ret_n10)), "values": ret_n10},
        "per_seed": results,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / "multi_seed_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== Multi-seed summary ===")
    print(f"Subsample NDCG@5:  {summary['subsample_ndcg_5']['mean']:.4f} ± {summary['subsample_ndcg_5']['std']:.4f}")
    print(f"Subsample NDCG@10: {summary['subsample_ndcg_10']['mean']:.4f} ± {summary['subsample_ndcg_10']['std']:.4f}")
    print(f"Retrieval NDCG@5:  {summary['retrieval_ndcg_5']['mean']:.4f} ± {summary['retrieval_ndcg_5']['std']:.4f}")
    print(f"Retrieval NDCG@10: {summary['retrieval_ndcg_10']['mean']:.4f} ± {summary['retrieval_ndcg_10']['std']:.4f}")


if __name__ == "__main__":
    main()
