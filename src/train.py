"""Training script for the two-tower recommendation model."""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import InputExample, losses
from torch.utils.data import DataLoader

from src.config import (
    TRAIN_LR, TRAIN_BATCH, TRAIN_EPOCHS,
    MODEL_SAVE_PATH, DATA_PROCESSED, REPORTS_DIR,
    ATTRACTION_EMBEDDINGS, ATTRACTION_IDS, ATTRACTIONS_PARQUET,
)
from src.model import TwoTowerRecommender

logger = logging.getLogger(__name__)


def build_training_examples(train: pd.DataFrame) -> tuple[list[InputExample], list[InputExample]]:
    """Build two example sets:
    - mnrl_examples: positive pairs for MultipleNegativesRankingLoss
    - cosine_examples: all pairs with float label for CosineSimilarityLoss
    """
    mnrl_examples = []
    cosine_examples = []
    for _, row in train.iterrows():
        label = float(row["label"])
        cosine_examples.append(InputExample(
            texts=[row["profile_text"], row["attraction_description"]],
            label=label,
        ))
        if row["label"] == 1:
            mnrl_examples.append(InputExample(
                texts=[row["profile_text"], row["attraction_description"]],
            ))
    return mnrl_examples, cosine_examples


def _add_attraction_descriptions(pairs: pd.DataFrame, attractions: pd.DataFrame) -> pd.DataFrame:
    """Join attraction description onto training pairs."""
    desc_map = attractions.set_index("attraction_id")["description"].to_dict()
    pairs = pairs.copy()
    pairs["attraction_description"] = pairs["attraction_id"].map(desc_map).fillna("")
    return pairs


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


def evaluate_model(
    model: TwoTowerRecommender,
    test: pd.DataFrame,
    attractions: pd.DataFrame,
) -> dict:
    test = _add_attraction_descriptions(test, attractions)
    all_attractions = attractions.to_dict("records")

    # Precompute all embeddings for speed
    texts = [a.get("description", "") for a in all_attractions]
    logger.info("Encoding all attractions for evaluation...")
    embeddings = model.encode_batch(texts, show_progress=True)
    model.load_precomputed_embeddings(embeddings, [a["attraction_id"] for a in all_attractions])

    ndcg_5_scores, ndcg_10_scores, recall_10_scores = [], [], []
    for pid in test["profile_id"].unique():
        profile_test = test[test["profile_id"] == pid]
        profile_text = profile_test["profile_text"].iloc[0]
        relevant_ids = set(profile_test[profile_test["label"] == 1]["attraction_id"].tolist())
        if not relevant_ids:
            continue

        ranked = model.rank_attractions(profile_text, top_k=50)
        ranked_ids = [r["attraction_id"] for r in ranked]

        relevances = [1 if aid in relevant_ids else 0 for aid in ranked_ids]
        ndcg_5_scores.append(_ndcg_at_k(relevances, 5))
        ndcg_10_scores.append(_ndcg_at_k(relevances, 10))
        recall_10_scores.append(_recall_at_k(ranked_ids, relevant_ids, 10))

    return {
        "ndcg_5": float(np.mean(ndcg_5_scores)) if ndcg_5_scores else 0.0,
        "ndcg_10": float(np.mean(ndcg_10_scores)) if ndcg_10_scores else 0.0,
        "recall_10": float(np.mean(recall_10_scores)) if recall_10_scores else 0.0,
        "n_profiles_evaluated": len(ndcg_5_scores),
    }


def precompute_and_save_embeddings(model: TwoTowerRecommender, attractions: pd.DataFrame):
    texts = attractions["description"].fillna("").tolist()
    ids = attractions["attraction_id"].tolist()

    logger.info(f"Precomputing embeddings for {len(texts)} attractions...")
    embeddings = model.encode_batch(texts, show_progress=True)

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    np.save(ATTRACTION_EMBEDDINGS, embeddings)
    with open(ATTRACTION_IDS, "w") as f:
        json.dump(ids, f)
    logger.info(f"Saved embeddings to {ATTRACTION_EMBEDDINGS}")
    return embeddings, ids


def train(
    train_path: Path = None,
    val_path: Path = None,
    test_path: Path = None,
    attractions_path: Path = None,
    epochs: int = TRAIN_EPOCHS,
    batch_size: int = TRAIN_BATCH,
    lr: float = TRAIN_LR,
    save_path: Path = MODEL_SAVE_PATH,
) -> dict:
    from src.config import DATA_PROCESSED, ATTRACTIONS_PARQUET
    if train_path is None:
        train_path = DATA_PROCESSED / "train_pairs.parquet"
    if val_path is None:
        val_path = DATA_PROCESSED / "val_pairs.parquet"
    if test_path is None:
        test_path = DATA_PROCESSED / "test_pairs.parquet"
    if attractions_path is None:
        attractions_path = ATTRACTIONS_PARQUET

    train_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)
    attractions = pd.read_parquet(attractions_path)

    train_df = _add_attraction_descriptions(train_df, attractions)

    logger.info("Building training examples...")
    mnrl_examples, cosine_examples = build_training_examples(train_df)
    logger.info(f"Training on {len(mnrl_examples)} positive pairs (MNRL) + {len(cosine_examples)} all pairs (cosine)")

    model = TwoTowerRecommender()
    mnrl_loader = DataLoader(mnrl_examples, shuffle=True, batch_size=batch_size)
    cosine_loader = DataLoader(cosine_examples, shuffle=True, batch_size=batch_size)
    mnrl_loss = losses.MultipleNegativesRankingLoss(model.encoder)
    cosine_loss = losses.CosineSimilarityLoss(model.encoder)

    # Train with both objectives simultaneously
    warmup_steps = int(len(mnrl_loader) * epochs * 0.1)
    logger.info(f"Training for {epochs} epoch(s), warmup={warmup_steps} steps")

    model.encoder.fit(
        train_objectives=[(mnrl_loader, mnrl_loss), (cosine_loader, cosine_loss)],
        epochs=epochs,
        warmup_steps=warmup_steps,
        optimizer_params={"lr": lr},
        show_progress_bar=True,
    )

    model.save(save_path)

    logger.info("Evaluating on test set...")
    metrics = evaluate_model(model, test_df, attractions)
    logger.info(f"Two-tower metrics: {metrics}")

    precompute_and_save_embeddings(model, attractions)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    existing = {}
    metrics_path = REPORTS_DIR / "baseline_metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            existing = json.load(f)
    existing["two_tower"] = metrics
    with open(metrics_path, "w") as f:
        json.dump(existing, f, indent=2)

    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    metrics = train()
    print("Final metrics:", metrics)
