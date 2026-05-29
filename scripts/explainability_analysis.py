#!/usr/bin/env python
"""Explainability analysis for the two-tower model.
Covers Thesis Section 4.3 — Підвищення пояснюваності моделі.

Uses embedding space analysis (no external explainability library needed):
1. Cosine similarity heatmap: profile templates vs attraction types
2. Nearest-neighbour probing: what does the model "think" each profile means?
3. Embedding t-SNE visualisation
"""

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    ATTRACTIONS_PARQUET, MODEL_SAVE_PATH, REPORTS_DIR,
    ATTRACTION_EMBEDDINGS, ATTRACTION_IDS,
)
from src.model import TwoTowerRecommender
from src.profile_generator import generate_profiles, PROFILE_TEMPLATES

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def load_model_and_data():
    attractions = pd.read_parquet(ATTRACTIONS_PARQUET)
    model = TwoTowerRecommender(model_path=MODEL_SAVE_PATH)
    embeddings = np.load(ATTRACTION_EMBEDDINGS)
    with open(ATTRACTION_IDS) as f:
        ids = json.load(f)
    model.load_precomputed_embeddings(embeddings, ids)
    return model, attractions, embeddings, ids


# === 1. Profile–Type similarity heatmap ===
def profile_type_heatmap(model, attractions, embeddings, ids):
    """For each profile template, compute mean cosine similarity to each interest type cluster."""
    profiles = PROFILE_TEMPLATES

    # Group attraction embeddings by interest type
    type_to_indices = {}
    attraction_dicts = attractions.to_dict("records")
    id_to_idx = {aid: i for i, aid in enumerate(ids)}
    for a in attraction_dicts:
        types = a.get("interest_types", [])
        if types is None:
            continue
        for t in list(types):
            if t not in type_to_indices:
                type_to_indices[t] = []
            idx = id_to_idx.get(str(a["attraction_id"]))
            if idx is not None:
                type_to_indices[t].append(idx)

    # Compute mean embedding per type
    type_names = sorted(type_to_indices.keys())
    type_centroids = {}
    for t in type_names:
        idxs = type_to_indices[t]
        centroid = embeddings[idxs].mean(axis=0)
        centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
        type_centroids[t] = centroid

    # Encode each profile template
    profile_names = [t["name"] for t in profiles]
    profile_texts = [t["description_template"] for t in profiles]
    profile_embs = model.encode_batch(profile_texts)

    # Build heatmap
    matrix = np.zeros((len(profile_names), len(type_names)))
    for i, p_emb in enumerate(profile_embs):
        for j, t in enumerate(type_names):
            matrix[i, j] = float(np.dot(p_emb, type_centroids[t]))

    fig, ax = plt.subplots(figsize=(14, 8))
    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(type_names)))
    ax.set_xticklabels(type_names, rotation=45, ha="right", fontsize=10)
    ax.set_yticks(range(len(profile_names)))
    ax.set_yticklabels(profile_names, fontsize=10)
    for i in range(len(profile_names)):
        for j in range(len(type_names)):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                    fontsize=8, color="white" if matrix[i, j] > 0.5 else "black")
    ax.set_title("Profile–Type Cosine Similarity (Embedding Space)", fontsize=13)
    ax.set_xlabel("Attraction Interest Type")
    ax.set_ylabel("Profile Template")
    plt.colorbar(im, ax=ax, label="Cosine Similarity")
    plt.tight_layout()
    path = REPORTS_DIR / "explainability_heatmap.png"
    plt.savefig(path, dpi=150)
    logger.info(f"Saved heatmap to {path}")
    plt.close()
    return matrix, profile_names, type_names


# === 2. Nearest-neighbour probing ===
def nearest_neighbour_probe(model, attractions, embeddings, ids):
    """For each profile template, show the top-5 nearest attractions and their types."""
    profiles = PROFILE_TEMPLATES
    attraction_dicts = attractions.to_dict("records")
    id_to_attr = {str(a["attraction_id"]): a for a in attraction_dicts}

    results = {}
    for t in profiles:
        profile_emb = model.encode_profile(t["description_template"])
        scores = embeddings @ profile_emb
        top_indices = np.argsort(scores)[::-1][:5]
        top_items = []
        for idx in top_indices:
            aid = ids[idx]
            a = id_to_attr.get(aid, {})
            types = list(a.get("interest_types", [])) if a.get("interest_types") is not None else []
            top_items.append({
                "name": a.get("name", "?"),
                "types": types,
                "score": round(float(scores[idx]), 4),
                "price_level": a.get("price_level", 0),
                "rating": round(a.get("avg_rating", 0), 1),
            })
        results[t["name"]] = {
            "expected_interests": t["interests"],
            "top_5": top_items,
        }
    return results


# === 3. t-SNE visualisation ===
def tsne_visualization(model, attractions, embeddings, ids):
    """2D t-SNE of attraction embeddings colored by interest type + profile template positions."""
    from sklearn.manifold import TSNE

    # Subsample for speed
    rng = np.random.RandomState(42)
    n_sample = min(2000, len(embeddings))
    sample_idx = rng.choice(len(embeddings), n_sample, replace=False)
    sample_embs = embeddings[sample_idx]

    attraction_dicts = attractions.to_dict("records")
    id_to_type = {}
    for a in attraction_dicts:
        types = a.get("interest_types", [])
        if types is not None and len(list(types)) > 0:
            id_to_type[str(a["attraction_id"])] = list(types)[0]
        else:
            id_to_type[str(a["attraction_id"])] = "other"

    sample_types = [id_to_type.get(ids[i], "other") for i in sample_idx]

    # Also encode profile templates
    profile_texts = [t["description_template"] for t in PROFILE_TEMPLATES]
    profile_embs = model.encode_batch(profile_texts)
    profile_names = [t["name"] for t in PROFILE_TEMPLATES]

    all_embs = np.vstack([sample_embs, profile_embs])
    logger.info(f"Running t-SNE on {len(all_embs)} points...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
    coords = tsne.fit_transform(all_embs)

    attr_coords = coords[:n_sample]
    prof_coords = coords[n_sample:]

    # Color map
    unique_types = sorted(set(sample_types))
    type_colors = {}
    cmap = plt.cm.get_cmap("tab20", len(unique_types))
    for i, t in enumerate(unique_types):
        type_colors[t] = cmap(i)

    fig, ax = plt.subplots(figsize=(14, 10))
    for t in unique_types:
        mask = [i for i, st in enumerate(sample_types) if st == t]
        if not mask:
            continue
        ax.scatter(attr_coords[mask, 0], attr_coords[mask, 1],
                   c=[type_colors[t]], label=t, alpha=0.4, s=10)

    # Overlay profile templates
    for i, name in enumerate(profile_names):
        ax.scatter(prof_coords[i, 0], prof_coords[i, 1],
                   c="black", marker="*", s=200, zorder=10)
        ax.annotate(name, (prof_coords[i, 0], prof_coords[i, 1]),
                    fontsize=8, fontweight="bold",
                    xytext=(5, 5), textcoords="offset points")

    ax.set_title("t-SNE of Attraction Embeddings + Profile Templates", fontsize=13)
    ax.legend(loc="upper right", fontsize=8, markerscale=3)
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    plt.tight_layout()
    path = REPORTS_DIR / "explainability_tsne.png"
    plt.savefig(path, dpi=150)
    logger.info(f"Saved t-SNE plot to {path}")
    plt.close()


def main():
    model, attractions, embeddings, ids = load_model_and_data()

    logger.info("=== 1. Profile-Type Heatmap ===")
    matrix, pnames, tnames = profile_type_heatmap(model, attractions, embeddings, ids)

    logger.info("=== 2. Nearest-Neighbour Probe ===")
    nn_results = nearest_neighbour_probe(model, attractions, embeddings, ids)
    for pname, data in nn_results.items():
        top = data["top_5"][0]
        logger.info(f"  {pname}: expects {data['expected_interests']} → top-1 = '{top['name']}' ({top['types']})")

    logger.info("=== 3. t-SNE Visualisation ===")
    tsne_visualization(model, attractions, embeddings, ids)

    # Save all results
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "heatmap_matrix": matrix.tolist(),
        "heatmap_profiles": pnames,
        "heatmap_types": tnames,
        "nearest_neighbours": nn_results,
    }
    with open(REPORTS_DIR / "explainability_results.json", "w") as f:
        json.dump(report, f, indent=2)
    logger.info("Done.")


if __name__ == "__main__":
    main()
