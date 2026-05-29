"""Two-tower recommendation model using sentence-transformers."""

import logging
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

from src.config import BASE_MODEL, MODEL_SAVE_PATH

logger = logging.getLogger(__name__)


class TwoTowerRecommender:
    def __init__(
        self,
        base_model: str = BASE_MODEL,
        model_path: Path = None,
    ):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {device}")
        if model_path and Path(model_path).exists():
            logger.info(f"Loading model from {model_path}")
            self.encoder = SentenceTransformer(str(model_path), device=device)
        else:
            logger.info(f"Loading base model: {base_model}")
            self.encoder = SentenceTransformer(base_model, device=device)

        self._attraction_embeddings: np.ndarray | None = None
        self._attraction_ids: list[str] | None = None

    def encode_profile(self, profile_text: str) -> np.ndarray:
        return self.encoder.encode(profile_text, convert_to_numpy=True, normalize_embeddings=True)

    def encode_attraction(self, attraction_text: str) -> np.ndarray:
        return self.encoder.encode(attraction_text, convert_to_numpy=True, normalize_embeddings=True)

    def encode_batch(self, texts: list[str], batch_size: int = 64, show_progress: bool = False) -> np.ndarray:
        return self.encoder.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
        )

    def score(self, profile_text: str, attraction_text: str) -> float:
        p_emb = self.encode_profile(profile_text)
        a_emb = self.encode_attraction(attraction_text)
        return float(np.dot(p_emb, a_emb))

    def load_precomputed_embeddings(self, embeddings: np.ndarray, attraction_ids: list[str]):
        self._attraction_embeddings = embeddings
        self._attraction_ids = attraction_ids

    def rank_attractions(
        self,
        profile_text: str,
        attractions=None,
        top_k: int = None,
    ) -> list[dict]:
        """Rank attractions by relevance to profile.

        Can use precomputed embeddings (fast) or score from scratch.
        Returns list of dicts with attraction data + relevance_score, sorted desc.
        """
        profile_emb = self.encode_profile(profile_text)

        if self._attraction_embeddings is not None:
            # Fast path: precomputed embeddings
            scores = self._attraction_embeddings @ profile_emb
            ranked_indices = np.argsort(scores)[::-1]
            if top_k:
                ranked_indices = ranked_indices[:top_k]

            if attractions is not None:
                # Return full attraction dicts
                id_to_attraction = {a["attraction_id"]: a for a in attractions}
                result = []
                for idx in ranked_indices:
                    aid = self._attraction_ids[idx]
                    if aid in id_to_attraction:
                        a = dict(id_to_attraction[aid])
                        a["relevance_score"] = float(scores[idx])
                        result.append(a)
                return result
            else:
                return [
                    {"attraction_id": self._attraction_ids[i], "relevance_score": float(scores[i])}
                    for i in ranked_indices
                ]
        else:
            # Slow path: encode from scratch
            if attractions is None:
                raise ValueError("Must provide attractions when precomputed embeddings not loaded")
            texts = [a.get("description", a.get("name", "")) for a in attractions]
            embeddings = self.encode_batch(texts)
            scores = embeddings @ profile_emb
            ranked_indices = np.argsort(scores)[::-1]
            if top_k:
                ranked_indices = ranked_indices[:top_k]
            result = []
            for idx in ranked_indices:
                a = dict(attractions[idx])
                a["relevance_score"] = float(scores[idx])
                result.append(a)
            return result

    def save(self, path: Path = MODEL_SAVE_PATH):
        Path(path).mkdir(parents=True, exist_ok=True)
        self.encoder.save(str(path))
        logger.info(f"Model saved to {path}")
