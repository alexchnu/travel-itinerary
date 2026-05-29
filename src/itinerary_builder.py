"""Combines ML ranking with route optimization to produce full itineraries."""

import json
import logging
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    ATTRACTION_EMBEDDINGS, ATTRACTION_IDS, ATTRACTIONS_PARQUET, MODEL_SAVE_PATH,
)
from src.model import TwoTowerRecommender
from src.route_optimizer import Attraction, Itinerary, build_itinerary

logger = logging.getLogger(__name__)


def _row_to_attraction(row: dict, score: float = 0.0) -> Attraction:
    hours = row.get("hours_dict", {})
    if isinstance(hours, str):
        try:
            hours = json.loads(hours)
        except Exception:
            hours = {}
    if hours is None:
        hours = {}
    hours = dict(hours)

    cats = row.get("categories_list", [])
    if isinstance(cats, str):
        try:
            import ast
            cats = ast.literal_eval(cats)
        except Exception:
            cats = []
    cats = list(cats) if cats is not None else []

    types = row.get("interest_types", [])
    if isinstance(types, str):
        try:
            import ast
            types = ast.literal_eval(types)
        except Exception:
            types = []
    types = list(types) if types is not None else []

    return Attraction(
        attraction_id=str(row["attraction_id"]),
        name=str(row.get("name", "")),
        lat=float(row.get("lat", 0)),
        lng=float(row.get("lng", 0)),
        interest_types=types,
        price_level=int(row.get("price_level", 2)),
        avg_rating=float(row.get("avg_rating", 3.5)),
        review_count=int(row.get("review_count", 0)),
        hours_dict=hours,
        description=str(row.get("description", ""))[:500],
        typical_visit_minutes=int(row.get("typical_visit_minutes", 60)),
        relevance_score=score,
        categories_list=cats,
    )


class ItineraryService:
    """High-level service combining ranking and routing."""

    def __init__(
        self,
        attractions_path: Path = None,
        model_path: Path = None,
        embeddings_path: Path = None,
        ids_path: Path = None,
    ):
        attractions_path = attractions_path or ATTRACTIONS_PARQUET
        model_path = model_path or MODEL_SAVE_PATH
        embeddings_path = embeddings_path or ATTRACTION_EMBEDDINGS
        ids_path = ids_path or ATTRACTION_IDS

        logger.info("Loading attractions...")
        self.attractions_df = pd.read_parquet(attractions_path)
        self.attraction_dicts = self.attractions_df.to_dict("records")
        self.attraction_by_id = {str(r["attraction_id"]): r for r in self.attraction_dicts}

        logger.info("Loading model...")
        self.model = TwoTowerRecommender(model_path=model_path)

        # Load precomputed embeddings if available
        if Path(embeddings_path).exists() and Path(ids_path).exists():
            logger.info("Loading precomputed embeddings...")
            embeddings = np.load(embeddings_path)
            with open(ids_path) as f:
                ids = json.load(f)
            self.model.load_precomputed_embeddings(embeddings, ids)
        else:
            logger.warning("Precomputed embeddings not found; will compute on-the-fly (slow)")

    def generate(
        self,
        profile_text: str,
        city: str,
        days: int,
        daily_budget: float,
        pace: str = "moderate",
        start_date: date = None,
        hotel_lat: float = None,
        hotel_lng: float = None,
    ) -> Itinerary:
        """Full pipeline: rank → route → itinerary."""
        # Step 1: rank all attractions
        ranked_raw = self.model.rank_attractions(profile_text)
        id_to_score = {r["attraction_id"]: r["relevance_score"] for r in ranked_raw}

        # Step 2: convert to Attraction objects preserving rank order
        ranked_attractions = []
        for r in ranked_raw:
            aid = r["attraction_id"]
            if aid in self.attraction_by_id:
                ranked_attractions.append(
                    _row_to_attraction(self.attraction_by_id[aid], score=id_to_score[aid])
                )

        # Step 3: route optimization
        itinerary = build_itinerary(
            ranked_attractions=ranked_attractions,
            city=city,
            days=days,
            daily_budget=daily_budget,
            pace=pace,
            start_date=start_date,
            hotel_lat=hotel_lat,
            hotel_lng=hotel_lng,
        )
        return itinerary

    def regenerate_day(
        self,
        profile_text: str,
        city: str,
        day_number: int,
        excluded_ids: set[str],
        days_total: int,
        daily_budget: float,
        pace: str = "moderate",
        start_date: date = None,
    ) -> "DayPlan":
        """Regenerate a single day after excluding certain attractions."""
        from src.route_optimizer import optimize_day, PACE_MAX_ATTRACTIONS
        from datetime import timedelta

        ranked_raw = self.model.rank_attractions(profile_text)
        id_to_score = {r["attraction_id"]: r["relevance_score"] for r in ranked_raw}

        # Exclude already-excluded ids
        candidates = []
        for r in ranked_raw:
            aid = r["attraction_id"]
            if aid in excluded_ids:
                continue
            if aid in self.attraction_by_id:
                candidates.append(_row_to_attraction(self.attraction_by_id[aid], id_to_score[aid]))

        if start_date is None:
            start_date = date.today()
        day_date = start_date + timedelta(days=day_number - 1)

        max_per_day = PACE_MAX_ATTRACTIONS.get(pace, 4)
        day_plan = optimize_day(
            candidates,
            day_date=day_date,
            max_attractions=max_per_day,
            budget_remaining=daily_budget,
        )
        day_plan.day_number = day_number
        return day_plan
