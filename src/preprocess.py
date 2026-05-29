"""Data loading and preprocessing pipeline for Yelp dataset."""

import json
import re
import logging
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

from src.config import (
    YELP_BUSINESS,
    YELP_REVIEW,
    ATTRACTIONS_PARQUET,
    DATA_PROCESSED,
    TARGET_CITY,
    CATEGORY_TO_INTEREST,
    NON_TOURIST_CATEGORIES,
    VISIT_DURATION,
)

logger = logging.getLogger(__name__)


def load_businesses(path: Path = YELP_BUSINESS) -> pd.DataFrame:
    """Load Yelp business JSON line-by-line to avoid memory issues."""
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    df = pd.DataFrame(records)
    logger.info(f"Loaded {len(df)} businesses from {path}")
    return df


def filter_city(df: pd.DataFrame, city: str = TARGET_CITY) -> pd.DataFrame:
    mask = df["city"].str.lower() == city.lower()
    result = df[mask].copy()
    logger.info(f"City filter ({city}): {len(result)} businesses")
    return result


def _parse_categories(categories_str) -> list[str]:
    if not isinstance(categories_str, str):
        return []
    return [c.strip().lower() for c in categories_str.split(",")]


def _is_tourist_relevant(categories: list[str]) -> bool:
    if not categories:
        return False
    # Exclude businesses dominated by non-tourist categories
    non_tourist_count = sum(1 for c in categories if c in NON_TOURIST_CATEGORIES)
    if non_tourist_count > len(categories) * 0.5:
        return False
    tourist_markers = {
        "restaurants", "food", "bars", "nightlife", "museums", "parks",
        "arts & entertainment", "active life", "shopping", "hotels & travel",
        "tours", "landmarks", "local flavor", "breweries", "coffee & tea",
    }
    return any(any(tm in c for tm in tourist_markers) for c in categories)


def filter_attractions(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["is_open"] == 1].copy()
    df["categories_list"] = df["categories"].apply(_parse_categories)
    mask = df["categories_list"].apply(_is_tourist_relevant)
    result = df[mask].copy()
    logger.info(f"Tourist filter: {len(result)} businesses")
    return result


def map_to_interest_types(df: pd.DataFrame) -> pd.DataFrame:
    def _map(categories: list[str]) -> list[str]:
        types = set()
        for cat in categories:
            if cat in CATEGORY_TO_INTEREST:
                types.add(CATEGORY_TO_INTEREST[cat])
            else:
                for key, interest in CATEGORY_TO_INTEREST.items():
                    if key in cat or cat in key:
                        types.add(interest)
        if not types:
            # Fallback heuristics
            flat = " ".join(categories)
            if any(w in flat for w in ["restaurant", "food", "eat", "dine"]):
                types.add("food")
            elif any(w in flat for w in ["bar", "club", "night", "brew", "wine"]):
                types.add("nightlife")
            elif any(w in flat for w in ["shop", "store", "market", "boutique"]):
                types.add("shopping")
            elif any(w in flat for w in ["park", "garden", "nature", "outdoor"]):
                types.add("nature")
            elif any(w in flat for w in ["museum", "gallery", "art", "theater"]):
                types.add("culture")
            else:
                types.add("local_experience")
        return sorted(types)

    df["interest_types"] = df["categories_list"].apply(_map)
    return df


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Coordinates
    df["lat"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["lng"] = pd.to_numeric(df["longitude"], errors="coerce")
    df = df.dropna(subset=["lat", "lng"])

    # Price level from attributes
    def _price(attrs):
        if isinstance(attrs, dict):
            p = attrs.get("RestaurantsPriceRange2")
            if p and str(p).isdigit():
                return int(p)
        return 2  # default medium

    df["price_level"] = df["attributes"].apply(_price)

    # Rating and review count
    df["avg_rating"] = pd.to_numeric(df["stars"], errors="coerce").fillna(3.5)
    df["review_count"] = pd.to_numeric(df["review_count"], errors="coerce").fillna(0)

    # Hours dict (keep as-is from Yelp)
    df["hours_dict"] = df["hours"].apply(lambda h: h if isinstance(h, dict) else {})

    # Typical visit duration from primary interest type
    def _visit_time(interest_types):
        if interest_types:
            primary = interest_types[0]
            return VISIT_DURATION.get(primary, VISIT_DURATION["default"])
        return VISIT_DURATION["default"]

    df["typical_visit_minutes"] = df["interest_types"].apply(_visit_time)

    return df


def aggregate_reviews(reviews_path: Path, business_ids: set, top_n: int = 5) -> dict[str, str]:
    """Read reviews file, collect top-N reviews per business."""
    biz_reviews = defaultdict(list)
    with open(reviews_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            bid = rec.get("business_id")
            if bid in business_ids:
                biz_reviews[bid].append((rec.get("stars", 0), rec.get("text", "")))

    result = {}
    for bid, reviews in biz_reviews.items():
        reviews.sort(key=lambda x: x[0], reverse=True)
        top_texts = [text for _, text in reviews[:top_n]]
        # Truncate each review to keep embeddings tractable
        combined = " ".join(t[:300] for t in top_texts)
        result[bid] = combined[:1500]
    return result


def build_description(row) -> str:
    """Build a text description for embedding from available fields."""
    parts = []
    parts.append(row["name"])
    cats = row.get("categories_list", [])
    if cats:
        parts.append(f"Categories: {', '.join(cats[:5])}")
    types = row.get("interest_types", [])
    if types:
        parts.append(f"Type: {', '.join(types)}")
    price = row.get("price_level", 2)
    price_str = {1: "budget", 2: "moderate", 3: "upscale", 4: "luxury"}.get(price, "moderate")
    parts.append(f"Price: {price_str}")
    rating = row.get("avg_rating", 3.5)
    parts.append(f"Rating: {rating:.1f}/5")
    reviews = row.get("description", "")
    if reviews:
        parts.append(reviews[:500])
    return ". ".join(parts)


def process_city(
    city: str = TARGET_CITY,
    min_reviews: int = 10,
    output_path: Path = ATTRACTIONS_PARQUET,
) -> pd.DataFrame:
    """Full pipeline: load → filter → feature extract → save."""
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    logger.info("Loading businesses...")
    df = load_businesses()

    logger.info(f"Filtering to city: {city}")
    df = filter_city(df, city)
    df = filter_attractions(df)
    df = map_to_interest_types(df)
    df = extract_features(df)

    # Filter by review count
    df = df[df["review_count"] >= min_reviews].copy()
    logger.info(f"After min_reviews filter: {len(df)}")

    # Aggregate reviews if review file exists
    if YELP_REVIEW.exists():
        logger.info("Aggregating reviews (this may take a while)...")
        business_ids = set(df["business_id"].tolist())
        reviews_map = aggregate_reviews(YELP_REVIEW, business_ids)
        df["description"] = df["business_id"].map(reviews_map).fillna("")
    else:
        logger.warning("Review file not found; using empty descriptions")
        df["description"] = ""

    df["description"] = df.apply(build_description, axis=1)

    # Select and rename output columns
    output_cols = [
        "business_id", "name", "lat", "lng",
        "categories_list", "interest_types",
        "price_level", "avg_rating", "review_count",
        "hours_dict", "description", "typical_visit_minutes",
    ]
    # Only keep columns that exist
    output_cols = [c for c in output_cols if c in df.columns]
    df = df[output_cols].copy()
    df = df.rename(columns={"business_id": "attraction_id"})

    df.to_parquet(output_path, index=False)
    logger.info(f"Saved {len(df)} attractions to {output_path}")
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    df = process_city()
    print(f"Done. {len(df)} attractions.")
    print(df.head())
