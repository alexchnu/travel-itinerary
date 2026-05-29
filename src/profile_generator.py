"""Synthetic user profile generation and training pair creation."""

import random
import logging
from pathlib import Path

import pandas as pd
import numpy as np

from src.config import DATA_PROCESSED, TRAINING_PAIRS_PARQUET

logger = logging.getLogger(__name__)

PROFILE_TEMPLATES = [
    {
        "name": "Cultural Enthusiast",
        "interests": ["culture", "history", "art"],
        "budget": "medium",
        "pace": "moderate",
        "description_template": (
            "I love exploring museums, galleries, and historical landmarks. "
            "I'm interested in learning about local history and culture, visiting art exhibitions, "
            "and experiencing the authentic heritage of a city. "
            "I prefer a moderate pace with time to absorb each experience."
        ),
    },
    {
        "name": "Foodie",
        "interests": ["food", "nightlife", "local_experience"],
        "budget": "medium",
        "pace": "relaxed",
        "description_template": (
            "I'm a passionate food lover who wants to explore the best local restaurants, "
            "food markets, breweries, and coffee shops. I enjoy trying local cuisine, "
            "street food, and specialty dining experiences. "
            "I also like visiting lively bars and nightlife spots."
        ),
    },
    {
        "name": "Outdoor Adventurer",
        "interests": ["nature", "adventure", "scenic"],
        "budget": "low",
        "pace": "intensive",
        "description_template": (
            "I love being outdoors and exploring nature. I enjoy hiking, parks, botanical gardens, "
            "scenic viewpoints, and any outdoor activities. "
            "I prefer an active itinerary with lots of walking and exploring natural areas."
        ),
    },
    {
        "name": "Family Traveler",
        "interests": ["family", "nature", "food"],
        "budget": "medium",
        "pace": "relaxed",
        "description_template": (
            "I'm traveling with young children and need family-friendly attractions. "
            "I'm looking for zoos, aquariums, amusement parks, parks, and interactive museums. "
            "Activities should be suitable for kids and the pace should be relaxed with breaks."
        ),
    },
    {
        "name": "Budget Backpacker",
        "interests": ["local_experience", "nature", "culture"],
        "budget": "low",
        "pace": "intensive",
        "description_template": (
            "I'm a budget traveler looking for free or cheap activities. "
            "I enjoy free museums, public parks, street art, local markets, and authentic "
            "neighborhood experiences. I want to see as much as possible at minimal cost."
        ),
    },
    {
        "name": "Luxury Traveler",
        "interests": ["food", "wellness", "art"],
        "budget": "high",
        "pace": "relaxed",
        "description_template": (
            "I prefer high-end experiences — fine dining restaurants, upscale bars, "
            "luxury spas, exclusive galleries, and premium experiences. "
            "Quality over quantity. I want a relaxed, curated itinerary at top-tier venues."
        ),
    },
    {
        "name": "History Buff",
        "interests": ["history", "religion", "culture"],
        "budget": "medium",
        "pace": "moderate",
        "description_template": (
            "I'm deeply interested in history, architecture, and heritage. "
            "I want to visit historical landmarks, churches, monuments, cemeteries, "
            "and any site of historical significance. I love learning the stories behind places."
        ),
    },
    {
        "name": "Nightlife Seeker",
        "interests": ["nightlife", "food", "local_experience"],
        "budget": "medium",
        "pace": "relaxed",
        "description_template": (
            "I'm most active in the evenings. I want to explore bars, clubs, music venues, "
            "comedy clubs, and the city's nightlife scene. "
            "For daytime, I enjoy casual cafes and local food spots."
        ),
    },
    {
        "name": "Photography Enthusiast",
        "interests": ["scenic", "photography", "art"],
        "budget": "low",
        "pace": "moderate",
        "description_template": (
            "I'm a photographer looking for visually stunning locations. "
            "I want scenic viewpoints, colorful neighborhoods, interesting architecture, "
            "public art installations, bridges, and any photogenic spots in the city."
        ),
    },
    {
        "name": "Wellness Traveler",
        "interests": ["wellness", "nature", "food"],
        "budget": "high",
        "pace": "relaxed",
        "description_template": (
            "I focus on health and wellness during my travels. "
            "I enjoy yoga studios, spas, healthy restaurants, farmers markets, "
            "peaceful parks, and mindful experiences. I want a relaxing and restorative trip."
        ),
    },
]

INTEREST_VARIATIONS = [
    "culture", "history", "art", "nature", "food", "nightlife",
    "shopping", "family", "adventure", "scenic", "photography",
    "local_experience", "wellness", "religion",
]

BUDGET_MAP = {"low": 1, "medium": 2, "high": 3}
PACE_MAP = {"relaxed": 2, "moderate": 3, "intensive": 5}  # max attractions/day


def _generate_profile_description(template: dict, interests: list[str]) -> str:
    base = template["description_template"]
    extra_interests = [i for i in interests if i not in template["interests"]]
    if extra_interests:
        extra = ", ".join(extra_interests)
        base += f" I'm also interested in {extra}."
    return base


def generate_profiles(n: int = 500, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    profiles = []
    profile_id = 0

    for _ in range(n):
        template = rng.choice(PROFILE_TEMPLATES)
        interests = list(template["interests"])

        # Add noise: randomly add or remove one interest
        if rng.random() < 0.4 and len(interests) > 1:
            interests.pop(rng.randrange(len(interests)))
        if rng.random() < 0.4:
            extra = rng.choice([i for i in INTEREST_VARIATIONS if i not in interests])
            interests.append(extra)

        # Budget variation
        budget_levels = list(BUDGET_MAP.keys())
        base_budget_idx = budget_levels.index(template["budget"])
        shift = rng.choice([-1, 0, 0, 1])
        new_idx = max(0, min(len(budget_levels) - 1, base_budget_idx + shift))
        budget = budget_levels[new_idx]

        pace = template["pace"]
        if rng.random() < 0.2:
            pace = rng.choice(list(PACE_MAP.keys()))

        description = _generate_profile_description(template, interests)

        profiles.append({
            "profile_id": profile_id,
            "template_name": template["name"],
            "profile_text": description,
            "interests": interests,
            "budget": budget,
            "pace": pace,
        })
        profile_id += 1

    return profiles


def _get_types(attraction: dict) -> set:
    """Safely extract interest_types as a Python set, handling numpy arrays."""
    types = attraction.get("interest_types", [])
    if types is None:
        return set()
    return set(list(types))


def _attraction_matches_profile(attraction: dict, profile: dict) -> bool:
    """Rule-based matching: does attraction align with profile interests/budget?"""
    profile_interests = set(profile["interests"])
    attr_types = _get_types(attraction)
    if not profile_interests.intersection(attr_types):
        return False
    profile_budget_num = BUDGET_MAP.get(profile["budget"], 2)
    attr_price = attraction.get("price_level", 2)
    if attr_price > profile_budget_num + 1:
        return False
    return True


def generate_training_pairs(
    profiles: list[dict],
    attractions: pd.DataFrame,
    positives_per_profile: int = 15,
    negatives_per_profile: int = 15,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate (profile, attraction) pairs with binary labels.

    Uses hard negatives (wrong type, similar price) to give the model
    a stronger learning signal beyond trivial food-vs-museum distinctions.
    """
    rng = random.Random(seed)
    attraction_dicts = attractions.to_dict("records")
    rows = []

    for profile in profiles:
        positives = [
            a for a in attraction_dicts
            if _attraction_matches_profile(a, profile) and a.get("avg_rating", 0) >= 3.5
        ]
        # Easy negatives: wrong type entirely
        easy_negatives = [
            a for a in attraction_dicts
            if not _get_types(a).intersection(set(profile["interests"]))
        ]
        # Hard negatives: right price range, wrong type (harder for model to distinguish)
        profile_budget_num = BUDGET_MAP.get(profile["budget"], 2)
        hard_negatives = [
            a for a in easy_negatives
            if abs(a.get("price_level", 2) - profile_budget_num) <= 1
        ]

        pos_sample = rng.sample(positives, min(positives_per_profile, len(positives)))

        # Mix 50% hard / 50% easy negatives
        n_hard = min(negatives_per_profile // 2, len(hard_negatives))
        n_easy = min(negatives_per_profile - n_hard, len(easy_negatives))
        neg_sample = (
            rng.sample(hard_negatives, n_hard) +
            rng.sample([a for a in easy_negatives if a not in hard_negatives[:n_hard]], n_easy)
        )

        for attr in pos_sample:
            rows.append({
                "profile_id": profile["profile_id"],
                "template_name": profile["template_name"],
                "profile_text": profile["profile_text"],
                "profile_interests": profile["interests"],
                "profile_budget": profile["budget"],
                "profile_pace": profile["pace"],
                "attraction_id": attr["attraction_id"],
                "label": 1,
            })
        for attr in neg_sample:
            rows.append({
                "profile_id": profile["profile_id"],
                "template_name": profile["template_name"],
                "profile_text": profile["profile_text"],
                "profile_interests": profile["interests"],
                "profile_budget": profile["budget"],
                "profile_pace": profile["pace"],
                "attraction_id": attr["attraction_id"],
                "label": 0,
            })

    return pd.DataFrame(rows)


def stratified_split(
    pairs: pd.DataFrame,
    profiles: list[dict],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by profile_id so no profile appears in multiple splits."""
    rng = random.Random(seed)

    # Group by template to ensure stratification
    template_profiles = {}
    for p in profiles:
        tmpl = p["template_name"]
        template_profiles.setdefault(tmpl, []).append(p["profile_id"])

    train_ids, val_ids, test_ids = set(), set(), set()
    for tmpl, ids in template_profiles.items():
        shuffled = list(ids)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        train_ids.update(shuffled[:n_train])
        val_ids.update(shuffled[n_train:n_train + n_val])
        test_ids.update(shuffled[n_train + n_val:])

    train = pairs[pairs["profile_id"].isin(train_ids)].copy()
    val = pairs[pairs["profile_id"].isin(val_ids)].copy()
    test = pairs[pairs["profile_id"].isin(test_ids)].copy()
    return train, val, test


def run_profile_generation(
    attractions_path: Path = None,
    output_path: Path = TRAINING_PAIRS_PARQUET,
    n_profiles: int = 500,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    from src.config import ATTRACTIONS_PARQUET
    if attractions_path is None:
        attractions_path = ATTRACTIONS_PARQUET

    attractions = pd.read_parquet(attractions_path)
    logger.info(f"Loaded {len(attractions)} attractions")

    profiles = generate_profiles(n_profiles)
    logger.info(f"Generated {len(profiles)} profiles")

    pairs = generate_training_pairs(profiles, attractions)
    logger.info(f"Generated {len(pairs)} training pairs")

    train, val, test = stratified_split(pairs, profiles)
    logger.info(f"Split: train={len(train)}, val={len(val)}, test={len(test)}")

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    pairs.to_parquet(output_path, index=False)
    train.to_parquet(DATA_PROCESSED / "train_pairs.parquet", index=False)
    val.to_parquet(DATA_PROCESSED / "val_pairs.parquet", index=False)
    test.to_parquet(DATA_PROCESSED / "test_pairs.parquet", index=False)

    profiles_df = pd.DataFrame(profiles)
    profiles_df.to_parquet(DATA_PROCESSED / "profiles.parquet", index=False)

    logger.info(f"Saved training pairs to {output_path}")
    return pairs, train, val, test


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_profile_generation()
