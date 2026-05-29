"""Inference wrapper — loaded once at service startup, called per request."""

import logging
from datetime import date
from pathlib import Path

from src.itinerary_builder import ItineraryService
from src.route_optimizer import Itinerary

logger = logging.getLogger(__name__)

_service: ItineraryService | None = None


def get_service() -> ItineraryService:
    global _service
    if _service is None:
        _service = ItineraryService()
    return _service


def generate_itinerary(
    profile_text: str,
    city: str,
    days: int,
    daily_budget: float,
    pace: str = "moderate",
    start_date: date = None,
    hotel_lat: float = None,
    hotel_lng: float = None,
) -> dict:
    service = get_service()
    itinerary = service.generate(
        profile_text=profile_text,
        city=city,
        days=days,
        daily_budget=daily_budget,
        pace=pace,
        start_date=start_date,
        hotel_lat=hotel_lat,
        hotel_lng=hotel_lng,
    )
    return itinerary.to_dict()


def regenerate_day(
    profile_text: str,
    city: str,
    day_number: int,
    excluded_ids: list[str],
    days_total: int,
    daily_budget: float,
    pace: str = "moderate",
    start_date: date = None,
) -> dict:
    service = get_service()
    day_plan = service.regenerate_day(
        profile_text=profile_text,
        city=city,
        day_number=day_number,
        excluded_ids=set(excluded_ids),
        days_total=days_total,
        daily_budget=daily_budget,
        pace=pace,
        start_date=start_date,
    )
    return day_plan.to_dict()
