"""Route optimization: greedy TSP-with-constraints for single and multi-day itineraries."""

import math
import logging
from dataclasses import dataclass, field
from datetime import date, time, datetime, timedelta
from typing import Optional

logger = logging.getLogger(__name__)

EARTH_RADIUS_KM = 6371.0
WALKING_SPEED_KMH = 5.0
TRANSIT_SPEED_KMH = 20.0
BUFFER_MINUTES = 15  # rest buffer between attractions


@dataclass
class Attraction:
    attraction_id: str
    name: str
    lat: float
    lng: float
    interest_types: list[str]
    price_level: int
    avg_rating: float
    review_count: int
    hours_dict: dict
    description: str
    typical_visit_minutes: int
    relevance_score: float = 0.0
    categories_list: list[str] = field(default_factory=list)

    @property
    def estimated_cost(self) -> float:
        """Rough cost estimate in USD from price_level (1-4)."""
        cost_map = {1: 8.0, 2: 20.0, 3: 40.0, 4: 80.0}
        return cost_map.get(self.price_level, 15.0)


@dataclass
class ScheduledAttraction:
    attraction: Attraction
    arrival_time: datetime
    departure_time: datetime
    travel_time_minutes: int
    travel_from_id: Optional[str] = None

    def to_dict(self) -> dict:
        a = self.attraction
        return {
            "id": a.attraction_id,
            "name": a.name,
            "lat": a.lat,
            "lng": a.lng,
            "arrival_time": self.arrival_time.strftime("%H:%M"),
            "departure_time": self.departure_time.strftime("%H:%M"),
            "category": a.interest_types[0] if a.interest_types else "other",
            "interest_types": a.interest_types,
            "rating": round(a.avg_rating, 1),
            "price_level": a.price_level,
            "description": a.description[:200] if a.description else "",
            "relevance_score": round(a.relevance_score, 4),
            "travel_time_from_previous": self.travel_time_minutes,
            "typical_visit_minutes": a.typical_visit_minutes,
        }


@dataclass
class DayPlan:
    day_number: int
    date: date
    scheduled: list[ScheduledAttraction] = field(default_factory=list)

    @property
    def total_travel_minutes(self) -> int:
        return sum(s.travel_time_minutes for s in self.scheduled)

    @property
    def total_visit_minutes(self) -> int:
        return sum(s.attraction.typical_visit_minutes for s in self.scheduled)

    @property
    def total_cost(self) -> float:
        return sum(s.attraction.estimated_cost for s in self.scheduled)

    def to_dict(self) -> dict:
        return {
            "day_number": self.day_number,
            "date": self.date.isoformat(),
            "attractions": [s.to_dict() for s in self.scheduled],
            "stats": {
                "total_attractions": len(self.scheduled),
                "total_travel_minutes": self.total_travel_minutes,
                "total_visit_minutes": self.total_visit_minutes,
                "estimated_cost": round(self.total_cost, 2),
            },
        }


@dataclass
class Itinerary:
    days: list[DayPlan]
    city: str
    start_date: date

    @property
    def total_attractions(self) -> int:
        return sum(len(d.scheduled) for d in self.days)

    @property
    def total_travel_minutes(self) -> int:
        return sum(d.total_travel_minutes for d in self.days)

    def to_dict(self) -> dict:
        return {
            "city": self.city,
            "start_date": self.start_date.isoformat(),
            "days": [d.to_dict() for d in self.days],
            "metrics": {
                "total_attractions": self.total_attractions,
                "total_travel_minutes": self.total_travel_minutes,
                "num_days": len(self.days),
            },
        }


def haversine_distance(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Return great-circle distance in km."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lng2 - lng1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def travel_time_minutes(
    lat1: float, lng1: float, lat2: float, lng2: float, mode: str = "walking"
) -> int:
    dist_km = haversine_distance(lat1, lng1, lat2, lng2)
    speed = WALKING_SPEED_KMH if mode == "walking" else TRANSIT_SPEED_KMH
    # Switch to transit for distances > 2 km
    if dist_km > 2.0:
        speed = TRANSIT_SPEED_KMH
    minutes = (dist_km / speed) * 60
    return max(5, int(minutes))


_DAY_ABBREV = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
_DAY_FULL = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _parse_hours(hours_str: str) -> tuple[time, time] | None:
    """Parse Yelp hours string '8:00-22:00' into (open_time, close_time)."""
    try:
        parts = hours_str.split("-")
        if len(parts) != 2:
            return None

        def _parse_time(s: str) -> time:
            h, m = s.split(":")
            return time(int(h) % 24, int(m))

        return _parse_time(parts[0]), _parse_time(parts[1])
    except Exception:
        return None


def is_open(attraction: Attraction, at: datetime) -> tuple[bool, time | None]:
    """Check if attraction is open at the given datetime. Returns (open, close_time)."""
    if not attraction.hours_dict:
        # No hours data — assume open 9-21
        return True, time(21, 0)

    weekday = at.weekday()
    # Support both abbreviated ("Mon") and full ("Monday") day names from Yelp
    hours_str = (attraction.hours_dict.get(_DAY_ABBREV[weekday])
                 or attraction.hours_dict.get(_DAY_FULL[weekday]))
    if not hours_str:
        # Day key present but value is None — assume closed that day, skip
        # But if ALL days are None, treat as no hours data (assume open)
        all_none = all(v is None for v in attraction.hours_dict.values())
        if all_none:
            return True, time(21, 0)
        return False, None

    parsed = _parse_hours(hours_str)
    if not parsed:
        return True, time(21, 0)

    open_time, close_time = parsed
    current_time = at.time()

    # Handle overnight hours (e.g., bar closes at 2:00 next day)
    if close_time <= open_time:
        is_currently_open = current_time >= open_time or current_time < close_time
        return is_currently_open, close_time

    return open_time <= current_time < close_time, close_time


def _two_opt_improve(
    scheduled: list[ScheduledAttraction],
    start_lat: float,
    start_lng: float,
    day_date: date,
    day_start: time,
) -> list[ScheduledAttraction]:
    """Simple 2-opt: try swapping pairs to reduce total travel time."""
    if len(scheduled) <= 2:
        return scheduled

    best_order = list(scheduled)
    best_travel = sum(s.travel_time_minutes for s in best_order)

    improved = True
    while improved:
        improved = False
        for i in range(len(best_order)):
            for j in range(i + 2, len(best_order)):
                new_order = best_order[:i] + list(reversed(best_order[i:j + 1])) + best_order[j + 1:]
                new_travel = sum(s.travel_time_minutes for s in new_order)
                if new_travel < best_travel:
                    best_order = new_order
                    best_travel = new_travel
                    improved = True
                    break
            if improved:
                break

    return best_order


def optimize_day(
    candidate_attractions: list[Attraction],
    day_date: date,
    day_start: time = time(9, 0),
    day_end: time = time(21, 0),
    max_attractions: int = 5,
    budget_remaining: float = 1000.0,
    start_lat: float = None,
    start_lng: float = None,
) -> DayPlan:
    """Greedy itinerary builder for a single day.

    Selects from candidate_attractions (pre-sorted by relevance score descending),
    respects opening hours, visit duration, travel time, and budget.
    """
    base_date = datetime.combine(day_date, day_start)
    end_dt = datetime.combine(day_date, day_end)

    current_dt = base_date
    current_lat = start_lat if start_lat is not None else (candidate_attractions[0].lat if candidate_attractions else 39.9526)
    current_lng = start_lng if start_lng is not None else (candidate_attractions[0].lng if candidate_attractions else -75.1652)

    selected: list[ScheduledAttraction] = []
    total_cost = 0.0
    prev_id = None

    for candidate in candidate_attractions:
        if len(selected) >= max_attractions:
            break

        travel_mins = travel_time_minutes(current_lat, current_lng, candidate.lat, candidate.lng)
        arrival_dt = current_dt + timedelta(minutes=travel_mins)

        # Check opening hours
        open_, close_time = is_open(candidate, arrival_dt)
        if not open_:
            continue

        # Ensure we can complete the visit before close and day_end
        departure_dt = arrival_dt + timedelta(minutes=candidate.typical_visit_minutes)

        if close_time:
            close_dt = datetime.combine(day_date, close_time)
            # Handle overnight close time
            if close_time < day_start:
                close_dt += timedelta(days=1)
            if departure_dt > close_dt:
                continue

        if departure_dt > end_dt:
            continue

        # Budget check
        if total_cost + candidate.estimated_cost > budget_remaining:
            continue

        selected.append(ScheduledAttraction(
            attraction=candidate,
            arrival_time=arrival_dt,
            departure_time=departure_dt,
            travel_time_minutes=travel_mins,
            travel_from_id=prev_id,
        ))

        current_dt = departure_dt + timedelta(minutes=BUFFER_MINUTES)
        current_lat = candidate.lat
        current_lng = candidate.lng
        total_cost += candidate.estimated_cost
        prev_id = candidate.attraction_id

    return DayPlan(day_number=0, date=day_date, scheduled=selected)


PACE_MAX_ATTRACTIONS = {"relaxed": 3, "moderate": 4, "intensive": 6}


def build_itinerary(
    ranked_attractions: list[Attraction],
    city: str,
    days: int,
    daily_budget: float,
    pace: str = "moderate",
    start_date: date = None,
    hotel_lat: float = None,
    hotel_lng: float = None,
) -> Itinerary:
    """Build a multi-day itinerary from a ranked list of attractions.

    Each day, greedy optimizer selects the best available attractions.
    Attractions used on previous days are excluded.
    """
    if start_date is None:
        start_date = date.today()

    max_per_day = PACE_MAX_ATTRACTIONS.get(pace, 4)
    used_ids: set[str] = set()
    day_plans: list[DayPlan] = []

    # Compute city center as starting point if no hotel provided
    if hotel_lat is None and ranked_attractions:
        hotel_lat = sum(a.lat for a in ranked_attractions[:20]) / min(20, len(ranked_attractions))
        hotel_lng = sum(a.lng for a in ranked_attractions[:20]) / min(20, len(ranked_attractions))

    for day_idx in range(days):
        day_date = start_date + timedelta(days=day_idx)
        candidates = [a for a in ranked_attractions if a.attraction_id not in used_ids]

        if not candidates:
            logger.warning(f"Day {day_idx + 1}: no candidates left")
            day_plans.append(DayPlan(day_number=day_idx + 1, date=day_date))
            continue

        day_plan = optimize_day(
            candidates,
            day_date=day_date,
            max_attractions=max_per_day,
            budget_remaining=daily_budget,
            start_lat=hotel_lat,
            start_lng=hotel_lng,
        )
        day_plan.day_number = day_idx + 1

        used_ids.update(s.attraction.attraction_id for s in day_plan.scheduled)
        day_plans.append(day_plan)

        logger.info(
            f"Day {day_idx + 1}: {len(day_plan.scheduled)} attractions, "
            f"travel={day_plan.total_travel_minutes}min"
        )

    return Itinerary(days=day_plans, city=city, start_date=start_date)
