#!/usr/bin/env python
"""Generate synthetic Philadelphia attraction data mimicking Yelp JSON format."""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import DATA_RAW

rng = random.Random(42)

PHILLY_BOUNDS = {
    "lat": (39.87, 40.04),
    "lng": (-75.28, -74.96),
}

ATTRACTION_TEMPLATES = [
    # (name_prefix, categories, price_range, visit_time_hint)
    ("Philadelphia Museum of Art", "Museums, Art Museums, Landmarks & Historical Buildings", 2, "museum"),
    ("Independence Hall", "Landmarks & Historical Buildings, History Museums", 1, "history"),
    ("Eastern State Penitentiary", "History Museums, Tours", 2, "museum"),
    ("Philadelphia Zoo", "Zoos, Family Fun, Parks", 2, "family"),
    ("Reading Terminal Market", "Food, Farmers Market, Local Flavor", 1, "food"),
    ("Fairmount Park", "Parks, Hiking, Outdoor", 1, "nature"),
    ("Penn Museum", "Museums, History Museums, Art Museums", 2, "museum"),
    ("Academy of Natural Sciences", "Museums, Family Fun, Science Museums", 2, "museum"),
    ("Franklin Institute", "Museums, Family Fun, Science Museums", 2, "family"),
    ("Elfreth's Alley", "Landmarks & Historical Buildings, Local Flavor", 1, "history"),
    ("Betsy Ross House", "Landmarks & Historical Buildings, History Museums", 1, "history"),
    ("Liberty Bell Center", "Landmarks & Historical Buildings, History Museums", 1, "history"),
    ("Magic Gardens", "Art Galleries, Art, Local Flavor", 2, "art"),
    ("Barnes Foundation", "Art Museums, Art Galleries", 3, "art"),
    ("Mutter Museum", "Museums, History Museums", 2, "museum"),
    ("Philadelphia Magic Gardens", "Art Galleries, Tours, Local Flavor", 2, "art"),
    ("The Rosenbach", "Art Museums, Libraries", 2, "culture"),
    ("National Constitution Center", "History Museums, Landmarks & Historical Buildings", 2, "history"),
    ("Christ Church", "Churches, Landmarks & Historical Buildings, History Museums", 1, "religion"),
    ("Philadelphia City Hall", "Landmarks & Historical Buildings, Local Flavor", 1, "scenic"),
    # Restaurants
    ("Zahav", "Restaurants, Israeli, Fine Dining", 4, "food"),
    ("Fork", "Restaurants, American (New), Fine Dining", 4, "food"),
    ("Vedge", "Restaurants, Vegan, Fine Dining", 3, "food"),
    ("Dizengoff", "Restaurants, Israeli, Cafes", 2, "food"),
    ("Jim's Steaks", "Restaurants, Cheesesteaks, Fast Food", 1, "food"),
    ("Geno's Steaks", "Restaurants, Cheesesteaks, Fast Food", 1, "food"),
    ("Parc", "Restaurants, French, Brasseries", 3, "food"),
    ("Vernick Food & Drink", "Restaurants, American, Wine Bars", 4, "food"),
    ("Los Caballitos", "Restaurants, Mexican, Bars", 2, "food"),
    ("The Dandelion", "Restaurants, British, Gastropubs", 3, "food"),
    ("Monks Cafe", "Bars, Belgian, Beer Bar", 2, "nightlife"),
    ("Yards Brewing Company", "Breweries, Tours, Beer Bar", 2, "nightlife"),
    ("Continental Midtown", "Bars, American, Cocktail Bars", 3, "nightlife"),
    ("Mac's Tavern", "Bars, American, Sports Bars", 2, "nightlife"),
    ("The Twisted Tail", "Bars, American, Live Music", 2, "nightlife"),
    # Parks & outdoor
    ("Rittenhouse Square", "Parks, Landmarks & Historical Buildings", 1, "nature"),
    ("Washington Square Park", "Parks, Landmarks & Historical Buildings", 1, "nature"),
    ("Penn Treaty Park", "Parks, Landmarks & Historical Buildings", 1, "nature"),
    ("Wissahickon Valley Park", "Parks, Hiking, Nature", 1, "nature"),
    ("Morris Arboretum", "Botanical Gardens, Parks, Art", 2, "nature"),
    ("Bartram's Garden", "Botanical Gardens, Parks, Historical", 1, "nature"),
    # Shopping
    ("Rittenhouse Row", "Shopping, Fashion, Boutiques", 3, "shopping"),
    ("Reading Terminal Market", "Shopping, Food, Markets", 1, "shopping"),
    ("Philadelphia Antique & Design", "Shopping, Antiques", 2, "shopping"),
    ("Old City Arts District", "Art Galleries, Shopping, Local Flavor", 2, "art"),
    # Wellness & other
    ("Philly Phitness Spa", "Spas, Beauty & Spas, Wellness", 3, "wellness"),
    ("Philadelphia Yoga Center", "Yoga, Fitness", 2, "wellness"),
    ("Philadelphia Visitor Center", "Tours, Local Flavor", 1, "local_experience"),
    ("Big Bus Philadelphia Tours", "Tours, Bus Tours", 2, "local_experience"),
    ("Ghost Tour of Philadelphia", "Tours, Walking Tours, Local Flavor", 2, "local_experience"),
    ("Philadelphia Insectarium", "Museums, Family Fun, Science", 2, "family"),
    ("Spruce Street Harbor Park", "Parks, Entertainment, Local Flavor", 1, "local_experience"),
    ("Penn's Landing", "Parks, Entertainment, Waterfront", 1, "scenic"),
    ("Philadelphia Observation Deck (City Hall Tower)", "Observation Decks, Landmarks", 2, "scenic"),
    ("Walnut Street Theatre", "Performing Arts, Theaters", 3, "art"),
    ("Academy of Music", "Performing Arts, Opera & Ballet, Music Venues", 3, "art"),
    ("World Cafe Live", "Music Venues, Bars, Entertainment", 2, "nightlife"),
    ("Fillmore Philadelphia", "Music Venues, Entertainment, Nightlife", 2, "nightlife"),
    ("South Street", "Shopping, Local Flavor, Nightlife", 2, "local_experience"),
    ("Manayunk Main Street", "Shopping, Restaurants, Local Flavor", 2, "shopping"),
    ("Italian Market", "Food, Shopping, Farmers Market, Local Flavor", 1, "local_experience"),
    ("Chinatown", "Restaurants, Food, Local Flavor", 1, "food"),
    ("Fisher Fine Arts Library", "Libraries, Architecture, Landmarks", 1, "culture"),
    ("Drexel University Dragon", "Art, Public Art, Scenic", 1, "art"),
    ("Mural Arts Philadelphia Tour", "Art, Tours, Walking Tours", 2, "art"),
    ("Color Factory", "Art, Interactive Art, Entertainment", 3, "art"),
]

REVIEW_SNIPPETS = {
    "museum": [
        "Absolutely stunning collection. Spent hours here and still didn't see everything.",
        "World-class exhibits. The staff is knowledgeable and friendly.",
        "A must-visit for anyone interested in history and culture.",
        "The audio guide is excellent. Kids loved the interactive sections.",
        "Incredible architecture alongside breathtaking collections.",
    ],
    "food": [
        "Best meal I've had in Philadelphia. Highly recommend the tasting menu.",
        "Fresh ingredients, creative preparation, excellent service.",
        "A local institution. The flavors are authentic and memorable.",
        "Great atmosphere and even better food. Will definitely return.",
        "Portions are generous and the quality is top notch.",
    ],
    "history": [
        "Standing here gives you chills thinking about what happened on this spot.",
        "Educational and moving. Every American should visit.",
        "Excellent guided tours available. Learned so much.",
        "Beautifully preserved. The rangers are incredibly knowledgeable.",
        "History comes alive here. A truly unique experience.",
    ],
    "nature": [
        "Beautiful green space right in the city. Perfect for a walk.",
        "Stunning views and well-maintained trails. Love coming here.",
        "A peaceful escape from the urban hustle.",
        "Great place for a picnic. The gardens are breathtaking in spring.",
        "Wildlife everywhere. Felt like we left the city entirely.",
    ],
    "nightlife": [
        "Fantastic atmosphere and great beer selection.",
        "Best cocktail bar in Philadelphia. The mixologists are creative.",
        "Lively crowd, great music, reasonably priced drinks.",
        "A neighborhood gem. Locals only spot with character.",
        "Outstanding live music. Come early to get a good spot.",
    ],
    "art": [
        "Thought-provoking exhibits that will stay with you.",
        "The collection here is extraordinary. Underrated gem.",
        "Beautiful space with rotating exhibitions. Always something new.",
        "The permanent collection alone is worth the trip.",
        "Staff are passionate about art and it shows.",
    ],
    "family": [
        "Kids absolutely loved it. Highly recommend for families.",
        "Interactive and engaging for all ages. Well worth the admission.",
        "Exhausting but so fun. The kids are still talking about it.",
        "Great rainy day activity. Lots to see and do.",
        "Friendly staff and loads of hands-on activities for children.",
    ],
    "default": [
        "A wonderful experience. Highly recommend to visitors.",
        "One of the highlights of our Philadelphia trip.",
        "Exceeded expectations. Will visit again on our next trip.",
        "Great value and memorable experience.",
        "Friendly staff, well organized, very enjoyable.",
    ],
}

HOURS_TEMPLATES = {
    "museum": {"Mon": "10:00-17:00", "Tue": "10:00-17:00", "Wed": "10:00-17:00",
               "Thu": "10:00-20:00", "Fri": "10:00-17:00", "Sat": "10:00-17:00", "Sun": "11:00-17:00"},
    "food": {"Mon": "11:00-22:00", "Tue": "11:00-22:00", "Wed": "11:00-22:00",
             "Thu": "11:00-23:00", "Fri": "11:00-23:00", "Sat": "10:00-23:00", "Sun": "10:00-21:00"},
    "nightlife": {"Mon": "16:00-2:00", "Tue": "16:00-2:00", "Wed": "16:00-2:00",
                  "Thu": "16:00-2:00", "Fri": "16:00-2:00", "Sat": "14:00-2:00", "Sun": "14:00-0:00"},
    "nature": {"Mon": "6:00-21:00", "Tue": "6:00-21:00", "Wed": "6:00-21:00",
               "Thu": "6:00-21:00", "Fri": "6:00-21:00", "Sat": "6:00-21:00", "Sun": "6:00-21:00"},
    "default": {"Mon": "9:00-18:00", "Tue": "9:00-18:00", "Wed": "9:00-18:00",
                "Thu": "9:00-18:00", "Fri": "9:00-18:00", "Sat": "10:00-17:00", "Sun": "11:00-17:00"},
}

# Rough Philly landmark coordinates
NAMED_COORDS = {
    "Philadelphia Museum of Art": (39.9656, -75.1810),
    "Independence Hall": (39.9489, -75.1500),
    "Eastern State Penitentiary": (39.9681, -75.1721),
    "Philadelphia Zoo": (39.9726, -75.1949),
    "Reading Terminal Market": (39.9532, -75.1591),
    "Fairmount Park": (39.9816, -75.1989),
    "Penn Museum": (39.9490, -75.1928),
    "Academy of Natural Sciences": (39.9568, -75.1739),
    "Franklin Institute": (39.9586, -75.1732),
    "Liberty Bell Center": (39.9494, -75.1499),
    "Betsy Ross House": (39.9513, -75.1444),
    "Barnes Foundation": (39.9609, -75.1741),
    "Barnes Foundation": (39.9609, -75.1741),
    "Rittenhouse Square": (39.9494, -75.1718),
    "Washington Square Park": (39.9461, -75.1477),
    "Penn's Landing": (39.9456, -75.1373),
    "South Street": (39.9432, -75.1575),
    "Italian Market": (39.9327, -75.1602),
    "Chinatown": (39.9556, -75.1569),
}


def rand_coord():
    lat = rng.uniform(*PHILLY_BOUNDS["lat"])
    lng = rng.uniform(*PHILLY_BOUNDS["lng"])
    return round(lat, 6), round(lng, 6)


def make_business(idx, template):
    name, cats, price_range, hint = template
    bid = f"biz_{idx:05d}"

    base_lat, base_lng = NAMED_COORDS.get(name, rand_coord())
    # Add small jitter if using named coord
    lat = round(base_lat + rng.uniform(-0.005, 0.005), 6)
    lng = round(base_lng + rng.uniform(-0.005, 0.005), 6)

    stars = round(rng.uniform(3.2, 5.0), 1)
    review_count = rng.randint(50, 3000)
    hours = HOURS_TEMPLATES.get(hint, HOURS_TEMPLATES["default"])

    return {
        "business_id": bid,
        "name": name,
        "city": "Philadelphia",
        "state": "PA",
        "latitude": lat,
        "longitude": lng,
        "stars": stars,
        "review_count": review_count,
        "is_open": 1,
        "categories": cats,
        "attributes": {"RestaurantsPriceRange2": str(price_range)},
        "hours": hours,
    }


def make_review(idx, bid, hint):
    snippets = REVIEW_SNIPPETS.get(hint, REVIEW_SNIPPETS["default"])
    text = " ".join(rng.sample(snippets, min(3, len(snippets))))
    return {
        "review_id": f"rev_{idx:07d}",
        "business_id": bid,
        "stars": rng.randint(3, 5),
        "text": text,
        "useful": rng.randint(0, 20),
    }


def generate(n_multiplier: int = 20):
    """Generate n_multiplier copies of each template with variations."""
    out_biz = DATA_RAW / "yelp" / "yelp_academic_dataset_business.json"
    out_rev = DATA_RAW / "yelp" / "yelp_academic_dataset_review.json"
    (DATA_RAW / "yelp").mkdir(parents=True, exist_ok=True)

    businesses = []
    idx = 0
    for tmpl in ATTRACTION_TEMPLATES:
        name, cats, price, hint = tmpl
        for rep in range(n_multiplier):
            if rep == 0:
                b = make_business(idx, tmpl)
            else:
                # Create a variation
                variant_name = f"{name} ({rng.choice(['Downtown', 'Uptown', 'Old City', 'Fishtown', 'Kensington', 'Manayunk', 'NoLibs', 'Fairmount', 'Center City', 'South Philly', 'West Philly', 'Germantown', 'Mt Airy', 'Chestnut Hill', 'Society Hill', 'Bella Vista', 'Queen Village', 'Graduate Hospital', 'Point Breeze', 'Passyunk'])})"
                variant = (variant_name, cats, price, hint)
                b = make_business(idx, variant)
            businesses.append(b)
            idx += 1

    print(f"Generated {len(businesses)} businesses")

    with open(out_biz, "w") as f:
        for b in businesses:
            f.write(json.dumps(b) + "\n")

    # Generate reviews
    review_idx = 0
    with open(out_rev, "w") as f:
        for b in businesses:
            hint = None
            for tmpl in ATTRACTION_TEMPLATES:
                if tmpl[0] in b["name"] or b["name"] in tmpl[0]:
                    hint = tmpl[3]
                    break
            if hint is None:
                hint = "default"
            n_reviews = min(b["review_count"], 20)
            for _ in range(n_reviews):
                r = make_review(review_idx, b["business_id"], hint)
                f.write(json.dumps(r) + "\n")
                review_idx += 1

    print(f"Generated {review_idx} reviews")
    print(f"Written to {out_biz} and {out_rev}")


if __name__ == "__main__":
    generate()
