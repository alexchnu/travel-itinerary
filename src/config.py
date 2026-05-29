from pathlib import Path

ROOT = Path(__file__).parent.parent

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_REFERENCE = ROOT / "data" / "reference"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

YELP_BUSINESS = DATA_RAW / "yelp" / "yelp_academic_dataset_business.json"
YELP_REVIEW = DATA_RAW / "yelp" / "yelp_academic_dataset_review.json"

ATTRACTIONS_PARQUET = DATA_PROCESSED / "philadelphia_attractions.parquet"
TRAINING_PAIRS_PARQUET = DATA_PROCESSED / "training_pairs.parquet"
ATTRACTION_EMBEDDINGS = DATA_PROCESSED / "attraction_embeddings.npy"
ATTRACTION_IDS = DATA_PROCESSED / "attraction_ids.json"

TARGET_CITY = "Philadelphia"

# Visit time estimates by category (minutes)
VISIT_DURATION = {
    "culture": 90,
    "history": 90,
    "art": 75,
    "museum": 120,
    "nature": 60,
    "park": 60,
    "food": 75,
    "nightlife": 90,
    "shopping": 60,
    "family": 90,
    "religion": 45,
    "scenic": 45,
    "photography": 60,
    "local_experience": 60,
    "adventure": 90,
    "wellness": 90,
    "default": 60,
}

# Model config
BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_SAVE_PATH = MODELS_DIR / "itinerary_recommender_v1"
TRAIN_LR = 2e-5
TRAIN_BATCH = 16
TRAIN_EPOCHS = 4

# Yelp category → interest type mapping
CATEGORY_TO_INTEREST = {
    # Culture / history / art
    "museums": "culture",
    "history museums": "history",
    "art museums": "art",
    "galleries": "art",
    "art galleries": "art",
    "landmarks & historical buildings": "history",
    "cultural center": "culture",
    "cultural centers": "culture",
    "performing arts": "art",
    "theaters": "art",
    "opera & ballet": "art",
    "music venues": "nightlife",
    "arts & entertainment": "culture",
    "cinema": "culture",
    "festivals": "local_experience",
    "venues & event spaces": "culture",
    "stadiums & arenas": "sports",
    "public services & government": "history",
    "education": "culture",
    "libraries": "culture",
    "universities": "culture",
    "colleges & universities": "culture",
    # Nature / outdoor
    "parks": "nature",
    "botanical gardens": "nature",
    "hiking": "adventure",
    "beaches": "nature",
    "zoos": "family",
    "aquariums": "family",
    "amusement parks": "family",
    "challenge courses": "adventure",
    "rock climbing": "adventure",
    "rafting/kayaking": "adventure",
    "dog parks": "nature",
    "playgrounds": "family",
    "swimming pools": "wellness",
    # Food
    "restaurants": "food",
    "food": "food",
    "bars": "nightlife",
    "nightlife": "nightlife",
    "coffee & tea": "food",
    "bakeries": "food",
    "desserts": "food",
    "breweries": "nightlife",
    "wineries": "nightlife",
    "pubs": "nightlife",
    "cocktail bars": "nightlife",
    "beer bar": "nightlife",
    "wine bars": "nightlife",
    "food tours": "local_experience",
    "markets": "local_experience",
    "farmers market": "local_experience",
    "specialty food": "food",
    "juice bars & smoothies": "wellness",
    # Shopping
    "shopping": "shopping",
    "fashion": "shopping",
    "antiques": "shopping",
    "bookstores": "local_experience",
    "vintage": "shopping",
    "accessories": "shopping",
    "gift shops": "shopping",
    "toy stores": "family",
    "cosmetics & beauty supply": "wellness",
    # Religion
    "churches": "religion",
    "synagogues": "religion",
    "mosques": "religion",
    "religious organizations": "religion",
    # Wellness / sports / fitness
    "spas": "wellness",
    "yoga": "wellness",
    "fitness & instruction": "wellness",
    "sports clubs": "sports",
    "gyms": "wellness",
    "trainers": "wellness",
    "beauty & spas": "wellness",
    "massage": "wellness",
    "pilates": "wellness",
    "meditation centers": "wellness",
    # Scenic / photography
    "observation decks": "scenic",
    "bridges": "scenic",
    "lighthouses": "scenic",
    "viewpoints": "scenic",
    # Local experience
    "tours": "local_experience",
    "walking tours": "local_experience",
    "escape games": "family",
    "comedy clubs": "nightlife",
    "local flavor": "local_experience",
    "event planning & services": "local_experience",
    "hotels & travel": "local_experience",
}

# Tourist-relevant Yelp categories (filter out non-tourist business types)
TOURIST_CATEGORIES = {
    "museums", "history museums", "art museums", "galleries", "landmarks & historical buildings",
    "cultural center", "performing arts", "theaters", "opera & ballet", "music venues",
    "parks", "botanical gardens", "hiking", "beaches", "zoos", "aquariums",
    "amusement parks", "restaurants", "food", "bars", "nightlife", "coffee & tea",
    "bakeries", "desserts", "breweries", "wineries", "food tours", "markets",
    "farmers market", "shopping", "fashion", "antiques", "bookstores", "churches",
    "synagogues", "mosques", "spas", "yoga", "observation decks", "bridges",
    "lighthouses", "tours", "walking tours", "escape games", "comedy clubs",
    "local flavor", "arts & entertainment", "active life", "casinos",
}

NON_TOURIST_CATEGORIES = {
    "auto repair", "doctors", "dentists", "hospitals", "lawyers", "financial services",
    "real estate", "home services", "contractors", "plumbing", "electricians",
    "automotive", "car dealers", "towing", "dry cleaning", "printing services",
    "pet services", "veterinarians",
}
