# Travel Itinerary Generator

Two-tower neural recommender + route optimization for personalized multi-day travel itineraries.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Workflow

### 1. Download data
See `scripts/download_yelp.md` for Yelp dataset instructions.
Place files in `data/raw/yelp/`.

### 2. Train
```bash
python scripts/train.py
```
This runs: data preprocessing → profile generation → ALS baseline → TF-IDF baseline → two-tower training.

### 3. Evaluate
```bash
python scripts/evaluate.py
```

### 4. Serve
```bash
python scripts/serve.py
```
Open http://localhost:8000

## Architecture

```
User request
    ↓
Profile text → two-tower encoder → profile embedding
                                          ↓
City attractions ← precomputed embeddings (dot product ranking)
                                          ↓
                              Top-K candidates
                                          ↓
                        Greedy route optimizer
                        (hours, budget, travel time constraints)
                                          ↓
                         Multi-day itinerary
                                          ↓
                     FastAPI + Leaflet map
```

## Key files

| File | Purpose |
|------|---------|
| `src/preprocess.py` | Yelp data loading, filtering, feature extraction |
| `src/profile_generator.py` | Synthetic user profile and training pair generation |
| `src/model.py` | Two-tower recommender (sentence-transformers) |
| `src/train.py` | Training loop with MultipleNegativesRankingLoss |
| `src/baselines/` | ALS and TF-IDF baselines |
| `src/route_optimizer.py` | Haversine distances, greedy TSP-with-constraints |
| `src/itinerary_builder.py` | Combines ranking + routing |
| `src/service.py` | FastAPI endpoints |
| `templates/index.html` | Single-page UI |
| `static/script.js` | Leaflet map, itinerary rendering |
