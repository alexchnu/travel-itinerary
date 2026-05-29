# Model Card: Travel Itinerary Two-Tower Recommender V3

Model card based on the Google Model Cards framework (Mitchell et al., 2019),
adapted for the recommendation task described in this thesis. Covers
Section 4.5 of the methodology document.

## Model Details

- **Name:** `itinerary_recommender_v1` (internal: V3)
- **Version:** 3.0 (dual-loss variant, final)
- **Date:** 2026-05-26
- **Type:** Content-based two-tower neural recommendation model
- **Architecture:** Bi-encoder; profile and attraction towers share a single
  fine-tuned MiniLM-L6 transformer (6 layers, 384-dim embeddings, 22.7M
  parameters)
- **Base model:** `sentence-transformers/all-MiniLM-L6-v2` (Apache 2.0)
- **Framework:** `sentence-transformers` 5.x on top of `torch` 2.12.0+cu130
- **License:** Inherits Apache 2.0 from base model; thesis-academic use

## Intended Use

- **Primary use case:** Rank candidate tourist attractions in a single city
  (Philadelphia) by relevance to a free-text traveller profile, then feed
  the top-K to a greedy TSP route optimizer that produces multi-day
  itineraries.
- **Intended users:** Tourists planning short city visits (1–7 days); the
  thesis demo serves them via a FastAPI web interface with an interactive
  Leaflet map.
- **Out-of-scope uses:**
  - Cities outside Philadelphia — embeddings are content-based, so the
    architecture would transfer, but data preparation, category mapping, and
    rating thresholds are city-specific.
  - Personalised recommendations from user history (collaborative
    filtering). The model is profile-based and cold-start by design.
  - Safety-critical decisions, ranking of medical/legal/financial businesses
    (filtered out by `NON_TOURIST_CATEGORIES`).

## Training Data

- **Source:** Yelp Open Dataset, academic release 2025
  ([yelp.com/dataset](https://business.yelp.com/data/resources/open-dataset/))
- **Corpus:** 5,277 Philadelphia businesses surviving the tourist-relevance
  filter (Yelp `categories ∩ TOURIST_CATEGORIES` ≠ ∅, ≥ 5 reviews,
  `is_open == 1`).
- **Attraction text input:** templated description combining name, mapped
  interest types, price level, rating, and the three most useful Yelp
  reviews (after length and language filtering). Average length ≈ 480 chars.
- **Profile text input:** 500 synthetic profiles generated from 10 hand-written
  templates (Foodie, History Buff, Outdoor Adventurer, …) with random
  perturbations to interests, budget, and pace.
- **Training pairs:** 14,863 (profile, attraction, label) tuples.
  - 7,363 positives (rule-based match + rating ≥ 3.5)
  - 7,500 negatives (50% hard negatives = correct price range, wrong type;
    50% easy negatives = wrong type entirely)
- **Split:** stratified by profile template — 80% train, 10% val, 10% test
  by `profile_id`. No profile appears in multiple splits, ensuring the test
  set measures generalisation to unseen users.

## Training Procedure

- **Hardware:** NVIDIA GeForce GTX 1660 SUPER (6 GB VRAM, CUDA 13.0)
- **Wall-clock:** ~225 s per training run (4 epochs)
- **Optimiser:** AdamW (sentence-transformers default)
- **Learning rate:** 2e-5
- **Batch size:** 16
- **Epochs:** 4
- **Warmup steps:** 10% of total steps (≈ 146)
- **Losses:** Two objectives optimised simultaneously:
  - `MultipleNegativesRankingLoss` on positive pairs (in-batch negatives,
    contrastive)
  - `CosineSimilarityLoss` on all pairs with float label ∈ {0.0, 1.0}
- **Final training loss:** 2.113

## Evaluation

Detailed methodology and per-template results in `evaluation_progress.md`.
Headline metrics (final V3):

| Protocol | NDCG@5 | NDCG@10 | Recall@10 |
|---|---|---|---|
| Subsample (~15 sampled positives per profile) | 0.148 | 0.162 | 0.030 |
| Retrieval (all valid attractions as positives) | 0.853 | 0.862 | – |

Baseline comparison (retrieval NDCG@5): ALS = 0.000 (cold-start
failure by design), TF-IDF = 0.874. The two-tower model trades a small
margin to TF-IDF on keyword-dense profiles for substantial gains on
semantically-phrased profiles (Photography Enthusiast: 0.677 → 1.000).

### Quantitative quality measures defined a priori

| Dimension | Measure | Threshold | Result |
|---|---|---|---|
| Ranking quality | Retrieval NDCG@5 | ≥ 0.70 | 0.853 ✓ |
| Coverage | NDCG@10 vs NDCG@5 | NDCG@10 ≥ NDCG@5 (consistency) | 0.862 ≥ 0.853 ✓ |
| Cold-start handling | Test profiles unseen | All test profiles unseen | Met ✓ |
| Inference latency | p95 latency for top-50 | ≤ 100 ms with precomputed embeddings | ≈ 8 ms ✓ |
| Memory footprint | Model + embeddings | ≤ 200 MB | 91 MB model + 8.1 MB embeddings ✓ |

## Limitations and Known Failure Modes

1. **Synthetic ground truth.** All training and test labels come from a
   rule-based matcher (`_attraction_matches_profile`). The model and the
   evaluation share the same labelling logic — an independent human
   evaluation would be required to claim generalisation to real user
   preferences. Suggested future work: small-scale user study (5–10
   travellers, blind ranking).
2. **Cold-start by construction.** No user history, no collaborative signal.
   ALS baseline scores 0 on the test split for this reason — preserved as
   a documented negative result. The two-tower architecture is the
   appropriate response.
3. **City scope.** Only Philadelphia. Cross-city evaluation requires
   re-running preprocessing.
4. **Long-tail categories under-represented.** History (54 attractions),
   adventure (13), religion (6), and family (48) have small absolute
   counts; the model has fewer chances to learn discriminative features
   for these.
5. **Description quality variance.** Yelp reviews dominate attraction
   descriptions; venues with few reviews have shorter, weaker descriptions
   and may be under-ranked.
6. **Single random seed in headline results.** Multi-seed stability check
   confirms results are stable: NDCG@5 (retrieval) = 0.924 ± 0.027 across
   seeds 42, 123, 7. See `multi_seed_report.md` for the full analysis.

## Ethical Considerations

- **No PII.** Yelp Open Dataset is anonymised (`user_id` is a hash); no
  user identities reach the model.
- **No price discrimination.** Budget level is supplied by the user, not
  inferred about them.
- **Cultural representation.** Recommendations are skewed by the corpus
  itself — businesses Yelp users review more get higher visibility.
  Smaller venues and minority-owned businesses may be systematically
  under-represented. Out of scope to correct in this thesis but documented
  as a fairness limitation.
- **No safety-critical use.** The model is filtered to tourist categories;
  it cannot recommend hospitals, schools, or legal services.

## How to Reproduce

```bash
# 1. Data
python -m src.preprocess

# 2. Profiles and pairs
python -c "from src.profile_generator import run_profile_generation; run_profile_generation()"

# 3. Train
python scripts/train.py

# 4. Evaluate
python scripts/evaluate.py
```

Random seed 42 is used throughout for reproducibility. Multi-seed
verification: `python scripts/multi_seed_eval.py` (seeds: 42, 123, 7).

## Maintenance

- **Owner:** Thesis author (this repository)
- **Retraining trigger:** Yelp dataset update (typically annual)
- **Monitoring:** Out of scope for the thesis demo. In a production
  deployment, recommended monitors are: per-template NDCG drift,
  inference latency, attractions opt-out rate from the UI.
- **Fallback:** see `governance.md` (Section 5.3 deliverable).
