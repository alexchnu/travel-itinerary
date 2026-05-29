# Model Governance and Fallback Plan

Covers Thesis Section 5.3 — Model Governance.

## Model Registry

| Property | Value |
|---|---|
| Model name | `itinerary_recommender_v1` (V3) |
| Version | 3.0 |
| Training date | 2026-05-26 |
| Checksum | SHA-256 of `models/itinerary_recommender_v1/model.safetensors` |
| Base model | `sentence-transformers/all-MiniLM-L6-v2` |
| Training data snapshot | `data/processed/training_pairs.parquet` (2026-05-26) |
| Evaluation NDCG@5 (retrieval) | 0.853 |
| Model card | `reports/model_card.md` |
| Robustness report | `reports/robustness_results.json` |

## Versioning Strategy

1. **Semantic versioning** (MAJOR.MINOR): major increments for architecture
   changes (e.g., switching to cross-encoder), minor for data refreshes.
2. Model artifacts are saved with version suffix:
   `models/itinerary_recommender_v{version}/`.
3. Each training run documents its seed, hyperparameters, and training loss
   in the saved model's `training_metadata.json`.

## Deployment Strategy

The current demo uses **direct deployment** (single model serves all traffic
via FastAPI). In a production scenario, the following strategies would be
recommended:

### Canary Deployment

1. Route 5% of traffic to the new model, 95% to the incumbent.
2. Monitor NDCG@5 via logged user interactions (clicks, excludes, time on
   itinerary page) for 7 days.
3. If the new model's online NDCG is within 5% of the incumbent, promote
   to 100%.
4. If degradation exceeds 5%, roll back automatically.

### A/B Testing

For evaluating architecture changes (e.g., cross-encoder re-ranker), run
a controlled experiment:

- Control: V3 two-tower model
- Treatment: V4 candidate
- Primary metric: NDCG@5 (retrieval-style)
- Secondary metrics: average click-through rate on recommended attractions,
  user session duration
- Minimum sample: 200 unique users per arm
- Statistical significance: p < 0.05

## Fallback Plan for Model Outages

### Level 1: Model loading failure

If `TwoTowerRecommender.__init__()` fails (corrupted weights, CUDA error,
missing file):

```python
# In src/inference.py, the get_service() wrapper already handles this:
# - Logs the error
# - Returns HTTP 503 to the client
# - The UI shows "Service temporarily unavailable"
```

**Recovery:** reload the previous known-good model checkpoint. The
`models/` directory retains the last two versions.

### Level 2: Inference degradation (model returns nonsensical rankings)

Detection: monitor the distribution of relevance scores. If the mean score
of the top-10 drops below 0.3 (typical clean range: 0.5–0.9), flag an
anomaly.

**Immediate fallback:** switch to TF-IDF cosine similarity baseline, which
achieves NDCG@5 = 0.874 in retrieval-style evaluation and requires no
neural model. The `src/baselines/tfidf_content.py` module is always
available.

```python
# Fallback code path in service.py:
# if model_health_check() fails:
#     result = tfidf_fallback.generate_itinerary(...)
```

### Level 3: Data pipeline corruption

If `philadelphia_attractions.parquet` is corrupted or empty:

- The preprocessing step (`src/preprocess.py`) is idempotent and can be
  re-run from the raw Yelp JSON.
- Raw data is preserved in `data/raw/yelp/` and not modified by any pipeline
  step.

## Retraining Triggers

| Trigger | Action |
|---|---|
| Yelp dataset update (annual) | Re-run full pipeline; compare new model to incumbent |
| Category mapping drift (>100 unmapped categories) | Expand `CATEGORY_TO_INTEREST`; re-preprocess; retrain |
| Online NDCG@5 drops below 0.70 | Investigate data shift; retrain with new data |
| New city added | Run preprocessing for new city; fine-tune or train from scratch |

## Access Control and Audit (Production-Grade)

For the thesis demo, the model is served locally without authentication.
In a production deployment:

1. **Read access**: API consumers authenticated via API key.
2. **Write access**: model retraining requires commit to `main` branch
   with passing CI (tests + evaluation threshold).
3. **Audit log**: all model predictions logged with timestamp, input hash,
   and output attraction IDs for post-hoc analysis.
4. **Data retention**: prediction logs retained for 90 days; model checkpoints
   retained for 1 year.
