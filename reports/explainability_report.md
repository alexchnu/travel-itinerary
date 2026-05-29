# Explainability Analysis Report

Covers Thesis Section 4.3 — Підвищення пояснюваності моделі.
Script: `scripts/explainability_analysis.py`.
Raw data: `reports/explainability_results.json`.
Visualisations: `explainability_heatmap.png`, `explainability_tsne.png`.

## Approach

For a two-tower bi-encoder, standard feature-attribution methods (LIME, SHAP)
are not directly applicable because the model's "decision" is a single cosine
similarity score between two independently encoded vectors — there is no
shared computation between input features and candidate features to
decompose.

Instead, we apply three complementary embedding-space analysis techniques
that are appropriate for bi-encoder architectures:

1. **Profile–Type Similarity Heatmap** — probes what the model has learned
   about the relationship between profile templates and attraction categories.
2. **Nearest-Neighbour Probing** — inspects what specific attractions the
   model considers most relevant for each profile archetype.
3. **t-SNE Visualisation** — reveals the global structure of the embedding
   space and whether profile templates land near their expected clusters.

## Method Justification

| Method | What it reveals | Limitation |
|---|---|---|
| Heatmap (cosine to type centroids) | Which categories each profile activates | Centroid averaging loses within-cluster variance |
| Nearest-neighbour probe | Concrete top-K interpretability | N=1 can be misleading; we check top-5 |
| t-SNE | Global cluster structure, outliers | Non-metric: distances are not preserved |

These three methods together provide a multi-scale view: macro (heatmap),
meso (t-SNE clusters), and micro (individual recommendations).

## 1. Profile–Type Similarity Heatmap

See `reports/explainability_heatmap.png`.

The heatmap shows cosine similarity between each profile template's embedding
and the centroid embedding of each interest type cluster.

### Key findings

- **Cultural Enthusiast** activates culture (0.93), history (0.93), and
  religion (0.90) most strongly — matching the template's declared interests.
- **Foodie** has highest similarity to nightlife (0.85) and food (0.78).
- **Outdoor Adventurer** peaks on adventure (0.92) and nature (0.91).
- **History Buff** correctly activates history (0.95), religion (0.92),
  and culture (0.91).
- **Wellness Traveler** shows strongest alignment with wellness (0.90).
- **Photography Enthusiast** peaks on art (0.91) and culture (0.77).

**Cross-template confusion:** Some profiles show moderate similarity to
unrelated types. For example, most profiles have non-trivial similarity
to "food" (0.4–0.6) because food-related language is pervasive in Yelp
descriptions. This is not a model failure — it reflects the data
distribution (69% of attractions are food-tagged).

## 2. Nearest-Neighbour Probe

For each of the 10 profile templates, the model's top-1 most similar
attraction:

| Profile Template | Expected Types | Top-1 Attraction | Actual Types |
|---|---|---|---|
| Cultural Enthusiast | culture, history, art | Beadworks | culture, shopping |
| Foodie | food, nightlife, local | Night Owls Fast Food | food, local, nightlife |
| Outdoor Adventurer | nature, adventure, scenic | Wissahickon Valley Trail | adventure, nature |
| Family Traveler | family, nature, food | Xenos Candy 'N' Gifts | food, shopping |
| Budget Backpacker | local, nature, culture | Papertini Floral & Event | local, shopping |
| Luxury Traveler | food, wellness, art | Sacred Paradise Spa | food, wellness |
| History Buff | history, religion, culture | Fireman's Hall Museum | culture, history |
| Nightlife Seeker | nightlife, food, local | Night Owls Fast Food | food, local, nightlife |
| Photography Enthusiast | scenic, photography, art | Universoul Circus | art, culture |
| Wellness Traveler | wellness, nature, food | Sacred Paradise Spa | food, wellness |

### Interpretation

8 out of 10 templates have at least one expected interest type in their
top-1 result. The two partial mismatches:

- **Family Traveler** → candy shop (food/shopping): there are only 48 family
  attractions in the corpus, so the model falls back to food items that
  mention family-friendly language in reviews.
- **Budget Backpacker** → floral design shop: the model picks a
  local_experience item (correct category) but the specific business is
  shopping-adjacent. Within the top-5, nature and culture items also appear.

## 3. t-SNE Embedding Space

See `reports/explainability_tsne.png`.

The 2D t-SNE projection of 2,000 sampled attraction embeddings, colored by
primary interest type, with 10 profile template positions overlaid as
black stars.

### Key observations

1. **Food cluster dominates** the center of the embedding space, consistent
   with the 69% data share.
2. **Nature, adventure, and wellness** form a distinct cluster, separated
   from the food mass.
3. **Culture, history, and art** overlap substantially, reflecting shared
   vocabulary in museum/gallery descriptions.
4. **Nightlife** forms a secondary cluster near food (bars and restaurants
   share Yelp review language).
5. **Profile templates position themselves near their expected clusters:**
   - Outdoor Adventurer ★ is near the nature/adventure cluster
   - History Buff ★ is near the culture/history overlap
   - Foodie ★ is deep in the food cluster
   - Wellness Traveler ★ is near the wellness sub-cluster

This confirms that the two-tower model has learned a semantically meaningful
embedding space where user intent (profile) and item content (attraction
description) are mapped to compatible representations.

## Discussion

### Advantages of the embedding-space approach

- No external explainability library required
- Works with any bi-encoder architecture
- Heatmap and t-SNE are visually intuitive for non-technical stakeholders

### Limitations

- These methods explain the **model's representation** but not individual
  predictions. For a specific user query, the explanation is implicit:
  "the model recommends this attraction because their embeddings are close."
- Negation and fine-grained preference modifiers ("not expensive", "avoid
  crowds") are not captured well by cosine similarity — this is a known
  limitation of bi-encoders compared to cross-encoders.

### Comparison with alternative explainability methods

| Method | Applicable? | Why (not)? |
|---|---|---|
| SHAP | Partially | Can be applied to cosine score as a function of input tokens; computationally expensive for 5277 items |
| LIME | Partially | Can perturb profile text and observe score changes; same scalability concern |
| Attention visualisation | No | MiniLM uses mean pooling, not CLS attention; attention weights are not reliable attributions |
| Embedding-space analysis | **Yes** | Native to bi-encoder architecture; efficient; provides global + local views |

For future work, SHAP on a small sample of predictions could complement
the embedding-space analysis with token-level attributions.
