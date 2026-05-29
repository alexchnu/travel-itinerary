# Yelp Dataset Download Instructions

1. Register at https://www.yelp.com/dataset
2. Download the dataset (you need `yelp_academic_dataset_business.json` and optionally `yelp_academic_dataset_review.json`)
3. Place them in `data/raw/yelp/`

## Minimum required files:
- `yelp_academic_dataset_business.json` (~120 MB)

## Optional for richer descriptions:
- `yelp_academic_dataset_review.json` (~6 GB — only first ~10M lines are read)

## Fallback (no Yelp access)
If Yelp is unavailable, place a CSV with these columns in `data/raw/yelp/fallback_attractions.csv`:
```
business_id,name,city,latitude,longitude,stars,review_count,categories,is_open,attributes,hours
```
Then modify `src/preprocess.py::load_businesses()` to read the CSV instead.
