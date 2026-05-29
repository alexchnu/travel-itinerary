#!/usr/bin/env python
"""Full training pipeline: data → profiles → baselines → two-tower."""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocess import process_city
from src.profile_generator import run_profile_generation
from src.baselines import matrix_factorization, tfidf_content
from src.train import train

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    from src.config import ATTRACTIONS_PARQUET

    logger.info("=== Phase 1: Data preprocessing ===")
    df = process_city()
    logger.info(f"Attractions ready: {len(df)}")

    logger.info("=== Phase 1b: Profile generation ===")
    pairs, train_df, val_df, test_df = run_profile_generation()
    logger.info(f"Pairs: {len(pairs)}")

    logger.info("=== Phase 2a: ALS baseline ===")
    als_m = matrix_factorization.run()
    logger.info(f"ALS: {als_m}")

    logger.info("=== Phase 2b: TF-IDF baseline ===")
    tfidf_m = tfidf_content.run()
    logger.info(f"TF-IDF: {tfidf_m}")

    logger.info("=== Phase 2c: Two-tower training ===")
    two_tower_m = train()
    logger.info(f"Two-tower: {two_tower_m}")

    logger.info("=== Training complete ===")
    import json
    from src.config import REPORTS_DIR
    metrics_path = REPORTS_DIR / "baseline_metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            all_m = json.load(f)
        print("\n=== Final Metrics ===")
        print(json.dumps(all_m, indent=2))


if __name__ == "__main__":
    main()
