#!/usr/bin/env python
"""Run full evaluation and generate comparison charts."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

from src.evaluate import run_all_evaluations, plot_comparison

if __name__ == "__main__":
    metrics = run_all_evaluations()
    plot_comparison(metrics)
    import json
    print(json.dumps(metrics, indent=2))
