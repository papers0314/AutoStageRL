"""
stats_loader.py — Replaces upstream Eureka's load_tensorboard_logs() for Human2Quad.

Upstream greps "Tensorboard Directory:" from subprocess stdout; we grep "Stats Path:".
Returned shape mirrors load_tensorboard_logs(): dict where each value is a list of
floats (one per epoch). The eureka.py "for metric in tensorboard_logs" loop works
unchanged.
"""

import json
import os
import logging
from collections import defaultdict
from typing import Optional

logger = logging.getLogger(__name__)


def find_stats_path(rl_filepath: str) -> Optional[str]:
    """Find 'Stats Path: <path>' in the subprocess log."""
    if not os.path.exists(rl_filepath):
        return None
    with open(rl_filepath, "r") as f:
        for line in f:
            if line.startswith("Stats Path:"):
                return line.split(":", 1)[1].strip()
    return None


def load_stats_logs(stats_path: str) -> dict:
    """Load stats.json; return dict of metric_name -> list[float]."""
    if not stats_path or not os.path.exists(stats_path):
        logger.warning(f"[stats] not found: {stats_path}")
        return {}
    try:
        with open(stats_path, "r") as f:
            data = json.load(f)
    except Exception as e:
        logger.warning(f"[stats] parse error {stats_path}: {e}")
        return {}

    out = defaultdict(list)
    for k, v in data.get("epoch_history", {}).items():
        if isinstance(v, list):
            out[k] = [float(x) for x in v]
    return dict(out)
