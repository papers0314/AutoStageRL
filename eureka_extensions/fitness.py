"""Multi-component fitness ranking.

Reads raw stats.json paths and the weights in cfg.vlm.fitness.
"""

import json
import logging
import os
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


# ==========================================================================
# Behavior fitness from the stage's advance condition.
# ==========================================================================
def _late(series, frac=0.25):
    if not series:
        return None
    q = max(1, int(len(series) * frac))
    return sum(series[-q:]) / q


def generic_behavior_score(epoch_history, stage, scale=10000.0):
    """Returns (score, info). 0.0 with reason if unscorable."""
    cond = (stage or {}).get("advance_condition") or {}
    metric, op, thr = cond.get("metric"), cond.get("op"), cond.get("threshold")
    if not metric or thr is None:
        return 0.0, {"reason": "no advance_condition"}
    series = epoch_history.get(metric, [])
    if not isinstance(series, list) or not series:
        return 0.0, {"reason": f"metric '{metric}' not in history"}
    late = _late([float(x) for x in series])
    thr = float(thr)
    if op in (">", ">="):
        frac = late / thr if thr > 0 else 0.0
    else:
        start = float(series[0])
        span = start - thr
        frac = (start - late) / span if span > 0 else 0.0
    frac = max(0.0, min(frac, 1.0))
    # capping at 1.0 alone flattened every criterion-meeting
    # candidate to an identical score. Break ties by speed: among
    # candidates that reached the criterion, prefer the one that reached it in
    # the fewest readings. Bounded to <1% of scale so it can never outweigh
    # genuine progress differences.
    _speed_bonus = 0.0
    if frac >= 1.0:
        try:
            _n = len(series)
            _first = next((i for i, x in enumerate(series)
                           if op in (">", ">=") and float(x) >= thr
                           or op in ("<", "<=") and float(x) <= thr), _n)
            _speed_bonus = 0.009 * (1.0 - float(_first) / max(_n, 1))
        except Exception:
            _speed_bonus = 0.0
    frac = frac + _speed_bonus  # 2.0 ranked an overshooting approach candidate (1.83) above one that correctly plateaued at target (1.65) # cap: exceeding own criterion 2x is enough
    return scale * frac, {"metric": metric, "late_mean": round(late, 5),
                          "threshold": thr, "progress_frac": round(frac, 4)}




def rank_with_silent_fallback(score_info_pairs, stage, epoch_histories, scale=10000.0):
    """ Cohort-level selection. Input: per-candidate
    (score, info) from generic_behavior_score, the stage dict, and each
    candidate's epoch_history. If ANY candidate shows real criterion signal
    (score >= 1% of scale), the criterion ranking stands untouched -- a dead
    candidate next to a live one earned its zero. Only when the
    whole cohort is criterion-silent (a final stage whose metric cannot
    fire within the sample budget) do we re-rank by movement in
    the logged metrics associated with the stage's declared progress_variables
    (METRIC_TO_STATE inverted + direct name overlap -- declared vars like
    curr_height are not logged as series; their metrics are). Task-agnostic:
    reads only VLM declarations and the manifest mapping.
    Returns (best_idx, fallback_used, detail)."""
    from eureka_extensions.validation import METRIC_TO_STATE
    scores = [s for s, _ in score_info_pairs]
    if max(scores) >= 0.01 * scale:
        return max(range(len(scores)), key=lambda i: scores[i]), False, {}
    pvars = set((stage or {}).get("progress_variables") or [])
    rel_metrics = set(m for m, (sv, _d) in METRIC_TO_STATE.items() if sv in pvars)
    rel_metrics |= pvars  # direct-name overlap (e.g. curr_dist is both)
    mv_scores, details = [], []
    for eh in epoch_histories:
        mv, det = 0.0, {}
        avail = [m for m in sorted(rel_metrics)
                 if isinstance(eh.get(m), list) and len(eh[m]) >= 4]
        for m in avail:
            ser = [float(x) for x in eh[m]]
            q = max(len(ser) // 4, 1)
            base = max(abs(sum(ser[:q]) / q), 1e-6)
            delta = abs(sum(ser[-q:]) / q - sum(ser[:q]) / q) / base
            mv += min(delta, 1.0)
            det[m] = round(min(delta, 1.0), 4)
        mv = mv / len(avail) if avail else 0.0
        mv_scores.append(mv); details.append(det)
    best = max(range(len(mv_scores)), key=lambda i: mv_scores[i])
    return best, True, {"movement": [round(m, 4) for m in mv_scores],
                        "winner_detail": details[best]}

__all__ = ["rank_candidates", "generic_behavior_score", "rank_with_silent_fallback"]
