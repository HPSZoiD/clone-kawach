"""EER + score stats. Scores = p_spoof (higher = more spoof-like).
Golden: perfect separation -> 0.0; bona [0.2,0.4] vs spoof [0.3,0.5] -> 0.5."""
from __future__ import annotations

import numpy as np


def eer(scores_bona, scores_spoof) -> tuple[float, float]:
    b = np.sort(np.asarray(scores_bona, dtype=np.float64))
    s = np.sort(np.asarray(scores_spoof, dtype=np.float64))
    if b.size == 0 or s.size == 0:
        raise ValueError("empty score arrays")
    thresholds = np.unique(np.concatenate([b, s]))
    mids = (thresholds[:-1] + thresholds[1:]) / 2.0
    cand = np.concatenate([[thresholds[0] - 1e-9], mids, [thresholds[-1] + 1e-9]])
    far = np.searchsorted(s, cand, side="left") / s.size            # P(spoof < t): spoof accepted
    frr = (b.size - np.searchsorted(b, cand, side="left")) / b.size  # P(bona >= t): bona rejected
    idx = int(np.argmin(np.abs(far - frr)))
    return float((far[idx] + frr[idx]) / 2.0), float(cand[idx])


def score_stats(x) -> dict:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    return {"n": int(x.size), "mean": float(x.mean()), "std": float(x.std()),
            "min": float(x.min()), "max": float(x.max())}