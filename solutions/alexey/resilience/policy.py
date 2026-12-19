"""Fast evidence of relevance of RD. Completed outcomes only, in a shared UTC clock."""

import numpy as np
from adaptive.policy import adjacent, hysteresis
from src.common import MIN
from .proba import variants


def evidence(t, y, proba, availability=None):
    """Mean signed probability margin on directional outcomes over the last 120 matured minutes."""
    m = t // MIN
    minutes, ids = np.unique(m, return_inverse=True)
    ready = m + 10
    if availability is not None:
        ready = np.maximum(ready, availability)
    ok = np.isfinite(y) & (y != 0) & (ready < m + 130)
    start = np.searchsorted(minutes, ready[ok])
    stop = np.searchsorted(minutes, m[ok] + 130)

    def roll(w):
        return (
            np.bincount(start, w, minlength=len(minutes) + 1)
            - np.bincount(stop, w, minlength=len(minutes) + 1)
        ).cumsum()[:-1]

    n = roll(None)
    alignment = roll((proba[ok, 2] - proba[ok, 0]) * y[ok]) / np.maximum(n, 1)
    # Ten distinct matured origin minutes limit correlated bursts.
    distinct = np.unique(ids[ok])
    origins = minutes[distinct]
    first = np.full(len(minutes), np.iinfo(np.int64).max, dtype="int64")
    np.minimum.at(first, ids[ok], ready[ok])
    count = np.searchsorted(
        np.sort(first[distinct]), minutes, "right"
    ) - np.searchsorted(origins + 130, minutes, "right")
    active = False
    enabled = []
    for i, score in enumerate(alignment):
        if n[i] < 40 or count[i] < 10 or score < 0.10:
            active = False
        elif score > 0.18:
            active = True
        enabled.append(active)
    return np.array(enabled)[ids], np.column_stack(
        [minutes, n, count, alignment, enabled]
    )


def quantile(t, p):
    """Prior 120 minutes, pooled across available instruments, in half-point bins."""
    minutes, ids = np.unique(t // MIN, return_inverse=True)
    score = np.maximum(p[:, 0], p[:, 2])
    ix = (score * 200).astype(int).clip(0, 200)
    hist = np.bincount(ids * 201 + ix, minlength=len(minutes) * 201).reshape(-1, 201)
    total = np.vstack([np.zeros((1, 201), dtype="int64"), hist.cumsum(0)])
    recent = total[:-1] - total[np.searchsorted(minutes, minutes - 120)]
    n = recent.sum(axis=1)
    cutoff = np.argmax(recent.cumsum(1) >= 0.8 * n[:, None], axis=1) / 200
    return np.where(n >= 100, np.clip(cutoff, 0.355, 0.47), 0.38)[ids]


def run(s, t, y, probs, rules, old, available=None):
    adj = adjacent(s, t)
    p = variants(probs.copy(), adj)
    pred = {
        k: hysteresis(p[k], adj, v["enter"], v["hold"])
        for k, v in rules["rules"].items()
    }
    backup = rules["backup"]
    mask, trace = evidence(t, y, p["V97_RD"], available)
    enter = quantile(t, p[backup])
    pred["adaptive_cut"] = hysteresis(p[backup], adj, enter, enter - 0.025)
    pred["evidence"] = np.where(mask, old["V97_RD"], pred[backup])
    pred["evidence_cut"] = np.where(mask, old["V97_RD"], pred["adaptive_cut"])
    pred["evidence_diverse"] = np.where(mask, old["V97_RD"], pred["diverse"])
    if "recent" in p:
        for name in ["recent", "recent_rd"]:
            pred[name] = hysteresis(p[name], adj, 0.40, 0.35)
        pred["transfer"] = hysteresis(
            0.75 * p[backup] + 0.25 * p["recent"], adj, 0.38, 0.35
        )
    return pred, mask, trace
