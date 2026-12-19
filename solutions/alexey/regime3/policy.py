"""Causal alternatives on the same closed one-minute bars."""

import numpy as np
import pandas as pd
from adaptive.policy import adjacent, hysteresis
from resilience.policy import evidence
from resilience.secondary import secondary
from src.common import MIN

FUSION = "regime_side"
BACKUP = "regime_backup"
NEW = (FUSION, BACKUP, "regime", "personal", "dynamic")
ADD = NEW + ("guard_side", "guard_split")
EXPERTS = (
    "automatic",
    "guard_side",
    "guard_split",
    "regime",
    "personal",
    "46_clean",
    "anna",
    "stack20",
)
PRIOR = np.array([0.18, 0.18, 0.12, 0.12, 0.12, 0.08, 0.10, 0.10])
VOL = 1.29391
TREND = 0.44813


def regime(x):
    # October training p85 of 10-min RMS / 63-min std, p70 of path efficiency.
    return np.where(x[:, 44] >= VOL, 2, np.where(x[:, 48] >= TREND, 1, 0)).astype(
        "int8"
    )


# Columns follow the regime codes (range, trend, volatility spike).
ENTER = np.array([0.40, 0.36, 0.42])
HOLD = ENTER - 0.06


def regime_side(s, t, split, rd, modes, *, fixed=False):
    """OHLCV controls activity. Only the sign comes from the RD-aware model."""
    if not len(s) or np.any((modes < 0) | (modes > 2)):
        raise ValueError("Expected windows with regime in 0..2")
    enter = 0.38 if fixed else ENTER[modes]
    hold = 0.32 if fixed else HOLD[modes]
    strength = np.maximum(split[:, 0], split[:, 2])
    # Compute the on/off state before looking at direction. Keep it through a
    # sign change, but never carry it across a missing bar or ticker boundary.
    idx = np.arange(len(s))
    reset = np.r_[True, ~adjacent(s, t)] | ~(strength >= hold)
    start = np.maximum.accumulate(np.where(reset, idx, 0))
    last = np.maximum.accumulate(np.where(strength >= enter, idx, -1))
    active = last >= start
    delta = rd[:, 2] - rd[:, 0]
    side = np.where(np.isfinite(delta), np.sign(delta), 0).astype("int8")
    return np.where(active, side, 0).astype("int8")


def thresholds(s, t, score):
    cut = np.full(len(s), 0.38)
    count = np.zeros(len(s), dtype=int)
    for indices in np.split(np.arange(len(s)), np.flatnonzero(s[1:] != s[:-1]) + 1):
        if not len(indices):
            continue
        times = t[indices]
        if (np.diff(times) <= 0).any():
            raise ValueError("Unsorted or duplicate minutes")
        roll = pd.Series(
            score[indices], index=pd.to_datetime(times, unit="ms")
        ).rolling("180min", closed="left", min_periods=1)
        n = roll.count().fillna(0).to_numpy()
        q = roll.quantile(0.80).fillna(0.38).to_numpy()
        w = np.where(n >= 24, n / (n + 60), 0.0)
        cut[indices] = np.clip(0.38 + w * (q - 0.38), 0.355, 0.48)
        count[indices] = n.astype(int)
    return cut, count


def weights(t, y, votes, available=None):
    """Intervals of influence start only on receipt of all 10 future candles."""
    m = t // MIN
    minutes, ids = np.unique(m, return_inverse=True)
    ready = m + 10 if available is None else np.maximum(m + 10, available)
    ok = np.isfinite(y) & (ready < m + 190)
    start = np.searchsorted(minutes, ready[ok])
    stop = np.searchsorted(minutes, m[ok] + 190)
    label = y[ok].astype("int64")
    f = []
    for key in EXPERTS:
        z = votes[key][ok]
        yes = np.isfinite(z)
        cells = 3 * (label[yes] + 1) + z[yes].astype("int64") + 1

        def hist(i):
            return np.bincount(
                i[yes] * 9 + cells, minlength=(len(minutes) + 1) * 9
            ).reshape(-1, 3, 3)

        cm = (hist(start) - hist(stop)).cumsum(0)[:-1]
        f1 = (
            2 * np.diagonal(cm, axis1=1, axis2=2) / np.maximum(1, cm.sum(1) + cm.sum(2))
        ).mean(1)
        n = cm.sum((1, 2))
        f.append((f1 - 0.33) * (n / (n + 200)))
    a = np.exp(20 * np.column_stack(f)) * PRIOR
    a /= a.sum(1, keepdims=True)
    return minutes, ids, a


def consensus(t, y, adj, votes, available):
    minutes, ids, a = weights(t, y, votes, available)
    net = np.zeros(len(t))
    total = np.zeros(len(t))
    for j, k in enumerate(EXPERTS):
        v = votes[k]
        w = a[ids, j] * np.isfinite(v)
        net += np.nan_to_num(v) * w
        total += w
    net /= np.maximum(total, 1e-10)
    # Strictly sub-threshold epsilon prevents expensive tie handling for neutral votes.
    q = np.column_stack([np.maximum(-net, 0), 1 - abs(net), np.maximum(net, 1e-12)])
    return hysteresis(q, adj, 0.36, 0.23), minutes, ids, a


def predict(s, t, y, rd, split, modes, prior, available=None, locked=None):
    if not len(t):
        raise ValueError("No samples")
    adj = adjacent(s, t)
    active, _ = evidence(t, y, rd, available)
    refs, trust = secondary(s, t, dict(split=split, V97_RD=rd), prior, active)
    a, b = refs["guard_side"], refs["guard_split"]
    # Trustworthy RD keeps the full signal. Otherwise use reversion in ranges,
    # direction from RD in trends and two-way confirmation in a volatility shock.
    mode_vote = np.where(
        modes == 0, b, np.where(modes == 1, a, np.where(a == b, a, 0))
    ).astype("int8")
    strength = np.maximum(split[:, 0], split[:, 2])
    enter, n = thresholds(s, t, strength)
    # An asset's own score distribution also adjusts entry when RD is healthy.
    offset = np.clip(enter - 0.38, -0.025, 0.06)
    full = hysteresis(rd, adj, 0.65 + offset, 0.55 + offset)
    alt = hysteresis(split, adj, enter, enter - 0.055)
    personal = np.where(trust, full, alt).astype("int8")
    out = dict(guard_side=a, guard_split=b, regime=mode_vote, personal=personal)
    out[FUSION] = regime_side(s, t, split, rd, modes)
    # Same pre-existing RD health test as guard_side, no calendar switch.
    out[BACKUP] = np.where(trust, prior["V97_RD"], out[FUSION]).astype("int8")
    votes = {**prior, **out}
    if locked:
        for key in EXPERTS:
            if key in locked:
                votes[key] = np.where(np.isfinite(locked[key]), locked[key], votes[key])
    out["dynamic"], minute, ids, w = consensus(t, y, adj, votes, available)
    return out, dict(
        minute=minute,
        ids=ids,
        weights=w,
        mode=modes,
        enter=np.where(trust, 0.65 + offset, enter),
        count=n,
        trust=trust,
    )


def availability(t, seen, ready):
    order = np.argsort(t)
    minutes, start = np.unique(t[order], return_index=True)
    receipts = np.minimum.reduceat(seen[order], start)
    # The origin time rule in weights/evidence also requires ten elapsed minutes.
    # A late packet must not affect decisions that were published earlier.
    receipts = np.minimum.accumulate(receipts[::-1])[::-1]
    return np.r_[minutes // MIN, 10**12][np.searchsorted(receipts, ready)]


def live_signals(pred, records, s, t, y, seen, ready, live, saved=None):
    ix = np.array(
        [i for i, v in enumerate(records) if live[i] and "split3" in v], dtype=int
    )
    for k in ADD:
        pred[k] = np.full(len(t), np.nan)
    if not len(ix):
        return {}
    old = {
        k: pred[k][ix] for k in ("automatic", "V97_RD", "46_clean", "anna", "stack20")
    }
    arr = lambda k: np.array([records[i][k] for i in ix])
    a = availability(t[ix], seen[ix], ready[ix])
    locked = None
    if saved:
        history = [saved.get((str(s[i]), int(t[i])), {}) for i in ix]
        locked = {k: np.array([row.get(k, np.nan) for row in history]) for k in EXPERTS}
    out, info = predict(
        s[ix], t[ix], y[ix], arr("V97_RD"), arr("split3"), arr("mode3"), old, a, locked
    )
    for k, v in out.items():
        pred[k][ix] = v
    if saved:
        # Keep older published forecasts immutable, including missing strategies.
        for j, i in enumerate(ix):
            for key in (FUSION, BACKUP):
                if history[j] and key not in history[j]:
                    pred[key][i] = np.nan
    return dict(
        weights=dict(zip(EXPERTS, info["weights"][-1].tolist())),
        by_symbol={
            str(s[ix[j]]): dict(
                mode=int(info["mode"][j]),
                fusion_enter=float(ENTER[info["mode"][j]]),
                fusion_hold=float(HOLD[info["mode"][j]]),
                strength=float(max(records[ix[j]]["split3"][::2])),
                enter=float(info["enter"][j]),
                count=int(info["count"][j]),
                trust=bool(info["trust"][j]),
            )
            for j in np.flatnonzero(seen[ix] == seen.max())
        },
    )
