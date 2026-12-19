"""Expected gross return from mature, executable opportunities of the same model."""

import numpy as np
from live97.score import FEE, SLIP, MAIN
from regime3.policy import ADD, availability
from src.common import MIN

PARENTS = tuple(
    dict.fromkeys(("regime_backup", "regime_side", "automatic", *ADD, *MAIN))
)
PREFIX = "eco_"
CHILDREN = tuple(PREFIX + k for k in PARENTS)
COST = FEE + SLIP
HISTORY = 180
MIN_SAMPLES = 20
MIN_MINUTES = 10
CAP = 0.02
POOL = 60


def bucket(modes, sigma):
    """Three regimes crossed with three ex-ante ten-minute volatility ranges."""
    risk = np.asarray(sigma) * np.sqrt(10.0)
    return np.asarray(modes, dtype=int) * 3 + np.searchsorted(
        [2 * COST, 4 * COST], risk, side="right"
    )


def hurdle(side, cost=COST):
    # Net per unit = signed gross - cost * (2 + side * signed gross).
    return 2 * cost / (1 - cost * side)


class Gate:
    """One clock per stream. Admission depends only on information already received."""

    def __init__(self, t, groups, entry, exit_, available=None):
        m = t // MIN
        minutes, self.ids = np.unique(m, return_inverse=True)
        self.minutes = minutes
        self.n = len(minutes)
        self.groups = np.asarray(groups, dtype=int)
        if not len(m) or np.any((self.groups < 0) | (self.groups > 8)):
            raise ValueError("Invalid history or bucket")
        ready = m + 12
        if available is not None:
            ready = np.maximum(ready, available)
        stop = m + 12 + HISTORY
        ok = (
            (ready < stop)
            & np.isfinite(entry)
            & np.isfinite(exit_)
            & (entry > 0)
            & (exit_ > 0)
        )
        self.fast_end = np.searchsorted(minutes, m + 12 + 60)
        self.valid = ok
        self.start = np.searchsorted(minutes, ready)
        self.end = np.searchsorted(minutes, stop)
        self.returns = np.zeros(len(t))
        self.returns[ok] = np.clip(exit_[ok] / entry[ok] - 1, -CAP, CAP)

    def filter(self, z, detail=False, cost=COST):
        present = np.isfinite(z)
        take = present & (z != 0)
        past = take & self.valid
        a, b = self.start[past], self.end[past]
        orig = self.ids[past]
        groups = self.groups[past]
        first = np.full(self.n, self.n + 1, dtype=int)
        np.minimum.at(first, orig, a)
        last = np.full(self.n, self.n + 1, dtype=int)
        last[orig] = b
        known = first <= self.n

        def hist(v):
            return np.bincount(v, minlength=self.n + 1)

        distinct = (hist(first[known]) - hist(last[known])).cumsum()[:-1]

        def pool(w):
            def sums(x):
                return np.bincount(
                    x * 9 + groups, weights=w, minlength=(self.n + 1) * 9
                ).reshape(-1, 9)

            return (sums(a) - sums(b)).cumsum(axis=0)[:-1]

        count = pool(None)
        total = pool(self.returns[past] * z[past])
        n = count.sum(1)
        warm = (n >= MIN_SAMPLES) & (distinct >= MIN_MINUTES)
        pooled = total.sum(1) / (n + MIN_SAMPLES)
        edge = (total + POOL * pooled[:, None]) / (count + POOL)
        i = np.flatnonzero(take)
        ids = self.ids[i]
        gross = edge[ids, self.groups[i]]
        ok = warm[ids] & (gross > hurdle(z[i].astype(float), cost))
        result = np.zeros(len(z), dtype="int8")
        result[i[ok]] = z[i[ok]]
        if not present.all():
            result = np.where(present, result, np.nan)
        if not detail:
            return result
        return result, dict(
            gross=edge[self.ids, self.groups],
            n=n[self.ids],
            peers=count[self.ids, self.groups],
            minutes=distinct[self.ids],
            ready=warm[self.ids],
        )


def market_arrays(s, t, bars, context_cols=None):
    """Bar records use the first observed timestamp. Do not invent unavailable fills."""
    from resilience.features import micro
    from regime3.policy import regime

    g = np.zeros(len(t), dtype=int)
    entry, exit_ = np.full((2, len(t)), np.nan)
    at = np.full(len(t), 10**15, dtype=np.int64)
    if context_cols is not None:
        context = np.empty((len(t), len(context_cols)), dtype=np.float32)
    for symbol in np.unique(s):
        ix = np.flatnonzero(s == symbol)
        a = np.array(list(bars[symbol].values()))
        pos = np.searchsorted(a[:, 0], t[ix])
        assert np.array_equal(a[pos, 0], t[ix])
        x = micro(a[:, :7], pos)
        g[ix] = bucket(regime(x), x[:, 30])
        if context_cols is not None:
            context[ix] = x[:, context_cols]
        for shift, dest in [(2, entry), (12, exit_)]:
            j = np.minimum(pos + shift, len(a) - 1)
            valid = (a[j, 0] == t[ix] + shift * MIN) & (a[j, 6] > 0)
            dest[ix] = np.where(valid, a[j, 2], np.nan)
            if shift == 2:
                at[ix] = a[j, -1].astype(np.int64)
            else:
                at[ix] = np.maximum(at[ix], a[j, -1].astype(np.int64))
    if context_cols is not None:
        return g, entry, exit_, at, context
    return g, entry, exit_, at


def live_filter(pred, s, t, bars, seen, live, saved, high, alternatives=None):
    for key in CHILDREN:
        pred[key] = np.full(len(t), np.nan)
    ix = np.flatnonzero(live)
    if not len(ix):
        return {}
    cols = None if alternatives is None else alternatives.context_cols
    g, en, ex, at, *context = market_arrays(s[ix], t[ix], bars, cols)
    gate = Gate(t[ix], g, en, ex, availability(t[ix], seen[ix], at))
    history = [saved.get((str(s[i]), int(t[i]))) for i in ix]
    now = np.flatnonzero(seen[ix] == high)
    meta = {}
    for key, child in zip(PARENTS, CHILDREN):
        # Earlier parent decisions are immutable, even when the rolling buffer changes.
        z = np.array(
            [
                row.get(key, np.nan) if row is not None else pred[key][i]
                for row, i in zip(history, ix)
            ]
        )
        val, info = gate.filter(z, detail=True)
        if alternatives is not None:
            alternatives.update(key, gate, context[0], z, val, info, ix, history, now)
        pred[child][ix] = [
            row.get(child, np.nan) if row is not None else new
            for row, new in zip(history, val)
        ]
        meta[key] = {
            str(s[ix[j]]): dict(
                raw=int(z[j]),
                gross=float(info["gross"][j]),
                minimum=float(hurdle(z[j])),
                count=int(info["n"][j]),
                peers=int(info["peers"][j]),
                minutes=int(info["minutes"][j]),
                ready=bool(info["ready"][j]),
                allowed=bool(pred[child][ix[j]] != 0),
            )
            for j in now
            if np.isfinite(z[j]) and np.isfinite(pred[child][ix[j]])
        }
    return meta
