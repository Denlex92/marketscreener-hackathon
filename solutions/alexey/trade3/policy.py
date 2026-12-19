"""Three independent alternatives for each frozen parent strategy."""

import numpy as np
from economic.policy import COST, PARENTS, hurdle

COLS = (4, 6, 12, 30, 38, 48)
FEATURES = (
    "intercept",
    "side",
    "last",
    "move3",
    "move10",
    "volatility",
    "volume",
    "efficiency",
    "spike",
    "prior_gross",
)
KINDS = ("raw", "eco", "adaptive", "profit", "scaled")
ADDED = KINDS[2:]
KEYS = tuple(f"{mode}_{k}" for k in PARENTS for mode in ADDED)
PENALTY = 30.0
MIN_TRAIN = 40
BUFFER = np.array([0.0002, 0.0, 0.0005])
FAST_SHARE = np.array([0.25, 0.5, 0.25])


def prefix(kind, k):
    return k if kind == "raw" else kind + "_" + k


def recent(gate, z):
    # A shorter, pooled estimate for volatile or changing conditions.
    past = gate.valid & np.isfinite(z) & (z != 0) & (gate.start < gate.fast_end)

    def sums(weight=None):
        def hist(v):
            return np.bincount(v[past], weights=weight, minlength=gate.n + 1)

        return (hist(gate.start) - hist(gate.fast_end)).cumsum()[:-1]

    count = sums()
    estimate = sums(gate.returns[past] * z[past]) / (count + 20.0)
    return count[gate.ids], estimate[gate.ids]


def features(x, side, mode, edge):
    last, move3, move10, vol, volume, eff = x.T
    return (
        np.ones(len(x)),
        side,
        side * last.clip(-4, 4),
        side * move3.clip(-4, 4),
        side * move10.clip(-4, 4),
        np.log1p(1000.0 * vol).clip(0, 4),
        np.log1p(volume).clip(0, 4),
        eff,
        (mode == 2).astype(float),
        (edge * 500.0).clip(-4, 4),
    )


def fit_profit(gate, z, x, info):
    """Streaming ridge of signed net return in basis points, matured entries only."""
    active = np.flatnonzero(np.isfinite(z) & (z != 0))
    train = gate.valid[active]
    idx = active[train]
    a, b = gate.start[idx], gate.end[idx]
    xx = features(
        x[active],
        z[active].astype(float),
        gate.groups[active] // 3,
        info["gross"][active],
    )
    observed = [v[train].astype(float) for v in xx]
    ret = gate.returns[idx]
    target = 1e4 * (ret * z[idx] - COST * (2 + ret))

    def sums(w):
        def hist(i):
            return np.bincount(i, weights=w, minlength=gate.n + 1)

        return (hist(a) - hist(b)).cumsum()[:-1]

    d = len(xx)
    gram = np.empty((gate.n, d, d))
    rhs = np.empty((gate.n, d))
    for j, f in enumerate(observed):
        for k in range(j + 1):
            gram[:, j, k] = gram[:, k, j] = sums(f * observed[k])
        rhs[:, j] = sums(f * target)
    counts = gram[:, 0, 0].copy()
    gram += np.eye(d) * PENALTY
    gram[:, 0, 0] = counts + 10.0
    # Prior for a new model: zero gross return, therefore minus round-trip cost.
    rhs[:, 0] -= 10.0 * 2 * COST * 1e4
    beta = np.linalg.solve(gram, rhs[..., None])[..., 0]
    prediction = np.zeros(len(active))
    for j, col in enumerate(xx):
        prediction += col * beta[gate.ids[active], j]
    result = np.full(len(z), np.nan)
    ready = (info["n"][active] >= MIN_TRAIN) & info["ready"][active]
    result[active[ready]] = prediction[ready]
    return result, beta


def decide(gate, z, x, eco, info):
    legal = np.isfinite(z)
    mode = gate.groups // 3
    count, short = recent(gate, z)
    weight = FAST_SHARE[mode] * (count >= 20)
    expected = info["gross"] * (1 - weight) + short * weight
    limit = hurdle(z) + BUFFER[mode]
    adaptive = np.where(info["ready"] & (expected > limit), z, 0)
    profit, beta = fit_profit(gate, z, x, info)
    ml = np.where(profit > 0, z, 0)
    # This alternative changes only the notional, never entry timing or direction.
    confidence = np.where(
        info["ready"], np.clip(info["gross"] / (2 * hurdle(z)), 0, 1), 0
    )
    amount = np.where(legal & (z != 0), np.rint(25.0 + 75.0 * confidence), 0).astype(
        "int16"
    )

    def vote(v):
        return v.astype("int8") if legal.all() else np.where(legal, v, np.nan)

    return dict(
        raw=z, eco=eco, adaptive=vote(adaptive), profit=vote(ml), scaled=z
    ), dict(expected=expected, limit=limit, profit=profit, beta=beta, amount=amount)
