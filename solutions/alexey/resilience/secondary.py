"""Second-stage hypotheses. Only the 18 December replay is unseen for these designs."""

from adaptive.policy import adjacent, hysteresis
import numpy as np


def secondary(s, t, p, old, route):
    adj = adjacent(s, t)
    split = p["split"]
    z = split[:, 2] - split[:, 0]
    rd = p["V97_RD"][:, 2] - p["V97_RD"][:, 0]
    # Compare direction at similar scales. RD may change the sign but never increases activity.
    strength = np.maximum(split[:, 0], split[:, 2])

    def vote(sign):
        q = np.zeros_like(split)
        q[:, 0] = np.where(sign < 0, strength, 0)
        q[:, 2] = np.where(sign > 0, strength, 0)
        q[:, 1] = 1 - q[:, 0] - q[:, 2]
        return hysteresis(q, adj, 0.38, 0.32)

    # Retain the current production control when RD's trailing signed margin is strong.
    # Require additional evidence for high RD activity regimes, even if RD is correlated.
    mins, ids = np.unique(t // 60000, return_inverse=True)
    lo = np.searchsorted(mins, mins - 120)
    count = np.r_[0, np.bincount(ids).cumsum()]
    cum = np.r_[0, np.bincount(ids, rd**2).cumsum()]
    n = count[:-1] - count[lo]
    high = (n >= 100) & ((cum[:-1] - cum[lo]) > 0.35 * n)
    trust = route & ~high[ids]
    rd_side = vote(rd)
    mixed = vote(z + 0.07 * rd)
    clean = vote(z)
    # No future labels used. Time series are ordered within symbol.
    eroded = np.where(high[ids], mixed, clean)
    return dict(
        side_rd=rd_side,
        side_mix=mixed,
        guard_side=np.where(trust, old["V97_RD"], rd_side),
        guard_mix=np.where(trust, old["V97_RD"], mixed),
        guard_split=np.where(trust, old["V97_RD"], clean),
        guard_scale=np.where(trust, old["V97_RD"], eroded),
    ), trust
