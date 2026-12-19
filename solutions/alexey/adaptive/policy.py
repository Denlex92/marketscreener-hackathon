"""Three-class, one-minute direction policies in chronological symbol order."""
import numpy as np
from src.common import MIN
from src.models.core import scores

GRID = [(e/100, (e-gap)/100) for e in range(40, 71, 5)
        for gap in ((0, 5, 10) if e <= 60 else (5, 10, 15))]


def adjacent(symbols, times):
    return (symbols[1:] == symbols[:-1]) & (np.diff(times) == MIN)


def hysteresis(prob, adj, enter, hold):
    """Vectorized state machine. A direction persists only while it leads and clears hold."""
    sell, buy = prob[:, 0], prob[:, 2]
    strength = np.maximum(sell, buy)
    side = np.sign(buy - sell).astype("int8")
    keep = (strength >= hold) & (side != 0)
    if np.any(buy == sell):
        # Ties may retain a state but never initiate one.
        z = np.zeros(len(side), dtype="int8")
        high, low = np.broadcast_to(enter, z.shape), np.broadcast_to(hold, z.shape)
        for i, d in enumerate(side):
            prev = z[i-1] if i and adj[i-1] else 0
            if prev and (prev == d or d == 0) and strength[i] >= low[i]:
                z[i] = prev
            elif strength[i] >= high[i]:
                z[i] = d
        return z
    idx = np.arange(len(side))
    cont = np.r_[False, adj] & (side == np.roll(side, 1)) & keep & np.roll(keep, 1)
    start = np.maximum.accumulate(np.where(cont, 0, idx))
    last_entry = np.maximum.accumulate(np.where(strength >= enter, idx, -1))
    return np.where(keep & (last_entry >= start), side, 0).astype("int8")


def shifts(reference, truth, adj):
    """At close t the latest available label belongs to t-10. No crossing gaps."""
    idx = np.arange(len(truth))
    end = idx - 10
    segment = np.maximum.accumulate(np.where(np.r_[False, adj], 0, idx))
    first = np.maximum(segment, end - 239)
    n = end - first + 1
    errors = (reference != 0).astype(int) - (truth != 0).astype(int)
    cs = np.r_[0, errors.cumsum()]
    delta = cs[np.maximum(end + 1, 0)] - cs[first]
    return np.where((n >= 120) & (abs(delta)*100 > 15*n), np.sign(delta)*.05, 0.)


def select(prob, y, adj):
    grid = []
    for enter, hold in GRID:
        pred = hysteresis(prob, adj, enter, hold)
        grid.append(dict(enter=enter, hold=hold, f1=float(scores(y, pred)["macro_f1"]),
                         switches=int(((np.diff(pred) != 0) & adj).sum())))
    top = max(x["f1"] for x in grid)
    return min((x for x in grid if top - x["f1"] < .005), key=lambda x:x["switches"])


def variants(prob, y, adj, enter, hold):
    ref = hysteresis(prob, adj, enter, hold)
    offset = shifts(ref, y, adj)
    return {
        "argmax": (prob.argmax(axis=1)-1).astype("int8"),
        "entry_only": hysteresis(prob, adj, enter, enter),
        "peer_thresholds": hysteresis(prob, adj, .65, .50),
        "hysteresis": ref,
        "auto": hysteresis(prob, adj, np.round(enter+offset, 2), np.round(hold+offset, 2)),
    }, offset
