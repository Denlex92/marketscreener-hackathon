"""Shared rules for the offline replay and first-observation forecasts."""

import numpy as np
from adaptive.policy import adjacent, hysteresis
from ensemble.turn_gate import confirm


def vote(p, threshold):
    return np.where(
        (p[:, 2] > p[:, 0]) & (p[:, 2] >= threshold),
        1,
        np.where((p[:, 0] > p[:, 2]) & (p[:, 0] >= threshold), -1, 0),
    ).astype("int8")


def signals(s, t, d, u, primary, backup):
    adj = adjacent(s, t)
    turn = vote(u, 0.85)
    boundary = (t // 60000) % 240 < 10
    return dict(
        anna=hysteresis(d, adj, 0.65, 0.50),
        anna_turn=turn,
        anna_gate=confirm(primary, turn, adj, "reverse", 5, 1, 5),
        anna_boundary=np.where(boundary, backup, primary),
    )


def add_live(pred, records, s, t):
    idx = np.array(
        [i for i, row in enumerate(records) if "anna" in row and "anna_turn" in row],
        dtype=int,
    )
    for k in ("anna", "anna_turn", "anna_gate", "anna_boundary"):
        pred[k] = np.full(len(t), np.nan)
    if not len(idx):
        return
    values = signals(
        s[idx],
        t[idx],
        np.array([records[i]["anna"] for i in idx]),
        np.array([records[i]["anna_turn"] for i in idx]),
        pred["automatic"][idx],
        pred["V97_clean"][idx],
    )
    for key, v in values.items():
        pred[key][idx] = v
