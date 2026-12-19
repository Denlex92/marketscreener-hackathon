"""Common clocks. Each period starts flat. Prices unavailable at execution never fill."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from adaptive.data import ms
from team97.evaluate import metrics
from src.common import MIN
from live97.score import FEE, SLIP, SIZE, MAIN
from .policy import signals, vote


def paper(s, t, z, entry, exit_, *, ledger=None, size=None):
    ids = np.flatnonzero((z != 0) & np.isfinite(entry))
    keep = []
    last = -1
    until = -1
    for i in ids:
        if s[i] != last:
            last = s[i]
            until = -1
        if t[i] >= until:
            keep.append(i)
            until = t[i] + 10 * MIN if np.isfinite(exit_[i]) else np.inf
    idx = np.array(keep, dtype=int)
    filled = idx[np.isfinite(exit_[idx])]
    ratio = exit_[filled] / entry[filled]
    cash = SIZE if size is None else np.asarray(size)[filled].astype(float)
    costs = cash * (1 + ratio) * (FEE + SLIP)
    net = cash * z[filled] * (ratio - 1) - costs
    if ledger is not None:
        ledger.update(idx=filled, net=net)
    _, u = np.unique(t[filled], return_inverse=True)
    equity = np.r_[0, np.cumsum(np.bincount(u, weights=net))]
    return dict(
        trades=len(net),
        unpriced=len(idx) - len(net),
        net=net.sum(),
        costs=costs.sum(),
        drawdown=np.max(np.maximum.accumulate(equity) - equity),
        wins=(net > 0).sum(),
        per_trade=net.mean() if len(net) else np.nan,
    )


def run(w, part):
    a = w / "anna18"
    raw = dict(np.load(a / ("pred-" + part + ".npz")))
    ref = dict(np.load(w / "hybrid" / (part + "-replay.npz")))
    stack = dict(np.load(a / (part + ".npz")))
    controls = dict(np.load(a / ("controls-" + part + ".npz")))
    for data in (ref, stack, controls):
        for k in ("s", "t"):
            assert np.array_equal(data[k], raw[k])
    s, t, y = ref["s"], ref["t"], ref["y"]
    new = signals(s, t, raw["d"], raw["u"], ref["automatic"], ref["V97_clean"])
    turns = dict(
        anna_turn=new.pop("anna_turn"),
        stack_turn=vote(stack["p"], 0.21),
        turn=raw["own"].astype("int8"),
        turn_clean=raw["backup"].astype("int8"),
    )
    pred = {k: v for k, v in {**ref, **controls, **new}.items() if k in MAIN}
    assert set(MAIN) - set(pred) == {"pilot", "shadow17"}
    masks = {part: np.ones(len(t), bool)}
    if part == "dec":
        d14, d16, d17 = map(ms, ["2026-12-14", "2026-12-16", "2026-12-17"])
        masks.update(
            dec13=t + 12 * MIN < d14,
            dec13_15=t + 12 * MIN < d16,
            dec16=(t >= d16) & (t + 12 * MIN < d17),
            dec17=t >= d17,
            dec16plus=t >= d16,
            dec17_strict=t - 63 * MIN >= d17,
        )
    rows = []
    for label, mask in masks.items():
        ss, tt, entry, exit_ = [v[mask] for v in (s, t, raw["entry"], raw["exit"])]
        print(label, len(tt), flush=True)
        for task, truth, models in [
            ("direction", y, pred),
            ("turn", raw["target"], turns),
        ]:
            yy = truth[mask].astype("int8")
            for k, v in models.items():
                z = v[mask].astype("int8")
                q = metrics(yy, z, ss, tt)
                rows.append(
                    dict(
                        period=label,
                        task=task,
                        model=k,
                        first=pd.to_datetime(tt.min(), unit="ms", utc=True),
                        last=pd.to_datetime(tt.max(), unit="ms", utc=True),
                        **q,
                        **paper(ss, tt, z, entry, exit_),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(a / (part + "-scores.csv"), index=False, float_format="%.9f")
    print(
        df[
            df.model.isin(
                ["anna", "anna_turn", "stack_turn", "V97_RD", "automatic", "stack20"]
            )
        ].iloc[:6][["model", "macro_f1", "net"]],
        flush=True,
    )


if __name__ == "__main__":
    for part in sys.argv[2:]:
        run(Path(sys.argv[1]), part)
