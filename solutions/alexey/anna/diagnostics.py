"""Diagnostic comparisons for the December pilots and for delayed event detection."""

from pathlib import Path
import sys
import pandas as pd
import numpy as np
from adaptive.policy import adjacent, hysteresis
from adaptive.data import ms
from src.common import MIN, read
from live97.models import trusted
from team97.evaluate import metrics
from .evaluate import paper
from .policy import vote


def run(w, part):
    a = w / "anna18"
    raw = dict(np.load(a / ("pred-" + part + ".npz")))
    ref = dict(np.load(w / "hybrid" / (part + "-replay.npz")))
    s, t, y = ref["s"], ref["t"], ref["y"]
    assert np.array_equal(t, raw["t"]) and np.array_equal(s, raw["s"])
    adj = adjacent(s, t)
    if part == "july":
        with np.load(w / "rd-next/july.npz") as data:
            x = data["x"][:, read(w / "team97/columns.json")["keep"]]
            assert np.array_equal(data["t"], t) and np.array_equal(data["s"], s)
    else:
        x = np.load(w / ("team97/v-" + part + ".npy"), mmap_mode="r")
    extra = {}
    for k in ("pilot", "shadow17"):
        m = trusted(
            w / ("rd-next/" + k + ".joblib"),
            read(w.parent / ("outputs/RD-next/" + k + ".json"))["sha256"],
        )
        extra[k] = hysteresis(m.predict_proba(x), adj, 0.65, 0.55)
    masks = {part: np.ones(len(t), bool)}
    if part == "dec":
        d14, d16, d17 = map(ms, ["2026-12-14", "2026-12-16", "2026-12-17"])
        masks.update(
            dec13=t + 12 * MIN < d14,
            dec13_15=t + 12 * MIN < d16,
            dec16=(t >= d16) & (t + 12 * MIN < d17),
            dec17=t >= d17,
            dec16plus=t >= d16,
        )
    rows = []
    for label, mask in masks.items():
        ss, tt, entry, exit_ = [v[mask] for v in (s, t, raw["entry"], raw["exit"])]
        for k, v in extra.items():
            z = v[mask]
            rows.append(
                dict(
                    period=label,
                    task="direction",
                    model=k,
                    first=pd.to_datetime(tt.min(), unit="ms", utc=True),
                    last=pd.to_datetime(tt.max(), unit="ms", utc=True),
                    **metrics(y[mask], z, ss, tt),
                    **paper(ss, tt, z, entry, exit_),
                )
            )
    pd.DataFrame(rows).to_csv(a / (part + "-extra.csv"), index=False)
    stack = np.load(a / (part + ".npz"))
    assert np.array_equal(t, stack["t"]) and np.array_equal(s, stack["s"])
    turns = dict(anna_turn=vote(raw["u"], 0.85), stack_turn=vote(stack["p"], 0.21))
    rows = []
    for label, mask in masks.items():
        i = np.flatnonzero(adj & mask[:-1] & mask[1:])
        for name, z in {
            **turns,
            "turn": raw["own"],
            "turn_clean": raw["backup"],
        }.items():
            delay = int(name.startswith("turn"))
            q = metrics(
                raw["target"][i].astype("int8"), z[i + delay].astype("int8"), s[i], t[i]
            )
            rows.append(dict(period=label, model=name, delay_minutes=delay, **q))
    pd.DataFrame(rows).to_csv(a / (part + "-aligned.csv"), index=False)
    print(part, flush=True)


if __name__ == "__main__":
    for part in sys.argv[2:]:
        run(Path(sys.argv[1]), part)
