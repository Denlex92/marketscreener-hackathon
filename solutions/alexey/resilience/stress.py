"""Unknown lag stress test. Same RD block delay and matched support as rdnext.lag."""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from rdnext.lag import aligned, delayed, model
from rdnext.guard import replay
from adaptive.policy import hysteresis, adjacent
from adaptive.data import ms
from team97.evaluate import metrics
from src.common import MIN
from .policy import evidence
from .secondary import secondary


def stress(w, part):
    root = w / "rd-resilience"
    lab = w / "team97"
    m, names = model(lab, "V97_RD")
    cols = np.flatnonzero([k.startswith("rd") for k in names])
    assert len(cols) == 19
    x = np.load(lab / ("v-" + part + ".npy"), mmap_mode="r")
    with np.load(lab / (part + ".npz")) as file:
        s, t, y = [file[k] for k in ("s", "t", "y")]
    i = aligned(s, t)
    s, t, y = s[i], t[i], y[i]
    adj = adjacent(s, t)
    with np.load(w / "rd-next" / ("delay-" + part + ".npz")) as file:
        assert np.array_equal(file["t"], t) and np.array_equal(file["s"], s)
        cached = dict(file)
    with np.load(root / ("proba-" + part + ".npz")) as file:
        split = file["split"][i]
        base = file["V97_RD"][i]
    masks = {part: np.ones(len(t), bool)}
    if part == "dec":
        d16, d17 = map(ms, ["2026-12-16", "2026-12-17"])
        masks = {
            "dec13_15": t + 12 * MIN < d16,
            "dec16": (t >= d16) & (t + 12 * MIN < d17),
            "dec17": t >= d17,
        }
    results = []
    for lag in (0, 1, 3, 5, 10):
        p = (
            base
            if not lag
            else np.vstack(
                [
                    m.predict_proba(delayed(x, j, cols, lag))
                    for j in np.array_split(i, 16)
                ]
            )
        )
        z = hysteresis(p, adj, 0.65, 0.55)
        assert np.array_equal(z, cached["V97_" + str(lag)])
        control = replay(t, y, z, cached["V97_clean"])[0]
        route, _ = evidence(t, y, p)
        methods, trust = secondary(
            s, t, dict(split=split, V97_RD=p), dict(V97_RD=z), route
        )
        for label, mask in masks.items():
            for method, signals in [
                ("automatic", control),
                ("guard_side", methods["guard_side"]),
                ("guard_split", methods["guard_split"]),
            ]:
                results.append(
                    dict(
                        period=label,
                        lag=lag,
                        model=method,
                        **metrics(y[mask], signals[mask], s[mask], t[mask]),
                    )
                )
        print(part, lag, flush=True)
    pd.DataFrame(results).to_csv(
        w.parent / "outputs/RD-resilience" / ("lag-" + part + ".csv"), index=False
    )


if __name__ == "__main__":
    for part in ("dec", "oct"):
        stress(Path(sys.argv[1]), part)
