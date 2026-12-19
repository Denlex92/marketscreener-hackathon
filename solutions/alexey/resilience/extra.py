from pathlib import Path
import numpy as np
import pandas as pd
import sys
import time
from adaptive.data import ms
from src.common import MIN
from .policy import evidence
from .secondary import secondary
from .evaluate import compare


def run(w, part):
    root = w / "rd-resilience"
    out = w.parent / "outputs/RD-resilience"
    with np.load(w / "hybrid" / (part + "-replay.npz")) as d:
        s, t, y = [d[k] for k in ("s", "t", "y")]
        old = {k: d[k] for k in ("V97_RD", "automatic")}
    with np.load(root / ("proba-" + part + ".npz")) as file:
        p = {k: file[k] for k in ("V97_RD", "split")}
    route, _ = evidence(t, y, p["V97_RD"])
    pred, trust = secondary(s, t, p, old, route)
    with np.load(w / "anna18" / ("pred-" + part + ".npz")) as f:
        entry, exit_ = f["entry"], f["exit"]
    results = []
    masks = {part: np.ones(len(t), bool)}
    if part == "dec":
        d16, d17 = map(ms, ["2026-12-16", "2026-12-17"])
        masks = {
            "dec13_15": t + 12 * MIN < d16,
            "dec16": (t >= d16) & (t + 12 * MIN < d17),
            "dec17": t >= d17,
        }
        common = np.intersect1d(s[masks["dec13_15"]], s[masks["dec17"]])
        for tag in ("dec13_15", "dec17"):
            masks[tag + "_matched"] = masks[tag] & np.isin(s, common)
    for label, mask in masks.items():
        z = {k: v[mask] for k, v in pred.items()}
        z["automatic"] = old["automatic"][mask]
        df = compare(
            label, s[mask], t[mask], y[mask], z, entry[mask], exit_[mask], trust[mask]
        )
        df.loc[df.model.str.startswith("guard_"), "rd_share"] = trust[mask].mean()
        results.append(df[df.model != "automatic"])
    pd.concat(results).to_csv(out / ("extra-" + part + ".csv"), index=False)
    print(part, flush=True)


if __name__ == "__main__":
    w = Path(sys.argv[1])
    for part in ("dec", "july", "oct", "sep"):
        for i in range(120):
            if (w / "rd-resilience" / ("proba-" + part + ".npz")).exists():
                break
            time.sleep(2)
        time.sleep(1)
        run(w, part)
