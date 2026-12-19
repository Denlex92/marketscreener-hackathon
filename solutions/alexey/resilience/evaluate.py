"""Compare the same origins, the same targets, and the same paper fills."""

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from adaptive.data import ms
from adaptive.policy import adjacent, hysteresis
from anna.evaluate import paper
from team97.evaluate import metrics
from src.common import MIN, read
from .policy import run


def boot(y, s, z):
    _, codes = np.unique(s, return_inverse=True)
    n = codes.max() + 1
    w = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=2000)

    def score(p):
        cm = (
            w
            @ np.bincount(codes * 9 + 3 * (y + 1) + p + 1, minlength=n * 9).reshape(
                n, 9
            )
        ).reshape(-1, 3, 3)
        return (
            2 * np.diagonal(cm, axis1=1, axis2=2) / np.maximum(1, cm.sum(1) + cm.sum(2))
        ).mean(1)

    ref = score(z["automatic"])
    return {k: np.quantile(score(v) - ref, [0.025, 0.975]) for k, v in z.items()}


def compare(name, s, t, y, pred, entry, exit_, route):
    z = {k: v.astype("int8") for k, v in pred.items()}
    y = y.astype("int8")
    results = []
    bounds = boot(y, s, z)
    for k, v in z.items():
        stats = metrics(y, v, s, t)
        n = stats["signals"]
        results.append(
            dict(
                period=name,
                model=k,
                **stats,
                precision=(1 - stats["error_rate"]) if n else np.nan,
                **paper(s, t, v, entry, exit_),
                ci_lo=bounds[k][0],
                ci_hi=bounds[k][1],
                rd_share=route.mean() if k.startswith("evidence") else np.nan,
            )
        )
    df = pd.DataFrame(results)
    for field in ["macro_f1", "false_1000", "miss_rate", "net"]:
        df["delta_" + field] = (
            df[field] - df.loc[df.model == "automatic", field].iloc[0]
        )
    return df


def record(trace, path):
    df = pd.DataFrame(
        trace, columns=["minute", "outcomes", "origins", "alignment", "use_rd"]
    )
    df["utc"] = pd.to_datetime(df.minute, unit="m", utc=True)
    df.to_csv(path, index=False)


def offline(w, part):
    root = w / "rd-resilience"
    out = w.parent / "outputs/RD-resilience"
    rules = read(out / "selected.json")
    with np.load(root / (part + ".npz")) as file:
        s, t, y = [file[k] for k in ("s", "t", "y")]
    with np.load(w / "hybrid" / (part + "-replay.npz")) as file:
        assert all(
            np.array_equal(file[k], arr) for k, arr in [("s", s), ("t", t), ("y", y)]
        )
        old = {
            k: file[k]
            for k in ("automatic", "V97_RD", "V97_clean", "46_clean", "stack20")
        }
    with np.load(w / "anna18" / ("pred-" + part + ".npz")) as file:
        assert np.array_equal(file["t"], t) and np.array_equal(file["s"], s)
        entry, exit_ = file["entry"], file["exit"]
        old["anna"] = hysteresis(file["d"], adjacent(s, t), 0.65, 0.50)
    with np.load(root / ("proba-" + part + ".npz")) as data:
        p = dict(data)
    pred, route, trace = run(s, t, y, p, rules, old)
    record(trace, out / ("signal-" + part + ".csv"))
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
    frames = []
    for label, mask in masks.items():
        methods = {
            k: v[mask]
            for k, v in {**old, **pred}.items()
            if label.startswith("dec17") or k not in ("recent", "recent_rd", "transfer")
        }
        f = compare(
            label,
            s[mask],
            t[mask],
            y[mask],
            methods,
            entry[mask],
            exit_[mask],
            route[mask],
        )
        frames.append(f)
        print(label, len(f), len(s[mask]), flush=True)
    pd.concat(frames).to_csv(out / (part + ".csv"), index=False)
    np.savez(
        root / ("signals-" + part + ".npz"),
        **{
            k: v
            for k, v in pred.items()
            if k not in ("recent", "recent_rd", "transfer")
        },
    )


if __name__ == "__main__":
    w = Path(sys.argv[1])
    for part in sys.argv[2:]:
        for i in range(160):
            if (w / "rd-resilience" / ("proba-" + part + ".npz")).exists():
                break
            time.sleep(2)
        time.sleep(1)
        offline(w, part)
