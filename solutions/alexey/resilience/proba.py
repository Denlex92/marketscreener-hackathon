"""Run frozen variants and select the fallback on Oct 21–23 only."""

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from src.common import read, write, digest
from adaptive.policy import adjacent, hysteresis
from team97.evaluate import metrics
from src.models.core import scores
from rdnext.lag import model
from .train import infer, load


def variants(p, adj):
    p["diverse"] = (p["symmetric"] + p["split"] + p["V97_clean"] + p["46_clean"]) / 4
    prev = np.r_[False, adj]
    p["smooth"] = np.where(
        prev[:, None],
        0.65 * p["diverse"] + 0.35 * np.roll(p["diverse"], 1, axis=0),
        p["diverse"],
    )
    p["weak_rd"] = 0.90 * p["diverse"] + 0.10 * p["V97_RD"]
    return p


def get(w, part):
    root = w / "rd-resilience"
    lab = w / "team97"
    with np.load(root / (part + ".npz")) as file:
        x, s, t, y = [file[k] for k in ("x", "s", "t", "y")]
    path = lab / (part + ".npz") if part != "july" else w / "rd-next/july.npz"
    with np.load(path) as file:
        for k, r in zip(("s", "t", "y"), (s, t, y)):
            assert np.array_equal(file[k], r)
        if part == "july":
            x124 = file["x"]
    names = read(lab / "columns.json")
    v = (
        x124[:, names["keep"]]
        if part == "july"
        else np.load(lab / ("v-" + part + ".npy"), mmap_mode="r")
    )
    fit = ["split", "symmetric"] + (["recent", "recent_rd"] if part == "dec" else [])
    trained = load(root, fit)
    pieces = [
        infer(x[j : j + 100000], v[j : j + 100000], trained)
        for j in range(0, len(t), 100000)
    ]
    p = {k: np.vstack([b[k] for b in pieces]) for k in fit}
    for k in ("V97_RD", "V97_clean", "46_clean"):
        if part == "july":
            m, cols = model(lab, k)
            if k.startswith("V"):
                z = v[:, [names["names"].index(c) for c in cols]]
            else:
                from src.features.builder import NAMES

                z = x124[:, [78 + NAMES.index(c) for c in cols]]
            p[k] = m.predict_proba(z)
        else:
            p[k] = np.load(lab / (k + "-" + part + ".npy"))
    np.savez(root / ("proba-" + part + ".npz"), **p)
    print("probabilities", part, len(y), flush=True)
    return s, t, y, p


def select(s, t, y, p):
    adj = adjacent(s, t)
    p = variants(p, adj)
    rows = []
    chosen = {}
    for k in ["symmetric", "split", "diverse", "smooth", "weak_rd"]:
        grid = []
        for i in (36, 38, 40, 42, 44, 46, 48, 50, 52):
            for gap in (0, 3, 6):
                e, h = i / 100, (i - gap) / 100
                z = hysteresis(p[k], adj, e, h)
                grid.append(
                    (
                        float(scores(y, z)["macro_f1"]),
                        int(np.count_nonzero(adj & (z[:-1] != z[1:]))),
                        e,
                        h,
                    )
                )
        best = max(q[0] for q in grid)
        # Within .002 of best F1 prefer fewer switches.
        f, n, e, h = min((q for q in grid if q[0] >= best - 0.002), key=lambda q: q[1])
        chosen[k] = dict(enter=e, hold=h)
        rows.append(
            dict(
                model=k,
                enter=e,
                hold=h,
                **metrics(y, hysteresis(p[k], adj, e, h), s, t),
            )
        )
        print(k, e, h, f, flush=True)
    # Select among RD-independent methods only. Never consult test scores.
    eligible = [r for r in rows if r["model"] != "weak_rd"]
    top = max(r["macro_f1"] for r in eligible)
    backup = min(
        (r for r in eligible if r["macro_f1"] >= top - 0.002),
        key=lambda r: r["false_1000"],
    )["model"]
    return chosen, backup, rows


if __name__ == "__main__":
    w = Path(sys.argv[1])
    out = w.parent / "outputs/RD-resilience"
    base = w / "rd-resilience"
    for i in range(100):
        if (base / "symmetric.json").exists():
            break
        time.sleep(2)
    for part in sys.argv[2:]:
        data = get(w, part)
        if part == "validation":
            rules, backup, rows = select(*data)
            pd.DataFrame(rows).to_csv(out / "validation.csv", index=False)
            write(
                out / "selected.json",
                dict(
                    rules=rules,
                    backup=backup,
                    fit="October 1–20",
                    validation="October 21–23",
                    artifacts={
                        k: digest(base / (k + ".joblib"))
                        for k in ("symmetric", "split", "recent", "recent_rd")
                    },
                ),
            )
        del data
