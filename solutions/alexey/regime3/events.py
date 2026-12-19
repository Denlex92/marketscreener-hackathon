"""Event-by-event changes on exactly the same adjacent windows as live97."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from adaptive.policy import adjacent
from .policy import NEW
from .evaluate import periods, read


def paired(s, t, y, control, variant):
    link = adjacent(s, t)
    starts = np.r_[0, np.flatnonzero(~link | (y[:-1] != y[1:])) + 1]
    directed = y[starts] != 0

    def missed(v):
        return directed & ~np.logical_or.reduceat(v == y, starts)

    def wrong(v):
        return link & (y[:-1] == y[1:]) & (v[:-1] != v[1:])

    a, b = missed(control), missed(variant)
    p, q = wrong(control), wrong(variant)
    return dict(
        events=directed.sum(),
        old_missed=a.sum(),
        new_missed=b.sum(),
        recovered=(a & ~b).sum(),
        lost=(~a & b).sum(),
        old_false=p.sum(),
        new_false=q.sum(),
        removed=(p & ~q).sum(),
        added=(~p & q).sum(),
        pairs=link.sum(),
    )


def compute(w):
    g = w / "regime-side"
    result = []
    for part in ("july", "sep", "oct", "dec", "live", "live_plus", "live_now"):
        with np.load(g / (part + "-out.npz")) as file:
            s, t, y = (file[k] for k in ("s", "t", "y"))
            methods = {
                k: file[k] for k in (*NEW, "guard_side", "guard_split", "fixed_side")
            }
        if part.startswith("live"):
            ids, ts, truth, _, old, *_ = read(w, part)
            assert (
                np.array_equal(s, ids)
                and np.array_equal(t, ts)
                and np.array_equal(y, truth, equal_nan=True)
            )
            anna = old["anna"]
            methods["automatic"] = old["automatic"]
        else:
            with np.load(w / "hybrid" / (part + "-replay.npz")) as f:
                assert np.array_equal(f["t"], t) and np.array_equal(f["s"], s)
                methods["automatic"] = f["automatic"]
            anna = np.ones(len(s))
        for label, mask in periods(part, t, s, y, anna).items():
            for control in (
                "automatic",
                "guard_side",
                "guard_split",
                "fixed_side",
                "regime",
            ):
                for target in NEW:
                    if target == control:
                        continue
                    result.append(
                        dict(
                            period=label,
                            control=control,
                            variant=target,
                            **paired(
                                s[mask],
                                t[mask],
                                y[mask],
                                methods[control][mask],
                                methods[target][mask],
                            ),
                        )
                    )
    pd.DataFrame(result).to_csv(w.parent / "outputs/RegimeSide/events.csv", index=False)


if __name__ == "__main__":
    compute(Path(sys.argv[1]))
