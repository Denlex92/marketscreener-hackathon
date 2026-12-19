"""Paired backtests, blocked profitable/losing trades, and the trajectory of errors."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from anna.evaluate import paper
from team97.evaluate import metrics
from regime3.events import paired
from .data import dataset, PARTS
from .policy import PARENTS


def compare(s, t, y, en, ex, z, gated, ready):
    stats = {}
    ledgers = []
    for side, v in (("raw", z), ("eco", gated)):
        ledger = {}
        row = {**metrics(y, v, s, t), **paper(s, t, v, en, ex, ledger=ledger)}
        ledgers.append(ledger)
        stats.update({side + "_" + k: q for k, q in row.items()})
    diff = paired(s, t, y, z, gated)
    assert (
        diff["lost"] == stats["eco_missed"] - stats["raw_missed"]
        and diff["recovered"] == 0
    )
    before, after = ledgers
    blocked = gated[before["idx"]] == 0
    extra = ~np.isin(after["idx"], before["idx"])
    shifted = ~blocked & ~np.isin(before["idx"], after["idx"])
    stats.update(
        warmup=((z != 0) & ~ready).sum(),
        blocked_losses=(blocked & (before["net"] < 0)).sum(),
        blocked_wins=(blocked & (before["net"] > 0)).sum(),
        blocked_flat=(blocked & (before["net"] == 0)).sum(),
        blocked_net=before["net"][blocked].sum(),
        displaced=shifted.sum(),
        displaced_net=before["net"][shifted].sum(),
        new_entries=extra.sum(),
        new_net=after["net"][extra].sum(),
        removed=diff["removed"],
        added=diff["added"],
    )
    for k in (
        "macro_f1",
        "false",
        "false_1000",
        "missed",
        "miss_rate",
        "costs",
        "net",
        "trades",
        "signals",
    ):
        stats["delta_" + k] = stats["eco_" + k] - stats["raw_" + k]
    np.testing.assert_allclose(
        stats["delta_net"],
        stats["new_net"] - stats["blocked_net"] - stats["displaced_net"],
        atol=1e-6,
    )
    return stats


def run(w, part):
    root = w / "econ"
    s, t, y, old, en, ex, gate, masks = dataset(w, part)
    print(part, len(s), flush=True)
    stats = []
    series = []
    step = 3600000 if part == "dec" or part.startswith("live") else 86400000
    whole = next(iter(masks.values()))
    units = t // step
    groups = [
        (
            str(pd.Timestamp(u * step, unit="ms", tz="UTC")),
            np.flatnonzero(whole & (units == u)),
        )
        for u in np.unique(units[whole])
    ]
    for k in PARENTS:
        z = old[k]
        v, info = gate.filter(z, detail=True)
        for label, mask in masks.items():
            if not mask.any() or not np.isfinite(z[mask]).all():
                continue
            row = compare(
                s[mask],
                t[mask],
                y[mask].astype("int8"),
                en[mask],
                ex[mask],
                z[mask].astype("int8"),
                v[mask].astype("int8"),
                info["ready"][mask],
            )
            stats.append(dict(period=label, model=k, **row))
        for stamp, ix in groups:
            if not np.isfinite(z[ix]).all():
                continue
            for kind, arr in [("raw", z), ("eco", v)]:
                q = metrics(y[ix].astype("int8"), arr[ix].astype("int8"), s[ix], t[ix])
                series.append(
                    dict(
                        part=part,
                        utc=stamp,
                        model=k,
                        kind=kind,
                        **{
                            j: q[j]
                            for j in (
                                "n",
                                "macro_f1",
                                "events",
                                "missed",
                                "miss_rate",
                                "pairs",
                                "false",
                                "false_1000",
                                "signals",
                            )
                        },
                    )
                )
        print(k, end=" ", flush=True)
    print("done", len(stats), flush=True)
    for name, rows in [("scores", stats), ("timeline", series)]:
        pd.DataFrame(rows).to_csv(root / (part + "-" + name + ".csv"), index=False)


if __name__ == "__main__":
    for key in sys.argv[2:] or PARTS:
        run(Path(sys.argv[1]), key)
