"""Apples-to-apples evaluation on the same origin windows and execution prices."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from anna.evaluate import paper
from team97.evaluate import metrics
from regime3.events import paired
from economic.policy import PARENTS
from economic.data import dataset, PARTS
from .policy import decide, COLS, KINDS, FEATURES

CUTOFF = 1797619530978
ALL = (*PARTS, "live_trade")


def compare(s, t, y, en, ex, forecasts, amount):
    rows = []
    for kind in KINDS:
        z = forecasts[kind]
        ledger = {}
        size = amount if kind == "scaled" else None
        stats = paper(s, t, z, en, ex, ledger=ledger, size=size)
        qty = (
            amount[ledger["idx"]]
            if size is not None
            else np.full(stats["trades"], 100.0)
        )
        mean = qty.mean() if len(qty) else np.nan
        if kind == "raw":
            base = ledger
            initial = metrics(y, z, s, t)
        if kind == "scaled":
            assert np.array_equal(base["idx"], ledger["idx"])
            np.testing.assert_allclose(
                ledger["net"], base["net"] * qty / 100, atol=1.0e-7
            )
        if kind in ("raw", "scaled"):
            errors = initial
            removed = added = 0
        else:
            errors = metrics(y, z, s, t)
            pair = paired(s, t, y, forecasts["raw"], z)
            removed, added = pair["removed"], pair["added"]
            assert (
                errors["false"] == initial["false"] - removed + added
                and pair["recovered"] == 0
            )
        rows.append(
            dict(
                kind=kind,
                **errors,
                **stats,
                removed=removed,
                added=added,
                total_size=qty.sum(),
                mean_size=mean,
                per100=100 * stats["net"] / qty.sum() if len(qty) else np.nan,
                equal_size_net=base["net"].sum() * mean / 100
                if kind == "scaled"
                else np.nan,
            )
        )
    return rows


def run(w, part):
    root = w / "trade3"
    root.mkdir(exist_ok=True)
    s, t, y, old, en, ex, gate, masks, x = dataset(
        w, part, context_cols=COLS, cutoff=CUTOFF if part == "live_trade" else None
    )
    print(part, len(t), flush=True)
    stats = []
    series = []
    models = []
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
        eco, info = gate.filter(z, True)
        choices, detail = decide(gate, z, x, eco, info)
        models.append(
            dict(
                part=part,
                model=k,
                minute=int(gate.minutes[-1]),
                n=int(info["n"][np.argmax(t)]),
                **dict(zip(FEATURES, detail["beta"][-1])),
            )
        )
        for label, mask in masks.items():
            if not mask.any() or not np.isfinite(z[mask]).all():
                continue
            local = {tag: u[mask].astype("int8") for tag, u in choices.items()}
            rows = compare(
                s[mask],
                t[mask],
                y[mask].astype("int8"),
                en[mask],
                ex[mask],
                local,
                detail["amount"][mask],
            )
            for row in rows:
                warm = (
                    ~np.isfinite(detail["profit"])
                    if row["kind"] == "profit"
                    else ~info["ready"]
                )
                stats.append(
                    dict(
                        period=label,
                        model=k,
                        **row,
                        warmup=int((mask & (z != 0) & warm).sum())
                        if row["kind"] in ("eco", "adaptive", "profit")
                        else 0,
                    )
                )
        for stamp, ix in groups:
            if not np.isfinite(z[ix]).all():
                continue
            for kind in KINDS:
                if kind != "scaled":
                    q = metrics(
                        y[ix].astype("int8"),
                        choices[kind][ix].astype("int8"),
                        s[ix],
                        t[ix],
                    )
                    if kind == "raw":
                        orig = q
                else:
                    q = orig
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
        print(k, flush=True)
    for n, rows in [("scores", stats), ("timeline", series), ("coefficients", models)]:
        pd.DataFrame(rows).to_csv(root / (part + "-" + n + ".csv"), index=False)
    print("done", len(stats), flush=True)


if __name__ == "__main__":
    for part in sys.argv[2:] or ALL:
        run(Path(sys.argv[1]), part)
