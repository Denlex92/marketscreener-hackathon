"""Read-only replay of first-observed, timely windows. No writes to the live service."""

from pathlib import Path
import sqlite3
import json
import sys
import numpy as np
from src.common import MIN, read, write
from team97.features import features
from team97.vladimir import matrix, base
from adaptive.data import targets
from .features import micro
from .train import infer, load
from .policy import run
from .secondary import secondary
from .evaluate import compare, record


def snapshot(w, day, cutoff=None):
    home = w / "live97"
    root = w / "rd-resilience"
    ticks = read(w / "adaptive-1m/artifacts/adaptive-model.json")["tick"]
    cols = read(w / "team97/columns.json")["keep"]
    with sqlite3.connect(
        (home / "signals.sqlite").as_uri() + "?mode=ro", uri=True
    ) as db:
        saved = {
            (a, b): json.loads(c)
            for a, b, c in db.execute(
                "select sym,t,output from signals where t>=? and t<?",
                (day, day + 86400000),
            )
        }
    db.close()
    with sqlite3.connect(
        (home / "stream.sqlite").as_uri() + "?mode=ro", uri=True
    ) as db:
        db.execute("begin")
        high = db.execute("select max(seen) from packets").fetchone()[0]
        high = min(high, cutoff) if cutoff is not None else high
        rows = db.execute(
            "select sym,t,seen,generated,done,output from forecasts where t>=? and t<? and seen<=? order by sym,t",
            (day, day + 86400000, high),
        ).fetchall()
        raw = db.execute(
            "select sym,t,rd,o,h,l,c,v,seen from bars where t>=? and t<? and seen<=? order by sym,t",
            (day - 63 * MIN, day + 86400000 + 12 * MIN, high),
        ).fetchall()
    db.close()
    source = {}
    for sym, *row in raw:
        source.setdefault(sym, []).append(row)
    samples = []
    for sym, t, seen, gen, done, msg in rows:
        if gen + max(0, done - seen) + 1500 >= t + 2 * MIN or (sym, t) not in saved:
            continue
        samples.append((sym, t, seen, json.loads(msg), saved[sym, t]))
    if not samples:
        raise ValueError("No published forecasts")
    names, ts, seen = map(np.array, zip(*[r[:3] for r in samples]))
    u, s = np.unique(names, return_inverse=True)
    y, entry, exit_ = np.full((3, len(s)), np.nan)
    available = np.full(len(s), 10**12, dtype="int64")
    x = []
    v = []
    for j, k in enumerate(u):
        a = np.array(source[k])
        a = a[a[:, 0] <= ts[s == j].max() + 12 * MIN]
        rows = np.flatnonzero(s == j)
        i = np.searchsorted(a[:, 0], ts[rows])
        assert np.array_equal(a[i, 0], ts[rows]) and np.all(a[i, 7] <= seen[rows])
        # Every input existed by the timestamp of this forecast.
        assert (
            np.lib.stride_tricks.sliding_window_view(a[:, 7], 64)[i - 63].max(1)
            <= seen[rows]
        ).all()
        full = a[:, :7]
        x.append(micro(full, i))
        v.append(matrix(base(full, i), features(full, i))[:, cols])
        for h, out in [(2, entry), (12, exit_)]:
            p = np.minimum(i + h, len(a) - 1)
            out[rows] = np.where(
                (a[p, 0] == a[i, 0] + h * MIN) & (a[p, 6] > 0), a[p, 2], np.nan
            )
        ok = (i + 10 < len(a)) & (
            a[np.minimum(i + 10, len(a) - 1), 0] == a[i, 0] + 10 * MIN
        )
        if ok.any():
            y[rows[ok]] = targets(a[:, 5], i[ok], ticks.get(k, 0.0))
            label_seen = np.lib.stride_tricks.sliding_window_view(a[:, 7], 11)[
                i[ok]
            ].max(1)
            order = np.argsort(ts)
            first, idx = np.unique(ts[order], return_index=True)
            receipt = np.minimum.reduceat(seen[order], idx)
            # Delay eligibility until the complete outcome was available to every instrument.
            if (np.diff(receipt) < 0).any():
                raise ValueError("Non-monotone live origins")
            at = np.searchsorted(receipt, label_seen)
            available[rows[ok]] = np.r_[first // MIN, 10**12][at]
    models = load(root, ["symmetric", "split", "recent", "recent_rd"])
    p = infer(np.vstack(x), np.vstack(v), models)
    for k in ("V97_RD", "V97_clean", "46_clean"):
        p[k] = np.array([a[3][k] for a in samples])
    old = {
        k: np.array([a[4][k] for a in samples], dtype="int8")
        for k in ("V97_RD", "V97_clean", "46_clean", "automatic", "stack20")
    }
    return s, ts, y, available, p, old, entry, exit_, high, u


def evaluate(w, day, cutoff=None):
    from adaptive.data import ms

    out = w.parent / "outputs/RD-resilience"
    rules = read(out / "selected.json")
    s, t, y, available, p, old, entry, exit_, high, names = snapshot(w, ms(day), cutoff)
    pred, route, trace = run(s, t, y, p, rules, old, available)
    new, trust = secondary(s, t, p, old, route)
    record(trace, out / ("signal-" + day + ".csv"))
    # A fully elapsed holding period is required. No fabricated fills on missing bars.
    valid = np.isfinite(y) & (t + 12 * MIN <= max(t))
    if not valid.any():
        raise ValueError("No mature origins")
    z = {k: v[valid] for k, v in {**old, **pred, **new}.items()}
    report = compare(
        day, s[valid], t[valid], y[valid], z, entry[valid], exit_[valid], route[valid]
    )
    report.loc[report.model.str.startswith("guard_"), "rd_share"] = trust[valid].mean()
    from team97.evaluate import metrics
    import pandas as pd

    diagnostics = []
    for j in np.unique(s[valid]):
        for group, mask in [("only", s[valid] == j), ("without", s[valid] != j)]:
            if not np.any(mask):
                continue
            for key in ("automatic", "guard_side", "guard_split"):
                diagnostics.append(
                    dict(
                        ticker_id=int(j),
                        ticker=str(names[j]),
                        group=group,
                        model=key,
                        **metrics(
                            y[valid][mask].astype("int8"),
                            z[key][mask],
                            s[valid][mask],
                            t[valid][mask],
                        ),
                    )
                )
    pd.DataFrame(diagnostics).to_csv(out / ("influence-" + day + ".csv"), index=False)
    report.to_csv(out / (day + ".csv"), index=False)
    write(
        out / (day + ".json"),
        dict(
            last_received=high,
            origins=len(s),
            matched=valid.sum(),
            mature=np.isfinite(y).sum(),
            min_t=t[valid].min(),
            max_t=t[valid].max(),
            tickers=len(np.unique(s[valid])),
            minutes=len(np.unique(t[valid])),
        ),
    )
    print(
        report[
            [
                "model",
                "n",
                "macro_f1",
                "false_1000",
                "miss_rate",
                "net",
                "ci_lo",
                "ci_hi",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    evaluate(
        Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None
    )
