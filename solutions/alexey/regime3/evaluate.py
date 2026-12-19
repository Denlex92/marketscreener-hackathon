"""Compare hourly, daily and full-period metrics without fitting on the scored outcomes."""

import sys
import sqlite3
import json
from pathlib import Path
import numpy as np
import pandas as pd
from adaptive.data import ms
from adaptive.policy import adjacent, hysteresis
from src.common import MIN
from team97.evaluate import metrics
from live97.score import MAIN
from resilience.evaluate import compare
from resilience.replay import snapshot
from .policy import NEW, EXPERTS, predict, regime, regime_side


def read(w, part, cutoff=None):
    root = w / "rd-resilience"
    if part.startswith("live"):
        day = ms("2026-12-18")
        cutoff = cutoff or {
            "live": 1797615930935,
            "live_plus": 1797616710904,
            "live_now": 1797617611034,
        }[part]
        s, t, y, av, p, old, en, ex, high, names = snapshot(w, day, cutoff)
        with sqlite3.connect(
            (w / "live97/signals.sqlite").as_uri() + "?mode=ro", uri=True
        ) as db:
            saved = {
                (k, m): json.loads(v)
                for k, m, v in db.execute(
                    "select sym,t,output from signals where t>=?", (day,)
                )
            }
        db.close()
        for key in MAIN:
            old[key] = np.array(
                [saved[names[k], m].get(key, np.nan) for k, m in zip(s, t)]
            )
        modes = np.empty(len(s), dtype=int)
        from resilience.features import micro

        with sqlite3.connect(
            (w / "live97/stream.sqlite").as_uri() + "?mode=ro", uri=True
        ) as db:
            for j, name in enumerate(names):
                a = np.array(
                    db.execute(
                        "select t,rd,o,h,l,c,v from bars where sym=? and seen<=? order by t",
                        (str(name), cutoff),
                    ).fetchall()
                )
                ix = np.searchsorted(a[:, 0], t[s == j])
                modes[s == j] = regime(micro(a, ix))
        db.close()
        return s, t, y, p, old, modes, en, ex, av, names
    with np.load(root / (part + ".npz")) as file:
        s, t, y, names = (file[k] for k in ("s", "t", "y", "names"))
        modes = regime(file["x"])
    with np.load(w / "hybrid" / (part + "-replay.npz")) as file:
        assert all(
            np.array_equal(v, file[k]) for k, v in [("s", s), ("t", t), ("y", y)]
        )
        old = {
            k: file[k]
            for k in ("automatic", "V97_RD", "V97_clean", "46_clean", "stack20")
        }
    with np.load(w / "anna18" / ("pred-" + part + ".npz")) as file:
        assert (
            np.array_equal(file["t"], t)
            and np.array_equal(file["s"], s)
            and np.array_equal(file["names"], names)
        )
        en, ex = file["entry"], file["exit"]
        old["anna"] = hysteresis(file["d"], adjacent(s, t), 0.65, 0.50)
    with np.load(root / ("proba-" + part + ".npz")) as file:
        p = {k: file[k] for k in ("V97_RD", "split")}
    return s, t, y, p, old, modes, en, ex, None, names


def periods(part, t, s, y, anna):
    if part.startswith("live"):
        ok = np.isfinite(y) & (t + 12 * MIN <= max(t))
        if part == "live_now":
            return {"dec18_now": ok, "dec18_shared": ok & np.isfinite(anna)}
        if part == "live":
            return {"dec18": ok}
        return {
            "dec18_full": ok,
            "dec18_anna": ok & np.isfinite(anna),
            "dec18_late": ok & (t > 1797615120000),
        }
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
        common = np.intersect1d(s[masks["dec13_15"]], s[masks["dec17"]])
        for name in ("dec13_15", "dec17"):
            masks[name + "_matched"] = masks[name] & np.isin(s, common)
    return masks


def go(w, part):
    out = w.parent / "outputs/RegimeSide"
    root = w / "regime-side"
    s, t, y, p, old, modes, en, ex, av, names = read(w, part)
    outpred, info = predict(s, t, y, p["V97_RD"], p["split"], modes, old, av)
    outpred["fixed_side"] = regime_side(
        s, t, p["split"], p["V97_RD"], modes, fixed=True
    )
    z = {**old, **outpred}
    if not part.startswith("live"):
        assert all(len(v) == len(t) for v in outpred.values())
    q = pd.DataFrame(info["weights"], columns=EXPERTS)
    q["utc"] = pd.to_datetime(info["minute"], unit="m", utc=True)
    q.to_csv(out / ("weights-" + part + ".csv"), index=False)
    frames = []
    specific = []
    breakdown = []
    if part == "live_now":
        pd.DataFrame(
            dict(
                symbol=names[s],
                time_utc=pd.to_datetime(t, unit="ms", utc=True),
                target=y,
                regime_id=modes,
                entry_threshold=info["enter"],
                prior_windows=info["count"],
                **outpred,
            )
        ).to_csv(out / "replay-audit.csv", index=False)
    masks = periods(part, t, s, y, old["anna"])
    for label, mask in masks.items():
        if not mask.any():
            continue
        forecasts = {
            k: v[mask].astype("int8")
            for k, v in z.items()
            if np.isfinite(v[mask]).all()
        }
        f = compare(
            label,
            s[mask],
            t[mask],
            y[mask],
            forecasts,
            en[mask],
            ex[mask],
            info["trust"][mask],
        )
        f.loc[f.model == "regime_backup", "rd_share"] = info["trust"][mask].mean()
        f["minutes"] = len(np.unique(t[mask]))
        f["calibrated"] = (info["count"][mask] >= 24).mean()
        frames.append(f)
        print(label, mask.sum(), flush=True)
        for j in range(3):
            use = mask & (modes == j)
            if not use.any():
                continue
            for key in ("automatic", "guard_side", "fixed_side", *NEW):
                # F1 by mode. Do not join switches or event runs across mode boundaries.
                from src.models.core import scores

                breakdown.append(
                    dict(
                        period=label,
                        mode=j,
                        model=key,
                        n=use.sum(),
                        macro_f1=scores(
                            y[use].astype("int8"), z[key][use].astype("int8")
                        )["macro_f1"],
                    )
                )
        if label in (
            "dec16",
            "dec17",
            "dec18",
            "dec18_full",
            "dec18_late",
            "dec18_now",
            "dec18_shared",
        ):
            for j in np.unique(s[mask]):
                for group in ("only", "without"):
                    ix = mask & ((s == j) if group == "only" else (s != j))
                    if not ix.any():
                        continue
                    for k in ("automatic", "guard_side", "fixed_side", *NEW):
                        specific.append(
                            dict(
                                period=label,
                                ticker=names[j],
                                group=group,
                                model=k,
                                **metrics(
                                    y[ix].astype("int8"),
                                    z[k][ix].astype("int8"),
                                    s[ix],
                                    t[ix],
                                ),
                            )
                        )
    pd.concat(frames).to_csv(root / (part + "-scores.csv"), index=False)
    if specific:
        pd.DataFrame(specific).to_csv(root / (part + "-ticker.csv"), index=False)
    pd.DataFrame(breakdown).to_csv(root / (part + "-mode.csv"), index=False)
    # Calculate trajectories on consecutive UTC days, or hours for the short windows.
    units = 3600000 if part == "dec" or part.startswith("live") else 86400000
    series = []
    valid = (
        np.isfinite(y) & (t + 12 * MIN <= max(t)) if av is not None else np.isfinite(y)
    )
    groups = t // units
    for j in np.unique(groups[valid]):
        mask = (groups == j) & valid
        for k, v in z.items():
            if not np.isfinite(v[mask]).all():
                continue
            series.append(
                dict(
                    part=part,
                    utc=str(pd.Timestamp(j * units, unit="ms", tz="UTC")),
                    model=k,
                    **metrics(
                        y[mask].astype("int8"), v[mask].astype("int8"), s[mask], t[mask]
                    ),
                )
            )
    pd.DataFrame(series).to_csv(root / (part + "-series.csv"), index=False)
    np.savez(
        root / (part + "-out.npz"),
        s=s,
        t=t,
        y=y,
        mode=modes,
        enter=info["enter"],
        **outpred,
    )


if __name__ == "__main__":
    for part in sys.argv[2:]:
        go(Path(sys.argv[1]), part)
