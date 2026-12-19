"""Load matching directions and replay without updating model weights."""

import sqlite3
import numpy as np
from adaptive.policy import adjacent, hysteresis
from anna.policy import signals
from regime3.evaluate import read as load_base, periods
from regime3.policy import predict, availability
from live97.models import trusted
from src.common import MIN, read
from .policy import bucket, market_arrays, Gate, PARENTS

CUTOFF = {
    "live": 1797615930935,
    "live_plus": 1797616710904,
    "live_now": 1797617611034,
    "live_cost": 1797618571081,
}
PARTS = ("july", "sep", "oct", "dec", *CUTOFF)


def add_archive(w, part, s, t, old):
    with (
        np.load(w / "anna18" / ("controls-" + part + ".npz")) as c,
        np.load(w / "hybrid" / (part + "-replay.npz")) as r,
        np.load(w / "anna18" / ("pred-" + part + ".npz")) as raw,
    ):
        for f in (c, r, raw):
            assert np.array_equal(f["t"], t) and np.array_equal(f["s"], s)
            for k in f.files:
                if k in PARENTS and k not in old and f is not raw:
                    old[k] = f[k]
        other = signals(s, t, raw["d"], raw["u"], r["automatic"], r["V97_clean"])
        old.update({k: v for k, v in other.items() if k in PARENTS})
    if part == "july":
        with np.load(w / "rd-next/july.npz") as data:
            x = data["x"][:, read(w / "team97/columns.json")["keep"]]
            assert np.array_equal(data["t"], t) and np.array_equal(data["s"], s)
    else:
        x = np.load(w / ("team97/v-" + part + ".npy"), mmap_mode="r")
    for k in ("pilot", "shadow17"):
        m = trusted(
            w / ("rd-next/" + k + ".joblib"),
            read(w.parent / ("outputs/RD-next/" + k + ".json"))["sha256"],
        )
        old[k] = hysteresis(m.predict_proba(x), adjacent(s, t), 0.65, 0.55)


def dataset(w, part, *, context_cols=None, cutoff=None):
    cutoff = cutoff or CUTOFF.get(part)
    s, t, y, p, old, modes, en, ex, av, names = load_base(w, part, cutoff)
    out, _ = predict(s, t, y, p["V97_RD"], p["split"], modes, old, av)
    old.update(out)
    if cutoff is not None:
        bars = {}
        with sqlite3.connect(
            (w / "live97/stream.sqlite").as_uri() + "?mode=ro", uri=True
        ) as db:
            for sym, *row in db.execute(
                "select sym,t,rd,o,h,l,c,v,seen from bars where seen<=? order by sym,t",
                (cutoff,),
            ):
                bars.setdefault(sym, {})[row[0]] = row
            actual = {
                (k, m): v
                for k, m, v in db.execute(
                    "select sym,t,seen from forecasts where seen<=?", (cutoff,)
                )
            }
        db.close()
        symbols = names[s]
        seen = np.array([actual[k, m] for k, m in zip(symbols, t)])
        groups, ent, ext, at, *context = market_arrays(symbols, t, bars, context_cols)
        np.testing.assert_array_equal(groups // 3, modes)
        np.testing.assert_allclose(ent, en, equal_nan=True)
        np.testing.assert_allclose(ext, ex, equal_nan=True)
        gate = Gate(t, groups, en, ex, availability(t, seen, at))
    else:
        add_archive(w, part, s, t, old)
        with np.load(w / "rd-resilience" / (part + ".npz")) as a:
            x = a["x"]
            groups = bucket(modes, x[:, 30])
            if context_cols is not None:
                context = [x[:, context_cols]]
            del x
        gate = Gate(t, groups, en, ex)
    assert set(PARENTS) == set(old), (set(PARENTS) - set(old), set(old) - set(PARENTS))
    if part == "live_trade":
        ok = np.isfinite(y) & (t + 12 * MIN <= max(t))
        masks = {"dec18_trade": ok, "dec18_trade_anna": ok & np.isfinite(old["anna"])}
    elif part == "live_cost":
        ok = np.isfinite(y) & (t + 12 * MIN <= max(t))
        masks = {"dec18_cost": ok, "dec18_cost_anna": ok & np.isfinite(old["anna"])}
    else:
        masks = periods(part, t, s, y, old["anna"])
    if context_cols is not None:
        return s, t, y, old, en, ex, gate, masks, context[0]
    return s, t, y, old, en, ex, gate, masks
