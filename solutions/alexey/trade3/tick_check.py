from pathlib import Path
import sys
import numpy as np
import pandas as pd
from adaptive.data import archive, processed, targets
from regime3.evaluate import periods
from team97.evaluate import metrics
from src.common import read, MIN


def instruments(pages):
    by_symbol = {}
    for page in pages:
        assert page["retCode"] == 0 and page["result"]["category"] == "linear"
        for info in page["result"]["list"]:
            if (
                info["contractType"] != "LinearPerpetual"
                or info["settleCoin"] != "USDT"
            ):
                continue
            base = info["baseCoin"]
            if info["symbol"] == base + "USDT":
                by_symbol[base] = float(info["priceFilter"]["tickSize"])
    assert not pages[-1]["result"].get("nextPageCursor")
    return by_symbol


def bybit_label(price, i, tick):
    # Keep the volatility and consistency rules, require more than three
    # exchange ticks in absolute price units, with floating-point tolerance.
    y = targets(price, i, 0.0)
    move = np.abs(price[i + 10] - price[i])
    return np.where(move > 3 * tick + np.spacing(price[i]) * 8, y, 0).astype("int8")


def audit(w):
    pages = [
        read(w / "trade3" / ("bybit-" + str(i) + ".json"))
        for i in range(len(list((w / "trade3").glob("bybit-*.json"))))
    ]
    ticks = instruments(pages)
    print(
        "spec UTC",
        pd.to_datetime(pages[0]["time"], unit="ms", utc=True),
        len(ticks),
        flush=True,
    )
    old = read(w / "adaptive-1m/artifacts/adaptive-model.json")["tick"]
    result = []
    for part in ("dec", "july", "oct", "sep"):
        with np.load(w / "rd-resilience" / (part + ".npz")) as file:
            s, t, names, y = [file[k] for k in ("s", "t", "names", "y")]
        z = np.load(w / "hybrid" / (part + "-replay.npz"))["automatic"]
        known = np.zeros(len(y), bool)
        alt = y.copy()
        cuts = np.searchsorted(s, np.arange(len(names) + 1))
        data = (
            processed(w / "build")
            if part == "oct"
            else archive(
                w
                / ({"dec": "oot-dec", "sep": "oot-sept", "july": "rd-next"}[part])
                / "raw"
            )
        )
        ids = {k: j for j, k in enumerate(names)}
        for symbol, a in data:
            if symbol not in ids or symbol not in ticks:
                continue
            j = ids[symbol]
            lo, hi = cuts[j : j + 2]
            if hi <= lo:
                continue
            sl = slice(lo, hi)
            i = np.searchsorted(a[:, 0], t[sl])
            assert (
                np.array_equal(a[i, 0], t[sl])
                and (a[i + 10, 0] == t[sl] + 10 * MIN).all()
            )
            check = targets(a[:, 5], i, old.get(symbol, 0.0))
            np.testing.assert_array_equal(check, y[sl])
            known[sl] = True
            alt[sl] = bybit_label(a[:, 5], i, ticks[symbol])
        for period, mask in periods(part, t, s, y, None).items():
            m = mask & known
            row = dict(
                period=period,
                windows=mask.sum(),
                matched=m.sum(),
                symbols=len(np.unique(s[m])),
                changed=(alt[m] != y[m]).sum(),
            )
            for key, lab in [("old", y), ("snapshot", alt)]:
                q = metrics(lab[m], z[m], s[m], t[m])
                row.update(
                    {
                        key + "_" + k: q[k]
                        for k in ("macro_f1", "events", "missed", "false")
                    }
                )
            result.append(row)
        print(part, known.sum(), (alt != y).sum(), flush=True)
        pd.DataFrame(result).to_csv(
            w.parent / "outputs/Trade3/tick_check.csv", index=False
        )


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
