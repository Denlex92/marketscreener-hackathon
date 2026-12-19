"""Run frozen forecasts. Align by ticker and time with the hybrid97 replay."""

import sys
from pathlib import Path
import numpy as np
from adaptive.data import archive, processed, ms
from src.common import MIN, read
from src.extended.features import build_features, build_turn_features
from src.extended.models import classify, probability
from .model import Anna


def run(w, part):
    dest = w / "anna18"
    path = dest / ("pred-" + part + ".npz")
    if path.exists():
        return
    sys.path.insert(0, str(w / "rd-next/dec20"))
    from live97.models import trusted

    models = Anna(dest)
    art = w / "oot-dec/MarketScreener-Git"
    main = trusted(
        art / "artifacts/turn-1m-v2.joblib",
        read(art / "manifests/extended-models.json")["models"]["turn-1m"]["sha256"],
    )
    clean = trusted(
        w / "team97/turn_clean.joblib", read(w / "team97/turn_clean.json")["sha256"]
    )
    raw = dict(
        processed(w / "build")
        if part == "oct"
        else archive(
            w / ({"dec": "oot-dec", "sep": "oot-sept", "july": "rd-next"}[part]) / "raw"
        )
    )
    with np.load(
        w / ("rd-next" if part == "july" else "team97") / (part + ".npz")
    ) as file:
        s, t, names = [file[k] for k in ("s", "t", "names")]
    d = np.empty((len(t), 3))
    u = np.empty_like(d)
    entry, exit_, target, own, backup = np.full((5, len(t)), np.nan)
    cuts = np.searchsorted(s, np.arange(len(names) + 1))
    for j, sym in enumerate(names):
        a = raw[sym]
        if part == "oct":
            a = a[(a[:, 0] >= ms("2026-10-24")) & (a[:, 0] < ms("2026-10-28"))]
        lo, hi = cuts[j : j + 2]
        ix = np.searchsorted(a[:, 0], t[lo:hi])
        assert np.array_equal(a[ix, 0], t[lo:hi]) and np.all(
            a[ix, 0] - a[ix - 63, 0] == 63 * MIN
        )
        for k in range(lo, hi, 16000):
            sl = slice(k, min(k + 16000, hi))
            i = ix[k - lo : k - lo + 16000]
            windows = a[i[:, None] + np.arange(-63, 1), 1:]
            d[sl], u[sl] = models.predict(windows, t[sl], 5)
            tx = np.column_stack(
                [build_features(windows), build_turn_features(windows)]
            )
            for arr, b in [(own, main), (backup, clean)]:
                arr[sl] = classify("turn-1m", probability(b, tx), b["tau"])
        for val, shift in [(entry, 2), (exit_, 12)]:
            p = np.minimum(ix + shift, len(a) - 1)
            val[lo:hi] = np.where(
                (a[p, 0] == a[ix, 0] + shift * MIN) & (a[p, 6] > 0), a[p, 2], np.nan
            )
        y = np.full(len(a), np.nan)
        for ids in np.split(
            np.arange(len(a)), np.flatnonzero(np.diff(a[:, 0]) != MIN) + 1
        ):
            if len(ids) < 67:
                continue
            i = ids[63:-3]
            c = a[ids[:64], 5]
            steps = np.diff(np.unique(c))
            tick = steps.min() / np.median(c) if len(steps) else 0
            log = np.log(a[:, 5])
            v = log[i]
            left = log[i[:, None] + np.arange(-3, 0)]
            right = log[i[:, None] + np.arange(1, 4)]
            sigma = np.diff(
                np.lib.stride_tricks.sliding_window_view(log, 64)[i - 63], axis=1
            ).std(1, ddof=1)
            h = np.maximum(0.65 * sigma * np.sqrt(3), 3 * tick)
            up = (
                (v <= left.min(1))
                & (v < right.min(1))
                & (np.minimum(left.max(1), right.max(1)) - v >= h)
            )
            down = (
                (v >= left.max(1))
                & (v > right.max(1))
                & (v - np.maximum(left.min(1), right.min(1)) >= h)
            )
            y[i] = up.astype(int) - down.astype(int)
            last = -100
            for z in i[up | down]:
                if z - last < 4:
                    y[z] = 0
                else:
                    last = z
        target[lo:hi] = y[ix]
        if j % 25 == 0:
            print(part, j, hi, flush=True)
    assert np.isfinite(target).all()
    np.savez(
        path,
        s=s,
        t=t,
        names=names,
        d=d,
        u=u,
        entry=entry,
        exit=exit_,
        target=target,
        own=own,
        backup=backup,
    )
    print("done", part, flush=True)


if __name__ == "__main__":
    for part in ("dec", "oct", "july", "sep"):
        run(Path(sys.argv[1]), part)
