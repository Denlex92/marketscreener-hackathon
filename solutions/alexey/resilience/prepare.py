"""Use the exact original (symbol, minute) keys for each offline comparison."""

from pathlib import Path
import sys
import numpy as np
from adaptive.data import archive, processed
from .features import micro


def keys(w, part):
    with np.load(
        w / ("rd-next" if part == "july" else "team97") / (part + ".npz")
    ) as file:
        return [file[k] for k in ("s", "t", "y", "names")]


def run(w, parts):
    dest = w / "rd-resilience"
    for part in parts:
        path = dest / (part + ".npz")
        if path.exists():
            continue
        s, t, y, names = keys(w, part)
        if part == "train":
            # October, 1-20 only. Downsample for a regularized, mirrored fit.
            ids = np.random.default_rng(42).choice(len(t), 600000, replace=False)
            s, t, y = s[ids], t[ids], y[ids]
        raw = dict(
            processed(w / "build")
            if part in ("train", "validation", "oct")
            else archive(
                w
                / ({"dec": "oot-dec", "sep": "oot-sept", "july": "rd-next"}[part])
                / "raw"
            )
        )
        order = np.lexsort((t, s))
        bounds = np.searchsorted(s[order], np.arange(len(names) + 1))
        x = None
        for j, sym in enumerate(names):
            a = raw[sym]
            ix = order[bounds[j] : bounds[j + 1]]
            if not len(ix):
                continue
            i = np.searchsorted(a[:, 0], t[ix])
            assert np.array_equal(a[i, 0], t[ix])
            mat = micro(a, i)
            if x is None:
                x = np.empty((len(t), mat.shape[1]), dtype="float32")
            x[ix] = mat
        np.savez(path, x=x, s=s, t=t, y=y, names=names)
        print(part, x.shape, flush=True)
        del x, raw


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2:])
