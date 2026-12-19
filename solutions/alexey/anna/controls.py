"""Additional frozen controls and pattern models."""

from pathlib import Path
import numpy as np
import sys
from adaptive.data import archive, processed
from adaptive.policy import adjacent, hysteresis
from hybrid97.controls import july_data
from ensemble.policy import components, combine
from ensemble.turn_gate import confirm
from rdnext.lag import model
from team97.features import ALL
from src.common import read
from src.features.builder import NAMES
from src.models.core import choose
from PatternLab.patterns import patterns, NAMES as PN
from live97.models import trusted


def run(w, part):
    lab = w / "team97"
    dest = w / "anna18" / ("controls-" + part + ".npz")
    if dest.exists():
        return
    rel = w / "oot-dec/MarketScreener-Git"
    rules = read(w.parent / "outputs/Team97/locked.json")
    pred = {}
    if part == "july":
        s, t, y, a, z, weight, x = july_data(w / "rd-next", lab, rel)
        names = np.load(w / "rd-next/july.npz")["names"]
        for k in ("46_clean", "97_RD", "97_clean"):
            m, cols = model(lab, k)
            b = m.predict_proba(x[:, [ALL.index(n) for n in cols]])
            if k == "46_clean":
                clean = b
            else:
                pred[k] = hysteresis(
                    b, adjacent(s, t), rules[k]["enter"], rules[k]["hold"]
                )
    else:
        with np.load(lab / (part + ".npz")) as file:
            s, t, y, x, names = (file[k] for k in ("s", "t", "y", "x", "names"))
        with np.load(lab / (part + "-clean.npz")) as file:
            a, z, weight = file["a"], file["turn"], float(file["weight"])
        clean = np.load(lab / ("46_clean-" + part + ".npy"))
    data = dict(a=a, b=clean, s=s, t=t, y=y)
    policy = dict(weight=weight, enter=0.70, hold=0.55)
    adj, offset, pred["original_clean"], pred["auto46_clean"] = components(data, policy)
    mix = combine(data, adj, offset, policy, dict(share=0.75, bias=-0.05, release=0.15))
    pred.update(
        blend_clean=mix, turn_gate_clean=confirm(mix, z, adj, "reverse", 5, 1, 5)
    )
    raw = dict(
        processed(w / "build")
        if part == "oct"
        else archive(
            w / ({"dec": "oot-dec", "sep": "oot-sept", "july": "rd-next"}[part]) / "raw"
        )
    )
    pf = np.empty((len(t), len(PN)), dtype="float32")
    cuts = np.searchsorted(s, np.arange(len(names) + 1))
    for j, sym in enumerate(names):
        bars = raw[sym]
        lo, hi = cuts[j : j + 2]
        ix = np.searchsorted(bars[:, 0], t[lo:hi])
        assert np.array_equal(bars[ix, 0], t[lo:hi])
        for k in range(lo, hi, 8192):
            i = ix[k - lo : k - lo + 8192]
            pf[k : k + len(i)] = patterns(bars[i[:, None] + np.arange(-63, 1), 1:])
    for k, h in read(rel / "PatternLab/locked.json")["artifact_hashes"].items():
        b = trusted(rel / "PatternLab/artifacts" / (k + ".joblib"), h)
        matrix = np.column_stack(
            [
                x[:, [NAMES.index(n) for n in b["base_features"]]],
                pf[:, [PN.index(n) for n in b["extra_features"]]],
            ]
        )
        pred["pat_" + k] = choose(b["model"].predict_proba(matrix), b["weight"])
        print(part, k, flush=True)
    np.savez(dest, s=s, t=t, **pred)


if __name__ == "__main__":
    for part in ("dec", "oct", "july", "sep"):
        run(Path(sys.argv[1]), part)
