"""Read-only verification of the private first-observation journals."""

from pathlib import Path
import sqlite3
import sys
import numpy as np
from src.common import NAMES, MIN, write
from src.infer import load_model
from src.extended.models import release, BACKUP, probability
from src.models.core import choose, rule
from src.features.builder import build
from src.extended.metrics import class_report
from src.labels.direction import label


def paired(home):
    def fetch(name, q):
        db = sqlite3.connect((home / name).resolve().as_uri() + "?mode=ro", uri=True)
        try:
            return db.execute(q).fetchall()
        finally:
            db.close()

    windows = fetch("audit.sqlite", "select sym,t,state from issued order by sym,t")
    bars = {
        (s, t): row
        for s, t, *row in fetch(
            "results.sqlite", "select symbol,t,rd,o,h,l,c,v from ds_first"
        )
    }
    truth = []
    xs = []
    record = []
    for symbol, t, code in windows:
        points = [bars.get((symbol, t + j * MIN)) for j in range(-63, 11)]
        if any(row is None for row in points):
            continue
        a = np.array(points)
        truth.append(label(a[63:, 4][None])[0])
        xs.append(build(a[:64])[0])
        record.append(code)
    if not xs:
        raise ValueError("No fully verified 64+10 windows")
    x = np.array(xs)
    y = np.array(truth)
    b = release(backup=True)[BACKUP]
    frozen = load_model()
    z = choose(probability(b, x[:, b["main_indices"]]), b["tau"])
    np.testing.assert_array_equal(z, record)
    out = {}
    for name, p in [
        ("state_no_rd", z),
        ("state_with_rd", choose(probability(frozen, x), frozen["weight"])),
        ("rule", rule(x)),
        ("majority", np.zeros_like(z)),
    ]:
        out[name] = class_report(y, p, dict(zip([-1, 0, 1], NAMES)))
    return out


if __name__ == "__main__":
    data = paired(Path(sys.argv[1]))
    write(Path(sys.argv[2]), data)
    print({k: (v["n"], v["macro_f1"]) for k, v in data.items()})
