"""No tuning on 17 or 18 Dec. Train on October or on fully observed 16 Dec windows."""

import sys
import joblib
import numpy as np
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from adaptive.data import ms
from src.common import MIN, write, digest
from .features import mirror


def learner(x, y, n=100, leaves=15, min_leaf=300, balance=True):
    return HGB(
        max_iter=n,
        max_leaf_nodes=leaves,
        learning_rate=0.08,
        min_samples_leaf=min_leaf,
        random_state=18,
        early_stopping=False,
        l2_regularization=4,
        class_weight="balanced" if balance else None,
    ).fit(x, y)


def save(root, name, m, info):
    path = root / (name + ".joblib")
    joblib.dump(m, path, compress=3)
    write(path.with_suffix(".json"), dict(sha256=digest(path), **info))
    print(name, info, flush=True)


def october(w):
    home = w / "rd-resilience"
    with np.load(home / "train.npz") as data:
        x, t, y = [data[k] for k in ("x", "t", "y")]
    assert np.max(t) + 10 * MIN < ms("2026-10-21")
    ok = y != 0
    # Estimate movement probability independently from its sign.
    move = learner(abs(x), ok, balance=False)
    sign = learner(
        np.vstack([x[ok], mirror(x[ok])]),
        np.r_[y[ok], -y[ok]],
        n=70,
        leaves=7,
        balance=False,
    )
    save(home, "split", (move, sign), dict(n=len(y), end=int(t.max())))
    m = learner(np.vstack([x, mirror(x)]), np.r_[y, -y], n=100)
    save(home, "symmetric", m, dict(n=len(y), end=int(t.max())))


def transition(w):
    home = w / "rd-resilience"
    with np.load(home / "dec.npz") as data:
        x, t, y = [data[k] for k in ("x", "t", "y")]
    mask = (t - 63 * MIN >= ms("2026-12-16")) & (t + 10 * MIN < ms("2026-12-17"))
    recent = x[mask]
    z = y[mask]
    info = dict(n=len(z), start=int(t[mask].min()), end=int(t[mask].max()))
    save(
        home,
        "recent",
        learner(
            np.vstack([recent, mirror(recent)]),
            np.r_[z, -z],
            n=40,
            leaves=7,
            min_leaf=175,
        ),
        info,
    )
    v = np.load(w / "team97/v-dec.npy")[mask]
    save(home, "recent_rd", learner(v, z, n=45, leaves=7, min_leaf=175), info)


def infer(x, v, models):
    out = {}
    if "split" in models:
        m, b = models["split"]
        active = m.predict_proba(abs(x))[:, 1]
        up = (b.predict_proba(x)[:, 1] + b.predict_proba(mirror(x))[:, 0]) * 0.5
        p = np.column_stack([active * (1 - up), 1 - active, active * up])
        p /= [0.11, 0.78, 0.11]
        out["split"] = p / p.sum(axis=1, keepdims=True)
    for k in ("symmetric", "recent"):
        if k not in models:
            continue
        m = models[k]
        out[k] = (m.predict_proba(x) + m.predict_proba(mirror(x))[:, ::-1]) * 0.5
    if "recent_rd" in models:
        out["recent_rd"] = models["recent_rd"].predict_proba(v)
    return out


def load(home, names):
    from src.common import read

    result = {}
    for name in names:
        path = home / (name + ".joblib")
        if digest(path) != read(path.with_suffix(".json"))["sha256"]:
            raise ValueError("artifact mismatch")
        result[name] = joblib.load(path)
    return result


if __name__ == "__main__":
    {"october": october, "transition": transition}[sys.argv[1]](Path(sys.argv[2]))
