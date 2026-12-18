"""OHLCV-only turning point at the latest closed bar, confirmed at t+3."""

from pathlib import Path
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from src.common import A, M, R, DATA, MIN, ROOT, read, write, digest
from src.features.builder import build, NAMES
from src.extended.turn import turn_labels
from src.extended.constants import CONFIG
from src.extended.metrics import class_report
from src.models.core import choose
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
import joblib
import sys

CLASSES = {-1: "TURN_DOWN", 0: "NO_TURN", 1: "TURN_UP"}
VERSION = "turn-now-v1"
IDX = [i for i, n in enumerate(NAMES) if not n.startswith("rd")]
FEATURES = [NAMES[i] for i in IDX] + [
    "is_top",
    "is_bottom",
    "from_low",
    "from_high",
    "top_wick",
    "bottom_wick",
]


def inputs(window):
    x = np.array(window, dtype="float64", copy=True)
    x[:, 0] = 0
    f = build(x)[:, IDX]
    _, o, h, l, c, v = x.T
    h4 = sliding_window_view(h, 4)[60:]
    l4 = sliding_window_view(l, 4)[60:]
    end = slice(63, None)
    scale = np.maximum(
        1e-12, sliding_window_view(np.abs(c[3:] - c[:-3]), 60)[1:].mean(axis=1)
    )
    top = h[end] >= h4.max(1)
    bot = l[end] <= l4.min(1)
    extra = np.column_stack(
        [
            top,
            bot,
            (h[end] - l4[:, :3].min(1)) / scale,
            (h4[:, :3].max(1) - l[end]) / scale,
            (h[end] - c[end]) / scale,
            (c[end] - l[end]) / scale,
        ]
    )
    return np.column_stack((f, extra)).astype("float32")


def rule(x):
    top = (x[:, -6] > 0) & (x[:, -4] >= 0.65) & (x[:, -2] >= 0.3)
    bot = (x[:, -5] > 0) & (x[:, -3] >= 0.65) & (x[:, -1] >= 0.3)
    return bot.astype("int8") - top.astype("int8")


def prepare(home, lo, hi, stride):
    frames = []
    manifest = read(M / "dataset-manifest.json")["symbols"]
    for symbol, m in sorted(manifest.items()):
        path = home / (symbol + ".npy")
        if digest(path) != m["processed_sha256"]:
            raise ValueError(symbol)
        a = np.load(path, allow_pickle=False)
        t = a[:, 0]
        a = a[(t >= lo) & (t < hi)]
        if len(a) < 67:
            continue
        for seq in np.split(a, np.flatnonzero(np.diff(a[:, 0]) != MIN) + 1):
            if len(seq) < 67:
                continue
            y = turn_labels(
                seq[:, 3],
                seq[:, 4],
                seq[:, 5],
                np.zeros(len(seq), int),
                CONFIG["turn_label"],
            )["y"]
            i = np.flatnonzero(np.isfinite(y) & (np.arange(len(y)) >= 63))[::stride]
            if not len(i):
                continue
            features = inputs(seq[:, 1:7])[i - 63]
            frames.append((features, y[i].astype("int8"), seq[i, 0].astype("int64")))
    return tuple(np.concatenate(x) for x in zip(*frames))


def quality(y, z):
    result = class_report(y, z, CLASSES)
    result.update(
        false_turns=int(((z != 0) & (z != y)).sum()),
        missed=int(((y != 0) & (z != y)).sum()),
        true_events=int((y != 0).sum()),
        calls=int((z != 0).sum()),
        issued_delay=0,
        confirmation_delay=3,
    )
    return result


def train(home):
    start, b1, b2, end = [
        int(np.datetime64("2026-10-" + d, "ms").astype("int64"))
        for d in ("01", "20", "24", "28")
    ]
    print("prepare train", flush=True)
    x, y, _ = prepare(home, start, b1, 8)
    n_train = len(y)
    majority = int(np.bincount(y + 1).argmax()) - 1
    print("fit", n_train, flush=True)
    h = HistGradientBoostingClassifier(
        max_iter=65,
        learning_rate=0.09,
        max_leaf_nodes=15,
        min_samples_leaf=100,
        l2_regularization=4,
        early_stopping=False,
        random_state=42,
    ).fit(x, y)
    del x, y
    print("validate", flush=True)
    x, y, _ = prepare(home, b1, b2, 1)
    prob = h.predict_proba(x)
    grid = [
        (float(f1_score(y, choose(prob, w), average="macro", labels=[-1, 0, 1])), w)
        for w in (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0)
    ]
    best, weight = max(grid)
    file = A / (VERSION + ".joblib")
    A.mkdir(exist_ok=True)
    joblib.dump(h, file, compress=3)
    header = dict(
        version=VERSION,
        artifact=file.name,
        sha256=digest(file),
        features=FEATURES,
        classes=list(CLASSES.values()),
        event_offset=0,
        confirmation=3,
        weight=weight,
        train=n_train,
        validation=len(y),
        validation_f1=best,
        grid=grid,
        dataset=digest(M / "dataset-manifest.json"),
        source=digest(Path(__file__)),
        protocol=digest(ROOT / "configs/acceptance.md"),
        config=CONFIG["turn_label"],
        timeframe="1m",
    )
    write(M / "turn-now.json", header)
    print("locked", weight, "evaluate", flush=True)
    del x, y
    x, y, t = prepare(home, b2, end, 1)
    z = choose(h.predict_proba(x), weight)
    results = {}
    for key, v in [
        ("model", z),
        ("rule", rule(x)),
        ("majority", np.full_like(z, majority)),
    ]:
        results[key] = quality(y, v)
        results[key]["days"] = {
            str(np.datetime64(int(day), "D")): quality(
                y[t // 86400000 == day], v[t // 86400000 == day]
            )
            for day in np.unique(t // 86400000)
        }
    write(R / "turn-now.json", results)
    print({k: v["macro_f1"] for k, v in results.items()}, flush=True)


def load(folder=A):
    meta = read(M / "turn-now.json")
    file = Path(folder) / (VERSION + ".joblib")
    if (
        digest(file) != meta["sha256"]
        or meta["features"] != FEATURES
        or meta["version"] != VERSION
        or meta["source"] != digest(Path(__file__))
        or meta["protocol"] != digest(ROOT / "configs/acceptance.md")
        or meta["dataset"] != digest(M / "dataset-manifest.json")
        or meta["config"] != CONFIG["turn_label"]
    ):
        raise ValueError("Incompatible turn release")
    model = joblib.load(file)
    if list(model.classes_) != [-1, 0, 1] or model.n_features_in_ != len(FEATURES):
        raise ValueError("Invalid classes")
    return model, meta


if __name__ == "__main__":
    train(Path(sys.argv[1]) if len(sys.argv) > 1 else DATA / "processed")
