"""Live inference. Only the metadata of the last closed row may enter a prediction."""
from pathlib import Path
import math
import numpy as np
from src.common import MIN, digest, read

VERSION = "rd-compute-v1"
START = 1797552000000  # 18 Dec 2026 00:00 UTC
SPLIT = START + 1440 * MIN
BASES = {
    "adaptive": ("46_clean", "46_RD"),
    "fixed": ("original_clean", "original"),
}
COHORTS = {"latency": "adaptive", "latency_fixed": "fixed"}


def names(target):
    return [f"delay_{target}_{i}_{use}" for i in range(2) for use in range(2)]


ALL = tuple(key for target in BASES for key in names(target))


def delay_ms(point, t, generated):
    """Elapsed processing time, not time since candle close or network RTT."""
    if not isinstance(point, dict):
        return None
    if point.get("rdVersion") != "rd-minute-close-v1" or point.get("observationMode") != "observed":
        return None
    a, b, c = (point.get(k) for k in ("receivedAt", "computedAt", "availableAt"))
    if not all(type(v) is int for v in (a, b, c)) or not 0 < a <= b <= c <= generated:
        return None
    if b < t + MIN:
        return None
    ready = point.get("featureWindowReadyAt")
    if ready is not None and (type(ready) is not int or not t + MIN <= ready <= generated):
        return None
    return b - a


def features(prob, ms, use):
    p = np.asarray(prob, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all() or p.min() < 0 or abs(p.sum() - 1) > 1e-5:
        raise ValueError("Invalid base probabilities")
    logp = np.log(np.maximum(1e-8, p))
    x = [logp[0] - logp[1], logp[2] - logp[1]]
    if use:
        x.append(math.log1p(ms / 1000))
    return np.asarray(x)


def predict(model, record, ms):
    if ms is None or any(key not in record for bases in BASES.values() for key in bases):
        return {}
    values = {}
    for key in ALL:
        fit = model["models"][key]
        raw = features(record[fit["base"]], ms, fit["use"])
        x = (raw - fit["mean"]) / fit["scale"]
        if fit["use"]:
            x[-1] = max(-3., min(3., x[-1]))
        score = np.asarray(fit["coef"]) @ x + fit["intercept"]
        values[key] = int(score.argmax()) - 1
    return values


def load(root):
    path = Path(root) / "work/rd-latency/release.json"
    if not path.is_file():
        return None
    if digest(path) != path.with_suffix(".sha256").read_text().strip():
        raise ValueError("RD timing model checksum")
    model = read(path)
    if (model["version"] != VERSION or model["cutoff"] != SPLIT
            or set(model["models"]) != set(ALL)):
        raise ValueError("RD timing version mismatch")
    return model


def augment(model, record, point, t, generated):
    ms = delay_ms(point, t, generated)
    if ms is not None:
        record["rd_compute_ms"] = ms
    if model is not None and t >= SPLIT and ms is not None:
        record.update(predict(model, record, ms))
        record["rd_compute_version"] = VERSION
