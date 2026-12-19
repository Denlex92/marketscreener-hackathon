"""Optional shadow inference on validated 64x6 windows, isolated from the live service."""
from collections import deque
from pathlib import Path
import joblib
import numpy as np
import sklearn
from src.common import MIN, digest, read, valid
from src.features.builder import build, NAMES
from .data import targets


def load_candidate(folder):
    folder = Path(folder)
    meta = read(folder/"adaptive-model.json")
    path = folder/"direction-adaptive-1m-v1.joblib"
    if (digest(path) != meta["sha256"] or meta["features"] != NAMES
            or meta["sklearn"] != sklearn.__version__
            or any(digest(Path(__file__).parent/k) != h for k,h in meta["sources"].items())):
        raise ValueError("Check challenger weights, environment and source")
    model = joblib.load(path)
    if list(model.classes_) != [-1, 0, 1]:
        raise ValueError("Unexpected class order")
    return meta, model


def step(prob, previous, enter, hold):
    sell, _, buy = prob
    side = int(buy > sell) - int(sell > buy)
    if previous and side in (0, previous) and max(sell, buy) >= hold:
        return previous
    return side if max(sell, buy) >= enter else 0


class State:
    """One instrument. Supply the newly available label for t-10 only."""
    def __init__(self):
        self.pending = deque()
        self.errors = deque(maxlen=240)
        self.fixed = self.auto = 0

    def advance(self, probability, matured, enter, hold):
        if len(self.pending) == 10:
            if matured not in (-1, 0, 1):
                raise ValueError("Missing mature label")
            self.errors.append(int(self.pending.popleft() != 0) - int(matured != 0))
        count = len(self.errors)
        delta = sum(self.errors)
        shift = float(np.sign(delta)*.05) if count >= 120 and abs(delta)*100 > 15*count else 0.
        self.fixed = step(probability, self.fixed, enter, hold)
        self.pending.append(self.fixed)
        self.auto = step(probability, self.auto, round(enter+shift, 2), round(hold+shift, 2))
        return self.auto, shift


class Shadow:
    """In-memory replay only. Start a new instance after a restart or release change."""
    def __init__(self, folder, thresholds):
        self.meta, self.model = load_candidate(folder)
        self.policy = read(Path(thresholds))
        if self.policy["model"] != self.meta["sha256"]:
            raise ValueError("Wrong thresholds for model")
        self.history = {}

    def predict(self, symbol, end, bars):
        a = np.asarray(bars, dtype=float)
        if not symbol or end <= 0 or end % MIN or a.shape != (64, 6) or not valid(a).all():
            raise ValueError("Invalid closed window")
        old = self.history.get(symbol)
        if old and end <= old[0]:
            raise ValueError("Duplicate or out-of-order window")
        if (a[:, 5] == 0).sum() > 32:
            self.history[symbol] = (end, None, None)
            return {"status":"SKIPPED", "reason":"LOW_LIQUIDITY"}
        if old and end == old[0]+MIN and old[1] is not None:
            _, prices, state = old
            if not np.array_equal(prices[-63:], a[:-1, 4]):
                raise ValueError("Conflicting closing prices")
            prices = np.r_[prices[-73:], a[-1, 4]]
        else:
            prices, state = a[:, 4].copy(), State()
        y = None
        if len(prices) == 74:
            y = targets(prices, np.array([63]), self.meta["tick"].get(symbol, 0.))[0]
        prob = self.model.predict_proba(build(a))[0]
        direction, shift = state.advance(prob, y, self.policy["enter"], self.policy["hold"])
        self.history[symbol] = (end, prices, state)
        return dict(status="OK", direction=direction, shift=shift, reference=state.fixed)
