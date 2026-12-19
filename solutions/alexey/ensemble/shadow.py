"""Stateful shadow decisions for already validated windows. No network or order output."""
import numpy as np
from adaptive.shadow import step
from src.common import MIN
from .policy import blend


class Ensemble:
    """Pass the same adaptive offset as Shadow.predict and both probability triples."""
    def __init__(self, selection):
        self.params = selection["params"]
        self.policy = selection["policy"]
        self.history = {}

    def predict(self, symbol, timestamp, current, adaptive, shift):
        p = np.asarray([current, adaptive], dtype=float)
        if (p.shape != (2,3) or not np.isfinite(p).all() or (p < 0).any()
                or not np.allclose(p.sum(1),1) or shift not in (-.05,0,.05)
                or not symbol or timestamp <= 0 or timestamp % MIN):
            raise ValueError("Invalid ensemble input")
        last, prev = self.history.get(symbol, (0,0))
        if last >= timestamp:
            raise ValueError("Duplicate or out-of-order input")
        if timestamp != last + MIN:
            prev = 0
        score, enter, hold = blend(p[:1], p[1:], shift, self.policy, **self.params)
        direction = step(score[0], prev, enter, hold)
        self.history[symbol] = timestamp, direction
        return direction
