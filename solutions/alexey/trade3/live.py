"""Freeze all three decisions and the amount on the source minute."""

import numpy as np
from economic.policy import PARENTS
from .policy import KEYS, ADDED, decide, prefix, COLS


class LiveAlternatives:
    context_cols = COLS

    def __init__(self, pred, s):
        self.pred, self.symbols = pred, s
        self.meta = {}
        for name in (*KEYS, *("cash_" + key for key in PARENTS)):
            pred[name] = np.full(len(s), np.nan)

    def update(self, k, gate, x, z, val, info, ix, history, now):
        variants, detail = decide(gate, z, x, val, info)
        data = {prefix(tag, k): variants[tag] for tag in ADDED}
        data["cash_" + k] = np.where(np.isfinite(z), detail["amount"], np.nan)
        for name, v in data.items():
            self.pred[name][ix] = [
                row.get(name, np.nan) if row is not None else new
                for row, new in zip(history, v)
            ]
        self.meta[k] = {}
        for j in now:
            i = ix[j]
            if not np.isfinite(self.pred["cash_" + k][i]):
                continue
            net = detail["profit"][j]
            self.meta[k][str(self.symbols[i])] = dict(
                expected=float(detail["expected"][j]),
                limit=float(detail["limit"][j]),
                profit_bps=float(net) if np.isfinite(net) else None,
                size=int(self.pred["cash_" + k][i]),
                mode=int(gate.groups[j] // 3),
            )
