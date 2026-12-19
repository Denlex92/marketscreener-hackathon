"""Numeric export of Anna's v1 classifiers. No pickle deserialization in the service."""

import numpy as np
from sklearn.ensemble._hist_gradient_boosting.predictor import TreePredictor
from scipy.special import softmax
from src.common import digest

HASHES = {
    "direction": "4c68d2ff1894f4de5d3d087c1cd78279283fbd39ce836fec29d8ca51890fe064",
    "turn": "e2883fddb308adfc42f4ab6d805aa0e9cc3aa0d47927a23f02cd7ba4d7723e97",
}


class Trees:
    def __init__(self, home, name):
        path = home / (name + ".npz")
        if digest(path) != HASHES[name]:
            raise ValueError("Anna numeric weights checksum")
        with np.load(path, allow_pickle=False) as d:
            self.base = d["base"]
            self.width = d["x"].shape[1]
            empty = np.empty((0, 8), dtype=np.uint32)
            self.rows = [
                [TreePredictor(n, empty, empty) for n in row] for row in d["nodes"]
            ]
            np.testing.assert_allclose(self.predict(d["x"]), d["p"], atol=1e-12, rtol=0)

    def predict(self, x, threads=1):
        x = np.ascontiguousarray(x, dtype="float64")
        if x.ndim != 2 or x.shape[1] != self.width:
            raise ValueError("Anna feature width")
        out = np.tile(self.base, (len(x), 1))
        empty = np.empty((0, 8), dtype=np.uint32)
        mapping = np.zeros(self.width, dtype=np.uint32)
        for row in self.rows:
            for j, tree in enumerate(row):
                out[:, j] += tree.predict(x, empty, mapping, threads)
        return softmax(out, axis=1)


class Anna:
    def __init__(self, home):
        self.direction = Trees(home, "direction")
        self.turn = Trees(home, "turn")

    def predict(self, w, t, threads=1):
        from ms_features import anna15, build_extra

        x = anna15(w, t)
        return self.direction.predict(x, threads), self.turn.predict(
            np.column_stack([x, build_extra(w)]), threads
        )
