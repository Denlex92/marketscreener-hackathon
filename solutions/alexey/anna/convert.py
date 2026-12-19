"""One-time conversion of the two pinned v1 files only. Requires scikit-learn 1.6.1."""

import sys
import json
import hashlib
from pathlib import Path

PIN = {
    "direction": "f2e911dbe929460279864efb394da8db0e55ec5c0f0c434385a57ecc2e081711",
    "turn": "e03a4e3de2879fa8fa3cf704de4de258c51f74fe92b9c217b410131f1ede2cd6",
}

import sklearn
import numpy as np
import joblib.numpy_pickle as jp


class Reader(jp.NumpyUnpickler):
    def find_class(self, m, n):
        if m == "_loss":
            m = "sklearn._loss._loss"
        if (m, n) not in [
            ("numpy.random.bit_generator", "__pyx_unpickle_SeedSequence"),
            ("numpy.random.bit_generator", "SeedSequence"),
            ("numpy.random._pickle", "__generator_ctor"),
            ("numpy.random._pickle", "__bit_generator_ctor"),
            ("numpy.random._pcg64", "PCG64"),
            (
                "sklearn.ensemble._hist_gradient_boosting.gradient_boosting",
                "HistGradientBoostingClassifier",
            ),
            ("sklearn.ensemble._hist_gradient_boosting.predictor", "TreePredictor"),
            ("sklearn.ensemble._hist_gradient_boosting.binning", "_BinMapper"),
            ("sklearn._loss.loss", "HalfMultinomialLoss"),
            ("sklearn._loss.link", "MultinomialLogit"),
            ("sklearn._loss.link", "Interval"),
            ("sklearn._loss._loss", "__pyx_unpickle_CyHalfMultinomialLoss"),
            ("sklearn._loss._loss", "CyHalfMultinomialLoss"),
            ("joblib.numpy_pickle", "NumpyArrayWrapper"),
            ("numpy", "ndarray"),
            ("numpy", "dtype"),
            ("numpy._core.multiarray", "scalar"),
            ("numpy.core.multiarray", "scalar"),
        ]:
            raise ValueError((m, n))
        return super().find_class(m, n)


def convert(home):
    for name in PIN:
        with open(home / (name + ".Binary"), "rb") as f:
            if (
                hashlib.sha256(f.read()).hexdigest() != PIN[name]
                or json.loads((home / (name + ".Unknown")).read_text())["artifact"][
                    "sha256"
                ]
                != PIN[name]
            ):
                raise ValueError("Unexpected Anna artifact")
            f.seek(0)
            model = Reader(f.name, f, True).load()
            print(type(model), sklearn.__version__, list(vars(model))[:4])

            assert sklearn.__version__ == "1.6.1" and list(model.classes_) == [-1, 0, 1]
            assert (
                not model.is_categorical_.any()
                if model.is_categorical_ is not None
                else True
            )
            x = np.random.default_rng(42).standard_normal((300, model.n_features_in_))
            x[::5, ::2] = np.nan
            np.savez(
                home / (name + ".npz"),
                base=model._baseline_prediction,
                nodes=np.array([[p.nodes for p in row] for row in model._predictors]),
                x=x,
                p=model.predict_proba(x),
            )


if __name__ == "__main__":
    convert(Path(sys.argv[1]))
