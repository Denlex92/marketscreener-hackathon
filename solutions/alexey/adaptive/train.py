"""Train once, on October 1-20 only. Run evaluation separately."""
import argparse
from pathlib import Path
import numpy as np
import joblib
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from src.common import write, digest
from src.features.builder import NAMES
from .data import processed, dataset


def train(project, output):
    output.mkdir(exist_ok=True, parents=True)
    ticks = {}
    x, y, _, _, _, _, _ = dataset(processed(project), "2026-10-01", "2026-10-21", ticks, training=True)
    ids = np.random.RandomState(1).choice(len(y), 2_000_000, replace=False)
    print("Eligible, sampled", len(y), len(ids), flush=True)
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=.1, max_leaf_nodes=63,
        min_samples_leaf=200, l2_regularization=1., class_weight="balanced",
        early_stopping=False, random_state=0)
    model.fit(x[ids], y[ids].astype(int))
    path = output/"direction-adaptive-1m-v1.joblib"
    joblib.dump(model, path, compress=3)
    write(output/"adaptive-model.json", dict(artifact=path.name, sha256=digest(path),
          tick=ticks, features=NAMES, sklearn=sklearn.__version__, train_n=len(ids),
          eligible=len(y), training_end_exclusive="2026-10-21", sample_seed=1,
          sources={n:digest(Path(__file__).parent/n) for n in ("data.py", "train.py")}))
    print("Saved", path, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("project", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    train(args.project, args.output)
