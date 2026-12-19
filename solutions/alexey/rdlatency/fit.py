"""Fit once, only on the closed 18 December partition."""
from pathlib import Path
import sys
import hashlib
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from src.common import digest, write, read
from .model import VERSION, SPLIT, BASES, names, features
from .data import rows


def train(data):
    if not data or any(r["seen"]>=SPLIT or r["t"]+11*60000>SPLIT or r["y"] is None for r in data):
        raise ValueError("Ineligible training time")
    models = {}
    counts = {}
    for j,(target,bases) in enumerate(BASES.items()):
        y = np.array([r["y"][j] for r in data])
        counts[target] = np.bincount(y+1, minlength=3).tolist()
        if min(counts[target]) == 0:
            raise ValueError("Insufficient classes")
        for i,base in enumerate(bases):
            for use in (0,1):
                key = names(target)[2*i+use]
                x = np.array([features(r["record"][base],r["ms"],use) for r in data])
                mean,scale = x.mean(axis=0), np.maximum(x.std(axis=0),1e-8)
                z = (x-mean)/scale
                if use:
                    z[:,-1] = np.clip(z[:,-1],-3,3)
                lr = LogisticRegression(C=.1, class_weight="balanced", max_iter=500,
                                        solver="lbfgs",random_state=42).fit(z,y)
                assert list(lr.classes_) == [-1,0,1]
                models[key] = dict(base=base,use=use,mean=mean.tolist(),scale=scale.tolist(),
                                   coef=lr.coef_.tolist(),intercept=lr.intercept_.tolist())
    rows_hash = hashlib.sha256(json.dumps([(r["sym"],r["t"],r["ms"],r["y"],
        [r["record"][k] for pair in BASES.values() for k in pair]) for r in data],
        separators=(',',':'),allow_nan=False).encode()).hexdigest()
    stats = np.percentile([r["ms"] for r in data],[0,50,95,100]).tolist()
    return dict(version=VERSION,cutoff=SPLIT,n=len(data),symbols=len({r['sym'] for r in data}),
                minutes=len({r['t'] for r in data}),classes=counts,ms=stats,train_sha256=rows_hash,models=models)


def main(root):
    model = train(rows(root,True)[0])
    path = root / 'work/rd-latency/release.json'
    if path.exists() and read(path)!=model:
        raise ValueError("Existing weights differ, keep the frozen deployment")
    if not path.exists():
        write(path,model)
        path.with_suffix('.sha256').write_text(digest(path))
    print({k:v for k,v in model.items() if k!='models'})

if __name__ == '__main__':
    main(Path(sys.argv[1]))
