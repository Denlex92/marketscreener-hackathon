"""Compute frozen turn predictions on the same closed windows as both direction models."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

from adaptive.data import archive, processed, ms
from src.common import MIN, valid, digest, write
from src.extended.features import build_features, build_turn_features
from src.extended.models import release, probability

PERIODS = {
    "validation": ("2026-10-21","2026-10-24"),
    "oct": ("2026-10-24","2026-10-28"),
    "dec": ("2026-12-01","2027-01-01"),
    "sep": ("2026-09-01","2026-10-01"),
}


def init(folder):
    global model, limit
    limit = threadpool_limits(limits=1)
    model = release(folder/"artifacts", folder/"manifests")["turn-1m"]


def predict_symbol(task):
    symbol, raw, start, end = task
    a = raw[(raw[:,0] >= start) & (raw[:,0] < end)]
    t = a[:,0].astype("int64")
    if len(t) < 74:
        return None
    if not valid(a[:,1:]).all() or (np.diff(t)<=0).any() or (a[:,0]%MIN).any():
        raise ValueError(symbol)
    # Replicate the common evaluation mask. No future prices enter the predictor.
    i = np.arange(63,len(t)-10)
    i = i[(t[i+10]-t[i-63]==73*MIN) & (t[i]+60*MIN<end)]
    zero = np.r_[0,np.cumsum(a[:,6]==0)]
    i = i[zero[i+1]-zero[i-63]<=32]
    if not len(i):
        return None
    parts = []
    for j in range(0,len(i),2048):
        window = a[i[j:j+2048,None]+np.arange(-63,1),1:]
        x = np.column_stack((build_features(window),build_turn_features(window)))
        parts.append(probability(model,x))
    return symbol,t[i],np.vstack(parts)


def prepare(project, bundle, sep, dec, folder, workers):
    folder.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(workers,initializer=init,initargs=(bundle,)) as pool:
        for period,(start,end) in PERIODS.items():
            source = archive(sep if period=="sep" else dec) if period in ("dec","sep") else processed(project)
            tasks = ((sym,a,ms(start),ms(end)) for sym,a in source)
            rows = [r for r in pool.map(predict_symbol,tasks) if r is not None]
            path = folder/(period+"-turn.npz")
            np.savez(path,names=np.array([r[0] for r in rows]),
                     s=np.concatenate([np.full(len(r[1]),i,dtype="int32") for i,r in enumerate(rows)]),
                     t=np.concatenate([r[1] for r in rows]),turn=np.vstack([r[2] for r in rows]))
            print(period, len(rows), sum(len(r[1]) for r in rows),flush=True)
    write(folder/"turn-model.json",dict(sha256=digest(bundle/"artifacts/turn-1m-v2.joblib"),
                                       tau=release(bundle/"artifacts",bundle/"manifests")["turn-1m"]["tau"]))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for arg in ("project","bundle","sep","dec","folder"):
        cli.add_argument(arg,type=Path)
    cli.add_argument("--workers",type=int,default=3)
    prepare(**vars(cli.parse_args()))
