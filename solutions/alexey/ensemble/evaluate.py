"""Validation-only selection. Aggregate consecutive pairs by destination and events by onset."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from src.common import read, write, digest
from src.models.core import scores
from .policy import components, votes, combine, grid

TARGETS = {"fixed":"f", "adaptive":"y"}


def events(y, z, adj):
    # First run of each uninterrupted stretch has no observed onset.
    starts = np.r_[0, np.flatnonzero(~adj | (y[1:] != y[:-1]))+1]
    measured = (y[starts] != 0) & np.r_[False,adj][starts]
    hit = np.logical_or.reduceat(z == y, starts)
    false = adj & (y[1:] == y[:-1]) & (z[1:] != z[:-1])
    return starts[measured], starts[measured & ~hit], np.flatnonzero(false)+1


def measure(y,z,adj,days=None):
    e,m,f = events(y,z,adj)
    def row(y0,z0,pairs,errors,total,missed):
        return dict(n=len(y0),macro_f1=float(scores(y0,z0)["macro_f1"]),
                    pairs=int(pairs),false=int(errors),events=int(total),missed=int(missed),
                    false_1000=1000*int(errors)/pairs if pairs else None,
                    miss_rate=int(missed)/total if total else None,
                    signals=int(np.count_nonzero(z0)))
    result = row(y,z,int(adj.sum()),len(f),len(e),len(m))
    if days is None:
        return result
    detail = []
    for day in np.unique(days):
        mask = days == day
        counts = [int(mask[idx].sum()) for idx in (f,e,m)]
        detail.append(dict(day=str(np.datetime64(int(day),"D")),
                           **row(y[mask],z[mask],int((adj & mask[1:]).sum()),*counts)))
    return result,detail


def load(folder,name):
    with np.load(folder/(name+".npz"),allow_pickle=False) as file:
        data = dict(file)
    n = len(data["y"])
    if n < 2 or any(len(v)!=n for v in data.values()):
        raise ValueError("Invalid aligned sample")
    for p in (data["a"], data["b"]):
        if p.shape!=(n,3) or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1):
            raise ValueError("Invalid probability matrix")
    s,t = data["s"],data["t"]
    if ((s[1:]<s[:-1]) | ((s[1:]==s[:-1]) & (t[1:]<=t[:-1]))).any():
        raise ValueError("Window keys must increase")
    return data


def select(folder,output,policy):
    data = load(folder,"validation")
    adj,offset,current,auto = components(data,policy)
    def evaluate(z):
        return {k:measure(data[key],z,adj) for k,key in TARGETS.items()}
    old, new = evaluate(current), evaluate(auto)
    rows = []
    for params in grid():
        metrics = evaluate(combine(data,adj,offset,policy,params))
        feasible = all(metrics[k]["false"] < old[k]["false"] and
                       metrics[k]["missed"] < new[k]["missed"] for k in TARGETS)
        rows.append(dict(**params, feasible=feasible,
                         mean_f1=sum(r["macro_f1"] for r in metrics.values())/2,
                         **{k+"_"+field:v for k,r in metrics.items() for field,v in r.items()}))
    pd.DataFrame(rows).to_csv(output/"grid.csv",index=False)
    best = max(rows,key=lambda r:(r["feasible"],r["mean_f1"]))
    result = dict(params={k:best[k] for k in ("share","bias","release")},
                  feasible=best["feasible"],validation_f1=best["mean_f1"],policy=policy,
                  validation_sha256=digest(folder/"validation.npz"))
    write(output/"ensemble.json",result)
    print("Selected on validation",result,flush=True)
    return result["params"]


def run(folder,output):
    output.mkdir(exist_ok=True,parents=True)
    policy = read(folder/"policy.json")
    params = select(folder,output,policy)
    records,dates = [],[]
    for h in ("oct","dec","sep"):
        data = load(folder,h)
        adj,offset,current,auto = components(data,policy)
        variants = dict(current=current,auto=auto,**votes(current,auto),
                        ensemble=combine(data,adj,offset,policy,params))
        days = data["t"]//86400000
        for target,key in TARGETS.items():
            for method,z in variants.items():
                values,daily = measure(data[key],z,adj,days)
                info = dict(period=h,target=target,method=method)
                records.append(dict(**info,**values))
                dates.extend(dict(**info,**row) for row in daily)
        print(h, len(current),flush=True)
        pd.DataFrame(records).to_csv(output/"results.csv",index=False)
        pd.DataFrame(dates).to_csv(output/"daily.csv",index=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder",type=Path)
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    run(args.folder,args.output)
