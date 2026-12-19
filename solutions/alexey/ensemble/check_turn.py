"""Validation-only choice and paired daily evaluation of turn gating."""
from pathlib import Path
import argparse
from itertools import product
import numpy as np
import pandas as pd
from src.common import read, write, digest
from src.extended.models import classify
from .policy import components, combine
from .evaluate import load, measure, TARGETS
from .turn_gate import confirm


def inputs(folder,turn_folder,lock,period):
    d=load(folder,period)
    with np.load(turn_folder/(period+"-turn.npz")) as f:
        if not all(np.array_equal(d[k],f[k]) for k in ("s","t")):
            raise ValueError("Unaligned window keys")
        if not np.array_equal(f["names"],np.load(folder/(period+"-names.npy"))):
            raise ValueError("Unaligned symbols")
        turn=classify("turn-1m",f["turn"],read(turn_folder/"turn-model.json")["tau"])
    adj,offset,*_=components(d,lock["policy"])
    z=combine(d,adj,offset,lock["policy"],lock["params"])
    return d,adj,z,turn


def metrics(y,z,adj,days=None):
    if days is None:
        return measure(y,z,adj)
    stats,detail=measure(y,z,adj,days)
    starts=np.r_[0,np.flatnonzero(~adj | (y[1:]!=y[:-1]))+1]
    measured=(y[starts]!=0) & np.r_[False,adj][starts]
    first=np.minimum.reduceat(np.where(y==z,np.arange(len(y)),len(y)),starts)
    hit=measured & (first<len(y))
    delay=(first-starts)[hit]
    stats.update(mean_delay=float(delay.mean()) if len(delay) else None,
                 immediate=int((delay==0).sum()))
    return stats,detail


def select(args,lock):
    d,adj,z,turn=inputs(args.folder,args.turn,lock,"validation")
    base={k:metrics(d[v],z,adj) for k,v in TARGETS.items()}
    rows=[]
    grid = list(product(("all","reverse"),(1,3,5),(1,2,-1),(10,)))
    grid.extend(product(("reverse",),(1,3,5),(1,2,-1),(1,3,5)))
    for scope,lookback,wait,memory in grid:
        pred=confirm(z,turn,adj,scope,lookback,wait,memory)
        r={k:metrics(d[v],pred,adj) for k,v in TARGETS.items()}
        ok=all(r[k]["macro_f1"]>=base[k]["macro_f1"]-.005 and
               r[k]["miss_rate"]<=base[k]["miss_rate"]+.02 and
               r[k]["false"]<base[k]["false"] for k in TARGETS)
        reduction=np.mean([1-r[k]["false"]/base[k]["false"] for k in TARGETS])
        rows.append(dict(scope=scope,memory=memory,lookback=lookback,wait=wait,feasible=ok,reduction=float(reduction),
                      **{k+"_"+field:value for k,m in r.items() for field,value in m.items()}))
    pd.DataFrame(rows).to_csv(args.out/"validation.csv",index=False)
    feasible=[row for row in rows if row["feasible"]]
    if not feasible:
        print("No feasible policy; showing least disruptive diagnostic only")
    best=max(feasible,key=lambda r:r["reduction"]) if feasible else min(rows,key=lambda r:r["reduction"])
    result=dict(params={k:best[k] for k in ("scope","memory","lookback","wait")},baseline=base,
                turn=read(args.turn/"turn-model.json"),eligible=len(feasible),ensemble=lock)
    write(args.out/"selected.json",result)
    print("Selected",result["params"],len(feasible),flush=True)
    return result["params"]


def run(args):
    args.out.mkdir(exist_ok=True,parents=True)
    lock=read(args.ensemble)
    if lock["validation_sha256"]!=digest(args.folder/"validation.npz") or lock["policy"]!=read(args.folder/"policy.json"):
        raise ValueError("Incompatible ensemble")
    chosen=select(args,lock)
    rows,days=[],[]
    for h in ("oct","dec","sep"):
        d,adj,z,turn=inputs(args.folder,args.turn,lock,h)
        variants={"base":z,"selected":confirm(z,turn,adj,**chosen),
                  "strict":confirm(z,turn,adj,"all",3,-1),
                  "soft":confirm(z,turn,adj,"all",3,1)}
        control=dict(chosen)
        if control["wait"]<0:
            control["wait"]=1
        variants["wait_only"]=confirm(z,np.zeros_like(turn),adj,**control)
        variants["broad"]=confirm(z,turn,adj,"reverse",5,1,10)
        for k,pred in variants.items():
            for target,key in TARGETS.items():
                values,daily=metrics(d[key],pred,adj,d["t"]//86400000)
                info=dict(period=h,target=target,method=k)
                rows.append(dict(**info,**values,blocked=int(((z!=0)&(pred==0)).sum())))
                days.extend(dict(**info,**r) for r in daily)
        pd.DataFrame(rows).to_csv(args.out/"results.csv",index=False)
        pd.DataFrame(days).to_csv(args.out/"daily.csv",index=False)
        print(h,len(z),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for arg in ("folder","turn","ensemble","out"):
        cli.add_argument(arg,type=Path)
    run(cli.parse_args())
