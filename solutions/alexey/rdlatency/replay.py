"""Diagnostic replay with a hard cutoff at the first new real-time prediction."""
import csv
from pathlib import Path
import sys
import numpy as np
from live97.score import MAIN,simulate
from regime3.policy import ADD
from team97.evaluate import metrics
from src.common import write
from .data import rows
from .model import ALL, VERSION, BASES, names, predict, load

REFS = list(ADD)+MAIN


def matched(data, model):
    common = []
    for r in data:
        if not all(k in r["saved"] for k in REFS):
            continue
        z = predict(model, r["record"], r["ms"])
        if not z:
            continue
        if r["record"].get("rd_compute_version") == VERSION:
            if r["record"]["rd_compute_ms"] != r["ms"] or any(
                    z[k] != r["record"][k] for k in ALL):
                raise ValueError("Frozen forecast mismatch")
        common.append({**r,"p":{**r["saved"],**z}})
    return common


def compare(sample, bars):
    rows_out = []
    mature = [r for r in sample if r["y"] is not None]
    if not mature:
        raise ValueError("No matured API outcomes")
    sy = np.array([r["sym"] for r in mature])
    t = np.array([r["t"] for r in mature])
    for j,target in enumerate(BASES):
        y = np.array([r["y"][j] for r in mature])
        for k in names(target)+REFS+["neutral"]:
            def pick(r):
                return 0 if k=="neutral" else r["p"][k]
            z = np.array([pick(r) for r in mature])
            q = metrics(y,z,sy,t)
            if not np.isfinite(q["error_rate"]):
                q["error_rate"]=None
            fills = simulate(((r["sym"],r["t"],r["done"],pick(r)) for r in sample),bars)
            closed = [v for v in fills if v["status"]=="closed"]
            rows_out.append(dict(target=target,model=k,issued=len(sample),**q,
                down_n=int((y==-1).sum()),up_n=int((y==1).sum()),
                closed=len(closed),wins=sum(v["net"]>0 for v in closed),
                fees=sum(v["cost"] for v in closed),net=sum(v["net"] for v in closed),
                pending=len(fills)-len(closed)))
    return rows_out


def run(root):
    model=load(root)
    out=root/'outputs/RD-latency'
    out.mkdir(exist_ok=True,parents=True)
    data,bars=rows(root,False)
    first=min(r['seen'] for r in data if r['record'].get('rd_compute_version')==VERSION)
    # Later bars may confirm a previously issued target or fill its order.
    # Never include a signal issued in the live comparison.
    sample=matched([r for r in data if r['seen'] < first],model)
    results=compare(sample,bars)
    ms=np.array([r['ms'] for r in sample])
    info=dict(asof=max(r['seen'] for r in data),version=VERSION,start=min(r['seen'] for r in sample),stop=max(r['seen'] for r in sample),
        live=first,issued=len(sample),n=results[0]['n'],symbols=results[0]['symbols'],
        minutes=len({r['t'] for r in sample if r['y'] is not None}),
        quantiles=np.percentile(ms,[0,50,95,100]).tolist(),above=int((ms>model['ms'][-1]).sum()),
        training={k:v for k,v in model.items() if k!='models'},
        predictions_changed={k:sum(r["p"][k]!=r["p"][k[:-1]+'0'] for r in sample if r["y"] is not None)
                             for k in ALL if k.endswith('_1')})
    write(out/'replay.json',dict(info=info,results=results))
    with (out/'replay.csv').open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(results[0]),delimiter=';')
        wr.writeheader()
        wr.writerows(results)
    print(info)
    for r in results:
        if r['model'] in ALL+('46_clean','46_RD','anna','stack20','original','original_clean','V97_RD','V97_clean','neutral'):
            print(r['target'],r['model'],round(r['macro_f1'],4),r['false'],r['missed'],r['events'],r['signals'],r['wins'],r['closed'],round(r['net'],3))
    return info,results

if __name__=='__main__':
    run(Path(sys.argv[1]))
