"""Run from solutions/alexey. Only trusted, local models may be loaded."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from src.common import read, write, digest
from .shadow import load_candidate
from src.infer import load_model
from src.models.core import scores, choose
from src.evaluate import temporal
from .data import dataset, processed, archive
from .policy import adjacent, select, variants


def statistics(y, z, adj):
    r = scores(y, z)
    st = temporal(y, z, adj)
    return dict(n=len(y), macro_f1=r["macro_f1"], accuracy=r["accuracy"],
                false_1000=st["false_per_1000"], missed=st["miss_rate"],
                predicted_direction=(z!=0).mean(), true_direction=(y!=0).mean(),
                correct_direction=(z[z!=0]==y[z!=0]).mean() if (z!=0).any() else None)


def evaluate(project, sep, dec, bundle, output):
    output.mkdir(exist_ok=True, parents=True)
    metadata, model = load_candidate(bundle)
    ref = load_model(project/"artifacts", project/"manifests")
    rows, daily, coverage = [], [], []
    for period, source, start, end in [
        ("validation",processed(project),"2026-10-21","2026-10-24"),
        ("oct",processed(project),"2026-10-24","2026-10-28"),
        ("dec",archive(dec),"2026-12-01","2027-01-01"),
        ("sep",archive(sep),"2026-09-01","2026-10-01")]:
        args = (source, start, end, metadata["tick"])
        x,y,fixed,s,t,names,total = dataset(*args)
        adj = adjacent(s,t)
        prob = model.predict_proba(x)
        if period == "validation":
            locked = select(prob, y, adj)
            write(output/"thresholds.json", dict(**locked, model=metadata["sha256"],
                  reference=digest(project/"artifacts"/read(project/"manifests/model-manifest.json")["artifact"])))
            print("Validation", locked, flush=True)
            continue
        old = choose(ref["model"].predict_proba(x[:,ref["cols"]]), ref["weight"])
        choices, shift = variants(prob, y, adj, locked["enter"], locked["hold"])
        choices["current"] = old
        coverage.append(dict(period=period, available=int(total), matched=len(y), symbols=len(names),
                        label_mismatch=(fixed!=y).mean(), stricter=(shift>0).mean(), looser=(shift<0).mean(),
                        changed=(choices["auto"]!=choices["hysteresis"]).mean()))
        days = t // 86400000
        for target, truth in [("adaptive",y),("fixed",fixed)]:
            for name,z in choices.items():
                rows.append(dict(period=period,target=target,method=name,**statistics(truth,z,adj)))
                for day in np.unique(days):
                    mask = days == day
                    daily.append(dict(date=str(np.datetime64(int(day),"D")),target=target,method=name,
                                      n=int(mask.sum()),macro_f1=scores(truth[mask],z[mask])["macro_f1"]))
        for key,data in [("comparison",rows),("daily",daily),("coverage",coverage)]:
            pd.DataFrame(data).to_csv(output/(key+".csv"),index=False,float_format="%.9f")
        print(period,coverage[-1],flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("project","sep","dec","bundle","output"):
        cli.add_argument(arg, type=Path)
    evaluate(**vars(cli.parse_args()))
