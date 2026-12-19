"""Frozen predictions on the same eligible windows as adaptive.evaluate."""
import argparse
from pathlib import Path
import numpy as np
from adaptive.shadow import load_candidate
from adaptive.data import archive, processed, dataset
from src.infer import load_model
from src.common import digest, read, write


def prepare(project, bundle, thresholds, sep, dec, output, cached=None):
    output.mkdir(parents=True, exist_ok=True)
    metadata, candidate = load_candidate(bundle)
    ref = load_model(project/"artifacts", project/"manifests")
    policy = read(thresholds)
    manifest = read(project/"manifests/model-manifest.json")
    if policy["model"] != metadata["sha256"] or policy["reference"] != manifest["sha256"]:
        raise ValueError("Wrong model pair")
    write(output/"policy.json", dict(**policy, weight=ref["weight"]))
    for h, source, start, end in [
        ("validation",processed(project),"2026-10-21","2026-10-24"),
        ("oct",processed(project),"2026-10-24","2026-10-28"),
        ("dec",archive(dec),"2026-12-01","2027-01-01"),
        ("sep",archive(sep),"2026-09-01","2026-10-01")]:
        if cached is None:
            x,y,f,s,t,names,_ = dataset(source,start,end,metadata["tick"])
        else:
            with np.load(cached/(h+".npz"),allow_pickle=False) as data:
                x,y,f,s,t,names = (data[k] for k in ("x","y","f","s","t","names"))
        a = ref["model"].predict_proba(x[:,ref["cols"]])
        b = candidate.predict_proba(x)
        path = output/(h+".npz")
        np.save(output/(h+"-names.npy"),np.asarray(names))
        np.savez(path,y=y,f=f,s=s,t=t,a=a,b=b)
        print(h,len(y),digest(path),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("project","bundle","thresholds","sep","dec","output"):
        cli.add_argument(arg,type=Path)
    prepare(**vars(cli.parse_args()))
