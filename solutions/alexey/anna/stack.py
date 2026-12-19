"""Replay frozen dec20. Reconstruct 124 base features plus ten turn features from verified team97 caches."""

import sys
import warnings
from copy import deepcopy
from pathlib import Path
import numpy as np
from adaptive.data import archive, processed
from team97.vladimir import matrix
from src.common import digest, read, write

from hybrid97.policy import CFG


def run(lab, project, sep, dec, folder, out):
    sys.path.insert(0, str(folder))
    from ms_stack import Stack, sequence, torch, design
    from ms_features import vector, build_extra

    assert digest(folder / "artifacts/dec20.joblib") == CFG["stack_hash"]
    bundle = Stack().bundles[0]
    assert list(bundle["meta"].classes_) == [-1, 0, 1] and bundle["threshold"] == 0.21
    device = "cuda" if torch.cuda.is_available() else "cpu"
    nets = [deepcopy(m).eval().to(device) for m in bundle["nets"]]
    assert len(nets) == 4 and len(bundle["trees"]) == 16
    assert read(lab / "columns.json")["keep"][:14] == list(range(14))
    print(device, flush=True)

    @torch.inference_mode()
    def predict(x, w):
        x = np.column_stack([x, build_extra(w)])
        feats = []
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="X does not have valid feature names"
            )
            for ix, m in bundle["trees"]:
                z = np.nan_to_num(x[:, ix])
                if isinstance(m, tuple):
                    move = m[0].predict_proba(z)[:, 1]
                    up = m[1].predict_proba(z)[:, 1]
                    feats.append(
                        np.column_stack([move * (1 - up), 1 - move, move * up])
                    )
                else:
                    feats.append(m.predict_proba(z))
        seq = sequence(w).to(device)
        for net in nets:
            feats.append(
                torch.cat([net(b).softmax(1) for b in seq.split(1024)]).cpu().numpy()
            )
        return bundle["meta"].predict_proba(
            np.log(np.column_stack(feats).clip(1e-6, 1))
        )

    for part in ("dec", "oct", "sep", "july"):
        if (out / (part + ".npz")).exists():
            continue
        if part == "july":
            with np.load(folder.parent / "july.npz") as data:
                x, w, s, t = [data[k] for k in ("x", "w", "s", "t")]
            probs = np.vstack(
                [
                    predict(x[j : j + 8000], w[j : j + 8000])
                    for j in range(0, len(s), 8000)
                ]
            )
            np.savez(out / "july.npz", p=probs, s=s, t=t)
            continue
        raw = dict(
            processed(project)
            if part == "oct"
            else archive(sep if part == "sep" else dec)
        )
        with np.load(lab / (part + ".npz")) as file:
            s, t, names, x = (file[k] for k in ("s", "t", "names", "x"))
        v = np.load(lab / ("v-" + part + ".npy"), mmap_mode="r")
        bounds = np.searchsorted(s, np.arange(len(names) + 1))
        probs = np.empty((len(s), 3))
        parity = []
        for j, sym in enumerate(names):
            lo, hi = bounds[j : j + 2]
            a = raw[sym]
            i = np.searchsorted(a[:, 0], t[lo:hi])
            assert (
                np.array_equal(a[i, 0], t[lo:hi])
                and (a[i, 0] - a[i - 63, 0] == 63 * 60000).all()
            )
            w = a[i[:, None] + np.arange(-63, 1), 1:]
            b = matrix(v[lo:hi, :14], x[lo:hi])
            np.testing.assert_allclose(
                b[0], vector(w[0], int(t[lo]))[0], rtol=1e-5, atol=1e-6, equal_nan=True
            )
            probs[lo:hi] = predict(b, w)
            if j % 40 == 0:
                cpu = bundle["meta"].predict_proba(
                    design(
                        bundle,
                        np.column_stack([b[:128], build_extra(w[:128])]),
                        w[:128],
                    )
                )
                err = np.max(abs(cpu - probs[lo : lo + len(cpu)]))
                assert err < 1e-5, err
                parity.append(float(err))
                print(part, j, hi, err, flush=True)
        assert np.isfinite(probs).all() and np.allclose(probs.sum(1), 1)
        np.savez(out / (part + ".npz"), s=s, t=t, p=probs)
        write(
            out / (part + ".json"),
            dict(n=len(t), symbols=len(names), max_error=max(parity), device=device),
        )
        print("complete", part, flush=True)
        del x, raw


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
