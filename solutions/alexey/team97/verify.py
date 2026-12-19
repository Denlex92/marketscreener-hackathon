"""Check the upstream 124-vector on deterministic samples without loading weights."""
import sys
import runpy
from pathlib import Path
import numpy as np
from adaptive.data import processed
from src.common import digest, read, write
from .features import features
from .vladimir import matrix, base


def verify(project,root,source,out):
    expected = '01973dbd5f4e4e19c0a74a1d865e079f86246bab9468a856a45283cd93fa0f56'
    if digest(source)!=expected:
        raise ValueError('Check upstream predict.py version and line endings')
    ref = runpy.run_path(str(source))['vector']
    columns = read(root/'columns.json')
    keep = columns['keep']
    with np.load(root/'oct.npz') as data:
        names,t,s = data['names'].tolist(),data['t'],data['s']
    x = np.load(root/'v-oct.npy',mmap_mode='r')
    diff = []
    rng = np.random.default_rng(42)
    for symbol,a in processed(project):
        if symbol not in names:
            continue
        j = names.index(symbol)
        start,stop = np.searchsorted(s,[j,j+1])
        ids = rng.choice(np.arange(start,stop),size=min(3,stop-start),replace=False)
        ix = np.searchsorted(a[:,0],t[ids])
        for pos,i in zip(ids,ix):
            sample = a[i-63:i+1]
            upstream = ref(sample[:,1:],int(t[pos]))[0]
            idx = np.array([63])
            local = matrix(base(sample,idx),features(sample,idx))[0]
            np.testing.assert_allclose(upstream,local,atol=1e-6,rtol=1e-5,equal_nan=True)
            np.testing.assert_allclose(upstream[keep],x[pos],atol=1e-6,rtol=1e-5,equal_nan=True)
            diff.append(float(np.nanmax(abs(upstream[keep]-x[pos]))))
    result = dict(symbols=len(names),windows=len(diff),features=len(keep),
                  max_abs_error=max(diff),bitwise_numeric_matches=diff.count(0.),
                  source_sha256=expected)
    write(out/'parity.json',result)
    print(result)


if __name__=='__main__':
    verify(*map(Path,sys.argv[1:]))
