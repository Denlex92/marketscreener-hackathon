"""Execute in a separate environment with the pinned dec20 source on sys.path."""
from pathlib import Path
import sys
import numpy as np
from src.common import write,digest


def predict(folder,path,out):
    sys.path.insert(0,str(folder))
    from ms_stack import Stack,design
    from ms_features import vector
    stack=Stack()
    bundle=stack.bundles[1]
    assert np.array_equal(bundle['meta'].classes_,[-1,0,1])
    assert len(bundle['trees'])==16 and len(bundle['nets'])==4
    assert all(max(idx)<124 for idx,_ in bundle['trees'])
    with np.load(path) as data:
        w,x,t,s=(data[k] for k in ('w','x','t','s'))
    for i in np.linspace(0,len(t)-1,50).astype(int):
        np.testing.assert_allclose(x[i],vector(w[i],int(t[i]))[0],rtol=1e-5,atol=1e-6,equal_nan=True)
    p=[]
    for j in range(0,len(x),4096):
        h=design(bundle,x[j:j+4096],w[j:j+4096])
        assert h.shape[1]==60
        p.append(bundle['meta'].predict_proba(h))
        if j%40960==0:
            print(j,len(x),flush=True)
    np.savez(out,p=np.vstack(p),threshold=bundle['threshold'],t=t,s=s)
    write(out.with_suffix('.json'),dict(source=digest(path),model=digest(folder/'artifacts/dec20.joblib'),
                                         threshold=bundle['threshold'],components=20))


if __name__=='__main__':
    predict(*map(Path,sys.argv[1:]))
