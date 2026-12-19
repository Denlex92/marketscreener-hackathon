"""One time mask for section 15 and dec20. Run only on a frozen archive."""
from pathlib import Path
import sys
import numpy as np
from adaptive.data import archive,dataset,ms
from team97.features import features
from team97.vladimir import matrix,base
from src.common import read,digest,write
from .lag import LOCK


def build(raw,lo,hi,ticks,dest):
    a0=dict(archive(raw))
    old,y,_,s,t,names,_=dataset(a0.items(),lo,hi,ticks)
    x=np.empty((len(t),124),dtype='float32')
    w=np.empty((len(t),64,6))
    for j,k in enumerate(names):
        a=a0[k]
        a=a[(a[:,0]>=ms(lo)) & (a[:,0]<ms(hi))]
        p,q=np.searchsorted(s,[j,j+1])
        i=np.searchsorted(a[:,0],t[p:q])
        assert np.array_equal(a[i,0],t[p:q])
        w[p:q]=a[i[:,None]+np.arange(-63,1),1:]
        x[p:q]=matrix(base(a,i),features(a,i))
    assert np.array_equal(x[:,78:],old)
    assert t.min()>=ms(lo)+63*60000 and t.max()+10*60000<ms(hi)
    np.savez(dest,w=w,x=x,s=s,t=t,y=y,names=names)
    print(dest,len(y),len(names),flush=True)


if __name__=='__main__':
    root,meta=map(Path,sys.argv[1:])
    write(root/'july-source.json',{p.relative_to(root).as_posix():digest(p) for p in (root/'raw').glob('*/*.csv')})
    build(root/'raw',LOCK['test_start'],LOCK['test_end_exclusive'],read(meta)['tick'],root/'july.npz')
