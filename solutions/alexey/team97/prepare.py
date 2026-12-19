"""Create paired 46/97 feature matrices; no RD in eligibility or truth."""
from pathlib import Path
import sys
import numpy as np
from adaptive.data import processed, archive, dataset, ms
from .features import features


def main(project, sep, dec, dest):
    ticks = {}
    for key, source, start, end in [
        ('train',processed(project),'2026-10-01','2026-10-21'),
        ('validation',processed(project),'2026-10-21','2026-10-24'),
        ('dec',archive(dec),'2026-12-01','2027-01-01'),
        ('oct',processed(project),'2026-10-24','2026-10-28'),
        ('sep',archive(sep),'2026-09-01','2026-10-01')]:
        raw = dict(source)
        base,y,f,s,t,names,_ = dataset(raw.items(),start,end,ticks,training=key=='train')
        print(key,len(y),flush=True)
        ids = np.random.RandomState(1).choice(len(y),2_000_000,replace=False) if key=='train' else np.arange(len(y))
        x = np.empty((len(ids),97),dtype='float32')
        order = np.argsort(ids)
        bounds = np.searchsorted(s[ids[order]], np.arange(len(names)+1))
        for j,name in enumerate(names):
            a = raw[name]
            a = a[(a[:,0]>=ms(start)) & (a[:,0]<ms(end))]
            ix = order[bounds[j]:bounds[j+1]]
            i = np.searchsorted(a[:,0],t[ids[ix]])
            assert np.array_equal(a[i,0],t[ids[ix]])
            x[ix] = features(a,i)
        assert np.array_equal(base[ids],x[:,:46])
        np.savez(dest/(key+'.npz'),x=x,y=y[ids],f=f[ids],s=s[ids],t=t[ids],names=names)
        print('ready',key,flush=True)


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
