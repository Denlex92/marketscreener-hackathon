"""Distribution alerts for the last RD and |RD(t)-RD(t-1)|, separate from delayed quality."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from src.common import write,read


def bins(x,edges):
    return np.searchsorted(edges,x)


def frequencies(counts):
    return (counts+.5)/(counts.sum(axis=-1,keepdims=True)+.5*counts.shape[-1])


def psi(a,b):
    return np.sum((a-b)*np.log(a/b),axis=-1)


def channels(x):
    return dict(level=x[:,11],abs_move=abs(x[:,12]))


def main(lab,out):
    reference={}
    with np.load(lab/'train.npz') as data:
        for name,x in channels(data['x']).items():
            edges=np.unique(np.quantile(x,np.arange(.1,1,.1)))
            freq=frequencies(np.bincount(bins(x,edges),minlength=len(edges)+1))
            reference[name]=(edges.tolist(),freq.tolist())
    write(out/'rd_reference.json',reference)
    results=[]
    for part in ('dec','oct','sep'):
        with np.load(lab/(part+'.npz')) as file:
            t=file['t']//60000
            values=channels(file['x'])
        minutes,ids=np.unique(t,return_inverse=True)
        left=np.searchsorted(minutes,minutes-239)
        trace=pd.DataFrame({'utc':pd.to_datetime(minutes,unit='m',utc=True)})
        for name,x in values.items():
            edges,expected=reference[name]
            k=len(edges)+1
            counts=np.bincount(ids*k+bins(x,edges),minlength=len(minutes)*k).reshape(-1,k)
            cum=np.vstack([np.zeros(k),counts.cumsum(0)])
            hist=cum[1:]-cum[left]
            trace['n']=hist.sum(1)
            trace[name]=psi(frequencies(hist),np.asarray(expected))
        trace['alert']=(trace.n>=500)&(trace[['level','abs_move']].max(axis=1)>.25)
        trace.to_csv(out/(part+'-drift.csv'),index=False)
        for day,g in trace.groupby(trace.utc.dt.date):
            valid=g[g.n>=500]
            results.append(dict(date=day,minutes=len(valid),alerts=int(g.alert.sum()),
                    median_level=valid.level.median(),median_move=valid.abs_move.median()))
    pd.DataFrame(results).to_csv(out/'drift.csv',index=False)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
