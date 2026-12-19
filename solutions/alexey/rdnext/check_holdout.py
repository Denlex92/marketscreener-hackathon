"""Paired whole-symbol sensitivity and a separate, already-seen December diagnostic."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from team97.evaluate import metrics
from .compare import report


def main(root,lab,out):
    d=dict(np.load(root/'july-pred.npz'))
    s,t,y=(d.pop(k) for k in ('s','t','y'))
    rows=[]
    for day in np.unique(t//86400000):
        ix=t//86400000==day
        for tag,z in d.items():
            rows.append(dict(date=str(np.datetime64(int(day),'D')),model=tag,
                             **metrics(y[ix],z[ix],s[ix],t[ix])))
    pd.DataFrame(rows).to_csv(out/'july_daily.csv',index=False)
    n=len(np.unique(s))
    weights=np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=2000)
    estimates={}
    for tag,z in d.items():
        cell=np.bincount(s*9+(y+1)*3+z+1,minlength=n*9).reshape(n,9)
        cm=(weights@cell).reshape(-1,3,3)
        estimates[tag]=(2*np.diagonal(cm,axis1=1,axis2=2)/np.maximum(1,cm.sum(1)+cm.sum(2))).mean(1)
    rows=[]
    for tag,f in estimates.items():
        if tag=='stack20':
            continue
        lo,mid,hi=np.quantile(estimates['stack20']-f,[.025,.50,.975])
        rows.append(dict(model=tag,stack_minus_model_low=lo,median=mid,high=hi))
    pd.DataFrame(rows).to_csv(out/'july_bootstrap.csv',index=False)
    df=pd.read_csv(root/'dec20/private_live/decisions.csv',dtype={'symbol':str},keep_default_na=False)
    with np.load(lab/'dec.npz') as data:
        s,t,y,names=(data[k] for k in ('s','t','y','names'))
    ix=t>=pd.Timestamp('2026-12-17',tz='UTC').value//1000000
    assert np.array_equal(df.t,t[ix]) and np.array_equal(df.symbol,names[s[ix]])
    m=metrics(y[ix],df.stack_state.to_numpy(dtype='int8'),s[ix],t[ix])
    before=pd.read_csv(out/'automatic.csv')
    old=before[before.period=='dec17']
    combined=pd.concat([old,pd.DataFrame([dict(period='dec17',model='stack20',**m)])])
    combined.to_csv(out/'dec17_seen.csv',index=False)
    print('different labels',int((df.state!=y[ix]).sum()))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
