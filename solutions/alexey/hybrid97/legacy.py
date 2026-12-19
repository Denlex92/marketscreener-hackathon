"""Reproduce the original direction models on July and use aligned old caches elsewhere."""
from pathlib import Path
import sys
import joblib
import numpy as np
from src.common import digest,read
from src.extended.features import build_features,build_turn_features
from src.extended.models import probability,classify
from ensemble.policy import components,combine
from ensemble.turn_gate import confirm


def july(d,release,adaptive,out):
    base=release/'artifacts'
    info=read(release/'manifests/model-manifest.json')
    turns=read(release/'manifests/extended-models.json')['models']['turn-1m']
    meta=read(adaptive/'adaptive-model.json')
    def trusted(path,m):
        assert digest(path)==m['sha256']
        return joblib.load(path)
    old=trusted(base/info['artifact'],info)
    new=trusted(adaptive/meta['artifact'],meta)
    turn=trusted(base/'turn-1m-v2.joblib',turns)
    with np.load(d/'july.npz') as data:
        w,x,y,s,t=(data[k] for k in ('w','x','y','s','t'))
    x=x[:,78:]
    a=probability(old,x)
    b=new.predict_proba(x)
    tp=np.vstack([probability(turn,np.column_stack([build_features(v),build_turn_features(v)]))
                  for v in np.array_split(w,120)])
    np.savez(out/'july-old.npz',a=a,b=b,y=y,s=s,t=t,turn=tp)


def baselines(cache,out,part,s,t,y):
    if part=='july':
        with np.load(out/'july-old.npz') as f:
            data=dict(f)
        turns=data.pop('turn')
    else:
        with np.load(cache/(part+'.npz')) as f:
            data=dict(f)
        with np.load(cache/(part+'-turn.npz')) as f:
            assert np.array_equal(f['t'],t) and np.array_equal(f['s'],s)
            turns=f['turn']
    assert all(np.array_equal(v,data[k]) for k,v in [('t',t),('s',s),('y',y)])
    policy=read(cache/'policy.json')
    adj,offset,original,auto=components(data,policy)
    blend=combine(data,adj,offset,policy,dict(share=.75,bias=-.05,release=.15))
    labels=classify('turn-1m',turns,read(cache/'turn-model.json')['tau'])
    return dict(original=original,auto46=auto,blend=blend,turn_gate=confirm(blend,labels,adj,'reverse',5,1,5))


if __name__=='__main__':
    july(*map(Path,sys.argv[1:]))
