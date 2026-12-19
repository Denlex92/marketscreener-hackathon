"""Additional reconstruction and no-RD baselines on exactly the same event keys."""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from adaptive.policy import adjacent,hysteresis
from ensemble.policy import components,combine
from ensemble.turn_gate import confirm
from src.extended.features import build_features,build_turn_features
from src.extended.models import classify,probability,BACKUP
from src.common import digest,read
from team97.features import features
from team97.evaluate import metrics
from rdnext.lag import model
from .policy import CFG
from .evaluate import ms,periods


def july_data(d,lab,release):
    with np.load(d/'july.npz') as data:
        w,x,y,s,t=(data[k] for k in ('w','x','y','s','t'))
    path=release/'artifacts'/(BACKUP+'-v2.joblib')
    assert digest(path)==read(release/'manifests/extended-models.json')['models'][BACKUP]['sha256']
    b=joblib.load(path)
    a=b['model'].predict_proba(x[:,78:][:,b['main_indices']])
    turn,_=model(lab,'turn_clean')
    tp=np.vstack([probability(turn,np.column_stack([build_features(z),build_turn_features(z)]))
                  for z in np.array_split(w,120)])
    z=classify('turn-1m',tp,turn['tau'])
    start=np.r_[0,np.flatnonzero(~adjacent(s,t))+1]
    chunks=[]
    for lo,hi in zip(start,np.r_[start[1:],len(t)]):
        raw=np.column_stack([np.arange(t[lo]-63*60000,t[hi-1]+60000,60000),
                             np.vstack([w[lo,:63],w[lo:hi,-1]])])
        chunks.append(features(raw,np.arange(63,len(raw))))
    full=np.vstack(chunks)
    assert np.array_equal(full[:,:46],x[:,78:])
    return s,t,y,a,z,b['tau'],full


def main(lab,d,release,r,out,config):
    rules=read(config)
    stats,days=[],[]
    for part in CFG['periods']:
        if part=='july':
            s,t,y,a,z,weight,x=july_data(d,lab,release)
        else:
            with np.load(lab/(part+'.npz')) as file:
                s,t,y=(file[k] for k in ('s','t','y'))
            with np.load(lab/(part+'-clean.npz')) as file:
                a,z,weight=file['a'],file['turn'],float(file['weight'])
        adj=adjacent(s,t)
        pred={}
        for tag in (['46_clean','97_RD','97_clean'] if part=='july' else ['46_clean']):
            if part=='july':
                m,cols=model(lab,tag)
                from team97.features import ALL
                b=m.predict_proba(x[:,[ALL.index(n) for n in cols]])
            else:
                b=np.load(lab/('46_clean-'+part+'.npy'))
            if tag=='46_clean':
                clean=b
            else:
                pred[tag]=hysteresis(b,adj,rules[tag]['enter'],rules[tag]['hold'])
        data=dict(a=a,b=clean,s=s,t=t,y=y)
        policy=dict(weight=weight,enter=.70,hold=.55)
        adj,offset,pred['original_clean'],pred['auto46_clean']=components(data,policy)
        mix=combine(data,adj,offset,policy,dict(share=.75,bias=-.05,release=.15))
        pred.update(blend_clean=mix,turn_gate_clean=confirm(mix,z,adj,'reverse',5,1,5))
        masks=list(periods(part,t,s))
        if part=='dec':
            masks.extend([('dec13',t<ms('2026-12-14')),('dec14-16',(t>=ms('2026-12-14'))&(t<ms('2026-12-17')))])
        day=t//86400000
        masks.extend((str(np.datetime64(int(k),'D')),day==k) for k in np.unique(day))
        for label,mask in masks:
            for tag,v in pred.items():
                (days if label.startswith('2026-') else stats).append(
                    dict(period=label,model=tag,**metrics(y[mask],v[mask],s[mask],t[mask])))
        print(part,flush=True)
    for k,a in [('daily',days),('summary',stats)]:
        pd.DataFrame(a).to_csv(out/(k+'-controls.csv'),index=False,float_format='%.9f')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
