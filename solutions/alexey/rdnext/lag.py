"""Only the RD block moves. Price, volume, clock and prediction keys remain at t."""
import sys
from pathlib import Path
import numpy as np
import joblib
from src.common import digest,read
from adaptive.policy import adjacent,hysteresis

LOCK=read(Path(__file__).with_name('lock.json'))


def model(lab,tag):
    path=lab/(tag+'.joblib')
    meta=read(lab/(tag+'.json'))
    if digest(path)!=meta['sha256']:
        raise ValueError('Weight checksum')
    return joblib.load(path),meta['features']


def aligned(s,t,n=10):
    i=np.arange(n,len(t))
    return i[(s[i]==s[i-n]) & (t[i]-t[i-n]==n*60000)]


def delayed(x,i,cols,lag):
    a=x[i].copy()
    a[:,cols]=x[np.ix_(i-lag,cols)]
    return a


def run(lab,root,config):
    for part in ('dec','oct','sep'):
        with np.load(lab/(part+'.npz')) as file:
            s,t,y=file['s'],file['t'],file['y']
            i=aligned(s,t)
            alex=file['x'][:,:46].copy()
        adj=adjacent(s[i],t[i])
        result=dict(s=s[i],t=t[i],y=y[i])
        for family in ('V97','46'):
            tag=family+'_RD'
            m,names=model(lab,tag)
            cols=np.flatnonzero([n.startswith('rd') for n in names])
            x=np.load(lab/('v-'+part+'.npy'),mmap_mode='r') if family=='V97' else alex
            for lag in LOCK['lag_minutes']:
                key=family+'_'+str(lag)
                rule=config[tag]
                if not lag:
                    prob=np.load(lab/(tag+'-'+part+'.npy'))[i]
                else:
                    prob=np.vstack([m.predict_proba(delayed(x,j,cols,lag)) for j in np.array_split(i,24)])
                result[key]=hysteresis(prob,adj,rule['enter'],rule['hold'])
                print(part,key,len(i),flush=True)
            backup=family+'_clean'
            p=np.load(lab/(backup+'-'+part+'.npy'))[i]
            result[backup]=hysteresis(p,adj,config[backup]['enter'],config[backup]['hold'])
            np.savez(root/('delay-'+part+'.npz'),**result)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),read(Path(sys.argv[3])))
