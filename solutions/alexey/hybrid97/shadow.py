"""Local shadow only. Caller supplies a validated READY sequence and actual RD age."""
import sys
import numpy as np
from src.common import read,digest,MIN,valid
from rdnext.lag import model
from .policy import Router,CFG,stale


class Hybrid:
    def __init__(self,lab,dec20):
        if digest(dec20/'artifacts/dec20.joblib')!=CFG['stack_hash']:
            raise ValueError('Wrong dec20 weights')
        sys.path.insert(0,str(dec20))
        from ms_stack import Stack,design
        from ms_features import vector
        self.vector,self.design=vector,design
        self.bundle=Stack().bundles[1]
        assert list(self.bundle['meta'].classes_)==[-1,0,1]
        self.primary,names=model(lab,'V97_RD')
        self.backup,clean=model(lab,'V97_clean')
        meta=read(lab/'columns.json')
        assert names==meta['names'] and not any(k.startswith('rd') for k in clean)
        self.keep=meta['keep']
        self.clean=[names.index(k) for k in clean]
        self.router=Router()
        self.pending={}

    def begin(self,t,truth=None):
        """Pass only mature labels by ticker for t-10 at the close of t."""
        origin=t-10*MIN
        cm=np.zeros((2,3,3),dtype=np.int64)
        available=self.pending.get(origin,{})
        for symbol,y in (truth or {}).items():
            if y not in (-1,0,1):
                raise ValueError('Bad label')
            if symbol in available:
                a,b=available[symbol]
                cm[0,int(y)+1,a+1]+=1
                cm[1,int(y)+1,b+1]+=1
        status=self.router.begin(t,[(origin//MIN,cm)] if cm.sum() else [])
        self.pending={k:v for k,v in self.pending.items() if k>origin}
        return status

    def predict(self,symbol,timestamps,window,rd_age_minutes):
        w=np.array(window,dtype=float,copy=True)
        ts=np.asarray(timestamps)
        if ts.shape!=(64,) or not np.isfinite(ts).all() or (ts%MIN).any() or (np.diff(ts)!=MIN).any() or w.shape!=(64,6):
            raise ValueError('Expected 64 consecutive minutes')
        t=int(ts[-1])
        if not np.isfinite(w[:,0]).all():
            rd_age_minutes=None
        if stale(rd_age_minutes):
            w[:,0]=0.
        if not valid(w).all() or (w[:,5]==0).sum()>32:
            raise ValueError('Invalid or illiquid window')
        x=self.vector(w,t)
        features=x[:,self.keep]
        b=self.backup.predict_proba(features[:,self.clean])[0]
        a=p=None
        if not stale(rd_age_minutes):
            a=self.primary.predict_proba(features)[0]
            if not self.router.guard.backup:
                p=self.bundle['meta'].predict_proba(self.design(self.bundle,x,w[None]))[0]
        result=self.router.signal(symbol,t,a,b,p,rd_age_minutes)
        if result['primary'] is not None:
            self.pending.setdefault(t,{})[symbol]=(result['primary'],result['backup'])
        return result
