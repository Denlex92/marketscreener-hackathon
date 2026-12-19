"""One-minute delayed entry, never uses a future candle."""
from pathlib import Path
import numpy as np
from adaptive.shadow import step
from src.common import read,MIN
from rdnext.guard import Guard

CFG=read(Path(__file__).with_name('policy.json'))


def stack_vote(p):
    p=np.asarray(p)
    if p.shape[-1]!=3 or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(-1),1):
        raise ValueError('Bad probabilities')
    down,up=p[...,0],p[...,2]
    h=CFG['stack_threshold']
    return np.where((up>down)&(up>=h),1,np.where((down>up)&(down>=h),-1,0)).astype('int8')


def stale(age):
    age=np.asarray(age,dtype=float)
    return ~np.isfinite(age)|(age<0)|(age>=CFG['rd_max_age_exclusive_minutes'])


def combine(primary,backup,ensemble,adj,quality,age=0):
    prior=np.where(np.r_[False,adj],np.roll(primary,1),0)
    wait=(primary!=0)&(primary!=prior)&(ensemble==0)
    reserve=quality|stale(age)
    return np.where(reserve,backup,np.where(wait,0,primary)).astype('int8'),wait&~reserve


class Router:
    """One clock for the watchlist. One pair of independent hysteresis states per ticker."""
    def __init__(self):
        self.guard=Guard()
        self.symbols={}

    def begin(self,t,cohorts=()):
        if t%MIN:
            raise ValueError('Not a minute boundary')
        return self.guard.decide(t//MIN,cohorts)

    def signal(self,symbol,t,primary,backup,ensemble,age):
        if not symbol or t%MIN or self.guard.last!=t//MIN:
            raise ValueError('Call begin once for this minute')
        prev,a,b=self.symbols.get(symbol,(-MIN,0,0))
        if t<=prev:
            raise ValueError('Duplicate or old window')
        if t-prev!=MIN:
            a=b=0
        stack_vote(backup)
        clean=step(backup,b,CFG['backup_enter'],CFG['backup_hold'])
        z=clean
        if stale(age):
            main=0
            reason='rd_unavailable'
        else:
            stack_vote(primary)
            main=step(primary,a,CFG['primary_enter'],CFG['primary_hold'])
            if self.guard.backup:
                reason='quality'
            elif main and main!=a and int(stack_vote(ensemble))==0:
                reason='wait'
                z=0
            else:
                reason='primary'
                z=main
        self.symbols[symbol]=(t,main,clean)
        return dict(symbol=symbol,t=int(t),direction=int(z),route=reason,
                    primary=None if stale(age) else int(main),backup=int(clean))
