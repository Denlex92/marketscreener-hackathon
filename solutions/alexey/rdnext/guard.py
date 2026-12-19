"""Paired shadow forecasts. Run at closed minute t, pooled across symbols."""
import numpy as np
from collections import deque


def macro(cm):
    return (2*np.diag(cm)/np.maximum(cm.sum(0)+cm.sum(1),1)).mean()


class Guard:
    def __init__(self):
        self.q=deque()
        self.cm=np.zeros((2,3,3),dtype=np.int64)
        self.backup=False
        self.last=None
        self.last_label=None

    def decide(self,minute,cohorts):
        # Each cohort is (forecast origin minute, resolved confusion matrices).
        if self.last is not None and minute<=self.last:
            raise ValueError('Non-monotone clock')
        for origin,cm in cohorts:
            if origin+10>minute or (self.last_label is not None and origin<=self.last_label):
                raise ValueError('Immature or unordered labels')
            if cm.shape!=(2,3,3) or (cm<0).any() or not np.array_equal(cm[0].sum(1),cm[1].sum(1)):
                raise ValueError('Unpaired observations')
            self.last_label=origin
            self.q.append((origin,cm.copy()))
            self.cm+=cm
        while self.q and self.q[0][0]<=minute-250:
            self.cm-=self.q.popleft()[1]
        if self.last is None or minute-self.last>240:
            self.backup=False
        self.last=minute
        n=self.cm[0].sum()
        gain=macro(self.cm[0])-macro(self.cm[1])
        if n>=500 and n-self.cm[0,1].sum()>=50:
            if gain<-.02:
                self.backup=True
            elif gain>.04:
                self.backup=False
        return self.backup,n,gain


def replay(t,y,a,b):
    if (t%60000).any():
        raise ValueError('Unaligned times')
    minutes,ids=np.unique(t//60000,return_inverse=True)
    cells=np.array([np.bincount(ids*9+3*(y+1)+z+1,minlength=len(minutes)*9)
                    .reshape(-1,3,3) for z in (a,b)]).transpose(1,0,2,3)
    monitor=Guard()
    trace=[]
    lo=0
    for m in minutes:
        hi=np.searchsorted(minutes,m-10,side='right')
        mode,n,gain=monitor.decide(m,zip(minutes[lo:hi],cells[lo:hi]))
        trace.append((m,mode,n,gain))
        lo=hi
    mask=np.array([r[1] for r in trace])[ids]
    return np.where(mask,b,a),mask,trace
