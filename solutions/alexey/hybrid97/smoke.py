"""Run with the dec20 environment. No network or outbox."""
import sys
from pathlib import Path
import numpy as np
from src.common import MIN
from .shadow import Hybrid


def check(lab,d,r):
    service=Hybrid(lab,d/'dec20')
    with np.load(d/'july.npz') as data:
        w,s,t,y=(data[k] for k in ('w','s','t','y'))
    with np.load(r/'july-replay.npz') as data:
        expected=data['filter_only']
    first=np.flatnonzero((s[49:]==s[:-49])&(t[49:]-t[:-49]==49*MIN))[0]
    for j in range(first,first+48):
        _,count,_=service.begin(t[j],{'demo':int(y[j-10])} if j>=first+10 else None)
        assert count==max(0,j-first-9)
        timestamps=t[j]-np.arange(63,-1,-1)*MIN
        result=service.predict('demo',timestamps,w[j],0)
        assert result['direction']==expected[j]
    j+=1
    service.begin(t[j])
    ts=t[j]-np.arange(63,-1,-1)*MIN
    assert service.predict('stale',ts,w[j],5)['route']=='rd_unavailable'
    bad=w[j].copy()
    bad[:,0]=np.nan
    assert service.predict('missing',ts,bad,0)['route']=='rd_unavailable'
    print('48 chronological windows, label feedback, stale and missing RD passed')


if __name__=='__main__':
    check(*map(Path,sys.argv[1:]))
