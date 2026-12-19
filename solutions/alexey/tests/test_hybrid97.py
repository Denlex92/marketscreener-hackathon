import numpy as np
import pytest
from hybrid97.policy import Router,combine,stack_vote,stale
from hybrid97.evaluate import effects
from adaptive.policy import hysteresis,adjacent
from rdnext.guard import replay
from src.common import MIN


def test_new_entry_is_deferred_once_and_resets():
    a=np.array([1,1,1,0,-1,-1,1,1])
    b=-a
    adj=np.ones(7,bool)
    adj[1]=False
    z,waiting=combine(a,b,np.zeros(8),adj,np.array([False]*7+[True]))
    assert z.tolist()==[0,1,0,0,0,-1,0,-1]
    assert waiting.tolist()==[True,False,True,False,True,False,True,False]
    assert np.array_equal(combine(a,b,a,adj,False)[0],a)


def test_age_and_clock():
    r=Router()
    r.begin(MIN)
    assert r.signal('A',MIN,None,[.9,.05,.05],None,None)['direction']==-1
    assert stale(5) and stale(-1) and not stale(4.99)
    with pytest.raises(ValueError):
        r.signal('A',MIN,None,[.9,.05,.05],None,5)
    with pytest.raises(ValueError):
        r.begin(MIN)
    with pytest.raises(ValueError):
        stack_vote([.4,np.nan,.3])


def test_stream_equals_batch():
    rng=np.random.default_rng(42)
    n=160
    s=np.repeat(np.arange(20),n)
    t=np.tile(np.arange(1,n+1),20)*MIN
    t[70:n]+=MIN
    p,b,q=rng.dirichlet([.25,.25,.25],(3,len(t)))
    adj=adjacent(s,t)
    a=hysteresis(p,adj,.65,.55)
    u=hysteresis(b,adj,.45,.40)
    truth=u.copy()
    _,backup,_=replay(t,truth,a,u)
    assert backup.any()
    expected,_=combine(a,u,stack_vote(q),adj,backup)
    router=Router()
    z=np.empty_like(expected)
    for m in np.unique(t):
        cohort=[]
        ids=t==m-10*MIN
        if ids.any():
            cm=np.array([np.bincount((truth[ids]+1)*3+v[ids]+1,minlength=9).reshape(3,3) for v in (a,u)])
            cohort=[(m//MIN-10,cm)]
        router.begin(m,cohort)
        for i in np.flatnonzero(t==m):
            z[i]=router.signal(str(s[i]),m,p[i],b[i],q[i],0)['direction']
    np.testing.assert_array_equal(z,expected)


def test_event_accounting():
    y=np.array([0,1,0,1,1,0])
    old=np.array([0,1,0,1,1,0])
    new=np.array([0,0,0,0,1,0])
    result=effects(y,np.zeros(6),np.arange(6)*MIN,old,new)
    assert result['lost']==result['lost_single']==1
    assert result['false_added']==1 and result['false_removed']==0
