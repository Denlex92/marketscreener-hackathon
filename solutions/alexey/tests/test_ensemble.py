import numpy as np
import pytest
from adaptive.policy import adjacent
from ensemble.policy import votes, combine, grid, components
from ensemble.evaluate import measure
from ensemble.shadow import Ensemble
from src.evaluate import temporal
from src.common import MIN

POLICY = dict(enter=.7,hold=.55,weight=3.4)
PARAMS = dict(share=.75,bias=-.05,release=.15)


def test_disagreement():
    a,b = np.array([1,-1,0,1,-1]),np.array([1,1,-1,0,-1])
    v = votes(a,b)
    assert v["agree"].tolist() == [1,0,0,0,-1]
    assert v["either"].tolist() == [1,0,-1,1,-1]
    assert len(list(grid())) == 36


def test_daily_cross_midnight():
    y = np.array([0,1,1,1,0,-1,0,1,1])
    z = np.array([0,0,1,1,0,0,0,0,1])
    adj = np.ones(8,bool)
    adj[6] = False
    r, days = measure(y,z,adj,np.array([0,0,1,1,1,1,1,1,1]))
    assert r["events"] == 2 and r["missed"] == 1
    assert days[0]["events"] == 1 and days[0]["missed"] == 0
    assert days[1]["false"] == 2
    for key in ("events","missed","false","pairs","n"):
        assert r[key] == sum(d[key] for d in days)
    t = temporal(y,z,adj)
    assert r["miss_rate"] == t["miss_rate"] and r["false_1000"] == t["false_per_1000"]


def test_stream_and_prefix():
    rng = np.random.default_rng(42)
    n = 1300
    data = dict(a=rng.dirichlet([1,2,1],n),b=rng.dirichlet([1,1,1],n),
                s=np.arange(n)//650,t=np.arange(1,n+1)*MIN,y=np.zeros(n,int))
    data["t"][333:] += MIN
    adj,shift,*_ = components(data,POLICY)
    z = combine(data,adj,shift,POLICY,PARAMS)
    online = Ensemble(dict(params=PARAMS,policy=POLICY))
    for i in range(n):
        actual = online.predict(str(data["s"][i]),data["t"][i],data["a"][i],data["b"][i],shift[i])
        assert actual == z[i]
    data["y"][400:] = 1
    _,alt,*_ = components(data,POLICY)
    assert np.array_equal(shift[:410],alt[:410])


def test_duplicate_rejected():
    online = Ensemble(dict(params=PARAMS,policy=POLICY))
    args = ("A",MIN,[.2,.1,.7],[.1,.1,.8],0)
    assert online.predict(*args) == 1
    with pytest.raises(ValueError):
        online.predict(*args)
