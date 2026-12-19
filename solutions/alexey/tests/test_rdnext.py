import numpy as np
import pytest
import pandas as pd
from rdnext.guard import Guard,replay
from rdnext.drift import frequencies,psi
from rdnext.lag import aligned,delayed
from rdnext.forward import dates,process
from src.common import read,write


def test_common_lags():
    s=np.repeat([0,1],14)
    t=np.tile(np.arange(14),2)*60000
    t[16:]+=60000
    i=aligned(s,t)
    assert i.tolist()==[10,11,12,13,26,27]
    x=np.arange(28*3).reshape(-1,3)
    v=delayed(x,i,[1],10)
    assert np.array_equal(v[:,1],x[i-10,1])
    assert np.array_equal(v[:,[0,2]],x[i][:,[0,2]])


def test_delayed_quality_and_gap():
    m=Guard()
    cm=np.diag([100,300,100])
    worse=np.stack([cm[::-1],cm])
    with pytest.raises(ValueError):
        m.decide(9,[(0,worse)])
    assert m.decide(10,[(0,worse)])[0]
    assert m.decide(11,[])[0]
    assert not m.decide(300,[])[0]
    assert m.cm.sum()==0
    with pytest.raises(ValueError):
        m.decide(300,[])


def test_no_lookahead_and_restoration():
    t=np.tile(np.arange(600)*60000,20)
    y=(np.arange(len(t))%3-1).astype('int8')
    good=np.where(t<200*60000,-y,y)
    z,mask,_=replay(t,y,good,-good)
    assert mask[t==50*60000].all() and not mask[t==590*60000].any()
    alt=np.where(t>50*60000,-y,y)
    assert np.array_equal(z[t<=60*60000],replay(t,alt,good,-good)[0][t<=60*60000])


def test_psi():
    p=frequencies(np.array([10,20,0]))
    assert psi(p,p)==0 and psi(p,p[::-1])>0


def test_forward_lock(tmp_path,monkeypatch):
    raw=tmp_path/'raw'
    lab=tmp_path/'lab'
    out=tmp_path/'out'
    write(lab/'columns.json',dict(keep=list(range(97))))
    write(lab/'meta.json',dict(tick={}))
    def fake(raw,lo,hi,ticks,dest):
        rng=np.random.default_rng(int(lo[-2:]))
        n=3600
        np.savez(dest,x=rng.normal(size=(n,124)),y=rng.integers(-1,2,n,dtype=np.int8),
                 s=np.repeat(np.arange(4),900),t=np.tile(np.arange(900)*60000,4))
    monkeypatch.setattr('rdnext.forward.build',fake)
    monkeypatch.setattr('rdnext.forward.dates',lambda raw,today:dates(raw,'2026-12-22'))
    for i,stage in enumerate(('WAIT_TRAIN','WAIT_TRAIN','WAIT_VALIDATION','WAIT_TEST','COMPLETE'),17):
        p=raw/f'2026-12-{i}'
        p.mkdir(parents=True)
        (p/'a.csv').write_text('sample')
        process(raw,lab,lab/'meta.json',out)
        assert read(out/'status.json')['state']==stage
    assert read(out/'test.json')['day']=='2026-12-21'
    (raw/'2026-12-17/a.csv').write_text('changed')
    with pytest.raises(ValueError):
        process(raw,lab,lab/'meta.json',out)
