import numpy as np
from team97.features import ALL, features, indices
from team97.evaluate import metrics, periods
from adaptive.data import ms


def test_causal_and_rd_invariant():
    rng = np.random.default_rng(42)
    a = rng.uniform(1,2,(120,7))
    a[:,0] = np.arange(len(a))*60000
    a[:,3],a[:,4] = 2.,1.
    x = features(a,np.arange(63,120))
    assert len(set(ALL))==97 and x.shape==(57,97)
    assert len(indices(97,False))==78 and len(indices(46,False))==35
    np.testing.assert_allclose(x[5],features(a[5:69],np.array([63]))[0],rtol=1e-5,atol=1e-7)
    a[:,1] = rng.normal(size=len(a))
    z = features(a,np.arange(63,120))
    np.testing.assert_array_equal(x[:,indices(97,False)],z[:,indices(97,False)])
    assert np.sum((x!=z).any(0))==19


def test_flat_window():
    a = np.ones((64,7))
    a[:,0] = np.arange(64)*60000
    a[:,6] = 0
    x = features(a,np.array([63]))
    assert [ALL[i] for i in np.flatnonzero(~np.isfinite(x[0]))]==['tick_window_log']


def test_count_first_events_but_never_switch_across_gaps():
    a = np.array
    m = metrics(a([1,1,1,1,1]),a([0,1,-1,1,0]),a([0,0,0,1,1]),a([0,1,3,4,5])*60000)
    assert (m['events'],m['missed'],m['false'],m['pairs'])==(3,1,2,2)


def test_december():
    a,b = ms('2026-12-16'),ms('2026-12-17')
    t = np.array([a-660000,a-60000,a,b,b+63*60000])
    p = dict(periods('dec',t,np.zeros(len(t))))
    assert (p['dec13-15'] ^ p['dec16+']).all()
    assert p['dec16'].sum()==1 and p['dec17'].sum()==2
    assert p['before_common'].sum()==p['after_common'].sum()==1

def test_section15_projection():
    from team97.vladimir import LABELS, matrix, base, unique
    from team97.evaluate import RULES
    rng = np.random.default_rng(16)
    a = rng.uniform(1,2,(500,7))
    a[:,0] = np.arange(len(a))*60000
    a[:,3],a[:,4] = 2.,1.
    a[:,3] = rng.uniform(2,3,len(a))
    a[:,4] = rng.uniform(.5,1,len(a))
    a[rng.random(len(a))<.2,6] = 0
    a[::13,2:6] = 1.5
    a[::4,5] = 1.5
    a[1::4,5] = 1.5
    i = np.arange(63,len(a))
    whole = matrix(base(a,i),features(a,i))
    assert whole.shape==(437,124)
    assert len(RULES)==103
    names = [LABELS[k] for k in unique(whole)]
    assert sum(k.startswith('rd') for k in names)==19
    assert len(names)==97
    a[:,1] = rng.normal(size=len(a))
    other = matrix(base(a,i),features(a,i))
    assert np.array_equal(whole[:,[not k.startswith('rd') for k in LABELS]],
                          other[:,[not k.startswith('rd') for k in LABELS]],equal_nan=True)


def test_paired_resampling():
    from team97.uncertainty import bootstrap
    y = np.array([-1,1,0]*8)
    keys = ('46_RD','46_clean','V97_RD','V97_clean','97_RD','97_clean','blend_RD','blend_clean')
    rows = list(bootstrap(y,np.arange(len(y))//3,{k:y for k in keys},draws=25))
    assert len(rows)==8 and all(r['high']==r['low']==0 for r in rows)
