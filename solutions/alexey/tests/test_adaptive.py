import numpy as np
import pytest
from adaptive.data import dataset, targets, ms, tick_ratio
from adaptive.policy import GRID, shifts, hysteresis, variants, adjacent
from adaptive.shadow import State, Shadow
from src.common import MIN


def test_adaptive_direction_and_tick_floor():
    c = np.r_[np.full(64, 100.), [100.1]*9, 100.3]
    assert targets(c, np.array([63]), .0001)[0] == 1
    assert targets(c, np.array([63]), .002)[0] == 0
    assert targets(200-c, np.array([63]), .0001)[0] == -1
    c[64:68] = 100
    assert targets(c, np.array([63]), .0001)[0] == 0
    assert tick_ratio(np.array([])) == 0


def test_boundaries_and_liquidity():
    start = ms("2026-10-01")
    a = np.column_stack((start+np.arange(1440)*MIN, np.tile([0,5,5,5,5,1.], (1440,1))))
    a[:33,6] = 0
    b = np.delete(a, 500, axis=0)
    args = ([("A", b)], "2026-10-01", "2026-10-02", {})
    x,y,f,s,t,n,total = dataset(*args)
    assert t[0] == start+64*MIN and t[-1] == start+1379*MIN
    assert not np.any((t >= start+490*MIN) & (t <= start+563*MIN))
    a[800:,5] = 4
    a[800:,4] = 4
    changed = dataset([("A",np.delete(a,500,axis=0))], *args[1:])
    np.testing.assert_array_equal(x[t < start+800*MIN], changed[0][t < start+800*MIN])


def test_hysteresis_gaps_and_symbols():
    p = np.array([[.1,.1,.8],[.1,.3,.6],[.1,.3,.6],[.8,.1,.1],[.6,.3,.1]])
    adj = adjacent(np.array([1,1,1,1,2]),np.array([0,1,3,4,5])*MIN)
    assert hysteresis(p, adj, .70, .55).tolist() == [1,1,0,-1,0]
    assert len(set(GRID)) == 21


@pytest.mark.parametrize("sign", [1,-1])
def test_adaptation_delay_and_gap(sign):
    p = np.full(360, int(sign == 1))
    y = 1-p
    adj = np.ones(359,bool)
    adj[160] = False
    a = shifts(p,y,adj)
    assert not a[:129].any() and a[129] == .05*sign
    assert not a[161:290].any() and a[290] == .05*sign
    y[130:] = p[130:]
    assert np.array_equal(a[:140], shifts(p,y,adj)[:140])


def test_sequential_equivalence():
    rng = np.random.default_rng(42)
    p = rng.dirichlet([1,1,1],size=1200)
    p[301] = [.5,0,.5]
    y = np.zeros(1200,int)
    y[600:] = 1
    adj = np.ones(len(y)-1,bool)
    adj[599] = False
    result, offset = variants(p,y,adj,.7,.55)
    assert offset.max() > 0 and offset.min() < 0
    for i,prob in enumerate(p):
        if i in (0,600):
            state = State()
        z,adj_i = state.advance(prob, y[i-10] if i%600 >= 10 else None,.7,.55)
        assert z == result["auto"][i] and adj_i == offset[i]
        assert state.fixed == result["hysteresis"][i]


def test_shadow_skips_and_rejects_replay():
    client = Shadow.__new__(Shadow)
    client.history = {}
    a = np.tile([0.,2,2,2,2,0],(64,1))
    assert client.predict("X",100*MIN,a)["reason"] == "LOW_LIQUIDITY"
    with pytest.raises(ValueError):
        client.predict("X",100*MIN,a)
