import numpy as np
import pytest
from ensemble.turn_gate import TurnGate, confirm
from src.common import MIN


def test_reversal_waits_unless_confirmed():
    z = np.array([1,0,-1,-1,1,1])
    adj = np.ones(5,bool)
    turns = np.array([0,0,0,0,1,0])
    assert confirm(z,turns,adj,"reverse",5,1,5).tolist() == [1,0,0,-1,1,1]
    assert confirm(z,turns,adj,"reverse",5,-1,5).tolist() == [1,0,0,0,1,1]


def test_last_turn_and_age():
    z = np.array([0,0,1,0,1,1])
    turns = np.array([1,-1,0,0,0,1])
    assert confirm(z,turns,np.ones(5,bool),"all",3,-1).tolist() == [0,0,0,0,0,1]


@pytest.mark.parametrize("scope",["reverse","all"])
@pytest.mark.parametrize("wait",[-1,1,2])
def test_causal_stream(scope,wait):
    rng = np.random.default_rng(42)
    z = rng.integers(-1,2,size=2000)
    turns = rng.choice([-1,0,1],p=[.12,.76,.12],size=len(z))
    t = MIN*np.cumsum(rng.choice([1,2],size=len(z),p=[.94,.06]))
    adj = np.diff(t)==MIN
    expected = confirm(z,turns,adj,scope,3,wait,5)
    gate = TurnGate(scope,3,wait,5)
    for i,ts in enumerate(t):
        gate.step("other",ts,-z[i],-turns[i])
        assert gate.step("A",ts,z[i],turns[i])==expected[i]
    with pytest.raises(ValueError):
        gate.step("A",t[-1],1,1)
    np.testing.assert_array_equal(expected[:550],confirm(z[:550],turns[:550],adj[:549],scope,3,wait,5))
