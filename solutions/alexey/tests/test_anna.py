import numpy as np
from anna.policy import add_live, signals, vote
from anna.evaluate import paper
from live97.score import simulate
from src.common import MIN


def test_missing_history_no_fabricated_forecasts():
    s = np.array(["x"] * 5)
    t = np.arange(5) * MIN
    out = {"automatic": np.ones(5), "V97_clean": np.zeros(5)}
    record = lambda p: dict(anna=[0.0, 1 - p, p], anna_turn=[0.85, 0.1, 0.05])
    add_live(out, [{}, record(0.65), record(0.50), {}, record(0.50)], s, t)
    np.testing.assert_equal(out["anna"], [np.nan, 1, 1, np.nan, 0])
    np.testing.assert_equal(out["anna_turn"], [np.nan, -1, -1, np.nan, -1])
    np.testing.assert_equal(out["anna_boundary"], [np.nan, 0, 0, np.nan, 0])


def test_boundary_reserve_and_reversal():
    t = np.arange(239, 251) * MIN
    s = np.ones(len(t))
    d = np.tile([0.0, 1.0, 0.0], (len(s), 1))
    u = d.copy()
    p = np.ones(len(s), dtype=int)
    p[1:] = -1
    test = lambda: signals(s, t, d, u, p, p * 0)
    v = test()
    assert v["anna_gate"][1] == 0 and v["anna_gate"][2] == -1
    np.testing.assert_equal(v["anna_boundary"], [1] + [0] * 10 + [-1])
    u[1] = [0.85, 0.1, 0.05]
    assert test()["anna_gate"][1] == -1
    np.testing.assert_equal(
        vote(np.array([[0.15, 0, 0.85], [0.2, 0.3, 0.5]]), 0.85), [1, 0]
    )


def test_paper_matches_online():
    t = np.arange(40) * MIN
    s = np.zeros(40, dtype=int)
    z = np.where(t // MIN % 3 == 0, 1, -1)
    bars = {0: {i * MIN: [i * MIN, 0, 20 + i, 0, 0, 0, 1] for i in range(55)}}
    orders = simulate(zip(s, t, t + MIN, z), bars)
    stats = paper(s, t, z, 22 + t / MIN, 32 + t / MIN)
    assert len(orders) == stats["trades"] == 4
    np.testing.assert_allclose(sum(r["net"] for r in orders), stats["net"])
    np.testing.assert_allclose(sum(r["cost"] for r in orders), stats["costs"])


def test_unpriced_exit_blocks_only_its_symbol():
    s = np.repeat([0, 1], 2)
    t = np.tile([0, 11 * MIN], 2)
    q = paper(s, t, np.ones(4), np.ones(4), np.array([np.nan, 1.0, 1.0, 1.0]))
    assert q["unpriced"] == 1 and q["trades"] == 2
