import numpy as np
import pytest
from src.common import MIN
from economic.policy import Gate, PARENTS, live_filter
from trade3.policy import decide, FEATURES, KEYS
from trade3.live import LiveAlternatives
from trade3.evaluate import compare
from live97.score import simulate
from live97.serve import progress, history_csv, PROGRESS


def decisions(en, ex, z=None, groups=None, ready=None):
    n = len(en)
    z = np.ones(n) if z is None else z
    g = Gate(
        np.arange(n) * MIN,
        np.zeros(n, dtype=int) if groups is None else groups,
        en,
        ex,
        ready,
    )
    return decide(g, z, np.zeros((n, 6)), *g.filter(z, True))


def test_wins_losses_and_thresholds():
    a = np.ones(180)
    groups = np.arange(len(a)) % 3 * 3
    d, meta = decisions(a, 1.01 * a, groups=groups)
    assert d["profit"][50] == 0 and d["profit"][51] == 1
    assert meta["limit"][1] < meta["limit"][0] < meta["limit"][2]
    assert meta["beta"].shape == (len(a), len(FEATURES))
    assert meta["profit"][-1] > 0 and meta["amount"][-1] == 100
    d, m = decisions(a, 0.99 * a)
    assert not d["adaptive"].any() and not d["profit"].any()
    assert m["profit"][-1] < 0 and np.all(m["amount"] == 25)
    np.testing.assert_array_equal(d["scaled"], a)


def test_no_future_and_receipt_lag():
    n = 190
    rng = np.random.default_rng(59)
    a = np.ones(n)
    out = a + rng.normal(0.004, 0.01, n)
    full, meta = decisions(a, out)
    out[89:] = 0.88
    # Origin 89 first matures at 101.
    short, check = decisions(a[:101], out[:101])
    for key in full:
        np.testing.assert_equal(full[key][:101], short[key])
    for key in ("profit", "amount", "beta", "expected"):
        np.testing.assert_allclose(meta[key][:101], check[key], atol=1.0e-8)
    d, _ = decisions(a, 1.01 * a, ready=np.full(n, 90))
    assert d["profit"][90] and not d["profit"][:90].any()


def test_small_or_expired_training_set():
    v = np.ones(300)
    out = v * 1.01
    out[50:] = np.nan
    d, meta = decisions(v, out)
    assert d["profit"][90] and np.isnan(meta["profit"][-1])
    d, meta = decisions(v, v, v * 0)
    assert np.isnan(meta["profit"]).all()
    assert not meta["amount"].any()
    d, meta = decisions(v, v, v * np.nan)
    for k in d:
        assert np.isnan(d[k]).all()


@pytest.mark.parametrize("side", [-1, 1])
def test_sizing_matches_paper(side):
    t = np.arange(21) * MIN
    z = np.full(len(t), side)
    size = np.array([25, 60, 100])[np.arange(len(t)) // 10]
    book = {
        "S": {
            int(j * MIN): [j * MIN, 1, 100 + j, 101 + j, 99 + j, 100 + j, 3]
            for j in range(34)
        }
    }
    trades = simulate(
        [("S", int(v), int(v + MIN), side, int(b)) for v, b in zip(t, size)], book
    )
    q = compare(
        t * 0,
        t,
        z,
        102 + np.arange(len(t)),
        112 + np.arange(len(t)),
        dict.fromkeys(["raw", "eco", "adaptive", "profit", "scaled"], z),
        size,
    )
    assert q[-1]["total_size"] == 185 and [r["size"] for r in trades] == [
        25.0,
        60.0,
        100.0,
    ]
    assert q[-1]["net"] == pytest.approx(sum(x["net"] for x in trades))
    assert q[-1]["costs"] == pytest.approx(sum(x["cost"] for x in trades))
    assert q[-1]["equal_size_net"] == pytest.approx(q[0]["net"] * 185 / 300)
    with pytest.raises(ValueError):
        simulate([("S", 0, MIN, side, 101)], book)


def test_live_immutable_and_previous_cohorts(tmp_path):
    t = np.arange(64, 144) * MIN
    s = np.repeat("S", len(t))
    book = {
        "S": {
            int(j * MIN): [
                j * MIN,
                1,
                100 + j,
                101 + j,
                99 + j,
                100 + j,
                3,
                (j + 1) * MIN,
            ]
            for j in range(160)
        }
    }
    pred = {k: np.ones(len(t)) for k in PARENTS}
    saved = {("S", int(v)): {k: 1 for k in PARENTS} for v in t[:-1]}
    saved["S", int(t[-2])].update(
        cash_automatic=37, scaled_automatic=1, profit_automatic=0
    )
    alt = LiveAlternatives(pred, s)
    live_filter(pred, s, t, book, t + MIN, t > 0, saved, t[-1] + MIN, alt)
    assert len(KEYS) == 111 and len(alt.meta) == 37
    np.testing.assert_equal(pred["cash_automatic"][[-3, -2, -1]], [np.nan, 37, 100])
    np.testing.assert_equal(pred["profit_automatic"][[-3, -2, -1]], [np.nan, 0, 1])
    row = dict(name="profit_automatic", n=3, f1=0.5, miss=0.4, false=50.0, net=0.0)
    progress(tmp_path, dict(asof=1797617611034, models=[row]), "trade")
    progress(tmp_path, dict(asof=1797617611034, models=[]), "cost")
    assert (
        row["name"] in history_csv(tmp_path, PROGRESS["/trade-progress.csv"]).decode()
    )
    assert row["name"] not in history_csv(tmp_path, "cost").decode()
