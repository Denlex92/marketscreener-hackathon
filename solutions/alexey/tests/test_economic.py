import numpy as np
import pytest
from src.common import MIN
from economic.policy import COST, Gate, PARENTS, CHILDREN, hurdle, bucket, live_filter
from economic.evaluate import compare
from live97.serve import progress, history_csv, PROGRESS


@pytest.mark.parametrize("side", [1, -1])
def test_exact_cost_and_side(side):
    r = 1 + side * hurdle(side)
    assert side * (r - 1) == pytest.approx(COST * (1 + r))
    t = np.arange(100) * MIN
    z = np.full(len(t), side)
    ones = np.ones(len(t))

    def run(move, cost=COST):
        return Gate(t, t * 0, ones, ones + side * move).filter(z, cost=cost)

    assert not run(0.0015).any()
    assert run(0.004)[-1] == side
    assert not run(0.004, 0.003).any()
    assert not run(-0.004).any()


def test_only_mature_signals_are_visible():
    t = np.tile(np.arange(45), 2) * MIN
    en = np.ones(len(t))
    ex = en * 1.01
    z, q = Gate(t, t * 0, en, ex).filter(en, True)
    assert q["n"][11] == 0 and q["n"][12] == 2
    assert z[20] == 0 and z[21] == 1
    ex[t > 10 * MIN] = 0.99
    alt = Gate(t, t * 0, en, ex).filter(en)
    np.testing.assert_equal(alt[t <= 22 * MIN], z[t <= 22 * MIN])
    delayed = Gate(t, t * 0, en, ex, np.full(len(t), 22)).filter(en)
    assert delayed[21] == 0 and delayed[22] == 1


def test_missing_windows_gaps_expiry_and_cluster():
    t = np.r_[np.repeat(0, 40), 12, 13, 300] * MIN
    a = np.ones(len(t))
    _, meta = Gate(t, t * 0, a, 1.02 * a).filter(a, True)
    assert meta["minutes"][40] == 1 and not meta["ready"].any()
    assert meta["n"][-1] == 0
    z = np.arange(80) * MIN
    en = np.ones(80)
    ex = en * 1.02
    ex[:60] = np.nan
    pred = en.copy()
    pred[0] = np.nan
    v = Gate(z, z * 0, en, ex).filter(pred)
    assert np.isnan(v[0]) and not v[1:].any()
    np.testing.assert_equal(
        bucket([0, 1, 2], np.array([0.0001, 0.0008, 0.002])), [0, 4, 8]
    )


def test_overlap_and_profit_reconciliation():
    t = np.arange(24) * MIN
    r = np.ones(24, dtype="int8")
    v = r.copy()
    v[0] = 0
    a = compare(t * 0, t, r, np.ones(24), np.where(t == 0, 0.99, 1.01), r, v, r > 0)
    assert a["blocked_losses"] == 1 and a["blocked_wins"] == 0
    assert a["new_entries"] == 3 and a["displaced"] == 2
    assert a["delta_net"] == pytest.approx(2 * (1 - COST))


def test_published_signals_and_csv_isolated(tmp_path):
    t = np.arange(64, 144) * MIN
    p = {k: np.ones(len(t)) for k in PARENTS}
    assert len(p) == len(CHILDREN) == 37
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
    saved = {("S", int(v)): {k: 1 for k in PARENTS} for v in t[:-1]}
    saved["S", int(t[-2])][CHILDREN[0]] = 0
    data = live_filter(
        p, np.repeat("S", len(t)), t, book, t + MIN, t > 0, saved, t[-1] + MIN
    )
    assert np.isnan(p[CHILDREN[0]][0]) and p[CHILDREN[0]][-2] == 0
    assert data[PARENTS[0]]["S"]["allowed"] and p[CHILDREN[0]][-1] == 1
    row = dict(name=CHILDREN[0], n=5, f1=0.5, miss=0.3, false=50.0, net=0.0)
    progress(tmp_path, dict(asof=1797617611034, models=[row]), "cost")
    progress(tmp_path, dict(asof=1797617611034, models=[]), "fusion")
    assert CHILDREN[0] in history_csv(tmp_path, PROGRESS["/cost-progress.csv"]).decode()
    assert CHILDREN[0] not in history_csv(tmp_path, "fusion").decode()
