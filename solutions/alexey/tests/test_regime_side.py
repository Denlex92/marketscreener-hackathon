import numpy as np
import pytest
from live97.serve import progress, history_csv, PROGRESS
from regime3.policy import regime_side, live_signals, predict, FUSION, BACKUP
from src.common import MIN


def data(strength, sign):
    v = np.asarray(strength)
    return np.column_stack([0 * v, 1 - v, v]), np.column_stack(
        [0.5 - 0.5 * sign, 0 * v, 0.5 + 0.5 * sign]
    )


def test_mode_thresholds_and_no_sign_based_entry():
    t = np.arange(6) * 2 * MIN
    s = t * 0
    m = np.array([0, 1, 2] * 2)
    a, b = data([0.38] * 3 + [0.41] * 3, np.ones(6))
    v = regime_side(s, t, a, b, m)
    np.testing.assert_equal(v, [0, 1, 0, 1, 1, 0])
    np.testing.assert_equal(regime_side(s, t, a, b[:, ::-1], m), -v)
    np.testing.assert_equal(regime_side(s, t, a, b * 0.0001, m), v)
    np.testing.assert_equal(regime_side(s, t, a, b, m, fixed=True), np.ones(6))


def test_gaps_symbols_and_direction_changes():
    t = np.array([0, 1, 2, 3, 5, 6, 0, 1, 2]) * MIN
    s = np.repeat([0, 1], [6, 3])
    a, b = data(
        [0.41, 0.35, 0.35, 0.35, 0.35, 0.43, 0.35, 0.44, 0.28],
        np.array([1, -1, 0, -1, 1, 1, 1, -1, 1]),
    )
    np.testing.assert_equal(
        regime_side(s, t, a, b, s * 0), [1, -1, 0, -1, 0, 1, 0, -1, 0]
    )
    with pytest.raises(ValueError):
        regime_side(s, t, a, b, s + 2)


def test_backup_has_both_routes():
    n = 160
    t = np.arange(n) * MIN
    a, b = data([0.45] * n, np.full(n, 0.4))
    z, meta = predict(
        t * 0,
        t,
        np.ones(n),
        b,
        a,
        t * 0,
        {
            k: np.zeros(n)
            for k in ("automatic", "V97_RD", "46_clean", "anna", "stack20")
        },
    )
    assert meta["trust"].any() and not meta["trust"][0]
    np.testing.assert_equal(z[BACKUP], np.where(meta["trust"], 0, 1))
    np.testing.assert_equal(z[FUSION], np.ones(n))


def test_live_never_backfills_new_strategies():
    t = np.arange(3) * MIN
    old = {
        k: np.ones(3) for k in ("automatic", "V97_RD", "46_clean", "anna", "stack20")
    }
    row = dict(split3=[0.1, 0.4, 0.5], mode3=2, V97_RD=[0.85, 0.1, 0.05])
    info = live_signals(
        old,
        [row] * 3,
        np.array(["S"] * 3),
        t,
        t * 0,
        t + MIN,
        t + 11 * MIN,
        np.array([True, False, True]),
        {("S", 0): {"dynamic": 1}},
    )
    for k in (FUSION, BACKUP):
        np.testing.assert_equal(old[k], [np.nan, np.nan, -1])
    assert info["by_symbol"]["S"]["fusion_enter"] == 0.42


def test_fusion_csv_and_history_separation(tmp_path):
    row = dict(name=FUSION, n=8, f1=0.5, miss=0.4, false=50.0, net=0.0)
    progress(tmp_path, dict(asof=1797617611034, models=[row]), "fusion")
    progress(tmp_path, dict(asof=1797617611034, models=[]), "joint")
    assert FUSION in history_csv(tmp_path, PROGRESS["/fusion-progress.csv"]).decode()
    assert FUSION not in history_csv(tmp_path, "joint").decode()
