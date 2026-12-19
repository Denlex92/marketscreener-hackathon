import numpy as np
import pytest
from src.common import MIN
from regime3.policy import (
    EXPERTS,
    PRIOR,
    regime,
    thresholds,
    weights,
    predict,
    availability,
    live_signals,
    ADD,
)


def test_regime_priority():
    x = np.zeros((4, 59))
    x[:, 44] = [0.9, 1.1, 1.5, 1.8]
    x[:, 48] = [0.1, 0.55, 0.3, 0.77]
    np.testing.assert_equal(regime(x), [0, 1, 2, 2])


def test_personal_history_separate_expiry_and_prefix():
    s = np.repeat([0, 1], 90)
    t = np.tile(np.r_[np.arange(89), 600] * MIN, 2)
    strength = np.where(s == 0, 0.35, 0.46)
    cut, n = thresholds(s, t, strength)
    assert n[89] == n[179] == 0 and cut[89] == cut[179] == 0.38
    assert cut[23] == cut[113] == 0.38 and cut[24] < 0.38 < cut[114]
    before = cut.copy()
    strength[32:] = 0.48
    np.testing.assert_array_equal(before[:33], thresholds(s, t, strength)[0][:33])
    with pytest.raises(ValueError):
        thresholds(np.zeros(2), np.array([1, 1]), np.zeros(2))


def test_weights_wait_for_truth_and_expire():
    t = np.arange(300) * MIN
    y = np.arange(300) % 3 - 1
    votes = {k: -y for k in EXPERTS}
    votes["personal"] = y
    _, _, q = weights(t, y, votes)
    np.testing.assert_allclose(q[9], PRIOR)
    assert q[150, 4] > 0.8
    delayed = np.full(len(y), 150)
    _, _, q = weights(t, y, votes, delayed)
    np.testing.assert_allclose(q[149], PRIOR)
    assert q[150, 4] > 0.8
    _, _, q = weights(t, np.where(t < 40 * MIN, y, np.nan), votes)
    np.testing.assert_allclose(q[-1], PRIOR)
    np.testing.assert_allclose(q.sum(1), 1)


def test_labels_cannot_change_published_past():
    n = 240
    rng = np.random.default_rng(42)
    t = np.tile(np.arange(n) * MIN, 3)
    s = np.repeat(np.arange(3), n)
    y = rng.integers(-1, 2, len(t))
    rd = rng.dirichlet(np.ones(3), len(t))
    split = rng.dirichlet(np.ones(3), len(t))
    mode = rng.integers(0, 3, len(t))
    old = {
        k: rng.integers(-1, 2, len(t))
        for k in ("automatic", "V97_RD", "46_clean", "anna", "stack20")
    }
    mask = t <= 130 * MIN
    a, one = predict(s, t, y, rd, split, mode, old)
    y[t > 120 * MIN] *= -1
    b, two = predict(
        s[mask],
        t[mask],
        y[mask],
        rd[mask],
        split[mask],
        mode[mask],
        {k: v[mask] for k, v in old.items()},
    )
    for k in ADD:
        np.testing.assert_equal(a[k][mask], b[k])
    np.testing.assert_allclose(one["weights"][:131], two["weights"])


def test_availability_and_absent_forecasts():
    t = np.arange(4) * MIN
    seen = t + 90000
    np.testing.assert_equal(
        availability(t, seen, np.array([seen[1], seen[3], 10**15, seen[0]])),
        [1, 3, 10**12, 0],
    )
    pred = {}
    assert (
        live_signals(
            pred,
            [{}] * 4,
            np.zeros(4),
            t,
            np.zeros(4),
            seen,
            seen,
            np.ones(4, dtype=bool),
        )
        == {}
    )
    for k in ADD:
        assert np.isnan(pred[k]).all()


def test_archived_experts_restore_scores():
    n = 120
    t = np.arange(n) * MIN
    y = np.arange(n) % 3 - 1
    old = {k: -y for k in ("automatic", "V97_RD", "46_clean", "anna", "stack20")}
    p = np.tile([0.05, 0.9, 0.05], (n, 1))
    _, meta = predict(t * 0, t, y, p, p, t * 0, old, locked={"automatic": y})
    assert meta["weights"][-1, 0] > 0.95


def test_event_changes_do_not_bridge_gaps_or_symbols():
    from regime3.events import paired

    y = np.array([1, 1, 1, 1, 1, 1])
    s = np.array([0, 0, 0, 0, 1, 1])
    t = np.array([0, 1, 4, 5, 6, 7]) * MIN
    a = np.array([1, 0, 0, 0, 0, 1])
    b = np.array([0, 0, 1, 1, 0, 1])
    result = paired(s, t, y, a, b)
    assert result == dict(
        events=3,
        old_missed=1,
        new_missed=1,
        recovered=1,
        lost=1,
        old_false=2,
        new_false=1,
        removed=1,
        added=0,
        pairs=3,
    )


def test_live_joint_progress_isolation(tmp_path):
    from live97.serve import progress, history_csv

    row = dict(name="dynamic", n=3, f1=0.5, miss=0.3, false=50.0, net=0.0)
    progress(tmp_path, dict(asof=1797616771018, models=[row]), "joint")
    assert len(row["flipTrend"]) == len(row["trend"]) == len(row["missTrend"]) == 1
    assert row["flipTrend"][0][1] == 50 and row["missTrend"][0][1] == 0.3
    assert "dynamic" in history_csv(tmp_path, "joint").decode()
    progress(tmp_path, dict(asof=1797616771018, models=[]))
    assert "dynamic" not in history_csv(tmp_path).decode()
