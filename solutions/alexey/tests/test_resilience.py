import numpy as np
import pytest
from resilience.features import micro, mirror
from resilience.policy import evidence, quantile
from resilience.secondary import secondary
from src.common import MIN


def bars():
    r = np.random.default_rng(42)
    c = np.exp(r.normal(0, 0.01, 100).cumsum())
    o = np.r_[c[0], c[:-1]]
    return np.column_stack(
        [
            np.arange(len(c)) * MIN,
            r.normal(size=100),
            o,
            np.maximum(o, c) * 1.002,
            np.minimum(o, c) * 0.998,
            c,
            r.uniform(size=100),
        ]
    )


def test_micro_without_rd_and_future():
    a = bars()
    ref = micro(a, np.array([63, 70]))
    a[:, 1] = np.nan
    a[71:, 2:] = 1e6
    np.testing.assert_array_equal(micro(a, np.array([63, 70])), ref)
    np.testing.assert_array_equal(micro(a[7:71], np.array([63])), ref[1:])
    a[10, 0] += MIN
    with pytest.raises(ValueError):
        micro(a, np.array([70]))


def test_sign_symmetry():
    a = bars()
    ix = np.arange(63, 100)
    x = micro(a, ix)
    a[:, 2:6] = 1 / a[:, [2, 4, 3, 5]]
    np.testing.assert_allclose(micro(a, ix), mirror(x), atol=2e-6)
    np.testing.assert_equal(mirror(mirror(x)), x)


def test_activation_requires_distinct_and_mature():
    t = np.repeat(np.arange(32), 5) * MIN
    y = np.ones(len(t))
    p = np.tile([0.0, 0.4, 0.6], (len(t), 1))
    use, _ = evidence(t, y, p)
    assert not use[t < 19 * MIN].any() and use[t >= 19 * MIN].all()
    release = np.full(len(t), 25)
    use, _ = evidence(t, y, p, release)
    assert not use[t < 25 * MIN].any() and use[t >= 25 * MIN].all()
    y[:] = -1
    assert not evidence(t, y, p)[0].any()


def test_no_lookahead_and_stale_reset():
    t = np.r_[np.arange(100), np.arange(400, 430)] * MIN
    p = np.tile([0.05, 0.35, 0.60], (len(t), 1))
    y = np.ones(len(t))
    active, _ = evidence(t, y, p)
    assert active[99] and not active[100:].any()
    y[51:] = -1
    np.testing.assert_equal(evidence(t, y, p)[0][:61], active[:61])
    assert not evidence(t, np.full(len(t), np.nan), p)[0].any()


def test_history_quantile_excludes_current_minute():
    t = np.repeat(np.arange(50), 5) * MIN
    p = np.tile([0.3, 0.28, 0.42], (len(t), 1))
    q = quantile(t, p)
    p[t >= 30 * MIN] = [0.0, 0.0, 1.0]
    assert q[-1] == 0.42
    np.testing.assert_equal(q[t <= 30 * MIN], quantile(t, p)[t <= 30 * MIN])


def test_direction_vote_cannot_initiate_low_strength():
    s = np.array([0, 0, 1, 1])
    t = np.array([0, 1, 0, 1]) * MIN
    p = dict(
        split=np.array(
            [[0.2, 0.4, 0.4], [0.33, 0.4, 0.27], [0.33, 0.4, 0.27], [0.3, 0.4, 0.3]]
        ),
        V97_RD=np.tile([0.0, 0.0, 1.0], (4, 1)),
    )
    old = dict(V97_RD=np.ones(4))
    z, _ = secondary(s, t, p, old, np.zeros(4, dtype=bool))
    np.testing.assert_equal(z["guard_side"], [1, 1, 0, 0])
    p["V97_RD"] = p["V97_RD"][:, ::-1]
    z, _ = secondary(s, t, p, old, np.zeros(4, dtype=bool))
    np.testing.assert_equal(z["guard_side"], [-1, -1, 0, 0])
