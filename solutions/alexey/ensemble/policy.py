"""Combine frozen 1m decision scores. Neither output is a calibrated probability."""
from itertools import product
import numpy as np
from adaptive.policy import adjacent, shifts, hysteresis
from src.models.core import choose


def components(data, policy):
    a, b = data["a"], data["b"]
    adj = adjacent(data["s"], data["t"])
    enter, hold = policy["enter"], policy["hold"]
    fixed = hysteresis(b, adj, enter, hold)
    offset = shifts(fixed, data["y"], adj)
    auto = hysteresis(b, adj, np.round(enter+offset, 2), np.round(hold+offset, 2))
    current = choose(a, policy["weight"])
    return adj, offset, current, auto


def votes(a, b):
    # A conflict never triggers a directional call.
    agreement = np.where(a == b, a, 0)
    union = np.where(a == 0, b, np.where((b == 0) | (a == b), a, 0))
    return {"agree": agreement, "either": union}


def blend(a, b, offset, policy, share, bias, release):
    """share weights the adaptive model. Reduced score threshold when holding."""
    u = policy["weight"] * a[:, [0, 2]]
    base = u / np.maximum(u + a[:, 1:2], 1e-15)
    score = (1-share)*base + share*b[:, [0, 2]]
    enter = (1-share)*.5 + share*(policy["enter"]+offset) + bias
    return np.column_stack((score[:, 0], np.zeros(len(a)), score[:, 1])), enter, enter-release


def combine(data, adj, offset, policy, params):
    score, enter, hold = blend(data["a"], data["b"], offset, policy, **params)
    return hysteresis(score, adj, enter, hold)


def grid():
    for share,bias,release in product((.25,.5,.75),(-.10,-.05,0.,.05),(0.,.075,.15)):
        yield dict(share=share, bias=bias, release=release)
