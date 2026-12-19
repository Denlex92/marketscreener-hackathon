"""OHLCV only. All signed columns reverse under reflection of log prices."""

import numpy as np


def micro(a, idx):
    # a = time, RD, open, high, low, close, volume
    segments = np.r_[0, np.cumsum(np.diff(a[:, 0]) != 60000)]
    if (
        len(idx) == 0
        or idx.min() < 63
        or not np.all(segments[idx] == segments[idx - 63])
    ):
        raise ValueError("64 continuous bars required")
    o, h, l, c = np.log(a[:, 2:6].astype(float)).T
    v = a[:, 6].astype(float)
    next_move = np.diff(c, prepend=c[0])
    span = h - l
    body = c - o
    pos = 2 * c - h - l
    typical = (h + l + c) / 3

    def window(x, n):
        return np.lib.stride_tricks.sliding_window_view(x, n)[idx - n + 1]

    ret = window(next_move, 63)
    sigma = ret.std(1, ddof=1).clip(1e-7)
    last = c[idx]
    tr = window(span, 64)
    tick = np.where(ret != 0, abs(ret), np.inf).min(1)
    tick = np.where(np.isfinite(tick), tick, 0.0)
    # Six directional short-range measures plus multi-horizon distances.
    signed = [
        body[idx] / sigma,
        pos[idx] / sigma,
        pos[idx] / span[idx].clip(1e-9),
        (o[idx] - c[idx - 1]) / sigma,
        ret[:, -1] / sigma,
        ret[:, -2] / sigma,
    ]
    magnitude = [
        sigma,
        tick / sigma,
        tr.mean(1) / sigma,
        (ret == 0).mean(1),
        (tr == 0).mean(1),
        span[idx] / sigma,
        abs(ret).max(1) / sigma,
        (ret[:, 1:] * ret[:, :-1]).mean(1) / sigma**2,
    ]
    base = window(v, 64).mean(1).clip(1e-9)
    magnitude.append(v[idx] / base)
    for n in (3, 10, 30, 63):
        r = ret[:, -n:]
        z = window(typical, n)
        vol = window(v, n)
        avg = (vol * z).sum(1) / vol.sum(1).clip(1e-9)
        top = window(h, n).max(1)
        bottom = window(l, n).min(1)
        signed.extend(
            [
                (last - c[idx - n]) / (sigma * np.sqrt(n)),
                (last - z.mean(1)) / sigma,
                np.where(vol.sum(1) > 0, (last - avg) / sigma, 0),
                (2 * last - top - bottom) / (top - bottom).clip(1e-9),
                (vol * np.sign(r)).sum(1) / vol.sum(1).clip(1e-9),
                window(pos, n).mean(1) / sigma,
            ]
        )
        magnitude.extend(
            [
                np.sqrt((r * r).mean(1)) / sigma,
                tr[:, -n:].mean(1) / sigma,
                vol.mean(1) / base,
                (top - bottom) / (sigma * np.sqrt(n)),
                abs(r.sum(1)) / abs(r).sum(1).clip(1e-9),
            ]
        )
    x = np.column_stack(signed + magnitude).astype("float32")
    if not np.isfinite(x).all():
        raise ValueError("bad candle features")
    assert len(signed) == 30
    return x


def mirror(x):
    out = x.copy()
    out[:, :30] *= -1
    return out
