"""Independent reconstruction, not Vladimir's notebook. Inputs end at t."""
import numpy as np
from src.features.builder import NAMES, build
from numpy.lib.stride_tricks import sliding_window_view

EXTRA = """log1 log3 log5 log10 log20 log63 z5 z10 z20 z63 sigma63 sigma_ratio
slope20 r2_20 slope64 r2_64 ema10_z ema10_30_z loc20 range20 loc64 range64
span10 body_z up10 down10 up63 down63 rsi14 zero64 zero10 flat64 vol_ratio_log
signed_vol10 tick_window_log rd_asinh rd_asinh_mean rd_asinh_d1 rd_asinh_d10
rd_asinh_z rd_asinh_slope20 time_sin time_cos
rd_delta15 rd_delta63 ema10_gap ema10_30_gap wick_up wick_down
volume_log_ratio30 close_vwap20""".split()
ALL = NAMES + EXTRA


def indices(size, rd):
    return [i for i, name in enumerate(ALL[:size]) if rd or not name.startswith("rd")]


def features(a, i):
    base = build(a[:, 1:])[i-63]
    w = sliding_window_view(a[:, 1:], 64, axis=0)[i-63]
    d, o, h, l, c, v = w.transpose(1, 0, 2)
    p = np.log(c)
    last = p[:, -1]
    r = np.diff(p, axis=1)
    sd = r.std(1, ddof=1)
    den = sd.clip(1e-6)
    ret = [last-p[:, -k-1] for k in (1, 3, 5, 10, 20, 63)]
    f = ret + [x/den/np.sqrt(k) for x,k in zip(ret[2:], (5,10,20,63))]
    f += [sd, r[:, -10:].std(1, ddof=1)/den]

    def div(x, y, default=0.):
        return np.divide(x, y, out=np.full_like(x, default, dtype=float), where=y>0)

    def trend(x):
        t = np.arange(x.shape[1]) - (x.shape[1]-1)/2
        y = x-x.mean(1, keepdims=True)
        b = (y*t).sum(1)/(t*t).sum()
        return b, div(b*b*(t*t).sum(), (y*y).sum(1))

    for x in (p[:, -20:], p):
        b, fit = trend(x)
        f += [b/den, fit]

    def ema(span):
        alpha = 2/(span+1)
        value = p[:, 0]
        for col in p.T[1:]:
            value = value*(1-alpha)+col*alpha
        return value

    fast = ema(10)
    gap, cross = last-fast, fast-ema(30)
    f += [gap/den, cross/den]
    for k in (20, 64):
        lo = np.log(l[:, -k:].min(1))
        width = np.log(h[:, -k:].max(1))-lo
        f += [div(last-lo, width, .5), width/den]
    f += [np.log(h[:, -10:]/l[:, -10:]).mean(1)/den, (last-np.log(o[:, -1]))/den]
    for x in (r[:, -10:], r):
        f += [(x>0).mean(1), (x<0).mean(1)]
    tail = r[:, -14:]
    vol = v[:, -10:]
    tick = abs(np.diff(c, axis=1))
    tick[tick==0] = np.inf
    step = tick.min(1)
    f += [div(tail.clip(0).sum(1), abs(tail).sum(1), .5),
          (v==0).mean(1), (vol==0).mean(1), (h==l).mean(1),
          np.log(div(vol.mean(1), v.mean(1), 1.)+1e-6),
          div((vol*np.sign(r[:, -10:])).sum(1), vol.sum(1)),
          np.where(np.isfinite(step), np.log(step/c[:, -1]), np.nan)]
    z = np.arcsinh(d)
    m = z.mean(1)
    end = z[:, -1]
    angle = (a[i, 0]//60000%1440)*(2*np.pi/1440)
    f += [end, m, end-z[:, -2], end-z[:, -11],
          div(end-m, z.std(1, ddof=1)).clip(-10,10), trend(z[:, -20:])[0],
          np.sin(angle), np.cos(angle)]
    # Eight additional columns inferred from the report, exact formulae unavailable.
    op, cl = o[:, -1], c[:, -1]
    v20 = v[:, -20:]
    f += [d[:, -1]-d[:, -16], d[:, -1]-d[:, 0], gap, cross,
          (h[:, -1]-np.maximum(op, cl))/cl, (np.minimum(op, cl)-l[:, -1])/cl,
          np.log1p(v[:, -1])-np.log1p(v[:, -30:].mean(1)),
          div(((cl[:,None]-c[:, -20:])*v20).sum(1), (c[:, -20:]*v20).sum(1))]
    assert len(f) == len(EXTRA)
    return np.column_stack([base, *f]).astype('float32')
