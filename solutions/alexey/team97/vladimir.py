"""Section 15, upstream 584aac180c97f374a40a84ed751ab3cb4ed6fbf2.
Rebuild the 124 columns from 89 shared features, raw RD lags and 14 rolling statistics.
"""
import numpy as np
import pandas as pd
from .features import ALL

BASE = sorted(['body','range']+[f'{p}_{n}' for p in ('return','range','volume') for n in (5,15,30,63)])
LABELS = (['v_'+f for f in BASE]+ALL[11:22]+ALL[81:87]+[ALL[63],ALL[62]]+
          ['rd_delta15','rd_delta63']+ALL[46:89]+ALL[:46])


def base(a,i):
    _,_,o,h,l,c,v = a.T
    r = pd.Series((h-l)/c)
    lv = pd.Series(np.log1p(v))
    cols = dict(body=c[i]/o[i]-1,range=r.to_numpy()[i])
    for n in (5,15,30,63):
        cols[f'return_{n}'] = c[i]/c[i-n]-1
        cols[f'range_{n}'] = r.rolling(n).mean().to_numpy()[i]
        cols[f'volume_{n}'] = (lv-lv.rolling(n).mean()).to_numpy()[i]
    return np.column_stack([cols[k] for k in BASE]).astype('float32')


def matrix(b,x):
    return np.column_stack([b,x[:,11:22],x[:,81:87],x[:,[63,62]],x[:,89:91],x[:,46:89],x[:,:46]])


def unique(x):
    keep = []
    a = x[:10000].T.copy()
    for k in range(x.shape[1]):
        if not any(np.array_equal(a[j],a[k],equal_nan=True) and
                   np.array_equal(x[:,j],x[:,k],equal_nan=True) for j in keep):
            keep.append(k)
    return keep
