"""Within-day diagnostic. No hour is assumed to be the update timestamp."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from src.common import read
from adaptive.policy import adjacent, hysteresis
from .evaluate import metrics


def main(root,out):
    locked = read(out/'locked.json')
    with np.load(root/'dec.npz') as data:
        s,t,y,x = (data[key] for key in ('s','t','y','x'))
    bins = t//(6*3600000)
    rows = []
    for tag in ('V97_RD','V97_clean','46_RD','46_clean'):
        p = np.load(root/(tag+'-dec.npy'))
        rule = locked[tag]
        z = hysteresis(p,adjacent(s,t),rule['enter'],rule['hold']) if rule['enter'] else p.argmax(1).astype('int8')-1
        for b in np.unique(bins):
            mask = bins==b
            stat = metrics(y[mask],z[mask],s[mask],t[mask])
            rows.append(dict(start_utc=str(pd.Timestamp(int(b)*21600,unit='s',tz='UTC')),
                        model=tag,rd_abs_change_median=np.median(abs(x[mask,12])),
                        rd_abs_change_p95=np.quantile(abs(x[mask,12]),.95),**stat))
    pd.DataFrame(rows).to_csv(out/'december_6h.csv',index=False,float_format='%.9f')


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
