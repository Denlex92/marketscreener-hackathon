"""Paired ticker bootstrap. Keep entire minute sequences together."""
import numpy as np


def bootstrap(y,s,pred,draws=2000):
    names,id = np.unique(s,return_inverse=True)
    rng = np.random.default_rng(42)
    n = len(names)
    weights = rng.multinomial(n,np.full(n,1/n),size=draws)
    f = {}
    for key in ('46_RD','46_clean','V97_RD','V97_clean','97_RD','97_clean','blend_RD','blend_clean'):
        z = pred[key]
        cells = np.bincount(9*id+3*(y+1)+z+1,minlength=n*9).reshape(n,9)
        cm = (weights@cells).reshape(-1,3,3)
        f[key] = (2*np.diagonal(cm,axis1=1,axis2=2)/np.maximum(1,cm.sum(1)+cm.sum(2))).mean(1)
    for a,b in [('V97_RD','46_RD'),('V97_clean','46_clean'),('V97_RD','V97_clean'),
                ('46_RD','46_clean'),('V97_RD','97_RD'),('V97_clean','97_clean'),
                ('V97_RD','blend_RD'),('V97_clean','blend_clean')]:
        diff = f[a]-f[b]
        low,median,high = np.quantile(diff,[.025,.50,.975])
        yield dict(a=a,b=b,tickers=n,draws=draws,low=low,median=median,high=high)
