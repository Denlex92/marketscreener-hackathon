"""Paired direction-state comparisons. Compute predictions before slicing dates."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from adaptive.policy import adjacent, hysteresis
from adaptive.data import ms
from ensemble.policy import components, combine
from ensemble.turn_gate import confirm
from ensemble.check_turn import inputs
from src.models.core import scores
from src.common import write
from .uncertainty import bootstrap
from .fit import PAIRS, name

RULES = [(0.,0.)]+[(i/100,j/100) for i in range(30,86,5) for j in range(20,i+1,5)]
TAGS = [name(*p) for p in PAIRS]+['V97_RD','V97_clean']


def metrics(y,z,s,t):
    adj = adjacent(s,t)
    starts = np.r_[0,np.flatnonzero(~adj | (y[1:]!=y[:-1]))+1]
    event = y[starts]!=0
    missed = event & ~np.logical_or.reduceat(z==y,starts)
    switches = adj & (z[1:]!=z[:-1])
    false = switches & (y[1:]==y[:-1])
    signals = z!=0
    errors = signals & (y!=z)
    res = scores(y,z)
    return dict(n=len(t),symbols=len(np.unique(s)),macro_f1=res['macro_f1'],
        down=res['classes']['SELL_HOLD']['f1'],up=res['classes']['BUY_HOLD']['f1'],
        neutral=res['classes']['NEUTRAL']['f1'],events=event.sum(),missed=missed.sum(),
        miss_rate=missed.sum()/max(event.sum(),1),signals=signals.sum(),errors=errors.sum(),
        error_rate=errors.sum()/signals.sum() if signals.any() else np.nan,
        pairs=adj.sum(),switches=switches.sum(),false=false.sum(),
        false_1000=1000*false.sum()/max(1,adj.sum()))


def periods(part,t,s):
    yield part,np.ones(len(t),bool)
    if part=='dec':
        a,b = ms('2026-12-16'),ms('2026-12-17')
        yield 'dec13-15',t<a
        yield 'dec16+',t>=a
        yield 'dec16',(t>=a)&(t<b)
        yield 'dec17',t>=b
        before = t+10*60000<a
        after = t-63*60000>=b
        common = np.intersect1d(s[before],s[after])
        for k,m in [('before_common',before),('after_common',after)]:
            if len(common):
                yield k,m & np.isin(s,common)


def select(root,out):
    rows,locked = [],{}
    with np.load(root/'validation.npz') as d:
        y,adj = d['y'],adjacent(d['s'],d['t'])
    for tag in ('46_clean','46_RD','97_clean','97_RD','V97_clean','V97_RD'):
        p = np.load(root/(tag+'-validation.npy'))
        grid = []
        for e,h in RULES:
            z = hysteresis(p,adj,e,h) if e else p.argmax(1).astype('int8')-1
            grid.append(dict(model=tag,enter=e,hold=h,f1=scores(y,z)['macro_f1'],
                             switches=int(((np.diff(z)!=0)&adj).sum())))
        locked[tag] = max(grid,key=lambda r:(r['f1'],-r['switches']))
        rows.extend(grid)
        print(locked[tag],flush=True)
    write(out/'locked.json',locked)
    pd.DataFrame(rows).to_csv(out/'validation.csv',index=False)
    return locked


def predictions(root,cache,part,locked):
    policy = dict(weight=3.4,enter=.70,hold=.55)
    params = dict(share=.75,bias=-.05,release=.15)
    d,adj,ens,turn = inputs(cache,cache,dict(policy=policy,params=params),part)
    with np.load(root/(part+'.npz')) as file:
        for key in ('y','f','s','t'):
            assert np.array_equal(d[key],file[key])
        assert np.array_equal(file['names'],np.load(cache/(part+'-names.npy')))
    z = {}
    for tag in TAGS:
        p = np.load(root/(tag+'-'+part+'.npy'))
        assert p.shape==(len(d['y']),3) and np.allclose(p.sum(1),1)
        rule = locked[tag]
        z[tag] = hysteresis(p,adj,rule['enter'],rule['hold']) if rule['enter'] else p.argmax(1).astype('int8')-1
        z[tag+'_same'] = hysteresis(p,adj,.65,.55)
        z[tag+'_single'] = hysteresis(p,adj,.60,.60)
    with np.load(root/(part+'-clean.npz')) as clean:
        for variant in ('RD','clean'):
            if variant=='clean':
                d = dict(d,a=clean['a'],b=np.load(root/('46_clean-'+part+'.npy')))
                policy = dict(policy,weight=float(clean['weight']))
                turn = clean['turn']
            adj,offset,current,auto = components(d,policy)
            blend = combine(d,adj,offset,policy,params)
            if variant=='RD':
                assert np.array_equal(ens,blend)
            z['original_'+variant] = current
            z['auto_'+variant] = auto
            z['blend_'+variant] = blend
            z['gate_'+variant] = confirm(blend,turn,adj,'reverse',5,1,5)
    return d,z


def main(root,cache,out):
    out.mkdir(exist_ok=True,parents=True)
    locked = select(root,out)
    rows,daily,ci = [],[],[]
    for part in ('dec','oct','sep'):
        d,z = predictions(root,cache,part,locked)
        s,t = d['s'],d['t']
        day = t//86400000
        for period,mask in periods(part,t,s):
            basic = {k:v[mask] for k,v in z.items() if not k.endswith(('_single','_same'))}
            ci.extend(dict(period=period,**r) for r in bootstrap(d['y'][mask],s[mask],basic))
            for target,key in [('adaptive','y'),('fixed','f')]:
                y = d[key][mask]
                for tag,pred in z.items():
                    rows.append(dict(period=period,target=target,model=tag,
                                     **metrics(y,pred[mask],s[mask],t[mask])))
        for date in np.unique(day):
            mask = day==date
            for tag,pred in z.items():
                daily.append(dict(date=str(np.datetime64(int(date),'D')),model=tag,
                    **metrics(d['y'][mask],pred[mask],s[mask],t[mask])))
        for filename,table in [('results',rows),('daily',daily),('bootstrap',ci)]:
            pd.DataFrame(table).to_csv(out/(filename+'.csv'),index=False,float_format='%.9f')
        print(part,len(t),flush=True)


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:4]))
