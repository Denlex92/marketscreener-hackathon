"""Paired replay, including the full current production-candidate baselines."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from adaptive.data import ms
from adaptive.policy import adjacent,hysteresis
from team97.evaluate import metrics,periods
from rdnext.guard import replay
from src.common import read
from .policy import combine,stack_vote,CFG
from .legacy import baselines


def load(part,lab,d,r,cache,rules):
    if part=='july':
        with np.load(d/'july-pred.npz') as data:
            s,t,y=(data[k] for k in ('s','t','y'))
            methods={k:data[k] for k in ('V97_RD','V97_clean','46_RD','46_clean')}
            expected=data['stack20']
        path=d/'july-stack.npz'
    else:
        with np.load(lab/(part+'.npz')) as file:
            s,t,y=(file[k] for k in ('s','t','y'))
        methods={}
        for tag in ('V97_RD','V97_clean','46_RD','46_clean','97_RD','97_clean'):
            p=np.load(lab/(tag+'-'+part+'.npy'))
            rule=rules[tag]
            methods[tag]=hysteresis(p,adjacent(s,t),rule['enter'],rule['hold'])
        path=r/(part+'.npz')
    with np.load(path) as stack:
        assert np.array_equal(s,stack['s']) and np.array_equal(t,stack['t'])
        methods['stack20']=stack_vote(stack['p'])
    if part=='july':
        assert np.array_equal(expected,methods['stack20'])
    methods.update(baselines(cache,r,part,s,t,y))
    primary,backup=methods['V97_RD'],methods['V97_clean']
    auto,reserve,_=replay(t,y,primary,backup)
    methods['automatic']=auto
    methods['auto35']=replay(t,y,primary,methods['46_clean'])[0]
    adj=adjacent(s,t)
    methods['filter_only'],_=combine(primary,backup,methods['stack20'],adj,False)
    methods['hybrid'],wait=combine(primary,backup,methods['stack20'],adj,reserve)
    assert np.array_equal(methods['hybrid']!=auto,wait)
    np.savez(r/(part+'-replay.npz'),s=s,t=t,y=y,reserve=reserve,wait=wait,**methods)
    return s,t,y,methods,wait,reserve


def bootstrap(s,y,pred):
    _,codes=np.unique(s,return_inverse=True)
    n=codes.max()+1
    w=np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=2000)
    def f(z):
        cm=(w@np.bincount(codes*9+3*(y+1)+z+1,minlength=n*9).reshape(n,9)).reshape(-1,3,3)
        return (2*np.diagonal(cm,axis1=1,axis2=2)/np.maximum(1,cm.sum(1)+cm.sum(2))).mean(1)
    return np.quantile(f(pred['hybrid'])-f(pred['automatic']),[.025,.975])


def effects(y,s,t,old,new):
    a=adjacent(s,t)
    start=np.r_[0,np.flatnonzero(~a|(y[1:]!=y[:-1]))+1]
    event=y[start]!=0
    changed=np.flatnonzero(old!=new)
    hit=lambda p:np.logical_or.reduceat(y==p,start)
    lost=event&hit(old)&~hit(new)
    gained=event&~hit(old)&hit(new)
    false=lambda p:a&(y[1:]==y[:-1])&(p[1:]!=p[:-1])
    before,after=false(old),false(new)
    length=np.diff(np.r_[start,len(y)])
    return dict(waited=len(changed),correct_blocked=int((old[changed]==y[changed]).sum()),
                wrong_blocked=int((old[changed]!=y[changed]).sum()),lost=lost.sum(),
                gained=gained.sum(),lost_single=(lost&(length==1)).sum(),
                false_removed=(before&~after).sum(),false_added=(~before&after).sum())


def evaluate(part,lab,d,r,cache,config,out):
    rules=read(config)
    for k,prefix in [('V97_RD','primary'),('V97_clean','backup')]:
        for op in ('enter','hold'):
            assert rules[k][op]==CFG[prefix+'_'+op]
    s,t,y,pred,wait,reserve=load(part,lab,d,r,cache,rules)
    summary,daily,impact=[],[],[]
    masks=list(periods(part,t,s))
    if part=='dec':
        masks+=[('dec13',t<ms('2026-12-14')),('dec14-16',(t>=ms('2026-12-14'))&(t<ms('2026-12-17')))]
    day=t//86400000
    masks.extend((str(np.datetime64(int(k),'D')),day==k) for k in np.unique(day))
    for label,mask in masks:
        sx,tx,yx=s[mask],t[mask],y[mask]
        z={k:v[mask] for k,v in pred.items()}
        byday=label.startswith('2026-')
        rows=daily if byday else summary
        m={k:metrics(yx,v,sx,tx) for k,v in z.items()}
        for k,v in m.items():
            rows.append(dict(period=label,model=k,**v))
        diff=effects(yx,sx,tx,z['automatic'],z['hybrid'])
        old,new=m['automatic'],m['hybrid']
        assert diff['false_added']-diff['false_removed']==new['false']-old['false']
        assert diff['lost']-diff['gained']==new['missed']-old['missed']
        assert diff['waited']==wait[mask].sum()
        low,high=bootstrap(sx,yx,z) if not byday else (None,None)
        impact.append(dict(period=label,n=len(yx),backup=reserve[mask].mean(),**diff,
            delta_f1=new['macro_f1']-old['macro_f1'],low=low,high=high,
            delta_false=new['false']-old['false'],delta_missed=new['missed']-old['missed'],
            delta_false_1000=new['false_1000']-old['false_1000'],
            delta_miss_pp=(new['miss_rate']-old['miss_rate'])*100))
    for name,rows in [('daily',daily),('summary',summary),('impact',impact)]:
        pd.DataFrame(rows).to_csv(out/(name+'-'+part+'.csv'),index=False,float_format='%.9f')
    print(part,len(t),len(pred),flush=True)


def merge(out):
    for name in ('daily','summary','impact'):
        df=pd.concat(pd.read_csv(out/(name+'-'+p+'.csv')) for p in CFG['periods'])
        if name!='impact':
            df=pd.concat([df,pd.read_csv(out/(name+'-controls.csv'))])
            assert not df.duplicated(['period','model']).any()
            assert (df.groupby('period').model.nunique()==19).all()
        df.to_csv(out/(name+'.csv'),index=False,float_format='%.9f')


if __name__=='__main__':
    part=sys.argv[1]
    if part=='merge':
        merge(Path(sys.argv[2]))
    else:
        evaluate(part,*map(Path,sys.argv[2:]))
