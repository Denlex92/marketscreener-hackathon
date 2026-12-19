"""Chronological labels, parallel strategies and paper execution. No broker code."""
import numpy as np
from src.common import MIN,read
from src.extended.constants import CONFIG
from src.extended.aggregate import aggregate_arrays,model_series
from src.extended.direction import direction_labels
from src.extended.decision import decision_labels
from src.extended.turn import turn_labels
from adaptive.data import targets
from src.labels.direction import label as fixed_label
from adaptive.policy import adjacent,hysteresis
from ensemble.policy import components,combine
from ensemble.turn_gate import confirm
from hybrid97.policy import stack_vote,combine as hybrid,stale

from team97.evaluate import metrics
from rdnext.guard import Guard
from anna.policy import add_live

SIZE=100.
FEE=.0006
SLIP=.0002
TF={'5m':5,'15m':15,'1h':60}
HIGHER=[k+'-'+tf for tf in TF for k in ('direction','turn')]
PAT=['pat_'+s for s in ('candles','indicators','levels','shapes','all','no_rd_all')]
MAIN=['hybrid','automatic','V97_RD','V97_clean','stack20','filter_only','auto35','46_RD','46_clean',
      '97_RD','97_clean','pilot','shadow17','original','original_clean','auto46','auto46_clean',
      'blend','blend_clean','turn_gate','turn_gate_clean']+PAT+['anna','anna_gate','anna_boundary']
EXTRA=['turn','turn_clean','stack_turn','decision']+HIGHER+['anna_turn']


def labels(a,n,tick):
    ts=a[:,0].astype('int64')
    z=model_series(aggregate_arrays(ts,a[:,1:7],n),n)
    tt,x,seg=z['ts'],z['x'],z['seg']
    end=tt+(n-1)*MIN
    m=len(tt)
    if m<64:
        return {},end
    h,l,c=x[:,2],x[:,3],x[:,4]
    turn=turn_labels(h,l,c,seg,CONFIG['turn_label'])['y']
    out={'turn':np.r_[np.nan,turn[:-1]]}
    if n!=1:
        out['direction']=direction_labels(c,seg,CONFIG['direction_label'])['y']
        return out,end
    y=np.full(m,np.nan)
    i=np.arange(63,m-10)
    i=i[seg[i-63]==seg[i+10]]
    if len(i):
        y[i]=targets(c,i,tick)
    fixed=np.full(m,np.nan)
    if len(i):
        fixed[i]=fixed_label(c[i[:,None]+np.arange(11)])
    out.update(main=y,fixed=fixed,decision=decision_labels(h,l,c,seg,CONFIG['decision_label']))
    # dec20 forecasts the extremum at t, while our turn model forecasts t-1.
    v=np.full(m,np.nan)
    log=np.log(c)
    for ids in np.split(np.arange(m),np.flatnonzero(np.diff(seg))+1):
        if len(ids)<67:continue
        steps=np.diff(np.unique(c[ids[:64]]))
        step=steps.min()/np.median(c[ids[:64]]) if len(steps) else 0
        last=-100
        for j in ids[63:-3]:
            v[j]=0
            if j-last<4:continue
            u=log[j]
            left,right=log[j-3:j],log[j+1:j+4]
            threshold=max(3*step,.65*np.diff(log[j-63:j+1]).std(ddof=1)*np.sqrt(3))
            if u<=min(left) and u<min(right) and min(max(left),max(right))-u>=threshold:v[j]=1
            if u>=max(left) and u>max(right) and u-max(min(left),min(right))>=threshold:v[j]=-1
            if v[j]:last=j
    out['stack_turn']=v
    return out,end


def quality(t,y,primary,backup,seen,available):
    # A mature pair is used only if its final close was actually received by this poll.
    minute=t//MIN
    u,ids=np.unique(minute,return_inverse=True)
    lo=np.full(len(u),np.iinfo(np.int64).max,dtype='int64')
    np.minimum.at(lo,ids,seen)
    ok=np.isfinite(y)
    truth=np.where(ok,y,0).astype(int)
    ok&=available<=lo[np.minimum(len(u)-1,np.searchsorted(u,minute+10))]
    mat=np.array([np.bincount(ids[ok]*9+3*(truth[ok]+1)+p[ok]+1,minlength=len(u)*9)
                  .reshape(-1,3,3) for p in (primary,backup)]).transpose(1,0,2,3)
    monitor=Guard()
    marks=[]
    start=0
    for m in u:
        stop=np.searchsorted(u,m-10,side='right')
        state=monitor.decide(m,zip(u[start:stop],mat[start:stop]))
        marks.append(state)
        start=stop
    return np.array([r[0] for r in marks])[ids],marks[-1]


def strategies(records,s,t,y,seen,available,rules,age):
    def arr(k):return np.array([v[k] for v in records])
    adj=adjacent(s,t)
    pred={k:arr(k).astype('int8') for k in PAT+['turn','turn_clean','decision']}
    for k in HIGHER:
        pred[k]=np.array([v.get(k,np.nan) for v in records])
    for k,r in rules.items():
        pred[k]=hysteresis(arr(k),adj,r['enter'],r['hold'])
    pred['stack20']=stack_vote(arr('stack20'))
    p=arr('stack_turn')
    pred['stack_turn']=np.where((p[:,2]>p[:,0])&(p[:,2]>=.21),1,
                    np.where((p[:,0]>p[:,2])&(p[:,0]>=.21),-1,0)).astype('int8')
    for k in ('pilot','shadow17'):
        pred[k]=hysteresis(arr(k),adj,.65,.55)
    for suffix in ('','_clean'):
        data=dict(a=arr('original'+suffix),b=arr('46_clean' if suffix else 'adaptive'),
                  s=s,t=t,y=np.nan_to_num(y))
        policy=dict(weight=4. if suffix else 3.4,enter=.70,hold=.55)
        _,offset,original,auto=components(data,policy)
        mix=combine(data,adj,offset,policy,dict(share=.75,bias=-.05,release=.15))
        pred['original'+suffix]=original
        pred['auto46'+suffix]=auto
        pred['blend'+suffix]=mix
        pred['turn_gate'+suffix]=confirm(mix,pred['turn'+suffix],adj,'reverse',5,1,5)
    a,b,c=pred['V97_RD'],pred['V97_clean'],pred['46_clean']
    reserve,state=quality(t,y,a,b,seen,available)
    alt,_=quality(t,y,a,c,seen,available)
    pred['automatic']=np.where(reserve|stale(age),b,a)
    pred['auto35']=np.where(alt|stale(age),c,a)
    pred['filter_only']=hybrid(a,b,pred['stack20'],adj,False)[0]
    pred['hybrid'],wait=hybrid(a,b,pred['stack20'],adj,reserve,age)
    add_live(pred,records,s,t)
    return pred,state,wait,reserve|stale(age)


def simulate(signals,bars):
    """Fixed order on next not-yet-open bar, exit ten minutes later. No overlap per ticker."""
    trades=[]
    until={}
    for sym,t,ready,side,*money in signals:
        if not side or ready>=t+2*MIN or t+2*MIN<until.get(sym,0):continue
        amount=float(money[0]) if money else SIZE
        if not (0 < amount <= SIZE):
            raise ValueError('Paper position must be within the simulation budget')
        start=t+2*MIN
        end=start+10*MIN
        bytime=bars[sym]
        first=bytime.get(start)
        deal=dict(symbol=sym,size=amount,signal=int(t),side=int(side),start=int(start),end=int(end),
                  status='pending',entry=None,exit=None,net=None,cost=None)
        if first is None:
            if max(bytime)>=start:continue
        elif first[6]<=0:continue
        else:
            deal.update(status='open',entry=float(first[2]))
            last=bytime.get(end)
            if last is not None and last[6]>0:
                gross=amount*side*(last[2]/first[2]-1)
                cost=amount*(1+last[2]/first[2])*(FEE+SLIP)
                deal.update(status='closed',exit=float(last[2]),net=float(gross-cost),cost=float(cost))
            elif max(bytime)>=end:
                deal['status']='unpriced'
        until[sym]=end if deal['status']=='closed' else float('inf')
        trades.append(deal)
    return trades


def summary(y,z,s,t,n):
    valid=np.isfinite(z)&np.isfinite(y)
    count=int(valid.sum())
    r=dict(n=count,pending=int(np.isfinite(z).sum())-count,f1=None,hit=None,miss=None,
           false=None,wrong=None,events=0,missed=0,falseCount=0)
    if count:
        a,b=y[valid].astype('int8'),z[valid].astype('int8')
        q=metrics(a,b,s[valid],t[valid]//n)
        r.update(f1=q['macro_f1'],hit=(a==b).mean(),miss=q['miss_rate'] if q['events'] else None,
                 events=q['events'],missed=q['missed'],falseCount=q['false'],
                 false=q['false_1000'] if q['pairs'] else None,
                 wrong=q['error_rate'] if q['signals'] else None)
    return r
