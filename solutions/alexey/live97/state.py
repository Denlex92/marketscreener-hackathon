"""Deterministic, local paper ledger from first observations. Only live forecasts are scored."""
import time,sqlite3,json
from pathlib import Path
import numpy as np
from src.common import MIN,read
from rdlatency.model import ALL as DELAY_KEYS, COHORTS, VERSION, names as delay_names
from .score import MAIN,EXTRA,TF,labels,strategies,simulate,summary
from regime3.policy import ADD,FUSION,BACKUP,live_signals
from trade3.live import LiveAlternatives
from trade3.policy import KINDS,KEYS,prefix
from economic.policy import CHILDREN,PARENTS,live_filter


def plain(obj):
    if isinstance(obj,np.generic):return obj.item()
    raise TypeError(type(obj).__name__)


def freeze(home,s,t,pred,live,adapt=None):
    """Preserve the actual published classes across rolling-history refreshes."""
    db=sqlite3.connect(home/'signals.sqlite')
    db.execute('create table if not exists signals(sym text,t integer,output text,primary key(sym,t))')
    first=int(t.min())
    saved={(a,b):json.loads(c) for a,b,c in db.execute('select sym,t,output from signals where t>=?',(first,))}
    if adapt is not None:adapt(saved)
    inserts=[]
    for i in np.flatnonzero(live):
        key=(str(s[i]),int(t[i]))
        if key in saved:
            for k,value in saved[key].items():
                pred[k][i]=value
        else:
            inserts.append((*key,json.dumps({k:int(v[i]) for k,v in pred.items() if np.isfinite(v[i])})))
    with db:
        db.executemany('insert or ignore into signals values(?,?,?)',inserts)
    db.close()


def latency_signals(records, pred, timely):
    """Use only the engine's immutable predictions. No retrospective inference."""
    issued = np.array([r.get('rd_compute_version')==VERSION and
                       type(r.get('rd_compute_ms')) is int and r['rd_compute_ms']>=0 and
                       all(r.get(k) in (-1,0,1) for k in DELAY_KEYS) for r in records],dtype=bool)
    common = issued & timely
    for key in (*ADD,*MAIN):
        common &= np.isfinite(pred[key])
    for key in DELAY_KEYS:
        pred[key] = np.array([r[key] if ok else np.nan for r,ok in zip(records,common)])
    return common


def build(root):
    home=root/'work/live97'
    rules=read(root/'outputs/Team97/locked.json')
    ticks=read(root/'work/adaptive-1m/artifacts/adaptive-model.json')['tick']
    with sqlite3.connect((home/'stream.sqlite').as_uri()+'?mode=ro',uri=True) as db:
        db.execute('begin')
        high=db.execute('select max(seen) from packets').fetchone()[0]
        if not high:return {}
        lo=high-7*86400000
        raw=db.execute('select sym,t,rd,o,h,l,c,v,available,seen from bars where seen>=? order by sym,t',(lo-12*3600000,)).fetchall()
        packet=db.execute('select * from packets order by seen desc limit 1').fetchone()
        rows=db.execute('select sym,t,seen,generated,done,output from forecasts where seen>=? order by sym,t',(lo,)).fetchall()
        total=db.execute('select count(*) from packets').fetchone()[0]
    db.close()
    bars={}
    for sym,*row in raw:bars.setdefault(sym,{})[row[0]]=row
    result=dict(asof=high,packets=total,items=packet[2],errors=json.loads(packet[3]),bars=len(raw),
                updated=int(time.time()*1000),models=[],market=[],series={},trades={},history={})
    if not rows:return result
    groups={}
    for row in rows:groups.setdefault(row[0],[]).append(row)
    samples=[]
    warm={k:0 for k in TF}
    for sym,items in groups.items():
        a=np.array(list(bars[sym].values()))
        targets={}
        for tf,n in [('1m',1),*TF.items()]:
            lab,end=labels(a,n,ticks.get(sym,0))
            if n>1 and len(end):
                last=np.flatnonzero(np.diff(end)!=n*MIN)
                warm[tf]=max(warm[tf],min(64,len(end)-(last[-1]+1 if len(last) else 0)))
            for key,values in lab.items():
                k=key if n==1 else key+'-'+tf
                targets[k]=dict(zip(end,values))
        for _,t,seen,gen,done,payload in items:
            if t not in bars[sym]:continue
            outcome_seen=max((bars[sym].get(t+h*MIN,[10**15])[-1] for h in range(1,11)))
            result_at=gen+max(0,done-seen)+1500
            samples.append((sym,t,seen,gen,result_at,json.loads(payload),
                   {k:v.get(t,np.nan) for k,v in targets.items()},outcome_seen))
        result['series'][sym]=[[int(v[0]),v[5],v[1]] for v in list(bars[sym].values())[-180:]]
    s,t,seen,gen,done=[np.array([v[j] for v in samples]) for j in range(5)]
    records=[v[5] for v in samples]
    avail=np.array([v[7] for v in samples])
    live=done<t+2*MIN
    y=np.array([v[6].get('main',np.nan) for v in samples])
    age=(gen-t-MIN)/MIN
    pred,guard,wait,back=strategies(records,s,t,y,seen,np.where(live,avail,10**15),rules,age)
    def adapt(saved):
        result['adaptation']=live_signals(pred,records,s,t,y,seen,avail,live,saved)
        alternatives=LiveAlternatives(pred,s)
        result['economy']=live_filter(pred,s,t,bars,seen,live,saved,high,alternatives)
        result['alternatives']=alternatives.meta
    freeze(home,s,t,pred,live,adapt)
    result.update(warm=warm,reserve=bool(guard[0]),support=int(guard[1]),gain=float(guard[2]),
                  windows=len(t),timely=int(live.sum()),late=int((~live).sum()),matured=int((live&np.isfinite(y)).sum()))
    latency_live=latency_signals(records,pred,live)
    fixed=np.array([v[6].get('fixed',np.nan) for v in samples])
    current=np.flatnonzero(seen==high)
    for j in current:
        b=bars[s[j]][t[j]]
        result['market'].append(dict(sym=s[j],t=t[j],price=b[5],rd=b[1],compute=records[j].get('rd_compute_ms'),lag=b[7]-t[j]-MIN,
            age=gen[j]-t[j]-MIN,route='reserve' if back[j] else 'wait' if wait[j] else 'main',
            change=b[5]/bars[s[j]][t[j]-MIN][5]-1))
    result['market'].sort(key=lambda row:row['sym'])
    cutoff=int((home/'paper.start').read_text())
    timely=live.copy()
    for cohort in ('','paired','joint','fusion','cost','trade',*COHORTS):
        paired=bool(cohort)
        live=timely & np.isfinite(pred['anna']) if paired else timely
        if cohort in ('joint','fusion','cost','trade'):live=live & np.isfinite(pred['dynamic'])
        if cohort in ('fusion','cost','trade'):live=live & np.isfinite(pred[FUSION]) & np.isfinite(pred[BACKUP])
        if cohort in ('cost','trade'):
            for key in CHILDREN:
                live &= np.isfinite(pred[key])
        if cohort=='trade':
            for key in KEYS:
                live &= np.isfinite(pred[key])
        with_delay = cohort in COHORTS
        if with_delay:
            live=latency_live
        truth_main=fixed if cohort=='latency_fixed' else y
        view=result
        if paired:
            view=result[cohort]=dict(models=[],history={},trades={},timely=int(live.sum()),
                matured=int((live&np.isfinite(truth_main)).sum()),start=int(seen[live].min()) if live.any() else None)
        order=list(ADD)+MAIN+EXTRA
        if with_delay:
            order=delay_names(COHORTS[cohort])+list(ADD)+MAIN
            view['delayMeta']=dict(version=VERSION, target=COHORTS[cohort],
                current=sum(bool(live[j]) for j in current),
                count=len(current), sample=int(np.count_nonzero(live)))

        if cohort=='cost':
            order=[key for pair in zip(PARENTS,CHILDREN) for key in pair]+EXTRA
        if cohort=='trade':
            order=[prefix(kind,k) for k in PARENTS for kind in KINDS]+EXTRA
        for name in order:
            z=pred[name]
            tf=name.split('-')[-1] if '-' in name else '1m'
            n=TF.get(tf,1)
            if with_delay or name in MAIN or name in ADD or name in CHILDREN or name in KEYS:
                group='main'
                truth=truth_main
            else:
                group='higher' if n>1 else 'decision' if name=='decision' else 'turn'
                key={'turn_clean':'turn','anna_turn':'stack_turn'}.get(name,name)
                truth=np.array([v[6].get(key,np.nan) for v in samples])
            if paired and group=='turn':
                truth=np.array([v[6].get('stack_turn',np.nan) for v in samples])
            if cohort=='paired' and name in ADD:continue
            if cohort=='joint' and name in (FUSION,BACKUP):continue
            stats=summary(truth[live],z[live],s[live],t[live],n)
            allowed=live&(seen>=cutoff)&np.isfinite(z)
            if group=='turn':
                allowed &= np.isfinite(pred['anna_turn'])
            trades=zip(s[allowed],t[allowed],done[allowed],z[allowed])
            if name.startswith('scaled_'):
                trades=zip(s[allowed],t[allowed],done[allowed],z[allowed],pred['cash_'+name[7:]][allowed])
            deals=simulate(trades,bars) if group in ('main','decision','turn') else []
            closed=sorted((f for f in deals if f['status']=='closed'),key=lambda f:f['end'])
            equity=[0.]
            for f in closed:equity.append(equity[-1]+f['net'])
            view['trades'][name]=sorted(deals,key=lambda f:f['signal'],reverse=True)
            positions=[f for f in deals if f['status']=='open']
            unreal=sum(f['size']*f['side']*(bars[f['symbol']][max(bars[f['symbol']])][5]/f['entry']-1) for f in positions)
            view['models'].append(dict(name=name,group=group,tf=tf,**stats,closed=len(closed),
                  wins=sum(f['net']>0 for f in closed),total_size=sum(f['size'] for f in closed),opened=len(positions),floating=unreal,
                  orders=sum(f['status']=='pending' for f in deals),unpriced=sum(f['status']=='unpriced' for f in deals),
                  net=equity[-1],fees=sum(f['cost'] for f in closed),curve=equity[-150:],
                  signals={s[j]:int(z[j]) for j in current if (not with_delay or live[j]) and np.isfinite(z[j])}))
            indices=np.flatnonzero(live&np.isfinite(z))
            indices=indices[np.argsort(t[indices],kind='stable')][-80:][::-1]
            view['history'][name]=[[s[j],t[j],int(z[j]),int(truth[j]) if np.isfinite(truth[j]) else None] for j in indices]
    return json.loads(json.dumps(result,default=plain,allow_nan=False))
