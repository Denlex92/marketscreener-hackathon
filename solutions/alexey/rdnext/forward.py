"""One-shot update from completed daily archive snapshots. Never send live signals."""
import argparse
import datetime as dt
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from src.common import digest,read,write
from adaptive.policy import adjacent,hysteresis
from team97.evaluate import RULES,metrics
from src.models.core import scores
from .windows import build


def dates(raw,today):
    selected=[]
    for p in sorted(raw.glob('2026-12-??'))+sorted(raw.glob('202[7-9]-??-??')):
        if '2026-12-17'<=p.name<today and any(p.glob('*.csv')):
            selected.append(p.name)
    return selected


def next_day(day):
    return str(dt.date.fromisoformat(day)+dt.timedelta(days=1))


def choose(p,y,adj):
    def predict(e,h):
        return hysteresis(p,adj,e,h) if e else p.argmax(1).astype('int8')-1
    return max(RULES,key=lambda r:scores(y,predict(*r))['macro_f1'])


def process(raw,lab,meta,out):
    out.mkdir(exist_ok=True,parents=True)
    days=dates(raw,str(dt.datetime.now(dt.timezone.utc).date()))
    status=out/'status.json'
    if len(days)<3:
        write(status,dict(state='WAIT_TRAIN',available=days,minimum_days=3,minimum_windows=10000))
        return
    keep=read(lab/'columns.json')['keep']
    ticks=read(meta)['tick']
    def fetch(day):
        path=out/(day+'.npz')
        signature={p.name:digest(p) for p in sorted((raw/day).glob('*.csv'))}
        record=path.with_suffix('.json')
        if record.exists() and read(record)!=signature:
            raise ValueError('Archive changed. Use a fresh run directory.')
        if not path.exists():
            build(raw,day,next_day(day),ticks,path)
            write(record,signature)
        with np.load(path) as a:
            return a['x'][:,keep],a['y'],a['s'],a['t']
    xs,ys=[],[]
    for i,day in enumerate(days,1):
        x,y,_,_=fetch(day)
        xs.append(x)
        ys.append(y)
        if i>=3 and sum(map(len,ys))>=10000:
            break
    n=sum(map(len,ys))
    if n<10000:
        write(status,dict(state='WAIT_TRAIN',available=days,eligible=n))
        return
    path=out/'model.joblib'
    fit_info=out/'model.json'
    if not fit_info.exists():
        model=HGB(max_iter=60,max_leaf_nodes=7,min_samples_leaf=30,early_stopping=False,
                  class_weight='balanced',random_state=1,l2_regularization=1)
        model.fit(np.concatenate(xs),np.concatenate(ys))
        joblib.dump(model,path,compress=3)
        write(fit_info,dict(dates=days[:i],n=n,sha256=digest(path)))
    info=read(fit_info)
    if info['dates']!=days[:i] or info['sha256']!=digest(path):
        raise ValueError('Training lock mismatch')
    model=joblib.load(path)
    if len(days)==i:
        write(status,dict(state='WAIT_VALIDATION',**info))
        return
    v,labels,s,t=fetch(days[i])
    lock=out/'policy.json'
    if not lock.exists():
        e,h=choose(model.predict_proba(v),labels,adjacent(s,t))
        write(lock,dict(validation=days[i],enter=e,hold=h,sha256=digest(path)))
    rule=read(lock)
    if rule['validation']!=days[i] or rule['sha256']!=digest(path):
        raise ValueError('Validation lock mismatch')
    if len(days)==i+1:
        write(status,dict(state='WAIT_TEST',**rule))
        return
    test=days[i+1]
    result=out/'test.json'
    if result.exists() and read(result)['day']!=test:
        raise ValueError('Test already committed')
    z,y,s,t=fetch(test)
    p=model.predict_proba(z)
    pred=hysteresis(p,adjacent(s,t),rule['enter'],rule['hold']) if rule['enter'] else p.argmax(1).astype('int8')-1
    m=metrics(y,pred,s,t)
    if not np.isfinite(m['error_rate']):
        m['error_rate']=None
    write(result,dict(day=test,policy=rule,metrics=m))
    write(status,dict(state='COMPLETE',test=test))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for arg in ('raw','lab','meta','out'):
        cli.add_argument(arg,type=Path)
    process(**vars(cli.parse_args()))
