"""One immutable prediction per symbol and window, first-observation history."""
import time,sys,sqlite3,json,traceback
from datetime import datetime
from pathlib import Path
import numpy as np
from src.common import MIN,read
from src.service.adapter import DSBatch,normalize
from .collect import atomic,lock
from .models import Bank
from rdlatency.model import augment, load as load_timing

def now():
    return time.time_ns()//1000000


def parse(data):
    src=dict(data)
    stamp=src['generatedAt']
    if isinstance(stamp,str):
        dt=datetime.fromisoformat(stamp)
        if not dt.tzinfo:
            raise ValueError('Naive timestamp')
        src['generatedAt']=round(dt.timestamp()*1000)
    return DSBatch.model_validate(src)


def window(batch,item):
    row=dict(item)
    provenance=row.pop('rdProvenance',None)
    w,skip,_=normalize(batch,row,'live',batch.generatedAt,90000)
    if skip:
        raise ValueError(skip['reason'])
    if not isinstance(provenance,list) or len(provenance)!=64:
        raise ValueError('missing provenance')
    for ts,p in zip(w.timestamps,provenance):
        if not (p.get('observationMode')=='observed' and p.get('rdVersion')=='rd-minute-close-v1'
                and type(p.get('availableAt'))==int and ts+MIN<=p['availableAt']<=batch.generatedAt):
            raise ValueError('unknown RD source')
    return w,provenance


def db_open(home):
    db=sqlite3.connect(home/'stream.sqlite',timeout=20)
    db.executescript('''pragma journal_mode=WAL;
    create table if not exists packets(seen integer primary key,generated integer,items integer,errors text);
    create table if not exists bars(sym text,t integer,rd real,o real,h real,l real,c real,v real,
       available integer,seen integer,primary key(sym,t));
    create table if not exists forecasts(sym text,t integer,seen integer,generated integer,done integer,
       output text,primary key(sym,t));
    ''')
    return db


def ingest(db,bank,path,timing=None):
    seen=int(path.stem)
    batch=parse(read(path))
    gen=batch.generatedAt
    errors=[]
    if abs(gen-seen)>30000:
        raise ValueError('server clock offset exceeds 30s')
    with db:
        for item in batch.items:
            try:
                w,prov=window(batch,item)
            except Exception as exc:
                errors.append(str(exc)[:70])
                continue
            sym,t=w.symbol,w.windowEndTimestamp
            prev=db.execute('select max(t) from forecasts where sym=?',(sym,)).fetchone()[0]
            old={r[0]:r[1:] for r in db.execute('select t,rd,o,h,l,c,v from bars where sym=? and t between ? and ?',
                                              (sym,w.timestamps[0],t))}
            conflict=any(ts in old and old[ts]!=tuple(f) for ts,f in zip(w.timestamps,w.features))
            db.executemany('insert or ignore into bars values(?,?,?,?,?,?,?,?,?,?)',
                     [(sym,ts,*f,p['availableAt'],seen) for ts,f,p in zip(w.timestamps,w.features,prov)])
            if conflict:
                errors.append('revised '+sym)
                continue
            if prev is not None and t<=prev:
                errors.append('duplicate '+sym)
                continue
            if sum(f[-1]==0 for f in w.features)>32:
                errors.append('low volume '+sym)
                continue
            a=np.asarray(db.execute('select t,rd,o,h,l,c,v from bars where sym=? and t between ? and ? order by t',
                                 (sym,t-4000*MIN,t)).fetchall())
            p=bank.predict(a)
            augment(timing, p, prov[-1], t, gen)
            db.execute('insert into forecasts values(?,?,?,?,?,?)',
                       (sym,t,seen,gen,now(),json.dumps(p,allow_nan=False)))
        db.execute('insert into packets values(?,?,?,?)',(seen,gen,len(batch.items),json.dumps(errors)))


def main(root):
    home=root/'work/live97'
    handle=lock(home,'engine')
    (home/'engine.stop').unlink(missing_ok=True)
    bank=Bank(root)
    timing=load_timing(root)
    db=db_open(home)
    done={v[0] for v in db.execute('select seen from packets')}
    while not (home/'engine.stop').exists():
        for path in sorted((home/'raw').glob('[0-9]*.json')):
            if int(path.stem) in done:
                continue
            try:
                ingest(db,bank,path,timing)
                print(now(),path.name,db.execute('select count(*) from forecasts').fetchone()[0],flush=True)
            except Exception as exc:
                traceback.print_exc()
                with db:
                    db.execute('insert or ignore into packets values(?,null,0,?)',
                               (int(path.stem),json.dumps([type(exc).__name__])))
            done.add(int(path.stem))
        atomic(home/'engine.json',dict(at=now(),packets=len(done)))
        time.sleep(2)
    handle.close()


if __name__=='__main__':
    main(Path(sys.argv[1]))
