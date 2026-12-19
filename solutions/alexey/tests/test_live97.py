import numpy as np
import pytest
import json
from src.common import MIN,COLS
from regime3.policy import ADD
from live97.score import simulate,labels,quality,summary,MAIN,EXTRA
from live97.engine import parse,window,db_open,ingest
from live97.state import freeze
from live97.serve import csvdata,DOWNLOADS

T=1797599820000


def packet():
    ts=T-63*MIN
    return dict(contractVersion='model-window-64x6-v1',timeframe='1m',lookbackSteps=64,
          featureColumns=COLS,generatedAt='2026-12-18T13:18:51.499Z',items=[
          dict(symbol='S',state='READY',reason=None,windowStartTimestamp=ts,windowEndTimestamp=T,
          pointsCollected=64,expectedPoints=64,features=[[2,10,11,9,10,1] for _ in range(64)],
          rdProvenance=[dict(availableAt=ts+(i+1)*MIN+500,rdVersion='rd-minute-close-v1',
                             observationMode='observed') for i in range(64)])])


def test_live_contract():
    b=parse(packet())
    w,p=window(b,b.items[0])
    assert b.generatedAt==1797599931499 and w.timestamps[-1]==T
    assert len(p)==len(w.features)==64
    b.items[0]['rdProvenance'][-1]['availableAt']=b.generatedAt+1
    with pytest.raises(ValueError):window(b,b.items[0])
    b.items[0].pop('rdProvenance')
    with pytest.raises(ValueError):window(b,b.items[0])
    with pytest.raises(ValueError):parse(dict(packet(),generatedAt='2026-12-18T13:18:51'))


def test_repeated_and_revised(tmp_path):
    class Bank:
        def predict(self,a):
            assert len(a)==64
            return {'signal':1}
    db=db_open(tmp_path)
    for i in range(3):
        q=packet()
        if i==2:q['items'][0]['features'][0][0]=34.
        p=tmp_path/(str(1797599931300+i)+'.json')
        p.write_text(json.dumps(q))
        ingest(db,Bank(),p)
    assert db.execute('select count(*) from forecasts').fetchone()==(1,)
    assert db.execute('select count(*),max(rd) from bars').fetchone()==(64,2.)
    assert 'revised' in db.execute('select errors from packets order by seen desc').fetchone()[0]
    db.close()


def book(n):
    return {'S':{T+j*MIN:[T+j*MIN,1,100+j,110,90,100+j,50] for j in range(n)}}


@pytest.mark.parametrize('side',[-1,1])
def test_execution(side):
    signals=[('S',T,T+90000,side),('S',T+MIN,T+2*MIN,-side)]
    pending=simulate(signals,book(2))
    assert len(pending)==1 and pending[0]['status']=='pending'
    assert simulate(signals,book(12))[0]['status']=='open'
    closed=simulate(signals,book(13))
    assert len(closed)==1 and closed[0]['status']=='closed'
    assert closed[0]['entry']==102 and closed[0]['exit']==112
    assert closed[0]['net']==pytest.approx(side*100*(112/102-1)-.08*(1+112/102))
    assert len(csvdata(pending+closed).splitlines())==3


def test_bad_fills():
    signals=[('S',T,T+90000,1)]
    a=book(14)
    a['S'][T+12*MIN][-1]=0
    assert simulate(signals,a)[0]['status']=='unpriced'
    a['S'][T+2*MIN][-1]=0
    assert simulate(signals,a)==[]
    assert simulate([('S',T,T+2*MIN,1)],book(20))==[]


def test_targets_require_actual_horizon():
    ts=T+MIN*np.arange(74)
    raw=np.column_stack([ts,np.ones(74),*[np.arange(100,174)]*4,np.ones(74)])
    assert np.isnan(labels(raw[:-1],1,0)[0]['main'][63])
    assert labels(raw,1,0)[0]['main'][63]==1
    assert np.isnan(labels(np.delete(raw,65,axis=0),1,0)[0]['main'][63])
    assert not labels(raw,5,0)[0]
    assert len(set(MAIN+EXTRA+list(ADD)))==48


def test_old_signal_is_immutable(tmp_path):
    s=np.array(['S'])
    t=np.array([T])
    d={'k':np.array([1])}
    freeze(tmp_path,s,t,d,np.array([True]))
    d['k'][0]=-1
    freeze(tmp_path,s,t,d,np.array([True]))
    assert d['k'][0]==1


def test_quality_no_future():
    t=np.repeat(T+np.arange(35)*MIN,30)
    a=np.ones(len(t),dtype='int8')
    y=-a
    mask,_=quality(t,y,a,-a,t+MIN,t+11*MIN)
    assert not mask[t<T+26*MIN].any() and mask[-1]
    mask,_=quality(t,y,a,-a,t+MIN,t+12*MIN)
    assert not mask.any()
    assert summary(np.full(len(a),np.nan),a,a,t,1)['f1'] is None


def test_csv_routes_cover_each_cohort():
    assert DOWNLOADS == {
        '/latency-models.csv','/latency-trades.csv','/latency_fixed-models.csv','/latency_fixed-trades.csv',
        '/models.csv','/trades.csv','/paired-models.csv','/paired-trades.csv',
        '/trade-models.csv','/trade-trades.csv','/cost-models.csv','/cost-trades.csv','/joint-models.csv','/joint-trades.csv','/fusion-models.csv','/fusion-trades.csv',
    }
