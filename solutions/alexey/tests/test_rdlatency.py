import numpy as np
import pytest
from src.common import MIN, digest, write
from live97.score import labels, MAIN
from live97.state import latency_signals
from live97.serve import snapshot_table, PROGRESS
from regime3.policy import ADD
from rdlatency.model import BASES, ALL, SPLIT, augment, delay_ms, predict, load, features
from rdlatency.fit import train
from rdlatency.data import truth
from rdlatency.replay import matched, compare

T = SPLIT + 20*MIN


def point():
    return dict(observationMode='observed', rdVersion='rd-minute-close-v1',
                receivedAt=T+MIN+1000, computedAt=T+MIN+1950,
                availableAt=T+MIN+6000,featureWindowReadyAt=T+MIN+7000)


def probabilities():
    return {k:[.1,.7,.2] for group in BASES.values() for k in group}


def examples():
    return [dict(sym='S', t=SPLIT-(100-i)*MIN, seen=SPLIT-(99-i)*MIN, ms=i*40,
                 record=probabilities(), y=(i%3-1,(i+1)%3-1)) for i in range(60)]


@pytest.fixture(scope='module')
def model():
    return train(examples())


def test_calculation_is_not_candle_delay_or_request_time():
    p=point()
    assert delay_ms(p,T,T+MIN+10000)==950
    p['availableAt']+=4000
    assert delay_ms(p,T,T+MIN+12000)==950
    p['receivedAt']=p['computedAt']
    assert delay_ms(p,T,T+MIN+12000)==0


@pytest.mark.parametrize('bad',[dict(receivedAt=None), dict(computedAt=None),
    dict(computedAt=T+MIN+10),dict(receivedAt=True),dict(availableAt=T+MIN+1800),
    dict(featureWindowReadyAt=T+MIN+12000),dict(observationMode='estimated'),
    dict(rdVersion='unverified'),dict(receivedAt=0),dict(computedAt=T+MIN+10001)])
def test_bad_provenance_never_becomes_zero(bad,model):
    r=probabilities()
    augment(model,r,{**point(),**bad},T,T+MIN+10000)
    assert r==probabilities()


def test_training_rejects_late_rows_or_unconfirmed_label():
    for mutation in [dict(seen=SPLIT),dict(t=SPLIT-10*MIN),dict(y=None)]:
        rows=examples()
        rows[-1].update(mutation)
        with pytest.raises(ValueError):
            train(rows)


def test_control_and_candidate_have_one_feature_difference(model):
    a=probabilities()
    for k in BASES['fixed']:
        assert len(features(a[k], 500, True))==3
        assert np.array_equal(features(a[k],500,True)[:2],features(a[k],1300,False))
    for k in ALL:
        if k.endswith('_0'):
            assert predict(model,a,100)[k]==predict(model,a,20000)[k]
        assert len(model['models'][k]['mean'])==2+int(k[-1])
    assert predict(model,a,None)=={}
    assert model==train(examples())


def test_frozen_hash_and_unknown_schema(tmp_path,model):
    assert load(tmp_path) is None
    path=tmp_path/'work/rd-latency/release.json'
    write(path,model)
    path.with_suffix('.sha256').write_text(digest(path))
    assert load(tmp_path)==model
    path.write_text('{}')
    with pytest.raises(ValueError):
        load(tmp_path)


def test_dashboard_only_real_predictions_on_identical_keys(model):
    r=probabilities()
    augment(model,r,point(),T,T+MIN+8500)
    late=dict(r)
    incomplete=dict(r);del incomplete[ALL[-1]]
    missing_model=dict(r)
    pred={k:np.ones(5) for k in list(ADD)+MAIN}
    pred['anna'][4]=np.nan
    mask=latency_signals([r,{},late,incomplete,missing_model],pred,np.array([1,1,0,1,1],bool))
    np.testing.assert_array_equal(mask,[1,0,0,0,0])
    for key in ALL:
        assert np.isfinite(pred[key][0])
        assert np.isnan(pred[key][1:]).all()
    assert snapshot_table('latency')!=snapshot_table('latency_fixed')
    assert PROGRESS['/latency_fixed-progress.csv']=='latency_fixed'


def test_maturity_excludes_future_and_gaps():
    a=np.array([[T+i*MIN,1.,100.,103.,99.,100.+int(i>=64),1.,0,(T+(i+1)*MIN)+100] for i in range(76)])
    bars={'S':{int(r[0]):r for r in a}}
    assert not truth(bars,'S',{},T+74*MIN)
    q=truth(bars,'S',{},T+74*MIN+101)
    assert len(q)==1 and q[T+63*MIN][1]==1
    lab,end=labels(a,1,0)
    assert lab['fixed'][63]==1 and np.isnan(lab['fixed'][-10:]).all()
    del bars['S'][T+65*MIN]
    assert not truth(bars,'S',{},T+76*MIN+101)


def test_replay_does_not_replace_published_classes(model):
    r=probabilities(); augment(model,r,point(),T,T+MIN+8300)
    sample=dict(ms=950,record=r,saved={k:0 for k in list(ADD)+MAIN})
    assert len(matched([sample],model))==1
    r[ALL[0]]=99
    with pytest.raises(ValueError):
        matched([sample],model)


def test_same_trading_costs_and_clock():
    keys=list(ADD)+MAIN+list(ALL)
    sample=[dict(t=T+i*MIN,done=T+(i+1)*MIN+10,sym='S',ms=10,y=(1,1),
                 p={k:1 for k in keys}) for i in range(2)]
    bars={'S':{T+i*MIN:[T+i*MIN,0,100+i,100+i,100+i,100+i,1] for i in range(14)}}
    for r in compare(sample,bars):
        if r['model']=='neutral':
            assert not r['closed']
            continue
        assert r['closed']==1
        assert r['net']==pytest.approx(100*(112/102-1)-.08*(1+112/102))
