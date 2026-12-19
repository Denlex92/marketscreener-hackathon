"""Audit forecasts, common masks and paper trades against the dashboard at one cutoff."""
import csv
from pathlib import Path
import sys
import numpy as np
from src.common import read, write
from .model import ALL, BASES, VERSION, COHORTS, load, names
from .data import rows
from .replay import matched, compare


def profile(data, model):
    feature = model['models']['delay_fixed_0_1']
    ms = np.array([v['ms'] for v in data])
    z = (np.log1p(ms/1000)-feature['mean'][-1])/feature['scale'][-1]
    result = dict(n=len(data), clipped=int((np.abs(z)>3).sum()),
                  low=int((z < -3).sum()),high=int((z > 3).sum()),
                  min_ms=int(ms.min()),median_ms=float(np.median(ms)),max_ms=int(ms.max()))
    for key in ALL:
        p = np.array([v['p'][key] for v in data])
        result[key] = dict(down=int((p==-1).sum()), up=int((p==1).sum()),neutral=int((p==0).sum()))
    return result


def compare_live(live, data, bars):
    for cohort,target in COHORTS.items():
        view=live[cohort]
        assert len(data)==view["timely"]
        for m in view['models']:
            if m['name'] in names(target):
                scores={ (r['sym'],r['t']):r['p'][m['name']] for r in data }
                for sym,t,z,_ in view['history'][m['name']]:
                    assert scores[sym,t]==z
    if not any(r['y'] is not None for r in data):
        return []
    checks = compare(data,bars)
    for cohort,target in COHORTS.items():
        table={r['model']:r for r in checks if r['target']==target}
        for m in live[cohort]['models']:
            v=table[m['name']]
            for left,right in [('n','n'),('falseCount','false'),('events','events'),('missed','missed'),
                               ('wins','wins'),('closed','closed')]:
                assert m[left]==v[right], (cohort,m['name'],left,m[left],v[right])
            assert abs(m['net']-v['net']) < 1e-8
            assert abs(m['f1']-v['macro_f1']) < 1e-8
    return checks


def audit(root):
    home=root/'work/live97'
    out=root/'outputs/RD-latency'
    state=read(home/'latest.json')
    model=load(root)
    recorded,bars=rows(root,False,state['asof'])
    first=state['latency_fixed']['start']
    if not first:
        raise ValueError('Waiting for first timely latency prediction')
    offline=matched([r for r in recorded if r['seen']<first],model)
    active=matched([r for r in recorded if r['record'].get('rd_compute_version')==VERSION],model)
    checks=compare_live(state,active,bars)
    result=dict(asof=state['asof'],start=first,n=state['latency_fixed']['matured'],
                active=profile(active,model),replay=profile(offline,model),
                instruments=len({v['sym'] for v in active}),verified_minutes=len({v['t'] for v in active if v['y'] is not None}),
                predictions={k:[{x:y for x,y in m.items() if x not in (
                    'curve','signals','trend','flipTrend','missTrend')} for m in state[k]['models']] for k in COHORTS})
    write(out/'live.json',result)
    for name in ('live', 'delay_by_instrument'):
        table = checks if name=='live' else [
            dict(period=part,symbol=sym,**{k:v for k,v in profile([r for r in a if r['sym']==sym],model).items()
                                           if k not in ALL})
            for part,a in [('replay',offline),('live',active)] for sym in sorted({v['sym'] for v in a})]
        if not table:
            continue
        with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(table[0]),delimiter=';')
            writer.writeheader()
            writer.writerows(table)
    print('Matured:',result['n'],'Verified model/target pairs:',len(checks))
    for k in ('replay','active'):
        print(k,result[k]['n'],result[k]['low'],result[k]['high'])
        for key in ALL:
            print(key,result[k][key])


if __name__=='__main__':
    audit(Path(sys.argv[1]))
