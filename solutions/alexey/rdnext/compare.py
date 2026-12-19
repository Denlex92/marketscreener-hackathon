"""Summarise direction, matched delays, fallback, and post-update pilot."""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from adaptive.data import ms
from adaptive.policy import adjacent,hysteresis
from team97.evaluate import metrics,periods
from src.common import read,write,digest
from .lag import model
from .guard import replay


def call(p,adj,r):
    return hysteresis(p,adj,r['enter'],r['hold'])


def basic(data):
    return (data[k] for k in ('s','t','y'))


def report(part,s,t,y,pred):
    rows=[]
    for name,mask in periods(part,t,s):
        for method,z in pred.items():
            rows.append(dict(period=name,model=method,**metrics(y[mask],z[mask],s[mask],t[mask])))
    return rows


def switch(part,s,t,y,pred,out):
    z,back,trace=replay(t,y,pred['V97_RD'],pred['V97_clean'])
    pred['automatic']=z
    rows=report(part,s,t,y,pred)
    for name,mask in periods(part,t,s):
        for r in rows:
            if r['period']==name and r['model']=='automatic':
                r['backup_fraction']=back[mask].mean()
    q=pd.DataFrame(trace,columns=['minute','backup','matured','gain'])
    q['utc']=pd.to_datetime(q.minute,unit='m',utc=True)
    q['transition']=q.backup!=q.backup.shift(fill_value=False)
    q.to_csv(out/(part+'-guard.csv'),index=False)
    return rows


def pilot(lab,root,out,rules):
    with np.load(lab/'dec.npz') as data:
        s,t,y=basic(data)
    x=np.load(lab/'v-dec.npy')
    start,cut,end=map(ms,['2026-12-17','2026-12-17 18:00','2026-12-18'])
    eligible=(t-63*60000>=start)&(t+10*60000<end)
    train=eligible&(t+10*60000<cut)
    test=eligible&(t-63*60000>=cut)
    assert t[train].max()+10*60000<cut<=t[test].min()-63*60000
    adj=adjacent(s[test],t[test])
    pred={}
    for tag in ('V97_RD','V97_clean'):
        p=np.load(lab/(tag+'-dec.npy'))[test]
        pred[tag]=call(p,adj,rules[tag])
    for mask,key in [(train,'pilot'),(eligible,'shadow17')]:
        learner=HGB(max_iter=60,max_leaf_nodes=7,min_samples_leaf=30,early_stopping=False,
                    class_weight='balanced',random_state=1,l2_regularization=1)
        learner.fit(x[mask],y[mask])
        file=root/(key+'.joblib')
        joblib.dump(learner,file,compress=3)
        write(out/(key+'.json'),dict(n=int(mask.sum()),symbols=len(np.unique(s[mask])),
                    first=int(t[mask].min()),last=int(t[mask].max()),sha256=digest(file),
                    counts=np.bincount(y[mask]+1).tolist(),params=learner.get_params()))
        if key=='pilot':
            pred[key]=call(learner.predict_proba(x[test]),adj,rules['V97_RD'])
    pd.DataFrame(report('dec17_late',s[test],t[test],y[test],pred)).to_csv(out/'pilot.csv',index=False)


def historical(lab,root,out,rules):
    rows=[]
    for part in ('dec','oct','sep'):
        with np.load(lab/(part+'.npz')) as file:
            s,t,y=basic(file)
        adj=adjacent(s,t)
        pred={k:call(np.load(lab/(k+'-'+part+'.npy')),adj,rules[k])
              for k in ('V97_RD','V97_clean','46_RD','46_clean')}
        rows+=switch(part,s,t,y,pred,out)
        pd.DataFrame(rows).to_csv(out/'automatic.csv',index=False)
        print(part,flush=True)


def delays(root,out):
    rows=[]
    for part in ('dec','oct','sep'):
        with np.load(root/('delay-'+part+'.npz')) as data:
            s,t,y=basic(data)
            assert len(data.files)==15
            pred={k:data[k] for k in data.files if k not in ('s','t','y')}
        for family in ('V97','46'):
            z,back,_=replay(t,y,pred[family+'_0'],pred[family+'_clean'])
            for lag in (0,1,3,5,10):
                tag=family+'_'+str(lag)
                if lag:
                    z,back,_=replay(t,y,pred[tag],pred[family+'_clean'])
                pred[tag+'_auto']=z
        rows+=report(part,s,t,y,pred)
    pd.DataFrame(rows).to_csv(out/'delay.csv',index=False)


def independent(lab,root,out,rules,part='july'):
    with np.load(root/(part+'.npz')) as f:
        s,t,y=basic(f)
        x=f['x']
    with np.load(root/(part+'-stack.npz')) as stack:
        assert np.array_equal(t,stack['t']) and np.array_equal(s,stack['s'])
        d=stack['p']
        down,up=d[:,0],d[:,2]
        threshold=stack['threshold']
        pred={'stack20':np.where((up>down)&(up>=threshold),1,np.where((down>up)&(down>=threshold),-1,0)).astype('int8')}
    adj=adjacent(s,t)
    names=read(lab/'columns.json')
    v=x[:,names['keep']]
    for tag in ('V97_RD','V97_clean','46_RD','46_clean'):
        m,cols=model(lab,tag)
        if tag.startswith('V'):
            a=v[:,[names['names'].index(k) for k in cols]]
        else:
            from src.features.builder import NAMES
            a=x[:,[78+NAMES.index(k) for k in cols]]
        pred[tag]=call(m.predict_proba(a),adj,rules[tag])
    rows=switch(part,s,t,y,pred,out)
    pd.DataFrame(rows).to_csv(out/(part+'.csv'),index=False)
    np.savez(root/(part+'-pred.npz'),s=s,t=t,y=y,**pred)


if __name__=='__main__':
    mode=sys.argv[1]
    lab,root,out,config=map(Path,sys.argv[2:])
    rules=read(config)
    if mode=='historical':
        pilot(lab,root,out,rules)
        historical(lab,root,out,rules)
    elif mode=='delay':
        delays(root,out)
    elif mode=='july':
        independent(lab,root,out,rules)
    else:
        raise ValueError(mode)
