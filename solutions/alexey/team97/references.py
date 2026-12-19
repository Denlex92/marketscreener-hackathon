"""Paired historical benchmarks. Use only locally verified bundles."""
from pathlib import Path
import sys
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from src.common import digest, read, write
from src.extended.models import columns, classify, BACKUP
from src.extended.constants import CONFIG
from src.models.core import scores
from adaptive.data import archive, processed, ms
from ensemble import prepare_turn
from .features import indices


def train_turn(folder,root):
    def xy(split):
        with np.load(folder/f'1m-{split}.npz') as data:
            y = data['turn']
            idx = np.flatnonzero(np.isfinite(y))
            idx = idx[np.argsort(data['t'][idx],kind='stable')]
            return data['X'][idx][:,cols],y[idx].astype(int)
    key = 'turn-1m'
    cols = [i for i,f in enumerate(columns(key)) if not f.startswith('rd')]
    model = HistGradientBoostingClassifier(**CONFIG['hgb'],random_state=CONFIG['seed'])
    model.fit(*xy('train'))
    x,y = xy('validation')
    p = model.predict_proba(x)
    tau = max((scores(y,classify(key,p,t))['macro_f1'],t) for t in CONFIG['turn_grid'])[1]
    bundle = dict(model=model,cols=cols,tau=tau)
    path = root/'turn_clean.joblib'
    joblib.dump(bundle,path,compress=3)
    write(root/'turn_clean.json',dict(tau=tau,sha256=digest(path),features=[columns(key)[i] for i in cols]))
    return bundle


def main(root,project,sep,dec,ext,bundle):
    file = bundle/'artifacts'/f'{BACKUP}-v2.joblib'
    assert digest(file)==read(bundle/'manifests/extended-models.json')['models'][BACKUP]['sha256']
    ref = joblib.load(file)
    assert list(ref['main_indices'])==indices(46,False)
    turn = train_turn(ext,root)
    prepare_turn.model = turn
    for part in ('dec','oct','sep'):
        start,end = prepare_turn.PERIODS[part]
        source = processed(project) if part=='oct' else archive(sep if part=='sep' else dec)
        result = [prepare_turn.predict_symbol((sym,a,ms(start),ms(end))) for sym,a in source]
        rows = [r for r in result if r is not None]
        with np.load(root/(part+'.npz')) as data:
            assert np.array_equal(data['names'],[r[0] for r in rows])
            assert np.array_equal(data['t'],np.concatenate([r[1] for r in rows]))
            assert np.array_equal(data['s'],np.repeat(np.arange(len(rows)),[len(r[1]) for r in rows]))
            x = data['x'][:,ref['main_indices']]
        a = ref['model'].predict_proba(x)
        z = classify('turn-1m',np.vstack([r[2] for r in rows]),turn['tau'])
        np.savez(root/(part+'-clean.npz'),a=a,turn=z,weight=ref['tau'])
        print(part,len(z),turn['tau'],flush=True)


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
