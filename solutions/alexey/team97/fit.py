"""Launch with OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import joblib
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from src.common import digest, write, read
from .features import ALL

PAIRS = [(97, True),(97, False),(46, True),(46, False)]


def name(size,rd):
    return str(size)+('_RD' if rd else '_clean')


def fit(root,size,rd):
    tag = name(size,rd)
    names = read(root/'columns.json')['names'] if size=='V97' else ALL[:size]
    cols = [i for i,n in enumerate(names) if rd or not n.startswith('rd')]
    with np.load(root/'train.npz') as data:
        matrix = np.load(root/'v-train.npy') if size=='V97' else data['x']
        x = np.ascontiguousarray(matrix[:,cols])
        del matrix
        y = data['y'].astype(int)
    print(tag,x.shape,flush=True)
    model = HistGradientBoostingClassifier(max_iter=300,learning_rate=.1,
        max_leaf_nodes=63,min_samples_leaf=200,l2_regularization=1.,
        class_weight='balanced',early_stopping=False,random_state=1,verbose=1)
    model.fit(x,y)
    assert list(model.classes_) == [-1,0,1]
    path = root/(tag+'.joblib')
    joblib.dump(model,path,compress=3)
    write(root/(tag+'.json'),dict(features=[names[i] for i in cols],sklearn=sklearn.__version__,
        train_n=len(y),sha256=digest(path),params=model.get_params()))
    del x,y
    for part in ('validation','dec','oct','sep'):
        with np.load(root/(part+'.npz')) as data:
            x = np.load(root/('v-'+part+'.npy')) if size=='V97' else data['x']
        p = np.vstack([model.predict_proba(xx[:,cols]) for xx in np.array_split(x,20)])
        np.save(root/(tag+'-'+part+'.npy'),p)
        print(tag,part,len(p),flush=True)


if __name__ == '__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(fit,Path(sys.argv[1]),*pair) for pair in ([('V97',True),('V97',False)] if 'vladimir' in sys.argv else PAIRS)]
        for j in jobs:
            j.result()
