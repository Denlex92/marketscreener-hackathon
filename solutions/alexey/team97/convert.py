import sys
from pathlib import Path
import numpy as np
from adaptive.data import processed, archive
from src.common import write
from .vladimir import LABELS, matrix, base, unique


def convert(root,project,sep,dec):
    for part in ('train','validation','dec','oct','sep'):
        with np.load(root/(part+'.npz')) as file:
            data = dict(file)
        x = data.pop('x')
        source = archive(sep if part=='sep' else dec) if part in ('sep','dec') else processed(project)
        names = data['names'].tolist()
        s,t = data['s'],data['t']
        ix = np.lexsort((t,s))
        bounds = np.searchsorted(s[ix],np.arange(len(names)+1))
        b = np.empty((len(x),14),dtype='float32')
        for symbol,a in source:
            if symbol not in names:
                continue
            j = names.index(symbol)
            ids = ix[bounds[j]:bounds[j+1]]
            i = np.searchsorted(a[:,0],t[ids])
            assert np.array_equal(a[i,0],t[ids])
            b[ids] = base(a,i)
        combined = matrix(b,x)
        if part=='train':
            keep = unique(combined)
            if len(keep)!=97 or sum(LABELS[k].startswith('rd') for k in keep)!=19:
                raise ValueError('Unexpected training schema for section 15')
            print([LABELS[k] for k in keep],flush=True)
            write(root/'columns.json',dict(keep=keep,names=[LABELS[k] for k in keep]))
        np.save(root/('v-'+part+'.npy'),combined[:,keep])
        print(part,flush=True)
        del combined,x,b


if __name__=='__main__':
    convert(*map(Path,sys.argv[1:]))
