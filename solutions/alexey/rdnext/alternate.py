"""Exploratory fallback chosen after seeing December. No retuning or July selection."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from adaptive.policy import adjacent
from team97.evaluate import periods
from src.common import read
from .compare import basic,call,report
from .guard import replay


def main(lab,config,out):
    rules=read(config)
    result=[]
    for part in ('dec','oct','sep'):
        with np.load(lab/(part+'.npz')) as file:
            s,t,y=basic(file)
        adj=adjacent(s,t)
        main,backup=[call(np.load(lab/(tag+'-'+part+'.npy')),adj,rules[tag]) for tag in ('V97_RD','46_clean')]
        z,mask,_=replay(t,y,main,backup)
        rows=report(part,s,t,y,{'auto_35_exploratory':z})
        for row,(_,ix) in zip(rows,periods(part,t,s)):
            row['backup_fraction']=mask[ix].mean()
        result.extend(rows)
    pd.DataFrame(result).to_csv(out/'exploratory.csv',index=False)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
