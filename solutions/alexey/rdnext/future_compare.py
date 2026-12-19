"""Paired frozen references on exactly the same new day as the post-change model."""
from pathlib import Path
import sys
import pandas as pd
from src.common import read
from .compare import independent


def compare(lab,root,config):
    locked=read(root/'test.json')
    day=locked['day']
    independent(lab,root,root,read(config),part=day)
    old=pd.read_csv(root/(day+'.csv'))
    assert (old.n==locked['metrics']['n']).all()
    post=pd.DataFrame([dict(period=day,model='post_update',**locked['metrics'])])
    pd.concat([old,post],ignore_index=True).to_csv(root/'comparison.csv',index=False)


if __name__=='__main__':
    compare(*map(Path,sys.argv[1:]))
