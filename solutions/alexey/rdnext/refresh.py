"""Refresh completed post-change days from the authorised student archive."""
from datetime import datetime,timezone
from pathlib import Path
import getpass
import os
import re
import sys
import time
import httpx
from src.common import digest,write

BASE='https://ms.2eng.ru/api/ml/ds/dataset-prod/'


def refresh(folder):
    credential=os.environ.get('MS_AUTH') or getpass.getpass('Student DS login and password: ')
    auth=tuple(credential.split(':',1))
    if len(auth)!=2 or not all(auth):
        raise ValueError('Missing credentials')
    session=httpx.Client()
    def get(path):
        for retry in range(3):
            try:
                r=session.get(BASE+path,auth=auth,follow_redirects=False,timeout=30)
                if r.status_code==200:
                    return r.content
                if r.status_code not in (429,500,502,503,504):
                    raise RuntimeError(f'Archive status {r.status_code}')
            except httpx.RequestError:
                if retry==2:
                    raise
            time.sleep(2**retry)
        raise RuntimeError('Archive unavailable')
    today=str(datetime.now(timezone.utc).date())
    days=set(re.findall(r'href="(20[0-9]{2}-[0-9]{2}-[0-9]{2})/"',get('').decode()))
    if not days:
        raise ValueError('Unknown index')
    for day in sorted(d for d in days if '2026-12-18'<=d<today):
        dest=folder/day
        if dest.exists():
            continue
        page=get(day+'/').decode()
        names=set(re.findall(r'href="([A-Za-z0-9_-]+[.]csv)"',page))
        if not names:
            continue
        tmp=folder/('.pending-'+day)
        tmp.mkdir(parents=True,exist_ok=True)
        for name in sorted(names):
            data=get(day+'/'+name)
            if not data.lstrip(b'\xef\xbb\xbf').startswith(b'timestamp,symbol,rd_value,'):
                raise ValueError('Bad CSV')
            (tmp/name).write_bytes(data)
        if names!={f.name for f in tmp.glob('*.csv')}:
            raise ValueError('Inconsistent snapshot')
        write(tmp/'checksums.json',{f:digest(tmp/f) for f in sorted(names)})
        tmp.rename(dest)
        print(day,len(names))


if __name__=='__main__':
    refresh(Path(sys.argv[1]))
