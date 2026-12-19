"""One read-only GET per minute. Windows background worker with an exclusive file lock."""
import json,os,sys,time
from pathlib import Path
import httpx

URL='https://ms.2eng.ru/api/ml/ds/feature-windows?contractVersion=model-window-64x6-v1&lookbackSteps=64&readyOnly=true'


def atomic(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False),encoding='utf8')
    for _ in range(10):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            time.sleep(.1)
    tmp.replace(path)


def lock(home,tag):
    import msvcrt
    f=open(home/(tag+'.lock'),'a+b')
    f.seek(0)
    msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
    (home/(tag+'.pid')).write_text(str(os.getpid()))
    return f


def main(home):
    handle=lock(home,'collector')
    auth=tuple(os.environ.pop('MS_AUTH').split(':',1))
    if len(auth)!=2 or not all(auth):
        raise ValueError('Missing login')
    raw=home/'raw'
    raw.mkdir(exist_ok=True)
    (home/'collect.stop').unlink(missing_ok=True)
    # Wait until observed RD is normally available. Respect the previous poll on restart.
    previous=home/'collector.json'
    last=json.loads(previous.read_text())['start']/1000 if previous.exists() else 0
    earliest=max(time.time(),last+60)
    due=earliest+(30-earliest)%60
    with httpx.Client(auth=auth,timeout=15,follow_redirects=False) as client:
        while not (home/'collect.stop').exists():
            now=time.time()
            if now<due:
                time.sleep(.5)
                continue
            last=now
            due=last+60
            info=dict(start=int(now*1000),pid=os.getpid())
            try:
                reply=client.get(URL)
                seen=int(time.time()*1000)
                info.update(status=reply.status_code,received=seen,ms=seen-info['start'])
                if reply.status_code==200:
                    data=reply.json()
                    if data.get('contractVersion')!='model-window-64x6-v1':
                        raise ValueError('contract')
                    file=raw/f'{seen}.json'
                    tmp=file.with_suffix('.tmp')
                    tmp.write_bytes(reply.content)
                    tmp.replace(file)
                    info.update(items=len(data['items']),generated=data['generatedAt'])
            except Exception as exc:
                info['error']=type(exc).__name__
            atomic(home/'collector.json',info)
            with (home/'polls.jsonl').open('a',encoding='utf8') as f:
                print(json.dumps(info),file=f)
            if info.get('status') in (401,403):
                return
            while time.time()<last+60 and not (home/'collect.stop').exists():
                time.sleep(min(.5,max(0,last+60-time.time())))
    handle.close()


if __name__=='__main__':
    main(Path(sys.argv[1]))
