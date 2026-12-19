"""Local process control. No persisted API credentials, no external listener."""
import sys,os,subprocess,getpass,time
from pathlib import Path
from src.common import read


def running(home,tag):
    import msvcrt
    with open(home/(tag+'.lock'),'a+b') as f:
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            return True
        f.seek(0)
        msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
        return False


def main(root,action):
    home=root/'work/live97'
    home.mkdir(exist_ok=True,parents=True)
    (root/'outputs/Live97').mkdir(exist_ok=True,parents=True)
    services={'collector':('collect','clean'), 'engine':('engine','rd-next/env'), 'dashboard':('serve','clean')}
    if action=='stop':
        for tag,(module,_) in services.items():
            (home/(('dashboard' if tag=='dashboard' else module)+'.stop')).touch()
        for _ in range(45):
            if not any(running(home,tag) for tag in services):break
            time.sleep(1)
    elif action=='start':
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                 PYTHONDONTWRITEBYTECODE='1',TEMP=str(home),TMP=str(home))
        auth=env.pop('MS_AUTH',None)
        for tag,(module,platform) in services.items():
            if running(home,tag):continue
            local=env.copy()
            if tag=='collector':
                local['MS_AUTH']=auth or getpass.getpass('Student DS (login:password): ')
                if ':' not in local['MS_AUTH']:
                    raise ValueError('Expected login:password')
            args=[str(root/'work'/platform/'Scripts/python.exe'),'-u','-m','live97.'+module,
                  str(home if tag=='collector' else root)]
            with (home/(module+'.log')).open('ab') as log:
                subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=log,stderr=log,
                      cwd=Path(__file__).resolve().parents[1],env=local,
                      creationflags=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP)
        for _ in range(45):
            if all(running(home,tag) for tag in services):break
            time.sleep(1)
    elif action!='status':
        raise ValueError('start, status or stop')
    for tag in services:
        print(tag,'RUNNING' if running(home,tag) else 'STOPPED')
    if (home/'collector.json').exists():
        print('Last request',read(home/'collector.json'))
    print('http://127.0.0.1:8797/')


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve(),sys.argv[2])
