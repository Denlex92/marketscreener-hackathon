"""Launch from a local console without writing credentials to disk."""
import getpass,os,subprocess,sys
from pathlib import Path

if __name__=='__main__':
    home=Path(sys.argv[1]).resolve()
    home.mkdir(exist_ok=True,parents=True)
    env=os.environ.copy()
    if not env.get('MS_AUTH'):
        env['MS_AUTH']=getpass.getpass('Student DS: ')
    with (home/'collector.log').open('ab') as log:
        proc=subprocess.Popen([sys.executable,'-u','-m','live97.collect',str(home)],env=env,
            stdin=subprocess.DEVNULL,stdout=log,stderr=log,
            creationflags=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP)
        print('collector',proc.pid)
