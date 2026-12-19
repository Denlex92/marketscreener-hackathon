"""Local read-only server. Scoring and paper fills run without an open browser."""
import csv,io,time,json,threading,traceback,sys,sqlite3
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from .collect import atomic,lock
from .state import build
from src.common import read

PORT=8797
VIEWS=('', 'paired-', 'joint-', 'fusion-', 'cost-', 'trade-', 'latency-', 'latency_fixed-')
PROGRESS={'/'+prefix+'progress.csv':prefix.rstrip('-') for prefix in VIEWS}
DOWNLOADS=frozenset('/'+prefix+kind+'.csv' for prefix in VIEWS for kind in ('models','trades'))


def csvdata(rows):
    if not rows:return b''
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode('utf-8-sig')


def snapshot_table(cohort):
    if cohort is True:cohort='paired'
    return {'':'snapshots','paired':'paired_snapshots','joint':'joint_snapshots',
            'fusion':'fusion_snapshots','cost':'cost_snapshots','trade':'trade_snapshots','latency':'latency_snapshots','latency_fixed':'latency_fixed_snapshots'}[cohort or '']


def progress(home,state,paired=False):
    table=snapshot_table(paired)
    db=sqlite3.connect(home/'signals.sqlite')
    db.execute(f'create table if not exists {table}(seen integer,name text,n integer,f1 real,miss real,changes real,net real,primary key(seen,name))')
    db.execute(f'create index if not exists {table}_name on {table}(name,seen)')
    with db:
        db.executemany(f'insert or ignore into {table} values(?,?,?,?,?,?,?)',
            [(state['asof'],m['name'],m['n'],m['f1'],m['miss'],m['false'],m['net']) for m in state['models']])
    for m in state['models']:
        points=db.execute(f'select seen,f1,changes,miss from {table} where name=? and f1 is not null order by seen desc limit 120',(m['name'],)).fetchall()
        for j,k in enumerate(('trend','flipTrend','missTrend'),1):
            m[k]=[(row[0],row[j]) for row in reversed(points) if row[j] is not None]
    db.close()


def history_csv(home,paired=False):
    table=snapshot_table(paired)
    db=sqlite3.connect((home/'signals.sqlite').as_uri()+'?mode=ro',uri=True)
    try:
        cols=['received_utc','model','verified','macro_f1','miss_rate','false_per_1000','net_usdt']
        f=io.StringIO()
        out=csv.writer(f)
        out.writerow(cols)
        out.writerows(db.execute(f"""select datetime(seen/1000,'unixepoch'),name,n,f1,miss,changes,net
                              from {table} where seen>=(select max(seen)-604800000 from {table})
                              order by seen,name"""))
        return f.getvalue().encode('utf-8-sig')
    finally:
        db.close()


def main(root):
    home=root/'work/live97'
    dest=root/'outputs/Live97'
    handle=lock(home,'dashboard')
    (home/'dashboard.stop').unlink(missing_ok=True)
    shared={}
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.headers.get('Host') not in ('127.0.0.1:8797','localhost:8797'):
                return self.send_error(403)
            path=self.path.split('?')[0]
            if path=='/':
                data=Path(__file__).with_name('index.html').read_bytes()
                mime='text/html; charset=utf-8'
            elif path=='/api/state':
                payload=shared.copy()
                for key in ('collector','engine'):
                    try: payload[key]=read(home/(key+'.json'))
                    except OSError:pass
                data=json.dumps(payload,ensure_ascii=False,allow_nan=False).encode()
                mime='application/json; charset=utf-8'
            elif path=='/rd-latency' and (dest/'rd-latency.html').is_file():
                data=(dest/'rd-latency.html').read_bytes()
                mime='text/html; charset=utf-8'
            elif path=='/trade3' and (dest/'trade3.html').is_file():
                data=(dest/'trade3.html').read_bytes()
                mime='text/html; charset=utf-8'
            elif path=='/economics' and (dest/'economics.html').is_file():
                data=(dest/'economics.html').read_bytes()
                mime='text/html; charset=utf-8'
            elif path=='/regime-side' and (dest/'regime-side.html').is_file():
                data=(dest/'regime-side.html').read_bytes()
                mime='text/html; charset=utf-8'
            elif path=='/regimes' and (dest/'regimes.html').is_file():
                data=(dest/'regimes.html').read_bytes()
                mime='text/html; charset=utf-8'
            elif path=='/archive' and (dest/'archive.html').is_file():
                data=(dest/'archive.html').read_bytes()
                mime='text/html; charset=utf-8'
            elif path in PROGRESS:
                data=history_csv(home,PROGRESS[path])
                mime='text/csv; charset=utf-8'
            elif path in DOWNLOADS and (dest/path[1:]).is_file():
                data=(dest/path[1:]).read_bytes()
                mime='text/csv; charset=utf-8'
            else:return self.send_error(404)
            self.send_response(200)
            self.send_header('Content-Type',mime)
            self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','no-store')
            self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(data)
        def log_message(self,*a):pass
    server=ThreadingHTTPServer(('127.0.0.1',PORT),Handler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    if not (home/'paper.start').exists():
        (home/'paper.start').write_text(str(int(time.time()*1000)))
    while not (home/'dashboard.stop').exists():
        try:
            path=home/'stream.sqlite'
            if path.exists():
                with sqlite3.connect(path) as db:
                    seen=db.execute('select max(seen) from packets').fetchone()[0]
                db.close()
                if seen and seen!=shared.get('asof'):
                    state=build(root)
                    exports=[]
                    for prefix in VIEWS:
                        view=state[prefix.rstrip('-')] if prefix else state
                        models=[{k:v for k,v in m.items() if k not in ('signals','curve')} for m in view['models']]
                        trades=[dict(model=k,**row) for k,v in view['trades'].items() for row in v]
                        exports.extend([(prefix+'models',models),(prefix+'trades',trades)])
                        for key,rows in view['trades'].items():
                            view['trades'][key]=rows[:100]
                        progress(home,dict(asof=state['asof'],models=view['models']),prefix.rstrip('-'))
                    shared.update(state)
                    for name,rows in exports:
                        tmp=dest/(name+'.tmp')
                        tmp.write_bytes(csvdata(rows))
                        try:
                            tmp.replace(dest/(name+'.csv'))
                        except PermissionError:
                            print('CSV locked by another application:',name,flush=True)
                    atomic(home/'latest.json',state)
                    print(seen,len(models),len(trades),flush=True)
        except Exception:
            traceback.print_exc()
            time.sleep(3)
        time.sleep(.65)
    server.shutdown()
    handle.close()


if __name__=='__main__':
    main(Path(sys.argv[1]))
