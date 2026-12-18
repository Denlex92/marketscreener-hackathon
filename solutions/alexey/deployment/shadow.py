"""Read first-observation DS packets. No calls to the exchange or external outputs."""

import argparse
import json
import sqlite3
import time
from pathlib import Path
from collections import Counter
import numpy as np
from src.common import MIN, write
from src.service.adapter import DSBatch, normalize
from src.service.unified import create_app
from src.labels.direction import label
from src.extended.metrics import class_report
from src.extended.constants import CONFIG
from src.extended.turn import turn_labels
from src.turn_now import CLASSES
from src.common import NAMES


def open_log(home):
    home.mkdir(exist_ok=True, parents=True)
    db = sqlite3.connect(home / "audit.sqlite")
    db.executescript("""
    CREATE TABLE IF NOT EXISTS packets(seen INTEGER PRIMARY KEY,n INTEGER,ok INTEGER,counts TEXT);
    CREATE TABLE IF NOT EXISTS bars(sym TEXT,t INTEGER,o REAL,h REAL,l REAL,c REAL,v REAL,seen INTEGER,PRIMARY KEY(sym,t));
    CREATE TABLE IF NOT EXISTS issued(sym TEXT,t INTEGER,seen INTEGER,done INTEGER,state INTEGER,turn INTEGER,PRIMARY KEY(sym,t));
    """)
    return db


def consume(db, app, clock, path, watch):
    seen = int(path.stem)
    if db.execute("select 1 from packets where seen=?", (seen,)).fetchone():
        return False
    batch = DSBatch.model_validate_json(path.read_bytes())
    # Archive replay uses the recorded reception time. Allow up to 5s clock skew.
    now = time.time_ns() // 1000000 if watch else seen
    clock[0] = (
        max(now, batch.generatedAt) if abs(batch.generatedAt - now) <= 5000 else now
    )
    engine = app.state.engine
    if not engine:
        raise RuntimeError("No valid models")
    counts = Counter()
    with db:
        for item in batch.items:
            started = time.monotonic_ns()
            if watch:
                clock[0] = max(clock[0], time.time_ns() // 1000000)
            w, skip, _ = normalize(batch, item, "shadow", clock[0], 90000)
            if skip:
                counts[skip["reason"]] += 1
                continue
            if len(item.get("rdProvenance") or []) != 64:
                counts["MISSING_PROVENANCE"] += 1
                continue
            if clock[0] - (w.windowEndTimestamp + MIN) > 90000:
                counts["STALE"] += 1
                continue
            result = engine.item(batch, item)
            if result["status"] != "OK":
                counts[result["reason"]] += 1
                continue
            sym = w.symbol
            db.executemany(
                "insert or ignore into bars values(?,?,?,?,?,?,?,?)",
                [(sym, t, *f[1:], seen) for t, f in zip(w.timestamps, w.features)],
            )
            done = clock[0] + (time.monotonic_ns() - started) // 1000000
            d, r = result["results"]
            db.execute(
                "insert or ignore into issued values(?,?,?,?,?,?)",
                (sym, w.windowEndTimestamp, seen, done, d["code"], r["code"]),
            )
            counts["OK"] += 1
        db.execute(
            "insert into packets values(?,?,?,?)",
            (seen, len(batch.items), counts["OK"], json.dumps(counts)),
        )
    return True


def ledger(rows, bars, field):
    # This is an analytical paper scenario. An event is not an order.
    result = Counter()
    trades = []
    until = {}
    for sym, t, seen, done, state, turn in rows:
        side = state if field == "direction" else (turn if turn == state else 0)
        if not side:
            continue
        if done >= t + 2 * MIN:
            result["late"] += 1
            continue
        if t < until.get(sym, 0):
            continue
        if (sym, t + 2 * MIN) not in bars:
            result["no_entry"] += 1
            continue
        entry = bars[sym, t + 2 * MIN]
        if entry[4] <= 0 or entry[5] <= done:
            result["no_entry"] += 1
            continue
        end = bars.get((sym, t + 12 * MIN))
        if not end or end[4] <= 0:
            result["pending_or_unpriced"] += 1
            until[sym] = float("inf")
            continue
        until[sym] = t + 10 * MIN
        ratio = end[0] / entry[0]
        fee = 0.08 * (1 + ratio)
        pnl = 100 * side * (ratio - 1) - fee
        trades.append((sym, t, int(side), entry[0], end[0], fee, pnl))
    result.update(
        dict(
            closed=len(trades),
            wins=sum(x[-1] > 0 for x in trades),
            costs=sum(x[-2] for x in trades),
            net=sum(x[-1] for x in trades),
        )
    )
    return dict(result), trades


def summary(db, home, watch):
    rows = db.execute("select * from issued order by sym,t").fetchall()
    bars = {(s, t): v for s, t, *v in db.execute("select * from bars order by sym,t")}
    counts = Counter()
    for (c,) in db.execute("select counts from packets"):
        counts.update(json.loads(c))
    first, last, n, total = db.execute(
        "select min(seen),max(seen),count(*),sum(n) from packets"
    ).fetchone()
    out = dict(
        mode="live_shadow" if watch else "recorded_replay",
        first_ms=first,
        last_ms=last,
        packets=n,
        windows=total,
        statuses=dict(counts),
        pairs=len(rows),
        symbols=len({x[0] for x in rows}),
        execution={},
    )
    turn = {}
    for sym in sorted({s for s, _ in bars}):
        a = np.array([[t, *v] for (s, t), v in bars.items() if s == sym])
        seg = np.r_[0, np.cumsum(np.diff(a[:, 0]) != MIN)]
        y = turn_labels(a[:, 2], a[:, 3], a[:, 4], seg, CONFIG["turn_label"])["y"]
        turn.update(
            {(sym, int(t)): int(r) for t, r in zip(a[:, 0], y) if np.isfinite(r)}
        )
    ds = []
    ev = []
    for s, t, seen, done, d, r in rows:
        seq = [bars.get((s, t + i * MIN)) for i in range(11)]
        if all(seq):
            ds.append((int(label(np.array([[b[3] for b in seq]]))[0]), d))
        if (s, t) in turn:
            ev.append((turn[s, t], r))
    for k, data, names in [
        ("direction", ds, dict(zip([-1, 0, 1], NAMES))),
        ("turn", ev, CLASSES),
    ]:
        out[k] = class_report(*np.asarray(data).T, names) if data else None
    for field in ("direction", "confirmed"):
        out["execution"][field], trades = ledger(rows, bars, field)
        write(home / (field + "-private.json"), trades)
    write(home / "summary.tmp", out)
    (home / "summary.tmp").replace(home / "summary.json")
    print(n, len(rows), len(ds), len(ev), out["execution"]["direction"], flush=True)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("home", type=Path)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--start-ms", type=int, default=0)
    parser.add_argument("--end-ms", type=int, default=10**14)
    args = parser.parse_args()
    if not args.source.is_dir():
        raise SystemExit("Packet directory not found")
    db = open_log(args.home)
    clock = [0]
    app = create_app(
        db=args.home / "results.sqlite",
        backup=True,
        current_turn=True,
        clock=lambda: clock[0],
    )
    config = dict(watch=args.watch, start=args.start_ms, end=args.end_ms)
    path = args.home / "mode.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise SystemExit("Use a separate directory for each mode and time range")
    write(path, config)
    last = db.execute("select coalesce(max(seen),0) from packets").fetchone()[0]
    while True:
        dirty = False
        for p in sorted(args.source.glob("[0-9]*.json")):
            if not p.stem.isdigit():
                continue
            ts = int(p.stem)
            if not args.start_ms <= ts <= args.end_ms or ts <= last:
                continue
            dirty = consume(db, app, clock, p, args.watch) or dirty
            last = ts
        if dirty or not args.watch:
            summary(db, args.home, args.watch)
        if not args.watch or (args.home / "stop").exists():
            break
        time.sleep(1)
    db.close()


if __name__ == "__main__":
    main()
