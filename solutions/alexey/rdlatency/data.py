"""Reproduce the two features and matched outcomes from recorded packets, read-only."""
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import numpy as np
from src.common import MIN, read
from src.labels.direction import label
from live97.score import labels
from .model import START, SPLIT, delay_ms


def truth(bars, sym, ticks, before):
    # No future partition may participate in label construction.
    a = np.array([r for r in bars[sym].values() if r[-1] < before and r[0] + MIN <= before])
    if len(a) < 74:
        return {}
    y, end = labels(a, 1, ticks.get(sym, 0.))
    out = {}
    for t, target in zip(end, y["main"]):
        if not np.isfinite(target) or t + 11 * MIN > before:
            continue
        rows = [bars[sym].get(t + j * MIN) for j in range(11)]
        if any(r is None or r[-1] >= before for r in rows):
            continue
        fixed = label(np.array([[r[5] for r in rows]]))[0]
        out[int(t)] = (int(target), int(fixed))
    return out


def rows(root, training, until=None):
    home = Path(root) / "work/live97"
    ticks = read(Path(root) / 'work/adaptive-1m/artifacts/adaptive-model.json')['tick']
    def connect(filename):
        return sqlite3.connect((home / filename).resolve().as_uri() + '?mode=ro', uri=True)
    lo = START if training else SPLIT
    top = SPLIT if training else (until or read(home / "latest.json")["asof"]) + 1
    with closing(connect('stream.sqlite')) as db:
        records = db.execute(
            "select sym,t,seen,generated,done,output from forecasts where seen>=? and seen<? and t>=? order by sym,t",
            (lo, top, lo)).fetchall()
        bars = defaultdict(dict)
        for sym, *r in db.execute(
                "select sym,t,rd,o,h,l,c,v,available,seen from bars where seen<? and t>=? order by sym,t",
                (top, lo-63*MIN)):
            bars[sym][r[0]] = r
    with closing(connect('signals.sqlite')) as db:
        signals = {(s,t):json.loads(p) for s,t,p in db.execute(
            "select sym,t,output from signals where t>=? and t<?",(lo,top))}
    actual = {sym:truth(bars, sym, ticks, top) for sym in bars}
    by_packet = {}
    data = []
    for sym,t,seen,gen,done,payload in records:
        when = gen + max(0, done - seen) + 1500
        if (sym,t) not in signals or when >= t + 2 * MIN:
            continue
        if seen not in by_packet:
            packet = read(home / "raw" / (str(seen) + ".json"))
            by_packet[seen] = {(r["symbol"],r["windowEndTimestamp"]):r["rdProvenance"][-1]
                               for r in packet["items"] if len(r.get("rdProvenance") or [])==64}
        point = by_packet[seen].get((sym,t))
        ms = delay_ms(point, t, gen)
        if ms is None:
            continue
        target = actual[sym].get(t)
        if training and target is None:
            continue
        data.append(dict(sym=sym,t=t,seen=seen,done=when,ms=ms,record=json.loads(payload),
                         saved=signals[sym,t], y=target))
    return data, bars
