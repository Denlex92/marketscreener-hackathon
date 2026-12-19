"""Time-bounded MarketScreener inputs and two labels on identical keys."""
from pathlib import Path
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view as windows
from src.common import MIN, COLS, read, valid, digest
from src.features.builder import build
from src.labels.direction import label


def ms(day):
    return int(pd.Timestamp(day, tz="UTC").value // 1_000_000)


def processed(project):
    project = Path(project)
    for symbol, meta in read(project/"manifests/dataset-manifest.json")["symbols"].items():
        f = project/"data/processed"/(symbol+".npy")
        if digest(f) != meta["processed_sha256"]:
            raise ValueError(f"Bad checksum for {symbol}")
        yield symbol, np.load(f, allow_pickle=False)


def archive(root):
    groups = {}
    for f in sorted(Path(root).glob("????-??-??/*.csv")):
        groups.setdefault(f.stem, []).append(f)
    for sym, files in sorted(groups.items()):
        chunks = []
        for f in files:
            frame = pd.read_csv(f, usecols=["symbol", "timestamp", *COLS], dtype={"symbol": str},
                                keep_default_na=False, float_precision="round_trip")
            if not frame.symbol.eq(sym).all() or not (frame.timestamp // 86400000 == ms(f.parent.name)//86400000).all():
                raise ValueError(f"Unexpected symbol/day in {f.name}")
            chunks.append(frame[["timestamp", *COLS]].to_numpy(dtype=float))
        a = np.concatenate(chunks)
        yield sym, a[np.argsort(a[:, 0])]


def tick_ratio(prices):
    unique = np.unique(prices)
    return float(np.diff(unique).min() / np.median(prices)) if len(unique) > 1 else 0.


def targets(price, i, tick):
    log = np.log(price)
    sigma = pd.Series(log).diff().rolling(63).std().to_numpy()[i]
    band = np.maximum(np.sqrt(10) * sigma, 3 * tick)
    change = windows(log, 11)[i, 1:] - log[i, None]
    last = change[:, -1]
    consistent = (np.sign(change) == np.sign(last)[:, None]).sum(axis=1) >= 7
    return np.where(consistent & (abs(last) > band), np.sign(last), 0).astype("int8")


def dataset(source, start, end, ticks, training=False):
    chunks, names = [], []
    total = 0
    for symbol, raw in source:
        a = raw[(raw[:, 0] >= ms(start)) & (raw[:, 0] < ms(end))]
        t = a[:, 0].astype("int64")
        if (not valid(a[:, 1:]).all() or (np.diff(t) <= 0).any()
                or (a[:, 0] % MIN != 0).any()):
            raise ValueError(f"Invalid bars for {symbol}")
        if training:
            ticks[symbol] = tick_ratio(a[:, 5])
        if len(t) < 74:
            continue
        i = np.arange(63, len(t)-10)
        i = i[t[i+10] - t[i-63] == 73 * MIN]
        total += len(i)
        eligible = (t[i]+60*MIN < ms(end)) & (windows(a[:, 6] == 0, 64)[i-63].sum(1) <= 32)
        i = i[eligible]
        if len(i):
            x = build(a[:, 1:])[i-63]
            y = targets(a[:, 5], i, ticks.get(symbol, 0.))
            fixed = label(windows(a[:, 5], 11)[i])
            chunks.append((x, y, fixed, np.full(len(i), len(names), dtype="int32"), t[i]))
            names.append(symbol)
    if not chunks:
        raise ValueError("No eligible windows")
    return (*map(np.concatenate, zip(*chunks)), names, total)
