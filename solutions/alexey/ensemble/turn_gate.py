"""Causal confirmation of a new ensemble run using a frozen turn classifier."""
import numpy as np
from src.common import MIN


def confirm(z, turns, adjacent, scope, lookback, wait, memory=10):
    """wait=-1 requires confirmation. Zero is emitted while waiting."""
    if scope not in ("all","reverse") or lookback<1 or wait < -1:
        raise ValueError("Invalid policy")
    idx = np.arange(len(z))
    segment = np.maximum.accumulate(np.where(np.r_[False,adjacent],0,idx))
    start = np.maximum.accumulate(np.where(np.r_[False,adjacent] & (z==np.roll(z,1)),0,idx))
    last_turn = np.maximum.accumulate(np.where(turns!=0,idx,-1))
    recent = (last_turn>=segment) & (idx-last_turn<lookback)
    match = recent & (turns[last_turn]==z) & (z!=0)
    accepted = np.maximum.accumulate(np.where(match,idx,-1))>=start
    if wait>=0:
        accepted |= idx-start>=wait
    if scope=="reverse":
        prior = np.maximum.accumulate(np.where(z!=0,idx,-1))[np.maximum(start-1,0)]
        reverse = (start>segment) & (prior>=segment) & (start-prior<=memory) & (z[prior]==-z)
        accepted |= ~reverse
    return np.where(accepted,z,0).astype("int8")


class TurnGate:
    """Single-stream equivalent. Store state separately per symbol."""
    def __init__(self, scope, lookback, wait, memory=10):
        self.scope, self.lookback, self.wait = scope, lookback, wait
        self.memory = memory
        self.state = {}

    def step(self, symbol, timestamp, direction, turn):
        if not symbol or timestamp<=0 or timestamp%MIN or direction not in (-1,0,1) or turn not in (-1,0,1):
            raise ValueError("Invalid minute or class")
        prior = self.state.get(symbol)
        if prior and timestamp<=prior["time"]:
            raise ValueError("Duplicate or old minute")
        if not prior or timestamp-prior["time"]!=MIN:
            prior = dict(side=0, turn=0, previous=0)
        if turn:
            prior.update(turn=turn, turn_time=timestamp)
        if direction!=prior["side"]:
            reverse = prior["previous"]==-direction and direction!=0 and timestamp-prior["last"]<=self.memory*MIN
            prior.update(start=timestamp, accepted=self.scope=="reverse" and not reverse)
        if direction:
            if prior["turn"]==direction and timestamp-prior["turn_time"]<self.lookback*MIN:
                prior["accepted"]=True
            if self.wait>=0 and timestamp-prior["start"]>=self.wait*MIN:
                prior["accepted"]=True
            prior.update(previous=direction,last=timestamp)
        prior.update(side=direction,time=timestamp)
        self.state[symbol]=prior
        return direction if direction and prior["accepted"] else 0
