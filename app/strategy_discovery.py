"""Deterministic, educational candidate discovery for historical paper research."""
from dataclasses import dataclass
import pandas as pd


@dataclass(frozen=True)
class Candidate:
    name: str
    family: str
    parameters: dict


def candidate_grid():
    """A fixed hypothesis grid; it does not claim these rules are profitable."""
    items = []
    for fast, slow in ((8, 30), (12, 50), (20, 50)):
        items.append(Candidate(f"EMA cross {fast}/{slow}", "ema_crossover",
                               {"fast": fast, "slow": slow}))
    for threshold in (25, 30, 35):
        items.append(Candidate(f"RSI recovery {threshold}", "rsi_recovery",
                               {"threshold": threshold}))
        items.append(Candidate(f"RSI rejection {100-threshold}", "rsi_rejection",
                               {"threshold": 100-threshold}))
    for lookback in (20, 40, 60):
        items.append(Candidate(f"Close breakout {lookback}", "close_breakout",
                               {"lookback": lookback}))
        items.append(Candidate(f"Close breakdown {lookback}", "close_breakdown",
                               {"lookback": lookback}))
    return items


def candidate_events(frame, candidate):
    """Signals use the signal candle and earlier data only; entry is simulated later."""
    close = frame["close"]
    family, params = candidate.family, candidate.parameters
    false = pd.Series(False, index=frame.index)
    long_mask, short_mask = false.copy(), false.copy()
    if family == "ema_crossover":
        fast = close.ewm(span=params["fast"], adjust=False).mean()
        slow = close.ewm(span=params["slow"], adjust=False).mean()
        long_mask = (fast > slow) & (fast.shift(1) <= slow.shift(1))
        short_mask = (fast < slow) & (fast.shift(1) >= slow.shift(1))
    elif family in ("rsi_recovery", "rsi_rejection"):
        delta = close.diff()
        gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
        rs = gain / loss.replace(0, float("nan"))
        rsi = 100 - 100/(1+rs)
        rsi = rsi.mask((loss == 0) & (gain > 0), 100)
        rsi = rsi.mask((loss == 0) & (gain == 0), 50)
        level = params["threshold"]
        if family == "rsi_recovery":
            long_mask = (rsi >= level) & (rsi.shift(1) < level)
        else:
            short_mask = (rsi <= level) & (rsi.shift(1) > level)
    elif family in ("close_breakout", "close_breakdown"):
        lookback = params["lookback"]
        prior_high = frame["high"].rolling(lookback).max().shift(1)
        prior_low = frame["low"].rolling(lookback).min().shift(1)
        if family == "close_breakout":
            long_mask = (close > prior_high) & (close.shift(1) <= prior_high.shift(1))
        else:
            short_mask = (close < prior_low) & (close.shift(1) >= prior_low.shift(1))
    else:
        raise ValueError(f"Unsupported candidate family: {family}")
    events = [{"index": int(i), "pattern": candidate.name, "side": "LONG"}
              for i in frame.index[long_mask.fillna(False)]]
    events += [{"index": int(i), "pattern": candidate.name, "side": "SHORT"}
               for i in frame.index[short_mask.fillna(False)]]
    return sorted(events, key=lambda event: event["index"])


def discover(frame):
    """Generate the pre-declared candidate events from supplied OHLC candles."""
    if len(frame) < 100:
        raise ValueError("At least 100 candles are required for discovery warm-up.")
    if not {"open", "high", "low", "close"}.issubset(frame.columns):
        raise ValueError("Frame must contain OHLC columns.")
    return [(candidate, candidate_events(frame, candidate))
            for candidate in candidate_grid()]
