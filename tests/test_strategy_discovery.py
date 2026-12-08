import pandas as pd
import pytest
from app.strategy_discovery import candidate_grid, candidate_events, discover


def sample_frame(n=240):
    close = [100 + i * 0.15 + (2 if (i // 12) % 2 else -2) for i in range(n)]
    return pd.DataFrame({"open": close, "high": [x+1 for x in close],
                         "low": [x-1 for x in close], "close": close})


def test_grid_has_15_candidates_and_five_families():
    grid = candidate_grid()
    assert len(grid) == 15
    assert {x.family for x in grid} == {"ema_crossover", "rsi_recovery",
        "rsi_rejection", "close_breakout", "close_breakdown"}


def test_discovery_requires_100_candles():
    with pytest.raises(ValueError, match="100 candles"):
        discover(sample_frame(99))


def test_past_events_do_not_change_when_future_prices_change():
    frame = sample_frame()
    candidate = candidate_grid()[0]
    before = candidate_events(frame, candidate)
    changed = frame.copy()
    changed.loc[180:, ["open", "high", "low", "close"]] += 10000
    after = candidate_events(changed, candidate)
    assert [x for x in before if x["index"] < 180] == [
        x for x in after if x["index"] < 180]


def test_discover_returns_every_candidate():
    assert len(discover(sample_frame())) == len(candidate_grid())
