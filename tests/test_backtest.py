import numpy as np
import pandas as pd
import pytest

from src.backtest import (SignalUsesFutureData, backtest, fake_bars, lookahead_guard, plant_edge)
from src.signals import core_signal


def bars_from(opens, closes):
    idx = pd.date_range("2021-01-01", periods=len(opens), freq="D")
    return pd.DataFrame({"open": opens, "close": closes, "high": np.maximum(opens, closes),
                         "low": np.minimum(opens, closes)}, index=idx)


def flag_signal(flags):
    def signal(df):
        return flags.reindex(df.index)
    return signal


def test_fake_bars_formula():
    df, flags = fake_bars(7)
    rng = np.random.default_rng(7)
    om, cm = rng.normal(0, 0.005, 1500), rng.normal(0, 0.008, 1500)
    assert abs(df["open"].iloc[0] - 100 * (1 + om[0])) < 1e-9
    assert abs(df["close"].iloc[0] - df["open"].iloc[0] * (1 + cm[0])) < 1e-9
    assert abs(df["open"].iloc[1] - df["close"].iloc[0] * (1 + om[1])) < 1e-9
    assert (df["high"] >= df[["open", "close"]].max(axis=1)).all()
    assert len(df) == 1500 and 100 < flags.sum() < 200


def test_flag_trade_buys_next_open_sells_open_after():
    df = bars_from([10, 10, 11, 12.1, 12.1], [10, 10, 11, 12, 12])
    flags = pd.Series([False, True, False, False, False], index=df.index)   # flag at close of day 1
    res = backtest(df, flag_signal(flags), cost=0.001, start_money=1000, bars_per_year=365, guard=False)
    t = res.trades.iloc[0]
    assert (t.entry_date, t.exit_date) == (df.index[2], df.index[3])
    assert abs(t.ret - ((1 - 0.001) ** 2 * 12.1 / 11 - 1)) < 1e-12
    assert len(res.trades) == 1


def test_consecutive_flags_are_separate_trades():
    df = bars_from([10] * 6, [10] * 6)
    flags = pd.Series([False, True, True, False, False, False], index=df.index)
    res = backtest(df, flag_signal(flags), cost=0.001, start_money=1000, bars_per_year=365, guard=False)
    assert len(res.trades) == 2 and abs(res.report["fees_paid"] - 1000 * 0.001 * 4 * 0.9995) < 2.0


def test_planted_edge_adds_one_percent_per_trade_no_cost():
    df, flags = fake_bars(7)
    planted = plant_edge(df, flags)
    res = backtest(planted, flag_signal(flags), cost=0.0, start_money=1000, bars_per_year=365, guard=False)
    base = backtest(df, flag_signal(flags), cost=0.0, start_money=1000, bars_per_year=365, guard=False)
    assert abs((res.trades.ret - base.trades.ret).mean()) > 0  # shifted
    # each planted trade is exactly 1.01x the unplanted trade's price ratio
    ratio = (1 + res.trades.ret.to_numpy()) / (1 + base.trades.ret.to_numpy())
    assert np.allclose(ratio, 1.01)


def test_holdings_switch_trades_at_next_open_and_costs():
    df = bars_from([10, 10, 12, 12, 9, 9], [10, 11, 12, 12, 9, 9])
    df["sma_dummy"] = 0
    tgt = pd.Series(["A", "A", "CASH", "CASH", "A", "A"], index=df.index, dtype=object)
    res = backtest({"A": df}, lambda b: tgt.reindex(b["A"].index), cost=0.0, start_money=100,
                   bars_per_year=365, cash_ticker="CASH", guard=False)
    # day0 close says A -> buy open day1 (10); day1 close says A; day1->day2 hold; day2 close says CASH -> sell open day3 (12)
    assert len(res.trades) == 1 and res.trades.iloc[0].exit_date == df.index[3]
    assert abs(res.report["end_equity"] - 100 * 12 / 10) < 1e-9


def test_guard_stops_cheating_signal():
    df, flags = fake_bars(7)
    planted = plant_edge(df, flags)
    cheat = lambda b: b["close"].shift(-1) > b["close"]
    with pytest.raises(SignalUsesFutureData, match="signal uses future data"):
        lookahead_guard(cheat, planted, cache=pytest.importorskip("pathlib").Path("/nonexistent/x.json"))


def test_guard_passes_trend_switch_and_caches(tmp_path):
    df, _ = fake_bars(8)
    sig = core_signal("X", "CASH", 50)
    cache = tmp_path / "g.json"
    assert lookahead_guard(sig, {"X": df}, cache=cache) == "checked"
    assert lookahead_guard(sig, {"X": df}, cache=cache) == "cached"
    assert lookahead_guard(core_signal("X", "CASH", 60), {"X": df}, cache=cache) == "checked"  # new settings -> new check
