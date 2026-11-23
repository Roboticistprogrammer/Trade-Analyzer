import numpy as np
import pandas as pd
import pytest

from src import gates
from src.backtest import SignalUsesFutureData, _run_trades, backtest_trades, fake_bars, lookahead_guard
from src.signals import breakout_signal, dip_buy_signal, sleeve_params, sleeve_signal


def mk(o, h, l, c):
    idx = pd.date_range("2022-01-01", periods=len(o), freq="D")
    return pd.DataFrame(dict(open=o, high=h, low=l, close=c), index=idx)


def codes(df, entries=(), exits=()):
    return pd.Series([("E" if i in entries else "") + ("X" if i in exits else "") for i in range(len(df))],
                     index=df.index, dtype=object)


def run(df, cd, max_hold=None, stop=0.08, cost=0.0):
    return _run_trades(df, cd, cost, 1000.0, 365, max_hold, stop)


def test_entry_next_open_exit_next_open():
    df = mk([10, 10, 11, 12, 13, 14], [10, 11, 12, 13, 14, 15], [9.9, 10, 11, 12, 13, 14], [10, 11, 12, 13, 14, 15])
    r = run(df, codes(df, entries={0}, exits={3}))
    t = r.trades.iloc[0]
    assert (t.entry_date, t.exit_date) == (df.index[1], df.index[4]) and t.entry_price == 10 and t.exit_price == 13
    assert abs(r.report["end_equity"] - 1300) < 1e-9


def test_stop_counts_from_entry_day_and_fills_at_stop():
    df = mk([10, 10, 10, 10], [10, 10, 10, 10], [10, 9.0, 10, 10], [10, 9.5, 10, 10])   # entry bar (1) low 9.0 < 9.2
    r = run(df, codes(df, entries={0}), stop=0.08)
    t = r.trades.iloc[0]
    assert t.reason == "stop" and t.exit_date == df.index[1] and abs(t.exit_price - 9.2) < 1e-12


def test_gap_below_stop_fills_at_open():
    df = mk([10, 10, 8.0, 8.0], [10, 10, 8, 8], [10, 9.9, 8, 8], [10, 9.9, 8, 8])
    r = run(df, codes(df, entries={0}), stop=0.08)
    t = r.trades.iloc[0]
    assert t.reason == "stop" and t.exit_date == df.index[2] and t.exit_price == 8.0


def test_time_exit_on_tenth_close_sells_next_open():
    n = 20
    df = mk([10.0] * n, [10.0] * n, [10.0] * n, [10.0] * n)
    r = run(df, codes(df, entries={0}), max_hold=10)
    t = r.trades.iloc[0]
    # buy open of bar 1 (close #1 is bar 1) -> 10th close is bar 10 -> sell open of bar 11
    assert t.entry_date == df.index[1] and t.exit_date == df.index[11] and t.reason == "time"


def test_one_trade_at_a_time_and_reentry_after_exit():
    n = 12
    df = mk([10.0] * n, [10.0] * n, [10.0] * n, [10.0] * n)
    r = run(df, codes(df, entries={0, 1, 2, 5}, exits={3}))
    # entries at closes 1 and 2 are ignored (in the trade); exit flagged at close 3 -> sold open 4; entry at close 5 -> bought open 6
    assert list(r.trades.entry_date) == [df.index[1]]
    assert list(r.trades.exit_date) == [df.index[4]]
    assert r.report['end_equity'] == 1000.0


def test_cost_on_both_sides():
    df = mk([10, 10, 10, 10], [10] * 4, [10] * 4, [10] * 4)
    r = _run_trades(df, codes(df, entries={0}, exits={1}), 0.001, 1000.0, 365, None, 0.08)
    assert abs(r.trades.ret.iloc[0] - ((1 - 0.001) ** 2 - 1)) < 1e-12


def test_family_signals_use_settings_and_codes():
    p = sleeve_params()
    assert p["dip_buy"]["rsi_below"] == 10 and p["dip_buy"]["max_hold"] == 10 and p["dip_buy"]["stop_pct"] == 0.08
    assert p["breakout"]["entry_lookback"] == 50 and p["breakout"]["exit_lookback"] == 20 and p["breakout"]["stop_pct"] == 0.10
    df, _ = fake_bars(5)
    for fam in ("dip_buy", "breakout"):
        c = sleeve_signal(fam, p[fam])(df)
        assert set(c.unique()) <= {"", "E", "X", "EX"} and (c.str.contains("E")).any()


def test_guard_passes_families_and_stops_a_cheat(tmp_path):
    df, _ = fake_bars(6)
    p = sleeve_params()
    cache = tmp_path / "g.json"
    for fam in ("dip_buy", "breakout"):
        assert lookahead_guard(sleeve_signal(fam, p[fam]), df, cache=cache) == "checked"
    cheat = lambda b: pd.Series(np.where(b["close"].shift(-1) > b["close"], "E", ""), index=b.index, dtype=object)
    with pytest.raises(SignalUsesFutureData):
        lookahead_guard(cheat, df, cache=tmp_path / "h.json")


def test_trade_from_equals_slice_of_full_run():
    df, _ = fake_bars(7)
    sig = breakout_signal(20, 10, 50)
    kw = dict(cost=0.001, start_money=1000, bars_per_year=365, stop_pct=0.1, guard=False)
    full = backtest_trades(df, sig, trade_from=df.index[300], **kw)
    short = backtest_trades(df.iloc[:900], sig, trade_from=df.index[300], **kw)
    assert np.allclose(full.equity.iloc[: len(short.equity)].to_numpy(), short.equity.to_numpy())


# ---- gates ----
def cand(family="breakout", fits=True, total=0.5, trades=10, pf=2.0, dd=0.2, neigh=(0.1, 0.2), test=None):
    c = dict(ticker="X", family=family, fits=fits, train=dict(total_return=total, trades=trades, profit_factor=pf, max_drawdown=dd))
    c["_neigh"], c["_test"] = [dict(total_return=x) for x in neigh], test or dict(total_return=0.1, max_drawdown=0.3)
    return c


def test_gates_funnel_order_and_counts():
    p = gates.GateParams()
    cands = [cand(fits=False), cand(total=-0.1), cand(trades=5), cand(pf=1.1), cand(neigh=(0.1, -0.2)),
             cand(test=dict(total_return=-0.01, max_drawdown=0.1)), cand(test=dict(total_return=0.2, max_drawdown=0.5)),
             cand(), cand(family="dip_buy", trades=14), cand(family="dip_buy", trades=15)]
    f = gates.run_gates(cands, p, neighbors_fn=lambda c: c["_neigh"], locked_fn=lambda c: c["_test"])
    assert f == [("candidates", 10), ("fits", 9), ("profitable", 8), ("enough_trades", 6), ("profit_factor", 5),
                 ("neighbors", 4), ("locked_test", 2)]
    stops = [c["stopped_at"] for c in cands]
    assert stops == ["fits", "profitable", "enough_trades", "profit_factor", "neighbors", "locked_test", "locked_test",
                     None, "enough_trades", None]


def test_locked_test_only_computed_for_survivors():
    p, seen = gates.GateParams(), []
    cands = [cand(total=-1), cand()]
    gates.run_gates(cands, p, neighbors_fn=lambda c: c["_neigh"], locked_fn=lambda c: seen.append(c) or c["_test"])
    assert len(seen) == 1


def test_gate_params_from_yaml():
    p = gates.GateParams.from_yaml()
    assert p.min_trades == {"dip_buy": 15, "breakout": 6} and p.min_profit_factor == 1.3 and p.max_dd_multiple == 2.0
