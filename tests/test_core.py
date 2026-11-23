import numpy as np
import pandas as pd

from src.backtest import backtest, fake_bars
from src.core import pick_safe, save_core, switch_list, window_stats
from src.signals import core_signal, trend_switch


def test_trend_variants_shapes():
    df, _ = fake_bars(3)
    for kind in ("sma", "ema", "cross"):
        s = trend_switch({"X": df}, "X", "CASH", 100, kind=kind, fast=20)
        assert set(s.unique()) <= {"X", "CASH"} and s.iloc[0] == "CASH"      # line not ready -> safe
    cross = trend_switch({"X": df}, "X", "CASH", 100, kind="cross", fast=20)
    assert (cross == "X").sum() > 0


def test_trade_from_starts_late_with_ready_line():
    df, _ = fake_bars(3)
    sig = core_signal("X", "CASH", 50)
    start = df.index[300]
    r = backtest({"X": df}, sig, cost=0.0, start_money=100, bars_per_year=365, cash_ticker="CASH", guard=False, trade_from=start)
    assert r.equity.index[0] == start and len(r.equity) == len(df) - 300
    # first position is the signal at the close before the start
    assert r.held.iloc[0] == sig({"X": df}).iloc[299]


def test_equity_slice_matches_full_run_on_the_overlap():
    df, _ = fake_bars(4)
    sig = core_signal("X", "CASH", 50)
    kw = dict(cost=0.001, start_money=100, bars_per_year=365, cash_ticker="CASH", guard=False)
    full = backtest({"X": df}, sig, trade_from=df.index[100], **kw)
    short = backtest({"X": df.iloc[:900]}, sig, trade_from=df.index[100], **kw)
    assert np.allclose(full.equity.iloc[: len(short.equity)].to_numpy(), short.equity.to_numpy())


def test_switch_list_ignores_first_buy():
    held = pd.Series(["X", "X", "CASH", "CASH", "X"], index=pd.date_range("2021-01-01", periods=5), dtype=object)
    sw = switch_list(held)
    assert [(x["from_"], x["to"]) for x in sw] == [("X", "CASH"), ("CASH", "X")]


def test_window_stats_uses_equity_before_the_window():
    eq = pd.Series([100, 110, 121, 60.5], index=pd.date_range("2021-01-01", periods=4))
    st = window_stats(eq, eq.index[2], eq.index[3], 100, 365)
    assert abs(st["total_return"] - (60.5 / 110 - 1)) < 1e-12 and not st["makes_money"]
    assert abs(st["max_drawdown"] - 0.5) < 1e-12


def test_pick_safe_rules():
    idx = pd.date_range("2021-01-01", periods=600)
    rng = np.random.default_rng(1)
    eng = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.02, 600)), index=idx)
    mirror = pd.Series(100 * np.cumprod(1 - eng.pct_change().fillna(0) * 0.5 + 0.0005), index=idx)   # moves against the engine
    follower = pd.Series(100 * np.cumprod(1 + eng.pct_change().fillna(0) * 0.9 + 0.0005), index=idx)  # correlated -> rejected
    flat = pd.Series(100 * np.cumprod(1 - 0.0002 + rng.normal(0, 0.001, 600)), index=idx)           # loses to cash on those days
    chosen, rows = pick_safe(eng, {"MIRROR": mirror, "FOLLOW": follower, "FLAT": flat}, idx[0], idx[-1], 365)
    by = {r["ticker"]: r for r in rows}
    assert not by["FOLLOW"]["eligible"] and by["FOLLOW"]["correlation"] > 0.5
    assert not by["FLAT"]["eligible"]
    assert chosen == "MIRROR"
    assert pick_safe(eng, {"FOLLOW": follower}, idx[0], idx[-1], 365)[0] is None       # none qualifies -> cash


def test_save_core_keeps_other_keys(tmp_path, monkeypatch):
    import src.core as core
    p = tmp_path / "system.yaml"
    p.write_text("sleeves:\n  a: 1\n")
    monkeypatch.setattr(core, "SYSTEM_YAML", p)
    save_core("ETH/USDT", "USDT", 200)
    import yaml
    d = yaml.safe_load(p.read_text())
    assert d["sleeves"] == {"a": 1} and d["core"] == {"engine": "ETH/USDT", "safe": "USDT", "line_days": 200}
