"""signals.py - the one place signal and measurement code lives.

The backtest and the bot both import from here. Everything is causal: a value
on day t uses only closes up to day t (except where a docstring says it uses
the previous day on purpose).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(close: pd.Series, length: int = 200) -> pd.Series:
    """Simple moving average of the close (the 'line')."""
    return close.rolling(length, min_periods=length).mean()


def above_line(close: pd.Series, length: int = 200) -> pd.Series:
    """True when the day's close is above that day's line. False while the line is not ready."""
    return close > sma(close, length)


def rsi(close: pd.Series, period: int = 2) -> pd.Series:
    """RSI with Wilder's smoothing (seeded with the simple mean of the first `period` changes)."""
    d = close.diff().to_numpy()
    gain = np.where(d > 0, d, 0.0)
    loss = np.where(d < 0, -d, 0.0)
    n = len(close)
    out = np.full(n, np.nan)
    if n <= period:
        return pd.Series(out, index=close.index)
    ag = gain[1 : period + 1].mean()
    al = loss[1 : period + 1].mean()
    for i in range(period, n):
        if i > period:
            ag = (ag * (period - 1) + gain[i]) / period
            al = (al * (period - 1) + loss[i]) / period
        if al == 0:
            out[i] = 100.0 if ag > 0 else 50.0
        else:
            out[i] = 100.0 - 100.0 / (1.0 + ag / al)
    return pd.Series(out, index=close.index)


def uptrend_days(close: pd.Series, length: int = 200) -> pd.Series:
    """1.0 on an uptrend day, 0.0 on a downtrend day, NaN while there is no line yet.

    Uses the PREVIOUS close against the PREVIOUS day's line, so a day's own
    move never decides its label.
    """
    prev_close = close.shift(1)
    prev_line = sma(close, length).shift(1)
    out = (prev_close > prev_line).astype(float)
    out[prev_line.isna()] = np.nan
    return out


def volatility(returns: pd.Series, bars_per_year: int, window: int = 20) -> pd.Series:
    """Std of the last `window` returns times sqrt(bars per year)."""
    return returns.rolling(window, min_periods=window).std() * np.sqrt(bars_per_year)


def wild_days(close: pd.Series, bars_per_year: int, window: int = 20, lookback: int = 365) -> pd.Series:
    """1.0 on a wild day (window-vol above its own median over the previous `lookback` days), 0.0 calm, NaN if not ready."""
    vol = volatility(close.pct_change(), bars_per_year, window)
    med = vol.shift(1).rolling(lookback, min_periods=lookback).median()
    out = (vol > med).astype(float)
    out[med.isna() | vol.isna()] = np.nan
    return out


def annualized_return(returns: pd.Series, bars_per_year: int) -> float:
    """Average of those days' returns times bars per year."""
    r = returns.dropna()
    return float(r.mean() * bars_per_year) if len(r) else float("nan")


def return_per_year(returns: pd.Series, bars_per_year: int) -> float:
    """(ending equity / starting equity) ** (bars per year / the run's bars) - 1."""
    r = returns.dropna()
    if not len(r):
        return float("nan")
    equity = float((1 + r).prod())
    return equity ** (bars_per_year / len(r)) - 1


def max_drawdown(returns: pd.Series) -> float:
    """Largest fall from an equity peak, as a positive fraction (closes only)."""
    eq = np.concatenate([[1.0], (1 + returns.dropna()).cumprod().to_numpy()])
    peak = np.maximum.accumulate(eq)
    return float(((peak - eq) / peak).max())


def profit_factor(trade_returns: pd.Series) -> float:
    wins = trade_returns[trade_returns > 0].sum()
    losses = -trade_returns[trade_returns < 0].sum()
    return float(wins / losses) if losses > 0 else float("inf")


# --------------------------------------------------------------------------
# The trend switch (the core). Used by the backtest and, later, the bot.
# --------------------------------------------------------------------------
def trend_switch(bars: dict[str, pd.DataFrame], engine: str, safe: str, line_length: int = 200,
                 kind: str = "sma", fast: int = 50) -> pd.Series:
    """At each close: hold the engine if it is "above its line", otherwise hold the safe asset.

    kind="sma"   : close above its `line_length`-day simple average (the core).
    kind="ema"   : close above its `line_length`-day exponential average (a neighbor).
    kind="cross" : the `fast`-day average above the `line_length`-day average (a neighbor).
    Returns the ticker to hold after each close; the backtest trades it at the next open.
    While the line is not ready the engine is not above it, so the safe asset is held.
    """
    close = bars[engine]["close"]
    if kind == "sma":
        above = close > sma(close, line_length)
    elif kind == "ema":
        above = close > close.ewm(span=line_length, adjust=False, min_periods=line_length).mean()
    elif kind == "cross":
        above = sma(close, fast) > sma(close, line_length)
    else:
        raise ValueError(f"unknown trend kind {kind!r}")
    return pd.Series(np.where(above, engine, safe), index=close.index, dtype=object)


def core_signal(engine: str, safe: str, line_length: int = 200, kind: str = "sma", fast: int = 50):
    """A signal(bars) function for src/backtest.py. engine, safe and line_length are settings."""
    def signal(bars):
        return trend_switch(bars, engine, safe, line_length, kind, fast)
    return signal


def load_core(path=None) -> dict:
    """Read the core (engine, safe asset, line_days) from config/system.yaml."""
    import yaml
    from src.settings import ROOT
    cfg = yaml.safe_load((path or ROOT / "config" / "system.yaml").read_text())
    core = cfg["core"] if "core" in cfg else cfg
    return {"engine": core["engine"], "safe": core["safe"],
            "line_length": int(core.get("line_days", core.get("line_length")))}


# --------------------------------------------------------------------------
# Sleeve families. Every number is a setting (config/sleeves.yaml).
# A sleeve signal returns, per close, a code: "E" = entry condition true, "X" = exit condition
# true, "EX" = both, "" = neither. The backtest decides what to do with them (entries only when
# flat, exits only when in a trade; the time stop and the broker stop live in the simulator).
# --------------------------------------------------------------------------
def sleeve_params(path=None) -> dict:
    import yaml
    from src.settings import ROOT
    return yaml.safe_load((path or ROOT / "config" / "sleeves.yaml").read_text())


def _codes(entry: pd.Series, exit_: pd.Series) -> pd.Series:
    arr = np.select([entry & exit_, entry, exit_], ["EX", "E", "X"], default="")
    return pd.Series(arr, index=entry.index, dtype=object)


def dip_buy_signal(rsi_below: float, line_length: int, exit_sma: int, rsi_period: int = 2, **_unused):
    """DIP-BUY (tickers that SNAP BACK): enter after RSI(rsi_period) < rsi_below while above the line;
    exit after a close above the exit_sma-day simple average."""
    def signal(bars):
        close = bars["close"]
        entry = (rsi(close, rsi_period) < rsi_below) & (close > sma(close, line_length))
        exit_ = close > sma(close, exit_sma)
        return _codes(entry, exit_)
    return signal


def breakout_signal(entry_lookback: int, exit_lookback: int, line_length: int, **_unused):
    """BREAKOUT (tickers that KEEP GOING): enter on the highest close of the last entry_lookback days
    (counting that day) while above the line; exit on the lowest close of the last exit_lookback days
    (counting that day) or a close below the line."""
    def signal(bars):
        close = bars["close"]
        line = sma(close, line_length)
        entry = (close >= close.rolling(entry_lookback, min_periods=entry_lookback).max()) & (close > line)
        exit_ = (close <= close.rolling(exit_lookback, min_periods=exit_lookback).min()) | (close < line)
        return _codes(entry, exit_)
    return signal


SLEEVE_FAMILIES = {"dip_buy": dip_buy_signal, "breakout": breakout_signal}


def sleeve_signal(family: str, params: dict):
    """signal(bars) for a family from its settings dict (extra keys such as stop_pct are ignored)."""
    return SLEEVE_FAMILIES[family](**params)
