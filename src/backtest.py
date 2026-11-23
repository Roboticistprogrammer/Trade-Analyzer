"""backtest.py - the backtester and its look-ahead guard.

Backtest rules (every run follows these):
- A signal is worked out at a bar's CLOSE and traded at the NEXT bar's OPEN.
- Long only, no leverage, no shorting. One asset held at a time (or cash).
- Cost: `cost` (a fraction of the traded value) on every buy and every sell.
- Idle money sits in the cash ticker and earns nothing.
- Equity is marked at each close. Money out is only counted once sold.
- Trades still open on the last bar are in the equity but not in the trade list.

Two kinds of signal, told apart by what they return:
- bool Series (a "flag" on a close): buy at the next open, sell at the open
  after that. Every flag is its own trade, even when two touch.
- Series of tickers (what to hold after each close): switch at the next open.

Look-ahead guard: the first time a signal is used, 30 random days (seed 7) are
re-worked using only the data up to that day and compared with the value worked
out from all the data. Any difference stops the run with "signal uses future
data". A signal that passed is not checked again unless its code changes.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.settings import ROOT
from src.signals import max_drawdown, profit_factor, return_per_year

GUARD_CACHE = ROOT / "logs" / "lookahead_guard.json"


class SignalUsesFutureData(Exception):
    """Raised by the guard."""


@dataclass
class Result:
    equity: pd.Series
    trades: pd.DataFrame
    report: dict
    held: pd.Series | None = None    # what was held during each bar (holding signals only)


# ---------------------------------------------------------------- guard ----
def _cell(v) -> str:
    if isinstance(v, (str, int, float, bool, type(None))):
        return repr(v)
    if isinstance(v, (pd.Series, pd.DataFrame, np.ndarray)):
        return hashlib.sha256(pd.util.hash_array(np.asarray(v).ravel().astype(str))).hexdigest()
    return type(v).__name__


def fingerprint(signal) -> str:
    """Hash of everything that defines the signal's code (its own, plus its module)."""
    parts = []
    try:
        parts.append(inspect.getsource(sys.modules[signal.__module__]))
    except (OSError, TypeError, KeyError):
        pass
    code = getattr(signal, "__code__", None)
    if code is not None:
        parts += [code.co_code.hex(), repr(code.co_consts), repr(code.co_names)]
    for cell in getattr(signal, "__closure__", None) or ():
        try:
            parts.append(_cell(cell.cell_contents))
        except ValueError:
            pass
    return hashlib.sha256("\x00".join(parts).encode()).hexdigest()


def _cut(bars, date):
    if isinstance(bars, dict):
        return {k: v.loc[:date] for k, v in bars.items()}
    return bars.loc[:date]


def _same(a, b) -> bool:
    na = a is None or (isinstance(a, float) and np.isnan(a))
    nb = b is None or (isinstance(b, float) and np.isnan(b))
    return (na and nb) if (na or nb) else bool(a == b)


def lookahead_guard(signal, bars, *, seed: int = 7, n_days: int = 30, cache=GUARD_CACHE, label: str = "") -> str:
    """Returns 'checked' or 'cached'; raises SignalUsesFutureData('signal uses future data')."""
    key = fingerprint(signal)
    try:
        known = json.loads(cache.read_text())
    except (OSError, ValueError):
        known = {}
    if key in known:
        return "cached"
    full = signal(bars)
    days = np.random.default_rng(seed).choice(len(full), size=min(n_days, len(full)), replace=False)
    for d in sorted(days):
        date = full.index[d]
        part = signal(_cut(bars, date))
        if len(part) == 0 or not _same(part.iloc[-1], full.iloc[d]):
            raise SignalUsesFutureData("signal uses future data")
    known[key] = {"label": label, "seed": seed, "days": int(len(days))}
    cache.parent.mkdir(exist_ok=True)
    cache.write_text(json.dumps(known, indent=1))
    return "checked"


# ------------------------------------------------------------ simulation ----
def _report(equity, trades, start_money, bars_per_year, fees, in_market) -> dict:
    r = equity.pct_change()
    r.iloc[0] = equity.iloc[0] / start_money - 1
    rpy, dd = return_per_year(r, bars_per_year), max_drawdown(r)
    t = trades
    return dict(
        start_equity=start_money, end_equity=float(equity.iloc[-1]),
        total_return=float(equity.iloc[-1] / start_money - 1),
        return_per_year=rpy, max_drawdown=dd, return_per_drawdown=rpy / dd if dd else float("nan"),
        profit_factor=profit_factor(t["pnl"]) if len(t) else float("nan"),
        trades=int(len(t)), win_rate=float((t["ret"] > 0).mean()) if len(t) else float("nan"),
        avg_trade=float(t["ret"].mean()) if len(t) else float("nan"),
        fees_paid=float(fees), bars=int(len(equity)), exposure=float(np.mean(in_market)),
    )


def _run_flags(df, flags, cost, start_money, bars_per_year) -> Result:
    o, c, f = df["open"].to_numpy(), df["close"].to_numpy(), flags.to_numpy(dtype=bool)
    n = len(df)
    cash, units, spent, entry_i, fees = float(start_money), 0.0, 0.0, 0, 0.0
    equity, held, trades = np.empty(n), np.zeros(n, dtype=bool), []
    for i in range(n):
        if units > 0:                                   # sell at this open
            gross = units * o[i]
            fee = gross * cost
            cash, fees, units = gross - fee, fees + fee, 0.0
            trades.append(dict(ticker="asset", entry_date=df.index[entry_i], exit_date=df.index[i],
                               entry_price=o[entry_i], exit_price=o[i], spent=spent,
                               pnl=cash - spent, ret=cash / spent - 1))
        if i > 0 and f[i - 1]:                          # buy at this open
            fee = cash * cost
            spent, units, fees, cash, entry_i = cash, (cash - fee) / o[i], fees + fee, 0.0, i
        equity[i] = cash + units * c[i]
        held[i] = units > 0
    eq = pd.Series(equity, index=df.index, name="equity")
    t = pd.DataFrame(trades)
    return Result(eq, t, _report(eq, t, start_money, bars_per_year, fees, held))


def _run_holdings(bars, target, cost, start_money, bars_per_year, cash_ticker, first_want=None) -> Result:
    names = [k for k in bars]
    idx = bars[names[0]].index
    for k in names[1:]:
        idx = idx.intersection(bars[k].index)
    o = {k: bars[k]["open"].reindex(idx).to_numpy() for k in names}
    c = {k: bars[k]["close"].reindex(idx).to_numpy() for k in names}
    tgt = target.reindex(idx).to_numpy(dtype=object)
    n = len(idx)
    held, cash, units, spent, entry_i, fees = cash_ticker, float(start_money), 0.0, 0.0, 0, 0.0
    equity, in_mkt, trades, held_arr = np.empty(n), np.zeros(n, dtype=bool), [], np.empty(n, dtype=object)
    for i in range(n):
        want = tgt[i - 1] if i > 0 else (cash_ticker if first_want is None else first_want)
        if want is None or (isinstance(want, float) and np.isnan(want)):
            want = cash_ticker
        if want != held:
            if held != cash_ticker:                     # sell what we hold
                gross = units * o[held][i]
                fee = gross * cost
                cash, fees, units = gross - fee, fees + fee, 0.0
                trades.append(dict(ticker=held, entry_date=idx[entry_i], exit_date=idx[i],
                                   entry_price=o[held][entry_i], exit_price=o[held][i], spent=spent,
                                   pnl=cash - spent, ret=cash / spent - 1))
            if want != cash_ticker:                     # buy the new one
                fee = cash * cost
                spent, units, fees, cash, entry_i = cash, (cash - fee) / o[want][i], fees + fee, 0.0, i
            held = want
        equity[i] = cash + (units * c[held][i] if held != cash_ticker else 0.0)
        in_mkt[i] = held != cash_ticker
        held_arr[i] = held
    eq = pd.Series(equity, index=idx, name="equity")
    t = pd.DataFrame(trades)
    return Result(eq, t, _report(eq, t, start_money, bars_per_year, fees, in_mkt), pd.Series(held_arr, index=idx, name="held"))


def backtest(bars, signal, *, cost: float, start_money: float, bars_per_year: int,
             cash_ticker: str | None = None, guard: bool = True, label: str = "",
             trade_from=None) -> Result:
    """bars: a DataFrame (flag signals) or {ticker: DataFrame} (holding signals).

    trade_from (holding signals only): the signal is worked out on ALL the bars given (so a 200-day
    line is ready on day one), but trading and equity start at the first bar on or after this date.
    The first position is whatever the signal said at the close just before it.
    """
    if guard:
        lookahead_guard(signal, bars, label=label)
    sig = signal(bars)
    if sig.dtype == bool:
        return _run_flags(bars, sig, cost, start_money, bars_per_year)
    first_want = None
    if trade_from is not None:
        pos = int(sig.index.searchsorted(pd.Timestamp(trade_from)))
        first_want = sig.iloc[pos - 1] if pos > 0 else None
        d0 = sig.index[pos]
        bars = {k: v.loc[d0:] for k, v in bars.items()}
        sig = sig.loc[d0:]
    return _run_holdings(bars, sig, cost, start_money, bars_per_year, cash_ticker, first_want)


# ---------------------------------------------------------- trade sleeves ----
TRADE_COLS = ["ticker", "entry_date", "exit_date", "entry_price", "exit_price", "reason",
              "bars_held", "spent", "proceeds", "pnl", "ret"]


def _run_trades(df, codes, cost, start_money, bars_per_year, max_hold, stop_pct, first_pending=False,
                ticker="asset") -> Result:
    """One trade at a time, fully invested when in a trade, flat (earning nothing) otherwise.

    - entry code "E" at a close while flat -> buy at the next open
    - exit code "X" at a close, or the `max_hold`-th close in the trade (the entry day's close is #1)
      -> sell at the next open
    - stop: `stop_pct` below the entry price, held at the broker, counts from the ENTRY DAY. If the
      bar's low touches it the sale is at the stop price (at the open if the bar gaps below it).
    - a trade still open on the last bar is in the equity but not in the trade list
    """
    o, l, c = df["open"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    code = codes.to_numpy(dtype=object)
    n = len(df)
    cash, units, spent, fees = float(start_money), 0.0, 0.0, 0.0
    in_pos, entry_i, stop, ncl = False, 0, 0.0, 0
    pend_buy, pend_sell = bool(first_pending), None
    equity, in_mkt, trades = np.empty(n), np.zeros(n, dtype=bool), []

    def sell(i, price, reason):
        nonlocal cash, units, fees, in_pos
        gross = units * price
        fee = gross * cost
        cash, fees, units, in_pos = gross - fee, fees + fee, 0.0, False
        trades.append(dict(ticker=ticker, entry_date=df.index[entry_i], exit_date=df.index[i],
                           entry_price=o[entry_i], exit_price=price, reason=reason, bars_held=i - entry_i,
                           spent=spent, proceeds=cash, pnl=cash - spent, ret=cash / spent - 1))

    for i in range(n):
        if in_pos and pend_sell:
            sell(i, o[i], pend_sell)
        pend_sell = None
        if pend_buy and not in_pos:
            fee = cash * cost
            spent, units, fees, cash = cash, (cash - fee) / o[i], fees + fee, 0.0
            entry_i, stop, ncl, in_pos = i, o[i] * (1 - stop_pct), 0, True
        pend_buy = False
        if in_pos:
            if i > entry_i and o[i] <= stop:
                sell(i, o[i], "stop")
            elif l[i] <= stop:
                sell(i, stop, "stop")
        if in_pos:
            ncl += 1
            equity[i], in_mkt[i] = cash + units * c[i], True
            if "X" in code[i]:
                pend_sell = "rule"
            elif max_hold and ncl >= max_hold:
                pend_sell = "time"
        else:
            equity[i] = cash
            if "E" in code[i] and i < n - 1:
                pend_buy = True
    eq = pd.Series(equity, index=df.index, name="equity")
    t = pd.DataFrame(trades, columns=TRADE_COLS)
    return Result(eq, t, _report(eq, t, start_money, bars_per_year, fees, in_mkt))


def backtest_trades(bars: pd.DataFrame, signal, *, cost: float, start_money: float, bars_per_year: int,
                    stop_pct: float, max_hold: int | None = None, guard: bool = True, label: str = "",
                    trade_from=None, ticker: str = "asset") -> Result:
    """Run a sleeve signal (codes "E"/"X"/"EX"/"") with the trade rules of `_run_trades`.

    trade_from: the signal is worked out on all the bars given, trading starts at the first bar on or
    after this date (a flagged entry on the close just before it is honoured)."""
    if guard:
        lookahead_guard(signal, bars, label=label)
    codes = signal(bars)
    first_pending = False
    if trade_from is not None:
        pos = int(codes.index.searchsorted(pd.Timestamp(trade_from)))
        first_pending = pos > 0 and "E" in codes.iloc[pos - 1]
        bars, codes = bars.iloc[pos:], codes.iloc[pos:]
    return _run_trades(bars, codes, cost, start_money, bars_per_year, max_hold, stop_pct, first_pending, ticker)


# ------------------------------------------------------------- fake data ----
def fake_bars(seed: int, n: int = 1500) -> tuple[pd.DataFrame, pd.Series]:
    """1,500 days of fake bars plus random flags. Draw order matters: open moves, close moves, flags."""
    rng = np.random.default_rng(seed)
    open_moves = rng.normal(0, 0.005, n)
    close_moves = rng.normal(0, 0.008, n)
    flags = rng.random(n) < 0.10
    o, c, prev = np.empty(n), np.empty(n), 100.0
    for i in range(n):
        o[i] = prev * (1 + open_moves[i])
        c[i] = o[i] * (1 + close_moves[i])
        prev = c[i]
    idx = pd.date_range("2020-01-01", periods=n, freq="D", name="date")
    df = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.002, "low": np.minimum(o, c) * 0.998,
                       "close": c, "volume": 1.0}, index=idx)
    return df, pd.Series(flags, index=idx)


def plant_edge(df: pd.DataFrame, flags: pd.Series, pct: float = 0.01) -> pd.DataFrame:
    """After every flagged close on day t, multiply every price from the open of day t+2 onward by 1+pct."""
    n = len(df)
    starts = np.flatnonzero(flags.to_numpy()) + 2
    bump = np.zeros(n + 1)
    np.add.at(bump, starts[starts < n], 1)
    mult = (1 + pct) ** np.cumsum(bump)[:n]
    out = df.copy()
    for col in ("open", "high", "low", "close"):
        out[col] = out[col].to_numpy() * mult
    return out
