"""data.py - download and load daily bars from Binance spot (via ccxt).

Files live in data/ (git-ignored), one CSV per ticker. Bars are daily, open
at 00:00 UTC. The still-forming bar is dropped (nothing after data_end is kept).
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from src.settings import ROOT, Settings, load_settings

DATA_DIR = ROOT / "data"


def path_for(ticker: str) -> Path:
    return DATA_DIR / (ticker.replace("/", "_") + "_1d.csv")


def download(ticker: str, s: Settings) -> pd.DataFrame:
    import ccxt

    ex = ccxt.binance({"enableRateLimit": True})
    since = int(s.data_start.timestamp() * 1000)
    end_ms = int((s.data_end + pd.Timedelta(days=1)).timestamp() * 1000)  # end is inclusive
    rows: list[list[float]] = []
    while since < end_ms:
        batch = ex.fetch_ohlcv(ticker, "1d", since=since, limit=1000)
        if not batch:
            break
        rows += [r for r in batch if r[0] < end_ms]
        nxt = batch[-1][0] + 86_400_000
        if nxt <= since:
            break
        since = nxt
        time.sleep(0.1)
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["ts"], unit="ms").dt.normalize()
    df = df.drop_duplicates("date").set_index("date").drop(columns="ts").sort_index()
    return df


def ensure(s: Settings | None = None, refresh: bool = False) -> None:
    s = s or load_settings()
    DATA_DIR.mkdir(exist_ok=True)
    for t in s.study_tickers:
        if t == s.cash_ticker:
            continue  # cash has no price series
        p = path_for(t)
        if p.exists() and not refresh:
            continue
        df = download(t, s)
        df.to_csv(p)
        print(f"{t}: {len(df)} bars {df.index[0].date()} -> {df.index[-1].date()}")


def load(ticker: str, end: pd.Timestamp | None = None) -> pd.DataFrame:
    """Load a ticker, cutting everything after `end` immediately."""
    df = pd.read_csv(path_for(ticker), index_col="date", parse_dates=True)
    if end is not None:
        df = df[df.index <= end]
    return df


if __name__ == "__main__":
    ensure(refresh="--refresh" in __import__("sys").argv)
