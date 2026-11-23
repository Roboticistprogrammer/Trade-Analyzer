"""labels.py - the three asset labels, used by every later prompt.

KEEPS GOING, SNAPS BACK and HOLDS UP. The window (start, end) and every event
minimum are arguments / settings (config/labels.yaml), because the quarterly
re-pick reuses this code with different ones.

Only closes up to `end` are ever read by the window logic: callers should cut
the data at `end` before passing it in. Indicators may use history from before
`start` (the 200-day line needs it); event counting and forward returns stay
inside [start, end].
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.settings import ROOT
from src.signals import annualized_return, rsi, sma, uptrend_days

LABELS = ("KEEPS GOING", "SNAPS BACK", "HOLDS UP")


@dataclass
class LabelParams:
    kg_lookback: int = 50
    kg_spacing: int = 20
    kg_horizon: int = 20
    kg_min_events: int = 6
    sb_rsi_below: float = 10
    sb_spacing: int = 5
    sb_horizon: int = 5
    sb_min_events: int = 12
    hu_max_corr: float = 0.5
    line_length: int = 200
    rsi_period: int = 2
    vol_window: int = 20
    wild_lookback: int = 365

    @classmethod
    def from_yaml(cls, path: Path = ROOT / "config" / "labels.yaml") -> "LabelParams":
        c = yaml.safe_load(path.read_text())
        return cls(
            kg_lookback=c["keeps_going"]["lookback"], kg_spacing=c["keeps_going"]["spacing"],
            kg_horizon=c["keeps_going"]["horizon"], kg_min_events=c["keeps_going"]["min_events"],
            sb_rsi_below=c["snaps_back"]["rsi_below"], sb_spacing=c["snaps_back"]["spacing"],
            sb_horizon=c["snaps_back"]["horizon"], sb_min_events=c["snaps_back"]["min_events"],
            hu_max_corr=c["holds_up"]["max_correlation"], line_length=c["line_length"],
            rsi_period=c["rsi_period"], vol_window=c["vol_window"], wild_lookback=c["wild_lookback"],
        )


@dataclass
class EventResult:
    edge: float          # mean forward return of kept events minus mean of all forward returns in the window
    events: int
    positive: bool       # edge > 0 and events >= minimum
    enough: bool         # events >= minimum


def event_edge(
    close: pd.Series, event: pd.Series, start, end, spacing: int, horizon: int, min_events: int
) -> EventResult:
    """Shared event logic: spacing rule, window-end rule, edge over the all-days baseline."""
    pos = np.flatnonzero(((close.index >= start) & (close.index <= end)))
    if len(pos) == 0:
        return EventResult(float("nan"), 0, False, False)
    last = pos[-1]
    c = close.to_numpy()
    ev = event.reindex(close.index, fill_value=False).to_numpy(dtype=bool)

    base_idx = pos[pos + horizon <= last]
    if len(base_idx) == 0:
        return EventResult(float("nan"), 0, False, False)
    base = (c[base_idx + horizon] / c[base_idx] - 1).mean()

    kept, last_kept = [], None
    for i in pos:
        if not ev[i]:
            continue
        if last_kept is not None and i - last_kept < spacing:
            continue                      # too soon after the last event kept
        kept.append(i)
        last_kept = i
    counted = [i for i in kept if i + horizon <= last]   # next `horizon` days must end inside the window
    if not counted:
        return EventResult(float("nan"), 0, False, False)
    fwd = np.array([c[i + horizon] / c[i] - 1 for i in counted])
    edge = float(fwd.mean() - base)
    enough = len(counted) >= min_events
    return EventResult(edge, len(counted), bool(edge > 0 and enough), enough)


def keeps_going(close: pd.Series, start, end, p: LabelParams | None = None) -> EventResult:
    """Event: highest close of the last `kg_lookback` days (counting today) while above the line."""
    p = p or LabelParams.from_yaml()
    line = sma(close, p.line_length)
    top = close >= close.rolling(p.kg_lookback, min_periods=p.kg_lookback).max()
    event = top & (close > line)
    return event_edge(close, event, start, end, p.kg_spacing, p.kg_horizon, p.kg_min_events)


def snaps_back(close: pd.Series, start, end, p: LabelParams | None = None, above_line: bool = True) -> EventResult:
    """Event: RSI(2) below `sb_rsi_below` while above (or, for the comparison number, below) the line."""
    p = p or LabelParams.from_yaml()
    line = sma(close, p.line_length)
    side = (close > line) if above_line else (close < line)
    event = (rsi(close, p.rsi_period) < p.sb_rsi_below) & side
    return event_edge(close, event, start, end, p.sb_spacing, p.sb_horizon, p.sb_min_events)


def holds_up(
    close: pd.Series, market_close: pd.Series, start, end,
    bars_per_year: int, cash_downtrend_return: float = 0.0, p: LabelParams | None = None,
) -> tuple[bool, float, float]:
    """(holds_up, annualized return on market downtrend days, daily correlation with the market).

    Both series are lined up on the days they share before returns are taken.
    """
    p = p or LabelParams.from_yaml()
    common = close.index.intersection(market_close.index)
    ra = close.reindex(common).pct_change()
    rm = market_close.reindex(common).pct_change()
    down = (uptrend_days(market_close, p.line_length) == 0).reindex(common, fill_value=False)
    w = (common >= start) & (common <= end)
    corr = float(ra[w].corr(rm[w]))
    return_down = annualized_return(ra[w & down.to_numpy()], bars_per_year)
    return bool(return_down > cash_downtrend_return and corr < p.hu_max_corr), return_down, corr
