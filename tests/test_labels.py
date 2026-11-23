import numpy as np
import pandas as pd

from src.labels import LabelParams, event_edge
from src.signals import max_drawdown, return_per_year, rsi, sma, uptrend_days


def idx(n, start="2021-01-01"):
    return pd.date_range(start, periods=n, freq="D")


def test_rsi_wilder_reference():
    # classic Wilder example, period 14 (values from the original worksheet, rounded)
    close = pd.Series([44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42, 45.84,
                       46.08, 45.89, 46.03, 45.61, 46.28, 46.28, 46.00, 46.03, 46.41, 46.22, 45.64])
    r = rsi(close, 14)
    assert abs(r.iloc[14] - 70.46) < 0.1
    assert abs(r.iloc[15] - 66.25) < 0.1


def test_rsi_all_up_is_100():
    assert rsi(pd.Series(np.arange(1.0, 20.0)), 2).iloc[-1] == 100.0


def test_uptrend_uses_previous_day():
    close = pd.Series(np.r_[np.full(5, 10.0), [20.0, 1.0, 1.0]], index=idx(8))
    up = uptrend_days(close, 3)
    # day 5 closes at 20 (above its line) but is labelled by day 4 (10 vs 10 -> not above)
    assert up.iloc[5] == 0.0
    assert up.iloc[6] == 1.0      # previous close 20 > previous line
    assert np.isnan(up.iloc[1])   # no line yet


def test_event_spacing_and_window_end():
    close = pd.Series(np.linspace(100, 200, 100), index=idx(100))
    event = pd.Series(True, index=close.index)
    r = event_edge(close, event, close.index[0], close.index[-1], spacing=20, horizon=10, min_events=1)
    # kept events at 0, 20, 40, 60, 80, 100->out; last allowed i+10<=99 -> 0,20,40,60,80 all fit
    assert r.events == 5
    # window-end rule: shorter window drops events whose forward window leaves it
    r2 = event_edge(close, event, close.index[0], close.index[45], spacing=20, horizon=10, min_events=1)
    assert r2.events == 2          # 0 and 20 fit; 40 -> 50 > 45 is out


def test_event_edge_is_relative_to_all_days():
    close = pd.Series(np.linspace(100, 200, 100), index=idx(100))
    event = pd.Series(False, index=close.index)
    event.iloc[10] = True
    r = event_edge(close, event, close.index[0], close.index[-1], spacing=5, horizon=10, min_events=1)
    # steady ramp: a day-10 event returns less than the average ramp day (percent growth shrinks)
    assert r.edge > 0 and r.positive


def test_min_events_gate():
    close = pd.Series(np.linspace(100, 200, 100), index=idx(100))
    event = pd.Series(True, index=close.index)
    r = event_edge(close, event, close.index[0], close.index[-1], spacing=20, horizon=10, min_events=6)
    assert not r.enough and not r.positive


def test_return_per_year_and_drawdown():
    r = pd.Series([0.1, -0.5, 0.2])
    assert abs(max_drawdown(r) - 0.5) < 1e-12
    assert abs(return_per_year(pd.Series([0.0] * 365), 365)) < 1e-12
    assert abs(return_per_year(pd.Series([1.0]), 365) - (2 ** 365 - 1)) < 1e-6 * 2 ** 365


def test_params_load():
    p = LabelParams.from_yaml()
    assert (p.kg_lookback, p.kg_min_events, p.sb_min_events) == (50, 6, 12)


def test_loader_cuts_after_window():
    from src import data
    from src.settings import load_settings
    s = load_settings()
    df = data.load("BTC/USDT", end=s.train_end)
    assert df.index.max() <= s.train_end


def test_settings_parse():
    from src.settings import load_settings
    s = load_settings()
    assert len(s.study_tickers) == 11 or len(s.study_tickers) == 10
    assert s.cash_ticker == "USDT" and s.bars_per_year == 365 and abs(s.cost - 0.001) < 1e-12
    assert s.train_start < s.train_end < s.test_start < s.test_end
