"""engine_check.py - Prompt 2: check the backtester on fake data before any real result.

Three checks with FIXED pass ranges (do not tune them to make a check pass):
  planted edge  - seed 7, +1% planted per flagged trade: average trade in [0.6%, 1.2%]
  pure noise    - seed 8, nothing added:                 average trade in [-0.4%, 0.2%]
  cheating signal must be stopped by the look-ahead guard; the real trend switch must get through.
Run:  python -m src.engine_check
"""
from __future__ import annotations

import html
import json
import subprocess
import sys

import numpy as np

from src import data
from src.backtest import SignalUsesFutureData, backtest, fake_bars, lookahead_guard, plant_edge
from src.settings import ROOT, load_settings
from src.signals import core_signal

PLANTED_RANGE = (0.006, 0.012)
NOISE_RANGE = (-0.004, 0.002)
SECTION = ROOT / "dashboard" / "sections" / "02_engine.html"


def flag_signal(flags):
    """The test strategy: a flagged close is a buy at the next open (sold at the open after)."""
    def signal(df):
        return flags.reindex(df.index)
    return signal


def cheating_signal(bars):
    """Buys when the NEXT day's close is higher than today's. Uses the future on purpose."""
    return bars["close"].shift(-1) > bars["close"]


def p(x, signed=False):
    return f"{x * 100:+.2f}%" if signed else f"{x * 100:.2f}%"


def run() -> dict:
    s = load_settings()
    kw = dict(cost=s.cost, start_money=s.starting_money, bars_per_year=s.bars_per_year)
    out = {"cost_per_side": s.cost, "checks": []}

    # 1. planted edge
    df, flags = fake_bars(7)
    planted = plant_edge(df, flags)
    r1 = backtest(planted, flag_signal(flags), label="flag strategy, seed 7", **kw)
    a1 = r1.report["avg_trade"]
    out["checks"].append(dict(name="planted edge", seed=7, pass_range=list(PLANTED_RANGE), result=a1,
                              trades=r1.report["trades"], passed=bool(PLANTED_RANGE[0] <= a1 <= PLANTED_RANGE[1])))
    # 2. pure noise
    df2, flags2 = fake_bars(8)
    r2 = backtest(df2, flag_signal(flags2), label="flag strategy, seed 8", **kw)
    a2 = r2.report["avg_trade"]
    out["checks"].append(dict(name="pure noise", seed=8, pass_range=list(NOISE_RANGE), result=a2,
                              trades=r2.report["trades"], passed=bool(NOISE_RANGE[0] <= a2 <= NOISE_RANGE[1])))
    # 3. cheating signal must be stopped; real trend switch must get through
    try:
        backtest(planted, cheating_signal, **kw)
        stopped, msg = False, "not stopped"
    except SignalUsesFutureData as e:
        stopped, msg = True, str(e)
    out["checks"].append(dict(name="cheating signal", pass_range="must be stopped", result=msg, passed=stopped))

    market, cash = s.market_ticker, s.cash_ticker
    bars = {market: data.load(market, end=s.train_end)}       # training window only
    real = core_signal(engine=market, safe=cash, line_length=200)
    try:
        how = lookahead_guard(real, bars, label=f"trend switch {market}/{cash}/200")
        how = {"checked": "30 random days matched", "cached": "30 random days matched (passed on an earlier run; code unchanged)"}[how]
        real_ok = True
    except SignalUsesFutureData as e:
        how, real_ok = str(e), False
    out["checks"].append(dict(name="real trend switch", pass_range="must get through", result=how,
                              engine=market, safe=cash, line_length=200, passed=real_ok))
    out["all_passed"] = all(c["passed"] for c in out["checks"])
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "engine_check.json").write_text(json.dumps(out, indent=2, default=float))
    write_section(out, r1, r2, s)
    subprocess.run([sys.executable, str(ROOT / "dashboard" / "build.py")], check=True)
    return out


# ------------------------------------------------------------- dashboard ----
TEAL, NAVY, BRONZE, INK = "#0f766e", "#1e3a5f", "#a16207", "#0b0f14"


def chart(res, rng, passed, title_result) -> str:
    """One SVG: the strategy's equity on the fake prices (top) and the average trade against its pass range (bottom)."""
    eq = res.equity
    W, H, left, right, top, bot = 1000, 330, 70, 20, 14, 215
    y0, y1 = float(min(eq.min(), res.report["start_equity"])), float(eq.max())
    pad = (y1 - y0) * 0.06 or 1
    y0, y1 = y0 - pad, y1 + pad
    X = lambda i: left + (W - left - right) * i / (len(eq) - 1)
    Y = lambda v: bot - (bot - top) * (v - y0) / (y1 - y0)
    pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(eq.to_numpy()))
    step = max(1, len(eq) // 125)
    hover = "".join(
        f'<rect x="{X(i) - (W - left - right) / len(eq) * step / 2:.1f}" y="{top}" width="{(W - left - right) / len(eq) * step:.1f}" '
        f'height="{bot - top}" fill="transparent" data-tip="{eq.index[i].date()}: ${eq.iloc[i]:,.0f}"/>'
        for i in range(0, len(eq), step))
    start_y = Y(res.report["start_equity"])
    grid = "".join(f'<text x="{left - 8}" y="{Y(v) + 4:.1f}" text-anchor="end" font-size="11" fill="#3d4a57">${v:,.0f}</text>'
                   f'<line x1="{left}" x2="{W - right}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#0f766e" stroke-opacity=".12"/>'
                   for v in np.linspace(y0 + pad, y1 - pad, 4))
    # gauge
    lo, hi = rng
    res_v = res.report["avg_trade"]
    gmin, gmax = min(lo, res_v) - 0.004, max(hi, res_v) + 0.004
    G = lambda v: left + (W - left - right) * (v - gmin) / (gmax - gmin)
    gy = 285
    col = TEAL if passed else BRONZE
    ticks = "".join(f'<text x="{G(v):.1f}" y="{gy + 30}" text-anchor="middle" font-size="11" fill="#3d4a57">{v * 100:+.1f}%</text>'
                    f'<line x1="{G(v):.1f}" x2="{G(v):.1f}" y1="{gy - 9}" y2="{gy + 9}" stroke="{NAVY}"/>' for v in (lo, hi))
    return f"""<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Equity on the fake prices and the average trade against its pass range">
  {grid}
  <line x1="{left}" x2="{W - right}" y1="{start_y:.1f}" y2="{start_y:.1f}" stroke="{NAVY}" stroke-dasharray="4 4"/>
  <polyline points="{pts}" fill="none" stroke="{TEAL}" stroke-width="1.8"/>
  <text x="{left}" y="{bot + 16}" font-size="11" fill="#3d4a57">{eq.index[0].date()}</text>
  <text x="{W - right}" y="{bot + 16}" font-size="11" text-anchor="end" fill="#3d4a57">{eq.index[-1].date()}</text>
  <text x="{W - right}" y="{start_y - 5:.1f}" font-size="11" text-anchor="end" fill="{NAVY}">starting money</text>
  {hover}
  <text x="{left}" y="{gy - 24}" font-size="12" font-weight="600" fill="{NAVY}">Average trade vs its pass range</text>
  <rect x="{G(lo):.1f}" y="{gy - 9}" width="{G(hi) - G(lo):.1f}" height="18" fill="{TEAL}" fill-opacity=".16" stroke="{TEAL}" data-tip="Pass range {lo * 100:+.1f}% to {hi * 100:+.1f}%"/>
  {ticks}
  <line x1="{G(0):.1f}" x2="{G(0):.1f}" y1="{gy - 12}" y2="{gy + 12}" stroke="#3d4a57" stroke-opacity=".4"/>
  <g data-tip="Average trade {res_v * 100:+.2f}% over {res.report['trades']} trades ({'pass' if passed else 'FAIL'})">
    <circle cx="{G(res_v):.1f}" cy="{gy}" r="8" fill="{col}" stroke="#fff" stroke-width="2"/>
    <text x="{G(res_v):.1f}" y="{gy - 16}" text-anchor="middle" font-size="12" font-weight="700" fill="{col}">{res_v * 100:+.2f}%</text>
  </g>
</svg>"""


def tag(ok, yes="pass", no="fail"):
    return f'<span class="tag {"pass" if ok else "fail"}">{yes if ok else no}</span>'


def write_section(out, r1, r2, s) -> None:
    c1, c2, c3, c4 = out["checks"]
    cost = out["cost_per_side"]
    panel = lambda title, sub, body: f'<div class="panel">\n    <h2>{title}</h2>\n    <p class="sub">{sub}</p>\n    {body}\n  </div>'
    p1 = panel(f'Planted edge {tag(c1["passed"])}',
               f'Fake bars (seed 7), +1.0% planted on every flagged trade, {p(cost)} cost each way. '
               f'{c1["trades"]} trades; the average trade should land in {p(PLANTED_RANGE[0])} to {p(PLANTED_RANGE[1])}.',
               chart(r1, PLANTED_RANGE, c1["passed"], c1["result"]))
    p2 = panel(f'Pure noise {tag(c2["passed"])}',
               f'Same kind of bars (seed 8) with nothing added. {c2["trades"]} trades; the average trade should land in '
               f'{p(NOISE_RANGE[0], True)} to {p(NOISE_RANGE[1], True)}, which is just the costs.',
               chart(r2, NOISE_RANGE, c2["passed"], c2["result"]))
    p3 = panel('Look-ahead guard',
               'The guard re-works the signal on 30 random days (seed 7) using only the data up to each day. Any difference stops the run.',
               f"""<table class="data guard"><thead><tr><th>Signal</th><th>What it does</th><th>Result</th></tr></thead><tbody>
      <tr data-tip="Cheating on purpose: it peeks at tomorrow's close"><td><b>Cheating signal</b></td>
        <td>Buys when the next day's close is higher than today's, on the planted-edge bars.</td>
        <td>{tag(c3["passed"], "stopped", "NOT STOPPED")} <code>{html.escape(c3["result"])}</code></td></tr>
      <tr data-tip="Engine and safe asset come from settings"><td><b>Real trend switch</b></td>
        <td>Holds {c4["engine"]} above its {c4["line_length"]}-day line, otherwise {c4["safe"]}; run on the {c4["engine"]} training bars.</td>
        <td>{tag(c4["passed"], "got through", "STOPPED")} <code>{html.escape(c4["result"])}</code></td></tr>
    </tbody></table>""")
    SECTION.write_text(f'<section id="engine">\n  {p1}\n  {p2}\n  {p3}\n</section>\n', encoding="utf-8")


if __name__ == "__main__":
    o = run()
    c1, c2, c3, c4 = o["checks"]
    for c in o["checks"]:
        print(f'{c["name"]:18} {"PASS" if c["passed"] else "FAIL"}  range={c["pass_range"]}  result={c["result"]}')
    print(f'FINGERPRINT P2: planted edge={c1["result"] * 100:.1f}% {"pass" if c1["passed"] else "fail"}, '
          f'noise={c2["result"] * 100:.1f}% {"pass" if c2["passed"] else "fail"}, '
          f'cheating signal={"stopped" if c3["passed"] else "not stopped"}, '
          f'real signal={"pass" if c4["passed"] else "fail"}')
