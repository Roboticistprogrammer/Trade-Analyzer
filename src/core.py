"""core.py - Prompt 3: find the core (one simple rule that holds most of the money).

Steps 1-4 read the training window only (data is cut at the training end when loaded).
The locked test is read for the first time in step 5 and is run ONCE: if results/core.json
already holds a locked-test result, this script refuses to run again unless --force is given
(and every forced rerun is counted in the file).

    python -m src.core --train-only   # steps 1-4, nothing written, locked test untouched
    python -m src.core                # everything
"""
from __future__ import annotations

import html
import json
import subprocess
import sys
from datetime import date

import numpy as np
import pandas as pd
import yaml

from src import data
from src.backtest import backtest
from src.settings import ROOT, load_settings
from src.signals import (annualized_return, core_signal, max_drawdown, return_per_year,
                         uptrend_days)

RESULTS = ROOT / "results"
CORE_JSON = RESULTS / "core.json"
SYSTEM_YAML = ROOT / "config" / "system.yaml"
SECTION = ROOT / "dashboard" / "sections" / "03_core.html"
LEDGER = RESULTS / "ideas_tested.csv"
LINE_DAYS = 200
MAX_CORR = 0.5
NEIGHBORS = [
    ("100-day line", dict(kind="sma", line_length=100)),
    ("150-day line", dict(kind="sma", line_length=150)),
    ("250-day line", dict(kind="sma", line_length=250)),
    ("200-day EMA", dict(kind="ema", line_length=200)),
    ("50/200 cross", dict(kind="cross", line_length=200, fast=50)),
]


# ------------------------------------------------------------- helpers ----
def inwin(x, a, b):
    return x[(x.index >= a) & (x.index <= b)]


def window_stats(eq: pd.Series, a, b, start_money: float, bpy: int) -> dict:
    """Stats for equity inside [a, b], measured from the equity just before `a` (or the starting money)."""
    w = inwin(eq, a, b)
    prior = eq[eq.index < a]
    base = float(prior.iloc[-1]) if len(prior) else float(start_money)
    r = w.pct_change()
    r.iloc[0] = w.iloc[0] / base - 1
    dd = max_drawdown(r)
    rpy = return_per_year(r, bpy)
    return dict(start_equity=base, end_equity=float(w.iloc[-1]), total_return=float(w.iloc[-1] / base - 1),
                return_per_year=rpy, max_drawdown=dd, return_per_drawdown=rpy / dd if dd else float("nan"),
                bars=int(len(w)), makes_money=bool(w.iloc[-1] > base))


def drawdown_series(eq: pd.Series, a, b, start_money: float) -> pd.Series:
    w = inwin(eq, a, b)
    prior = eq[eq.index < a]
    base = float(prior.iloc[-1]) if len(prior) else float(start_money)
    peak = np.maximum.accumulate(np.concatenate([[base], w.to_numpy()]))[1:]
    return pd.Series((peak - w.to_numpy()) / peak, index=w.index)


def switch_list(held: pd.Series) -> list[dict]:
    """Every change of what is held. The first buy is not a switch."""
    prev = held.shift(1)
    chg = held != prev
    chg.iloc[0] = False
    return [dict(date=d.date().isoformat(), from_=prev[d], to=held[d]) for d in held.index[chg]]


def switch_stats(held: pd.Series, a, b, bpy: int) -> dict:
    sw = [x for x in switch_list(held) if a <= pd.Timestamp(x["date"]) <= b]
    w = inwin(held, a, b)
    return dict(switches=len(sw), switches_per_year=len(sw) / (len(w) / bpy),
                share_of_time={k: float(v) for k, v in w.value_counts(normalize=True).items()},
                switch_list=sw)


# --------------------------------------------------------------- picks ----
def pick_engine(s) -> tuple[str, list[dict]]:
    path = RESULTS / "asset_profiles.csv"
    if not path.exists():
        raise SystemExit("Missing results/asset_profiles.csv - run Prompt 1 first (python -m src.study).")
    prof = pd.read_csv(path).set_index("ticker")
    rows = [dict(ticker=t, trend_gap=float(prof.loc[t, "trend_gap"])) for t in s.engine_candidates]
    return max(rows, key=lambda r: r["trend_gap"])["ticker"], rows


def pick_safe(engine_close: pd.Series, candidates: dict[str, pd.Series], start, end, bpy: int,
              cash_return: float = 0.0, line_length: int = LINE_DAYS, max_corr: float = MAX_CORR):
    """Safe asset: highest annualized return on the engine's downtrend days among candidates whose daily
    correlation with the engine is below max_corr and that beat cash. None if no candidate qualifies."""
    down = uptrend_days(engine_close, line_length) == 0
    rows = []
    for t, c in candidates.items():
        common = c.index.intersection(engine_close.index)
        rc, re_ = c.reindex(common).pct_change(), engine_close.reindex(common).pct_change()
        w = (common >= start) & (common <= end)
        dmask = down.reindex(common, fill_value=False).to_numpy() & w
        ret, corr = annualized_return(rc[dmask], bpy), float(rc[w].corr(re_[w]))
        rows.append(dict(ticker=t, return_on_engine_down_days=ret, correlation=corr,
                         eligible=bool(corr < max_corr and ret > cash_return)))
    ok = [r for r in rows if r["eligible"]]
    return (max(ok, key=lambda r: r["return_on_engine_down_days"])["ticker"] if ok else None), rows


# ----------------------------------------------------------------- runs ----
def run_core(bars, engine, safe, s, cost, trade_from, **kind):
    return backtest(bars, core_signal(engine, safe, **kind), cost=cost, start_money=s.starting_money,
                    bars_per_year=s.bars_per_year, cash_ticker=s.cash_ticker, trade_from=trade_from,
                    label=f"core {engine}/{safe} {kind}")


def load_bars(engine, safe, s, end):
    names = [engine] + ([safe] if safe != s.cash_ticker else [])
    return {t: data.load(t, end=end) for t in names}


def save_core(engine: str, safe: str, line_days: int) -> None:
    """Write core: engine / safe / line_days to config/system.yaml, leaving any other keys alone."""
    cfg = yaml.safe_load(SYSTEM_YAML.read_text()) if SYSTEM_YAML.exists() else None
    cfg = cfg or {}
    cfg["core"] = {"engine": engine, "safe": safe, "line_days": line_days}
    SYSTEM_YAML.parent.mkdir(exist_ok=True)
    SYSTEM_YAML.write_text(yaml.safe_dump(cfg, sort_keys=False))


def log_ideas(rows: list[dict]) -> None:
    """Every idea that gets tested is counted, including the ones that fail."""
    old = pd.read_csv(LEDGER) if LEDGER.exists() else pd.DataFrame(columns=["prompt", "idea", "passed", "date"])
    old = old[old["prompt"] != "P3"]
    new = pd.DataFrame([dict(prompt="P3", idea=r["idea"], passed=r["passed"], date=date.today().isoformat()) for r in rows])
    pd.concat([old, new]).to_csv(LEDGER, index=False)


def run(train_only: bool = False, force: bool = False) -> dict:
    s = load_settings()
    a, b, ta, tb = s.train_start, s.train_end, s.test_start, s.test_end
    bpy = s.bars_per_year
    prior = json.loads(CORE_JSON.read_text()) if CORE_JSON.exists() else {}
    if not train_only and prior.get("locked_test") and not force:
        raise SystemExit("The locked test was already run once (results/core.json). Refusing to run it again; "
                         "pass --force to rerun (it will be counted).")
    out: dict = dict(window=dict(train=[str(a.date()), str(b.date())], test=[str(ta.date()), str(tb.date())]),
                     cost_per_side=s.cost, steps={})

    # 1. engine
    engine, cand = pick_engine(s)
    out["engine_candidates"] = cand
    out["engine"] = engine
    # 2. safe asset (training window only)
    safe_closes = {t: data.load(t, end=b)["close"] for t in s.safe_candidates}
    engine_close = data.load(engine, end=b)["close"]
    chosen, safe_rows = pick_safe(engine_close, safe_closes, a, b, bpy)
    safe = chosen or s.cash_ticker
    out["safe_candidates"], out["safe"], out["safe_is_cash"] = safe_rows, safe, chosen is None
    # 3. the switch, training window
    train_bars = load_bars(engine, safe, s, b)
    assert max(df.index.max() for df in train_bars.values()) <= b
    r_train = run_core(train_bars, engine, safe, s, s.cost, a, kind="sma", line_length=LINE_DAYS)
    out["train"] = {**window_stats(r_train.equity, a, b, s.starting_money, bpy), **switch_stats(r_train.held, a, b, bpy),
                    "trades": r_train.report["trades"], "profit_factor": r_train.report["profit_factor"],
                    "fees_paid": r_train.report["fees_paid"]}
    # 4. neighbors (training window)
    neigh = []
    for name, kw in NEIGHBORS:
        r = run_core(train_bars, engine, safe, s, s.cost, a, **kw)
        neigh.append(dict(name=name, **kw, **window_stats(r.equity, a, b, s.starting_money, bpy),
                          switches=switch_stats(r.held, a, b, bpy)["switches"]))
    out["neighbors"] = neigh
    out["steps"]["4_neighbors"] = bool(all(n["makes_money"] for n in neigh))
    if train_only:
        return out

    # 5. locked test: the first time anything after the training window is read. Run once.
    full_bars = load_bars(engine, safe, s, tb)
    r_all = run_core(full_bars, engine, safe, s, s.cost, a, kind="sma", line_length=LINE_DAYS)
    same = r_all.equity[r_all.equity.index <= b]
    assert len(same) == len(r_train.equity) and np.allclose(same.to_numpy(), r_train.equity.to_numpy(), rtol=1e-9), \
        "the full-history run disagrees with the training-only run on the training window"
    out["test"] = {**window_stats(r_all.equity, ta, tb, s.starting_money, bpy), **switch_stats(r_all.held, ta, tb, bpy),
                   "profit_factor": r_all.report["profit_factor"]}
    out["steps"]["5_locked_test"] = out["test"]["makes_money"]
    out["locked_test"] = {"run": True, "runs": int(prior.get("locked_test", {}).get("runs", 0)) + 1,
                          "forced": bool(force)}
    # 6. cost check: both windows at double the cost
    r_dbl = run_core(full_bars, engine, safe, s, 2 * s.cost, a, kind="sma", line_length=LINE_DAYS)
    out["cost_check"] = dict(
        double_cost_per_side=2 * s.cost,
        train=window_stats(r_dbl.equity, a, b, s.starting_money, bpy),
        test=window_stats(r_dbl.equity, ta, tb, s.starting_money, bpy))
    out["steps"]["6_cost_check_makes_money_both"] = bool(out["cost_check"]["train"]["makes_money"] and out["cost_check"]["test"]["makes_money"])
    # buy and hold, for context only (no costs)
    c_all = full_bars[engine]["close"]
    bh = {}
    for k, (x, y) in dict(train=(a, b), test=(ta, tb)).items():
        r = c_all.pct_change()[(c_all.index >= x) & (c_all.index <= y)]
        bh[k] = dict(return_per_year=return_per_year(r, bpy), max_drawdown=max_drawdown(r))
    out["buy_and_hold_for_context"] = bh
    # 7. save to config/system.yaml only if steps 4 and 5 pass
    passed = out["steps"]["4_neighbors"] and out["steps"]["5_locked_test"]
    out["passed"] = bool(passed)
    if passed:
        save_core(engine, safe, LINE_DAYS)
        out["saved_to"] = "config/system.yaml"
    else:
        failed = [k for k in ("4_neighbors", "5_locked_test") if not out["steps"][k]]
        out["failed_steps"] = failed
        out["saved_to"] = None
    # chart data and files
    curve = dict(equity=r_all.equity, held=r_all.held,
                 bh=c_all[c_all.index >= a] / float(c_all[c_all.index < a].iloc[-1]) * s.starting_money
                 if (c_all.index < a).any() else c_all / c_all.iloc[0] * s.starting_money)
    RESULTS.mkdir(exist_ok=True)
    out["switch_list_all"] = switch_list(r_all.held)
    CORE_JSON.write_text(json.dumps(out, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log_ideas([
        dict(idea=f"engine pick: {engine} (biggest trend gap of {len(cand)} candidates)", passed=True),
        dict(idea=f"safe pick: {safe} ({'cash, no safe candidate qualified' if chotsen_none(out) else 'candidate'})", passed=True),
        dict(idea=f"core: {engine}/{safe} 200-day line, training", passed=bool(out['train']['makes_money'])),
        *[dict(idea=f"neighbor: {n['name']}", passed=n["makes_money"]) for n in neigh],
        dict(idea="locked test: core", passed=out["steps"]["5_locked_test"]),
        dict(idea="cost check: core at double cost", passed=out["steps"]["6_cost_check_makes_money_both"])])
    write_section(out, curve, s)
    subprocess.run([sys.executable, str(ROOT / "dashboard" / "build.py")], check=True)
    return out


def chotsen_none(out) -> bool:
    return out["safe_is_cash"]


# ------------------------------------------------------------ dashboard ----
TEAL, NAVY, BRONZE, MUTED = "#0f766e", "#1e3a5f", "#a16207", "#3d4a57"


def pct(x, signed=False):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else (f"{x * 100:+.1f}%" if signed else f"{x * 100:.1f}%")


def tag(ok, yes="pass", no="fail"):
    return f'<span class="tag {"pass" if ok else "fail"}">{yes if ok else no}</span>'


def panel(title, sub, body):
    return f'<div class="panel">\n    <h2>{title}</h2>\n    <p class="sub">{sub}</p>\n    {body}\n  </div>'


def hbars(rows, chosen):
    """rows: [(label, value)]; horizontal bars from a zero line."""
    W, left, right, rowh = 1000, 120, 230, 46
    lo, hi = min(0, min(v for _, v in rows)), max(0, max(v for _, v in rows))
    X = lambda v: left + (W - left - right) * (v - lo) / ((hi - lo) or 1)
    H = rowh * len(rows) + 30
    g = [f'<line x1="{X(0):.1f}" x2="{X(0):.1f}" y1="6" y2="{H - 24}" stroke="{MUTED}" stroke-opacity=".5"/>']
    for i, (lab, v) in enumerate(rows):
        y = 10 + i * rowh
        x0, x1 = sorted((X(0), X(v)))
        col = TEAL if lab == chosen else "#7f9bb8"
        g.append(f'<text x="{left - 12}" y="{y + 20}" text-anchor="end" font-size="14" font-weight="700" fill="#0b0f14">{lab.split("/")[0]}</text>'
                 f'<rect x="{x0:.1f}" y="{y}" width="{max(x1 - x0, 1):.1f}" height="28" fill="{col}" rx="2" data-tip="{lab}: trend gap {pct(v, True)}"/>'
                 f'<text x="{x1 + 8:.1f}" y="{y + 20}" font-size="13" fill="#0b0f14">{pct(v, True)}{"  (chosen)" if lab == chosen else ""}</text>')
    return f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Trend gap by engine candidate">{"".join(g)}</svg>'


def vbars(rows, core_label):
    """rows: [(label, value, is_core)] vertical bars with a zero line."""
    W, H, left, top, bot = 1000, 300, 70, 30, 255
    vals = [v for _, v, _ in rows]
    lo, hi = min(0, min(vals)), max(0, max(vals))
    pad = (hi - lo) * 0.12 or 0.1
    lo, hi = lo - (pad if lo < 0 else 0), hi + pad
    Y = lambda v: bot - (bot - top) * (v - lo) / (hi - lo)
    bw, gap = 100, (W - left - 20 - 100 * len(rows)) / (len(rows) + 1)
    g = [f'<line x1="{left}" x2="{W - 20}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" stroke="{MUTED}" stroke-opacity=".6"/>']
    for t in np.linspace(lo, hi, 5):
        g.append(f'<text x="{left - 8}" y="{Y(t) + 4:.1f}" text-anchor="end" font-size="11" fill="{MUTED}">{t * 100:.0f}%</text>'
                 f'<line x1="{left}" x2="{W - 20}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="{TEAL}" stroke-opacity=".1"/>')
    for i, (lab, v, is_core) in enumerate(rows):
        x = left + gap + i * (bw + gap)
        col = NAVY if is_core else (TEAL if v > 0 else BRONZE)
        y0, y1 = sorted((Y(0), Y(v)))
        g.append(f'<rect x="{x:.1f}" y="{y0:.1f}" width="{bw}" height="{max(y1 - y0, 1):.1f}" fill="{col}" rx="2" data-tip="{lab}: {pct(v, True)} a year after costs"/>'
                 f'<text x="{x + bw / 2:.1f}" y="{(y0 - 6) if v >= 0 else (y1 + 15):.1f}" text-anchor="middle" font-size="13" font-weight="700" fill="{col}">{pct(v, True)}</text>'
                 f'<text x="{x + bw / 2:.1f}" y="{bot + 20}" text-anchor="middle" font-size="12" fill="#0b0f14">{lab}</text>')
    return f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Return per year of the core and its neighbors">{"".join(g)}</svg>'


def core_chart(out, curve, s):
    eq, held, bh = curve["equity"], curve["held"], curve["bh"]
    a, b, ta, tb = s.train_start, s.train_end, s.test_start, s.test_end
    W, left, right = 1000, 70, 20
    n = len(eq)
    X = lambda i: left + (W - left - right) * i / (n - 1)
    # panels: equity (top), drawdown (mid), strip (bottom)
    e_top, e_bot, d_top, d_bot, s_top, s_bot = 28, 250, 285, 365, 385, 407
    lo, hi = float(min(eq.min(), bh.min(), s.starting_money)), float(max(eq.max(), bh.max()))
    pad = (hi - lo) * 0.05
    lo, hi = lo - pad, hi + pad
    YE = lambda v: e_bot - (e_bot - e_top) * (v - lo) / (hi - lo)
    dd = pd.concat([drawdown_series(eq, a, b, s.starting_money), drawdown_series(eq, ta, tb, s.starting_money)])
    ddmax = max(float(dd.max()), 0.05) * 1.1
    YD = lambda v: d_top + (d_bot - d_top) * v / ddmax
    pts = " ".join(f"{X(i):.1f},{YE(v):.1f}" for i, v in enumerate(eq.to_numpy()))
    bpts = " ".join(f"{X(i):.1f},{YE(v):.1f}" for i, v in enumerate(bh.reindex(eq.index).to_numpy()))
    dpts = f"{X(0):.1f},{d_top} " + " ".join(f"{X(i):.1f},{YD(v):.1f}" for i, v in enumerate(dd.reindex(eq.index).to_numpy())) + f" {X(n - 1):.1f},{d_top}"
    i_test = int(eq.index.searchsorted(ta))
    xt = X(i_test)
    colors = {s.cash_ticker: BRONZE, out["safe"]: BRONZE, out["engine"]: TEAL}
    strip, i = [], 0
    hv = held.to_numpy()
    while i < n:
        j = i
        while j + 1 < n and hv[j + 1] == hv[i]:
            j += 1
        strip.append(f'<rect x="{X(i):.1f}" y="{s_top}" width="{max(X(j + 1) - X(i), 0.8) if j + 1 < n else X(j) - X(i) + 1:.1f}" height="{s_bot - s_top}" fill="{colors.get(hv[i], MUTED)}" data-tip="{eq.index[i].date()} to {eq.index[j].date()}: holding {hv[i]}"/>')
        i = j + 1
    step = max(1, n // 160)
    colw = (W - left - right) / n * step
    hover = "".join(
        f'<rect x="{X(i) - colw / 2:.1f}" y="{e_top}" width="{colw:.1f}" height="{d_bot - e_top}" fill="transparent" '
        f'data-tip="{eq.index[i].date()}: ${eq.iloc[i]:,.0f}, drawdown {pct(-dd.iloc[i])}, holding {held.iloc[i]}"/>'
        for i in range(0, n, step))
    grid = "".join(f'<text x="{left - 8}" y="{YE(v) + 4:.1f}" text-anchor="end" font-size="11" fill="{MUTED}">${v / 1000:,.0f}k</text>'
                   f'<line x1="{left}" x2="{W - right}" y1="{YE(v):.1f}" y2="{YE(v):.1f}" stroke="{TEAL}" stroke-opacity=".12"/>'
                   for v in np.linspace(lo + pad, hi - pad, 5))
    years = "".join(f'<text x="{X(int(eq.index.searchsorted(pd.Timestamp(y, 1, 1)))):.1f}" y="{s_bot + 18}" font-size="11" fill="{MUTED}" text-anchor="middle">{y}</text>'
                    for y in range(a.year + 1, tb.year + 1))
    return f"""<svg viewBox="0 0 1000 462" width="100%" role="img" aria-label="Core equity on both windows with drawdown and holdings strip">
  <rect x="{xt:.1f}" y="{e_top - 14}" width="{W - right - xt:.1f}" height="{s_bot - e_top + 14}" fill="{BRONZE}" fill-opacity=".09"/>
  <text x="{xt + 8:.1f}" y="{e_top - 2}" font-size="13" font-weight="700" fill="{BRONZE}">locked test</text>
  {grid}
  <polyline points="{bpts}" fill="none" stroke="{MUTED}" stroke-width="1.2" stroke-dasharray="4 3" stroke-opacity=".8"/>
  <polyline points="{pts}" fill="none" stroke="{NAVY}" stroke-width="2"/>
  <text x="{left + 6}" y="{e_top + 12}" font-size="12" fill="{NAVY}" font-weight="700">core equity</text>
  <text x="{left + 90}" y="{e_top + 12}" font-size="12" fill="{MUTED}">&#8210;&#8210; {out['engine'].split('/')[0]} buy and hold</text>
  <text x="{left}" y="{d_top - 6}" font-size="11" fill="{MUTED}">drawdown (measured inside each window)</text>
  <polygon points="{dpts}" fill="{BRONZE}" fill-opacity=".35" stroke="{BRONZE}" stroke-width="1"/>
  <text x="{left - 8}" y="{d_bot + 4}" text-anchor="end" font-size="11" fill="{MUTED}">-{ddmax * 100:.0f}%</text>
  {''.join(strip)}
  <text x="{left - 8}" y="{s_top + 15}" text-anchor="end" font-size="11" fill="{MUTED}">held</text>
  <rect x="{left + 120}" y="{s_bot + 28}" width="12" height="10" fill="{TEAL}"/><text x="{left + 138}" y="{s_bot + 37}" font-size="11" fill="#0b0f14">{out['engine']}</text>
  <rect x="{left + 240}" y="{s_bot + 28}" width="12" height="10" fill="{BRONZE}"/><text x="{left + 258}" y="{s_bot + 37}" font-size="11" fill="#0b0f14">{out['safe']}{' (cash)' if out['safe_is_cash'] else ''}</text>
  {years}
  {hover}
</svg>"""


def write_section(out, curve, s) -> None:
    pe = panel(f'Engine: {out["engine"]}',
               f'Of the engine candidates, the one with the biggest trend gap (annualized return on uptrend days minus downtrend days, training window).',
               hbars([(r["ticker"], r["trend_gap"]) for r in out["engine_candidates"]], out["engine"]))
    if out["safe_candidates"]:
        rows = "".join(
            f'<tr data-tip="Needs correlation below {MAX_CORR} and a return above cash"><td><b>{r["ticker"]}</b></td><td>{pct(r["return_on_engine_down_days"], True)}</td>'
            f'<td>{r["correlation"]:.2f}</td><td>{tag(r["eligible"], "eligible", "not eligible")}</td></tr>' for r in out["safe_candidates"])
        sub = f'Each safe candidate on the engine\'s downtrend days. Only a correlation below {MAX_CORR} can be picked; the cash ticker wins if none beats it.'
    else:
        rows, sub = "", "There are no safe candidates in the settings, so the cash ticker is the safe asset."
    rows += (f'<tr data-tip="The bar every safe candidate has to beat"><td><b>{s.cash_ticker}</b> (cash)</td><td>+0.0%</td><td>&ndash;</td>'
             f'<td>{tag(out["safe_is_cash"], "chosen", "not chosen")}</td></tr>')
    ps = panel(f'Safe asset: {out["safe"]}', sub,
               f'<table class="data"><thead><tr><th>Candidate</th><th>Return on engine downtrend days</th><th>Correlation with engine</th><th>Result</th></tr></thead><tbody>{rows}</tbody></table>')
    nb = [("200-day line", out["train"]["return_per_year"], True)] + [(n["name"], n["return_per_year"], False) for n in out["neighbors"]]
    pn = panel(f'Neighbors {tag(out["steps"]["4_neighbors"])}',
               'Return per year after costs on the training window for the core (navy) and five nearby versions. It passes if every version makes money.',
               vbars(nb, "200-day line"))
    t, te = out["train"], out["test"]
    pc = panel(f'The core on both windows {tag(out["steps"]["5_locked_test"], "locked test pass", "locked test FAIL")}',
               f'{out["engine"]} above its {LINE_DAYS}-day line, otherwise {out["safe"]}; trades at the next open. '
               f'Train {pct(t["return_per_year"], True)} a year, max drawdown {pct(-t["max_drawdown"])}, {t["switches"]} switches. '
               f'Locked test {pct(te["return_per_year"], True)} a year, max drawdown {pct(-te["max_drawdown"])}, {te["switches"]} switches.',
               core_chart(out, curve, s))
    cc = out["cost_check"]
    def crow(win, label, c1, c2):
        return (f'<tr data-tip="{label}: single cost {pct(out["cost_per_side"])} per side, double {pct(cc["double_cost_per_side"])}"><td><b>{label}</b></td>'
                f'<td>{pct(c1["return_per_year"], True)}</td><td>{pct(-c1["max_drawdown"])}</td>'
                f'<td>{pct(c2["return_per_year"], True)}</td><td>{pct(-c2["max_drawdown"])}</td><td>{tag(c2["makes_money"], "still makes money", "loses money")}</td></tr>')
    cost_rows = crow("train", "Training", out["train"], cc["train"]) + crow("test", "Locked test", out["test"], cc["test"])
    pk = panel('Cost check',
               f'The same core rerun at double the cost: {pct(cc["double_cost_per_side"])} of the traded value on every buy and sell instead of {pct(out["cost_per_side"])}.',
               f'<table class="data"><thead><tr><th>Window</th><th>Return/yr at {pct(out["cost_per_side"])}</th><th>Max drawdown</th><th>Return/yr at {pct(cc["double_cost_per_side"])}</th><th>Max drawdown</th><th>Result</th></tr></thead><tbody>{cost_rows}</tbody></table>')
    SECTION.write_text('<section id="core">\n  ' + "\n  ".join([pe, ps, pn, pc, pk]) + "\n</section>\n", encoding="utf-8")


def main():
    train_only, force = "--train-only" in sys.argv, "--force" in sys.argv
    o = run(train_only=train_only, force=force)
    if train_only:
        print(json.dumps({k: o[k] for k in ("engine_candidates", "engine", "safe_candidates", "safe", "safe_is_cash")}, indent=1, default=str))
        print("train:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in o["train"].items() if k not in ("switch_list",)})
        for n in o["neighbors"]:
            print(f'  {n["name"]:14} return/yr={n["return_per_year"]:+.3f} maxDD={n["max_drawdown"]:.3f} total={n["total_return"]:+.3f} makes_money={n["makes_money"]}')
        print("neighbors pass:", o["steps"]["4_neighbors"])
        return
    t, te = o["train"], o["test"]
    for k, v in o["steps"].items():
        print(f"step {k}: {'pass' if v else 'FAIL'}")
    print("saved:", o["saved_to"], "" if o["passed"] else f"(failed: {o['failed_steps']})")
    print(f"FINGERPRINT P3: engine={o['engine']}, safe={o['safe']}, train return/yr={t['return_per_year'] * 100:.1f}%, "
          f"train max DD={t['max_drawdown'] * 100:.1f}%, test return/yr={te['return_per_year'] * 100:.1f}%, "
          f"test max DD={te['max_drawdown'] * 100:.1f}%, train switches={t['switches']}, "
          f"neighbors={'pass' if o['steps']['4_neighbors'] else 'fail'}, locked test={'pass' if o['steps']['5_locked_test'] else 'fail'}")


if __name__ == "__main__":
    main()
