"""sleeves.py - Prompt 4: find the sleeves (smaller strategies that trade more often than the core).

Every sleeve ticker is paired with BOTH families (dip-buy and breakout), so there are twice as many
candidates as sleeve tickers. Each candidate trades its own money, one trade at a time. The gates in
src/gates.py are applied in order. The locked test is only read for candidates that passed every
gate before it, and it is run ONCE: if results/sleeves.json already records a locked-test run this
script refuses to run again unless --force is given (forced reruns are counted).

    python -m src.sleeves --train-only   # steps 1-4 up to the neighbors gate; locked test untouched
    python -m src.sleeves
"""
from __future__ import annotations

import html
import json
import math
import subprocess
import sys
from datetime import date

import numpy as np
import pandas as pd

from src import data
from src.backtest import backtest_trades, lookahead_guard
from src.core import drawdown_series, window_stats
from src.gates import GateParams, STAGES, run_gates
from src.labels import LabelParams, keeps_going, snaps_back
from src.settings import ROOT, load_settings
from src.signals import profit_factor, sleeve_params, sleeve_signal

RESULTS, REPORTS = ROOT / "results", ROOT / "reports"
SLEEVES_JSON, SLEEVES_CSV, SLEEVES_MD = RESULTS / "sleeves.json", RESULTS / "sleeves.csv", REPORTS / "sleeves.md"
LEDGER = RESULTS / "ideas_tested.csv"
SECTION = ROOT / "dashboard" / "sections" / "04_sleeves.html"
FAMILIES = ("dip_buy", "breakout")
FAMILY_LABEL = {"dip_buy": "SNAPS BACK", "breakout": "KEEPS GOING"}
FAMILY_NAME = {"dip_buy": "dip-buy", "breakout": "breakout"}
STAGE_TITLE = {"candidates": "Candidates", "fits": "Fits (ticker has the family's label)",
               "profitable": "Profitable after costs (training)", "enough_trades": "Enough trades (training)",
               "profit_factor": "Profit factor at least 1.3 (training)", "neighbors": "Neighbors all profitable (training)",
               "locked_test": "Locked test"}


# --------------------------------------------------------------- rules ----
def rules_text(family: str, q: dict) -> str:
    stop = f"A stop is held at the broker {q['stop_pct'] * 100:.0f}% below the entry price, counting from the entry day."
    tail = "One trade at a time, fully invested while in a trade, flat and earning nothing otherwise."
    if family == "dip_buy":
        return (f"Buy at the next open after a close with RSI({q['rsi_period']}) below {q['rsi_below']:g} while the close is above its "
                f"{q['line_length']}-day line. Sell at the next open after a close above the {q['exit_sma']}-day simple moving average, "
                f"or after the {q['max_hold']}th close in the trade, whichever comes first. {stop} {tail}")
    return (f"Buy at the next open after a close that is the highest close of the last {q['entry_lookback']} days (counting that day) "
            f"while the close is above its {q['line_length']}-day line. Sell at the next open after a close that is the lowest close of the "
            f"last {q['exit_lookback']} days (counting that day), or after a close below its line. {stop} {tail}")


# --------------------------------------------------------------- stats ----
def trade_stats(t: pd.DataFrame) -> dict:
    if len(t) == 0:
        return dict(trades=0, win_rate=float("nan"), avg_win=float("nan"), avg_loss=float("nan"),
                    profit_factor=float("nan"), avg_trade=float("nan"), avg_bars_held=float("nan"), stops=0)
    wins, losses = t[t["ret"] > 0], t[t["ret"] <= 0]
    return dict(trades=int(len(t)), win_rate=float(len(wins) / len(t)),
                avg_win=float(wins["ret"].mean()) if len(wins) else float("nan"),
                avg_loss=float(losses["ret"].mean()) if len(losses) else float("nan"),
                profit_factor=float(profit_factor(t["pnl"])), avg_trade=float(t["ret"].mean()),
                avg_bars_held=float(t["bars_held"].mean()), stops=int((t["reason"] == "stop").sum()))


def sleeve_stats(r, a, b, s) -> dict:
    t = r.trades
    tw = t[(t["exit_date"] >= a) & (t["exit_date"] <= b)] if len(t) else t
    return {**window_stats(r.equity, a, b, s.starting_money, s.bars_per_year), **trade_stats(tw)}


def run_one(df, family, q, s, trade_from, ticker):
    return backtest_trades(df, sleeve_signal(family, q), cost=s.cost, start_money=s.starting_money,
                           bars_per_year=s.bars_per_year, stop_pct=q["stop_pct"], max_hold=q.get("max_hold"),
                           trade_from=trade_from, ticker=ticker, label=f"{family} {ticker}")


def neighbor_variants(family, sp):
    out = []
    for key, values in sp["neighbors"][family].items():
        for v in values:
            out.append((f"{key} = {v:g}", {**sp[family], key: v}))
    return out


def log_ideas(rows) -> None:
    """Every idea that gets tested is counted, including the ones that fail."""
    old = pd.read_csv(LEDGER) if LEDGER.exists() else pd.DataFrame(columns=["prompt", "idea", "passed", "date"])
    old = old[old["prompt"] != "P4"]
    new = pd.DataFrame([dict(prompt="P4", idea=i, passed=ok, date=date.today().isoformat()) for i, ok in rows])
    pd.concat([old, new]).to_csv(LEDGER, index=False)


# ----------------------------------------------------------------- run ----
def run(train_only: bool = False, force: bool = False) -> dict:
    s, gp, sp, lp = load_settings(), GateParams.from_yaml(), sleeve_params(), LabelParams.from_yaml()
    a, b, ta, tb = s.train_start, s.train_end, s.test_start, s.test_end
    prior = json.loads(SLEEVES_JSON.read_text()) if SLEEVES_JSON.exists() else {}
    if not train_only and prior.get("locked_test", {}).get("run") and not force:
        raise SystemExit("The sleeves' locked test was already run once (results/sleeves.json). Refusing to run it again; "
                         "pass --force to rerun (it will be counted).")
    out: dict = dict(window=dict(train=[str(a.date()), str(b.date())], test=[str(ta.date()), str(tb.date())]),
                     cost_per_side=s.cost, params=sp, gate_params=gp.__dict__)

    # 1. both families through the look-ahead guard on the market ticker (training data)
    mkt = data.load(s.market_ticker, end=b)
    out["guard"] = {f: lookahead_guard(sleeve_signal(f, sp[f]), mkt, label=f"{f} on {s.market_ticker}") for f in FAMILIES}

    # 2. label every sleeve ticker on training with src/labels.py
    bars = {t: data.load(t, end=b) for t in s.sleeve_tickers}
    assert max(df.index.max() for df in bars.values()) <= b
    labels = {}
    for t, df in bars.items():
        kg, sb = keeps_going(df["close"], a, b, lp), snaps_back(df["close"], a, b, lp)
        labels[t] = {"KEEPS GOING": kg.positive, "SNAPS BACK": sb.positive,
                     "kg_edge": kg.edge, "kg_events": kg.events, "sb_edge": sb.edge, "sb_events": sb.events}
    out["labels"] = labels
    cands = [dict(ticker=t, family=f, fits=bool(labels[t][FAMILY_LABEL[f]])) for t in s.sleeve_tickers for f in FAMILIES]

    # 3. each candidate on its own money, training window
    train_runs = {}
    for c in cands:
        r = run_one(bars[c["ticker"]], c["family"], sp[c["family"]], s, a, c["ticker"])
        train_runs[(c["ticker"], c["family"])] = r
        c["train"] = sleeve_stats(r, a, b, s)

    # 4. gates in order
    neighbor_runs = [0]

    def neighbors_fn(c):
        res = []
        for name, q in neighbor_variants(c["family"], sp):
            r = run_one(bars[c["ticker"]], c["family"], q, s, a, c["ticker"])
            neighbor_runs[0] += 1
            st = sleeve_stats(r, a, b, s)
            res.append(dict(name=name, total_return=st["total_return"], return_per_year=st["return_per_year"],
                            trades=st["trades"], max_drawdown=st["max_drawdown"]))
        return res

    full_bars = {}

    def locked_fn(c):
        """The first time anything after the training window is read. Only reached by survivors."""
        t, f = c["ticker"], c["family"]
        if t not in full_bars:
            full_bars[t] = data.load(t, end=tb)
        r = run_one(full_bars[t], f, sp[f], s, a, t)
        tr = train_runs[(t, f)]
        same = r.equity[r.equity.index <= b]
        assert len(same) == len(tr.equity) and np.allclose(same.to_numpy(), tr.equity.to_numpy(), rtol=1e-9), \
            "full-history run disagrees with the training-only run"
        assert int((r.trades["exit_date"] <= b).sum()) == len(tr.trades)
        c["_curve"] = r.equity
        return sleeve_stats(r, ta, tb, s)

    funnel = run_gates(cands, gp, neighbors_fn=neighbors_fn, locked_fn=locked_fn,
                       up_to="neighbors" if train_only else "locked_test")
    out["funnel"], out["neighbor_runs"] = funnel, neighbor_runs[0]
    reached_end = (not train_only) and funnel[-1][0] == "locked_test"
    passed = [c for c in cands if reached_end and c["stopped_at"] is None]
    out["candidates"] = cands
    out["passed"] = [dict(ticker=c["ticker"], family=c["family"]) for c in passed]
    out["locked_test"] = dict(run=bool(full_bars), runs=int(prior.get("locked_test", {}).get("runs", 0)) + (1 if full_bars else 0),
                              forced=bool(force), note="the locked test is only read for candidates that passed every earlier gate")
    if train_only:
        return out

    RESULTS.mkdir(exist_ok=True); REPORTS.mkdir(exist_ok=True)
    write_files(out, cands, passed, s, sp)
    log_ideas([(f"sleeve: {c['ticker']} {FAMILY_NAME[c['family']]}", c in passed) for c in cands])
    write_section(out, cands, passed, s, sp)
    subprocess.run([sys.executable, str(ROOT / "dashboard" / "build.py")], check=True)
    return out


# --------------------------------------------------------------- files ----
def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        o = float(o)
        return "inf" if math.isinf(o) else (None if math.isnan(o) else o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def write_files(out, cands, passed, s, sp) -> None:
    SLEEVES_JSON.write_text(json.dumps(_clean(out), indent=2))
    rows = []
    for c in cands:
        tr, te = c["train"], c.get("test") or {}
        nb = c.get("neighbors") or []
        rows.append(dict(
            ticker=c["ticker"], family=FAMILY_NAME[c["family"]], fits=c["fits"], stopped_at=c["stopped_at"] or "passed all gates",
            train_trades=tr["trades"], train_win_rate=tr["win_rate"], train_avg_win=tr["avg_win"], train_avg_loss=tr["avg_loss"],
            train_profit_factor=tr["profit_factor"], train_total_return=tr["total_return"], train_return_per_year=tr["return_per_year"],
            train_max_drawdown=tr["max_drawdown"], neighbors_run=len(nb), neighbors_profitable=sum(n["total_return"] > 0 for n in nb),
            neighbors_worst_return=min((n["total_return"] for n in nb), default=np.nan),
            test_trades=te.get("trades", np.nan), test_total_return=te.get("total_return", np.nan),
            test_return_per_year=te.get("return_per_year", np.nan), test_max_drawdown=te.get("max_drawdown", np.nan)))
    pd.DataFrame(rows).to_csv(SLEEVES_CSV, index=False, float_format="%.6g")

    md = ["# Sleeves\n", f"Training {s.train_start.date()} to {s.train_end.date()}; locked test {s.test_start.date()} to {s.test_end.date()}. "
          f"Cost {s.cost * 100:.2f}% per buy and per sell. Each candidate trades its own ${s.starting_money:,.0f}, one trade at a time.\n"]
    f = out["funnel"]
    md.append("Funnel: " + " -> ".join(f"{STAGE_TITLE[k].split(' (')[0].lower()} {n}" for k, n in f) + ".\n")
    if passed:
        for c in passed:
            tr, te = c["train"], c["test"]
            md.append(f"\n## {c['ticker']} {FAMILY_NAME[c['family']]}\n")
            md.append(rules_text(c["family"], sp[c["family"]]) + f" On training it made {tr['trades']} trades with a {tr['win_rate'] * 100:.1f}% win rate, "
                      f"an average win of {tr['avg_win'] * 100:+.1f}% and an average loss of {tr['avg_loss'] * 100:+.1f}% (profit factor {tr['profit_factor']:.2f}), "
                      f"{tr['return_per_year'] * 100:+.1f}% a year with a {tr['max_drawdown'] * 100:.1f}% max drawdown. On the locked test it made {te['trades']} trades, "
                      f"{te['return_per_year'] * 100:+.1f}% a year with a {te['max_drawdown'] * 100:.1f}% max drawdown.\n")
    else:
        md.append("\n**No sleeve passed.** Where the candidates stopped:\n")
    for stage in STAGES:
        names = [f"{c['ticker'].split('/')[0]} {FAMILY_NAME[c['family']]}" for c in cands if c["stopped_at"] == stage]
        if names:
            md.append(f"- Stopped at **{stage.replace('_', ' ')}**: " + ", ".join(names))
    (SLEEVES_MD).write_text("\n".join(md) + "\n", encoding="utf-8")


# ----------------------------------------------------------- dashboard ----
TEAL, NAVY, BRONZE, MUTED = "#0f766e", "#1e3a5f", "#a16207", "#3d4a57"


def pct(x, signed=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x * 100:+.1f}%" if signed else f"{x * 100:.1f}%"


def ratio(x):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else ("inf" if math.isinf(x) else f"{x:.2f}")


def tag(cls, text):
    return f'<span class="tag {cls}">{text}</span>'


def panel(title, sub, body):
    return f'<div class="panel">\n    <h2>{title}</h2>\n    <p class="sub">{sub}</p>\n    {body}\n  </div>'


def funnel_svg(funnel):
    W, left, rowh = 1000, 330, 42
    top = funnel[0][1] or 1
    H = rowh * len(funnel) + 10
    g = []
    for i, (k, n) in enumerate(funnel):
        y = 6 + i * rowh
        w = (W - left - 90) * n / top
        prev = funnel[i - 1][1] if i else n
        g.append(f'<text x="{left - 12}" y="{y + 21}" text-anchor="end" font-size="13" fill="#0b0f14">{html.escape(STAGE_TITLE[k])}</text>'
                 f'<rect x="{left}" y="{y}" width="{max(w, 2):.1f}" height="28" rx="2" fill="{NAVY if i == 0 else TEAL}" '
                 f'data-tip="{html.escape(STAGE_TITLE[k])}: {n} left" fill-opacity="{1 if n else .3}"/>'
                 f'<text x="{left + max(w, 2) + 8:.1f}" y="{y + 20}" font-size="14" font-weight="700" fill="#0b0f14">{n}'
                 f'{f"  (-{prev - n})" if i and prev != n else ""}</text>')
    return f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Funnel of candidates through the gates">{"".join(g)}</svg>'


def equity_svg(eq, ta, start_money):
    W, H, left, right, top, bot = 1000, 270, 70, 20, 24, 235
    n = len(eq)
    X = lambda i: left + (W - left - right) * i / (n - 1)
    lo, hi = float(min(eq.min(), start_money)), float(max(eq.max(), start_money))
    pad = (hi - lo) * 0.06 or 1
    lo, hi = lo - pad, hi + pad
    Y = lambda v: bot - (bot - top) * (v - lo) / (hi - lo)
    pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(eq.to_numpy()))
    xt = X(int(eq.index.searchsorted(ta)))
    step = max(1, n // 160)
    cw = (W - left - right) / n * step
    hover = "".join(f'<rect x="{X(i) - cw / 2:.1f}" y="{top}" width="{cw:.1f}" height="{bot - top}" fill="transparent" '
                    f'data-tip="{eq.index[i].date()}: ${eq.iloc[i]:,.0f}"/>' for i in range(0, n, step))
    grid = "".join(f'<text x="{left - 8}" y="{Y(v) + 4:.1f}" text-anchor="end" font-size="11" fill="{MUTED}">${v / 1000:,.0f}k</text>'
                   f'<line x1="{left}" x2="{W - right}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{TEAL}" stroke-opacity=".12"/>'
                   for v in np.linspace(lo + pad, hi - pad, 5))
    years = "".join(f'<text x="{X(int(eq.index.searchsorted(pd.Timestamp(y, 1, 1)))):.1f}" y="{bot + 16}" font-size="11" fill="{MUTED}" text-anchor="middle">{y}</text>'
                    for y in range(eq.index[0].year + 1, eq.index[-1].year + 1))
    y0 = Y(start_money)
    return f"""<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Sleeve equity on both windows">
  <rect x="{xt:.1f}" y="{top - 12}" width="{W - right - xt:.1f}" height="{bot - top + 12}" fill="{BRONZE}" fill-opacity=".09"/>
  <text x="{xt + 8:.1f}" y="{top}" font-size="13" font-weight="700" fill="{BRONZE}">locked test</text>
  {grid}<line x1="{left}" x2="{W - right}" y1="{y0:.1f}" y2="{y0:.1f}" stroke="{NAVY}" stroke-dasharray="4 4"/>
  <polyline points="{pts}" fill="none" stroke="{NAVY}" stroke-width="1.8"/>{years}{hover}
</svg>"""


def write_section(out, cands, passed, s, sp) -> None:
    f = out["funnel"]
    n_left = f[-1][1]
    parts = [panel("Funnel", f'{f[0][1]} candidates: each of the {len(s.sleeve_tickers)} sleeve tickers paired with both families. '
                   f'The count left after each gate, in order.', funnel_svg(f))]
    # every candidate, where it stopped
    rows = []
    for c in sorted(cands, key=lambda c: (c["family"], c["ticker"])):
        tr = c["train"]
        stop = c["stopped_at"]
        res = tag("pass", "passed all gates") if stop is None and (c.get("test")) else tag("fail", html.escape((stop or "-").replace("_", " ")))
        rows.append(f'<tr data-tip="{c["ticker"]} {FAMILY_NAME[c["family"]]}"><td><b>{c["ticker"].split("/")[0]}</b></td><td>{FAMILY_NAME[c["family"]]}</td>'
                    f'<td>{"yes" if c["fits"] else "no"}</td><td>{tr["trades"]}</td><td>{pct(tr["win_rate"])}</td><td>{ratio(tr["profit_factor"])}</td>'
                    f'<td>{pct(tr["return_per_year"], True)}</td><td>{pct(-tr["max_drawdown"])}</td><td>{res}</td></tr>')
    head = "".join(f"<th>{h}</th>" for h in ["Ticker", "Family", "Fits", "Train trades", "Win rate", "Profit factor", "Return / yr", "Max drawdown", "Stopped at"])
    parts.append(panel("Where each candidate stopped", "Training-window numbers for all candidates, and the first gate each one failed.",
                       f'<table class="data guard"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'))
    if not passed:
        why = "none reached the locked test" if n_left == 0 and f[-1][0] != "locked_test" else "none passed every gate"
        parts.append(panel("No sleeve passed", f"{why.capitalize()}. Nothing is saved as a sleeve; see reports/sleeves.md.",
                           "<p>Gates, in order: fits, profitable, enough trades, profit factor, neighbors, locked test.</p>"))
    for c in passed:
        tr, te = c["train"], c["test"]
        def r(label, key, fmt):
            return f"<tr><th>{label}</th><td>{fmt(tr[key])}</td><td>{fmt(te[key])}</td></tr>"
        table = ('<table class="data card"><thead><tr><th></th><th>Training</th><th>Locked test</th></tr></thead><tbody>'
                 + r("Trades", "trades", str) + r("Win rate", "win_rate", pct) + r("Average win", "avg_win", lambda x: pct(x, True))
                 + r("Average loss", "avg_loss", lambda x: pct(x, True)) + r("Profit factor", "profit_factor", ratio)
                 + r("Return per year", "return_per_year", lambda x: pct(x, True)) + r("Max drawdown", "max_drawdown", lambda x: pct(-x))
                 + "</tbody></table>")
        parts.append(panel(f'{c["ticker"].split("/")[0]} {FAMILY_NAME[c["family"]]} {tag("pass", "passed")}',
                           html.escape(rules_text(c["family"], sp[c["family"]])), table))
        parts.append(panel(f'{c["ticker"].split("/")[0]} {FAMILY_NAME[c["family"]]}: equity on both windows',
                           f"Its own ${s.starting_money:,.0f}; the locked test is shaded.", equity_svg(c["_curve"], s.test_start, s.starting_money)))
    SECTION.write_text('<section id="sleeves">\n  ' + "\n  ".join(parts) + "\n</section>\n", encoding="utf-8")


def main():
    train_only, force = "--train-only" in sys.argv, "--force" in sys.argv
    o = run(train_only=train_only, force=force)
    print("guard:", o["guard"])
    print("labels:", {t: [k for k in ("KEEPS GOING", "SNAPS BACK") if v[k]] for t, v in o["labels"].items()})
    print("funnel:", o["funnel"])
    for c in o["candidates"]:
        tr = c["train"]
        print(f'  {c["ticker"]:10} {c["family"]:9} fits={str(c["fits"]):5} trades={tr["trades"]:3} win={tr["win_rate"]:.2f} '
              f'PF={tr["profit_factor"]:.2f} ret/yr={tr["return_per_year"]:+.3f} maxDD={tr["max_drawdown"]:.3f} stopped_at={c["stopped_at"]}'
              + (f' neighbors={[round(n["total_return"], 2) for n in c["neighbors"]]}' if c.get("neighbors") else ""))
    if train_only:
        return
    fl = dict(o["funnel"])
    passed = ", ".join(f"{p['ticker'].split('/')[0]} {FAMILY_NAME[p['family']]}" for p in o["passed"]) or "none"
    print(f"FINGERPRINT P4: candidates={fl['candidates']}, fits={fl['fits']}, profitable={fl['profitable']}, "
          f"enough trades={fl['enough_trades']}, profit factor={fl['profit_factor']}, neighbors={fl['neighbors']}, "
          f"locked test={fl['locked_test']}, passed={passed}")


if __name__ == "__main__":
    main()
