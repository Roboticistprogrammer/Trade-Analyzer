"""study.py - Prompt 1: how each asset moves (training window only).

Writes results/asset_profiles.csv, results/correlations.csv,
reports/asset_study.md and dashboard/sections/01_assets.html.
Run:  python -m src.study
"""
from __future__ import annotations

import html
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml

from src import data
from src.labels import LabelParams, holds_up, keeps_going, snaps_back
from src.settings import ROOT, load_settings
from src.signals import (annualized_return, max_drawdown, return_per_year,
                         uptrend_days, wild_days)

RESULTS, REPORTS = ROOT / "results", ROOT / "reports"
SECTION = ROOT / "dashboard" / "sections" / "01_assets.html"


def pct(x, signed=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return f"{x * 100:+.1f}%" if signed else f"{x * 100:.1f}%"


def base(t: str) -> str:
    return t.split("/")[0]


def describe(row: dict) -> str:
    parts = []
    if row["kg_enough"]:
        parts.append("keeps going after new highs" if row["KEEPS GOING"] else "doesn't keep going after new highs")
    else:
        parts.append("too few new-high events to judge")
    if row["sb_enough"]:
        parts.append("bounces after quick drops" if row["SNAPS BACK"] else "doesn't bounce after quick drops")
    else:
        parts.append("too few quick-drop events to judge")
    c = row["corr_market"]
    parts.append("moves in lockstep with the market" if c >= 0.8 else
                 "moves with the market" if c >= 0.5 else
                 "only loosely follows the market" if c >= 0.3 else "barely moves with the market")
    if row["HOLDS UP"]:
        parts.append("holds up when the market falls")
    dd = row["max_drawdown"]
    parts.append("very rough ride" if dd >= 0.6 else "rough ride" if dd >= 0.4 else
                 "bumpy ride" if dd >= 0.2 else "smooth ride")
    return f"{base(row['ticker'])}: " + ", ".join(parts) + "."


def measure(s, p: LabelParams):
    start, end, bpy = s.train_start, s.train_end, s.bars_per_year
    closes = {}
    for t in s.study_tickers:
        if t == s.cash_ticker:
            continue
        df = data.load(t, end=end)               # nothing after the training window is kept
        assert df.index.max() <= end
        closes[t] = df["close"]
    mkt = closes[s.market_ticker]
    mkt_up = uptrend_days(mkt, p.line_length)
    in_win = lambda ix: (ix >= start) & (ix <= end)

    rows, rets = [], {}
    for t, c in closes.items():
        ret = c.pct_change()
        rets[t] = ret[in_win(ret.index)]
        r = rets[t]
        up = uptrend_days(c, p.line_length)[r.index]
        lab = up.notna()
        wild = wild_days(c, bpy, p.vol_window, p.wild_lookback)[r.index]
        kg = keeps_going(c, start, end, p)
        sb = snaps_back(c, start, end, p, True)
        sb_below = snaps_back(c, start, end, p, False)
        hu, down_ret, corr = holds_up(c, mkt, start, end, bars_per_year=bpy, cash_downtrend_return=0.0, p=p)
        rpy, dd = return_per_year(r, bpy), max_drawdown(r)
        row = dict(
            ticker=t, group=None, bars=len(r), first_bar=r.index[0].date().isoformat(),
            return_per_year=rpy, volatility=float(r.std() * np.sqrt(bpy)), max_drawdown=dd,
            return_per_drawdown=rpy / dd if dd else np.nan,
            uptrend_share=float((up[lab] == 1).mean()),
            trend_gap=annualized_return(r[up == 1], bpy) - annualized_return(r[up == 0], bpy),
            kg_edge=kg.edge, kg_events=kg.events, kg_enough=kg.enough,
            sb_edge=sb.edge, sb_events=sb.events, sb_enough=sb.enough,
            sb_edge_below_line=sb_below.edge, sb_events_below_line=sb_below.events,
            corr_market=corr, market_down_return=down_ret,
            calm_move=float(r[wild == 0].abs().mean()), wild_move=float(r[wild == 1].abs().mean()),
            calm_days=int((wild == 0).sum()), wild_days=int((wild == 1).sum()),
        )
        row["KEEPS GOING"], row["SNAPS BACK"], row["HOLDS UP"] = kg.positive, sb.positive, hu
        row["labels"] = " | ".join(l for l in ("KEEPS GOING", "SNAPS BACK", "HOLDS UP") if row[l])
        row["plain_line"] = describe(row)
        rows.append(row)
    corr = pd.DataFrame(rets).corr()
    return pd.DataFrame(rows), corr


def groups_for(df: pd.DataFrame) -> pd.DataFrame:
    types = yaml.safe_load((ROOT / "config" / "asset_types.yaml").read_text())
    df["group"] = df["ticker"].map(types).fillna("Other")
    return df


def write_report(df, s, p) -> None:
    md = [f"# Asset study (training window only)\n",
          f"Window: {s.train_start.date()} to {s.train_end.date()} - daily bars, {s.bars_per_year} bars per year. "
          f"Nothing after {s.train_end.date()} was read. Cash ({s.cash_ticker}) is treated as a flat 0.0% return.\n",
          f"Label rules: KEEPS GOING (new {p.kg_lookback}-day high above the {p.line_length}-day line, "
          f"{p.kg_horizon}-day forward edge, min {p.kg_min_events} events); SNAPS BACK (RSI({p.rsi_period}) < {p.sb_rsi_below:g} "
          f"above the line, {p.sb_horizon}-day forward edge, min {p.sb_min_events} events); HOLDS UP (positive annualized return on "
          f"{s.market_ticker} downtrend days and correlation below {p.hu_max_corr}).\n"]
    for lab in ("KEEPS GOING", "SNAPS BACK", "HOLDS UP"):
        md.append(f"\n## {lab}\n")
        hit = df[df[lab]]
        md += [f"- {r.plain_line}" for r in hit.itertuples()] or ["- none"]
    md.append("\n## No label\n")
    none = df[df["labels"] == ""]
    md += [f"- {r.plain_line}" for r in none.itertuples()] or ["- none"]
    late = df[df["first_bar"] > str(s.train_start.date())]
    if len(late):
        md.append("\n## Notes\n")
        md.append("- Coins that listed late have fewer bars in the window, and their 200-day line (and the calm/wild "
                  "split, which needs 385 days of history) starts later: "
                  + ", ".join(f"{base(r.ticker)} (first bar {r.first_bar}, {r.bars} bars)" for r in late.itertuples()) + ".")
    (REPORTS / "asset_study.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def heat_color(v: float) -> tuple[str, str]:
    """White -> teal for positive, white -> bronze for negative. Returns (background, text)."""
    a = min(abs(v), 1.0)
    end = (15, 118, 110) if v >= 0 else (161, 98, 7)
    rgb = tuple(round(255 + (e - 255) * a) for e in end)
    return f"rgb{rgb}", ("#fff" if a > 0.55 else "#0b0f14")


def write_section(df, corr, s) -> None:
    tagcls = {"KEEPS GOING": "kg", "SNAPS BACK": "sb", "HOLDS UP": "hu"}
    head = ["Ticker", "Labels", "Return / yr", "Max drawdown", "Up days", "Trend gap", "Corr. w/ market",
            "Return on market-down days", "Calm / wild move", "Keeps going", "Snaps back"]
    rows = []
    for g, sub in df.groupby("group", sort=False):
        rows.append(f'<tr class="grp"><td colspan="{len(head)}">{html.escape(g)}</td></tr>')
        for r in sub.to_dict("records"):
            tags = " ".join(f'<span class="tag {tagcls[l]}">{l.lower()}</span>' for l in tagcls if r[l])
            rows.append(
                f'<tr data-tip="{html.escape(r["plain_line"], quote=True)}"><th>{base(r["ticker"])}</th><td>{tags or "&ndash;"}</td>'
                f'<td>{pct(r["return_per_year"], True)}</td><td>{pct(-r["max_drawdown"])}</td><td>{pct(r["uptrend_share"])}</td>'
                f'<td>{pct(r["trend_gap"], True)}</td><td>{r["corr_market"]:.2f}</td><td>{pct(r["market_down_return"], True)}</td>'
                f'<td>{pct(r["calm_move"])} / {pct(r["wild_move"])}</td>'
                f'<td>{pct(r["kg_edge"], True)} <small>n={r["kg_events"]}</small></td>'
                f'<td>{pct(r["sb_edge"], True)} <small>n={r["sb_events"]}</small></td></tr>')
    rows.append(f'<tr class="grp"><td colspan="{len(head)}">Cash</td></tr>'
                f'<tr data-tip="Flat 0.0% return; every safe candidate has to beat it"><th>{s.cash_ticker}</th>'
                f'<td><span class="tag cash">cash</span></td><td>+0.0%</td><td>0.0%</td><td>&ndash;</td><td>&ndash;</td>'
                f'<td>&ndash;</td><td>+0.0%</td><td>&ndash;</td><td>&ndash;</td><td>&ndash;</td></tr>')
    thead = "".join(f"<th>{h}</th>" for h in head)

    names = [base(t) for t in corr.columns]
    hm = ['<table class="heat"><thead><tr><th></th>' + "".join(f"<th>{n}</th>" for n in names) + "</tr></thead><tbody>"]
    for i, a in enumerate(corr.index):
        cells = []
        for j, b in enumerate(corr.columns):
            v = float(corr.loc[a, b])
            bg, fg = heat_color(v)
            cells.append(f'<td style="background:{bg};color:{fg}" data-tip="{base(a)} vs {base(b)}: {v:.2f}">{v:.2f}</td>')
        hm.append(f"<tr><th>{names[i]}</th>{''.join(cells)}</tr>")
    hm.append("</tbody></table>")

    n_win = f"{s.train_start.date()} to {s.train_end.date()}"
    SECTION.write_text(f"""<section id="assets">
  <div class="panel">
    <h2>How each asset moves</h2>
    <p class="sub">Training window {n_win} only. Labels are tags; hover a row for its plain-English line.</p>
    <table class="data"><thead><tr>{thead}</tr></thead><tbody>
{chr(10).join(rows)}
    </tbody></table>
  </div>
  <div class="panel">
    <h2>Correlation heat map</h2>
    <p class="sub">Daily-return correlation between every pair of study tickers, {n_win}. Hover a cell for the pair.</p>
    {''.join(hm)}
  </div>
</section>
""", encoding="utf-8")


def main() -> pd.DataFrame:
    s = load_settings()
    p = LabelParams.from_yaml()
    data.ensure(s)
    df, corr = measure(s, p)
    df = groups_for(df)
    RESULTS.mkdir(exist_ok=True); REPORTS.mkdir(exist_ok=True)
    out = df.drop(columns=["kg_enough", "sb_enough"])
    out.to_csv(RESULTS / "asset_profiles.csv", index=False, float_format="%.6g")
    corr.to_csv(RESULTS / "correlations.csv", float_format="%.4f")
    write_report(df, s, p)
    write_section(df, corr, s)
    subprocess.run([sys.executable, str(ROOT / "dashboard" / "build.py")], check=True)
    return df


if __name__ == "__main__":
    d = main()
    n = lambda l: int(d[l].sum())
    print(d[["ticker", "labels", "return_per_year", "max_drawdown", "corr_market", "kg_edge", "kg_events", "sb_edge", "sb_events"]].to_string(index=False))
    print(f"FINGERPRINT P1: tickers={len(d)}, keeps_going={n('KEEPS GOING')}, snaps_back={n('SNAPS BACK')}, holds_up={n('HOLDS UP')}")
