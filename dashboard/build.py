"""Build dashboard/index.html from dashboard/sections/*.html (joined in name order).

The output is one self-contained file (CSS and JS inlined) that opens by
double-clicking, with no server. Settings shown on the home section are read
from the "My settings" block of CLAUDE.md, so they cannot drift.
"""
from __future__ import annotations

import html
import re
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROJECT = "Trade Analyzer"

SETTING_LABELS = [
    "Bar size", "Data", "Training", "Study tickers", "Market ticker",
    "Engine candidates", "Safe candidates", "Cash ticker",
    "Studied but never traded", "Sleeve tickers", "Cost", "Starting money",
]


def read_settings() -> dict[str, str]:
    text = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    block = text.split("## My settings", 1)[1].split("\n## ", 1)[0]
    out: dict[str, str] = {}
    for line in block.splitlines():
        m = re.match(r"- ([^:]+): (.*)", line)
        if m and m.group(1) in SETTING_LABELS:
            out[m.group(1)] = m.group(2).strip()
    return out


TRIM = {"Bar size", "Data"}  # long lines: show the first sentence, full text on hover


def short(label: str, value: str) -> str:
    if label in TRIM:
        return re.split(r"(?<=[a-z0-9\)])\. ", value, 1)[0].rstrip(".")
    return value.rstrip(".")


def settings_rows(s: dict[str, str]) -> str:
    rows = []
    for label in SETTING_LABELS:
        if label in s:
            rows.append(
                f'<tr data-tip="{html.escape(s[label], quote=True)}">'
                f"<th>{label}</th><td>{html.escape(short(label, s[label]))}</td></tr>"
            )
    return "\n".join(rows)


def ticker_rows(s: dict[str, str]) -> tuple[str, int]:
    study = s.get("Study tickers", "").rstrip(".").split()
    market = s.get("Market ticker", "").split(".")[0].strip()
    engine = s.get("Engine candidates", "").rstrip(".").split()
    cash = s.get("Cash ticker", "").split(".")[0].strip()
    rows = []
    for t in study:
        tags = []
        if t == market:
            tags.append('<span class="tag market">market</span>')
        if t in engine:
            tags.append('<span class="tag engine">engine candidate</span>')
        tags.append('<span class="tag">sleeve</span>')
        rows.append(f'<tr data-tip="{t}"><th>{t}</th><td>{" ".join(tags)}</td></tr>')
    rows.append(f'<tr data-tip="Idle money sits here"><th>{html.escape(cash)}</th>'
                '<td><span class="tag cash">cash</span></td></tr>')
    return "\n".join(rows), len(study)


def main() -> Path:
    s = read_settings()
    trows, n = ticker_rows(s)
    subs = {
        "{{PROJECT}}": PROJECT,
        "{{TODAY}}": date.today().strftime("%A, %d %B %Y"),
        "{{SETTINGS_ROWS}}": settings_rows(s),
        "{{TICKER_ROWS}}": trows,
        "{{TICKER_COUNT}}": str(n),
    }
    body = "\n".join(
        p.read_text(encoding="utf-8") for p in sorted((HERE / "sections").glob("*.html"))
    )
    for k, v in subs.items():
        body = body.replace(k, v)
    css = (HERE / "assets" / "style.css").read_text(encoding="utf-8")
    js = (HERE / "assets" / "present.js").read_text(encoding="utf-8")
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{PROJECT}</title>
<style>{css}</style></head>
<body>
<main>
{body}
</main>
<div id="ring"></div><canvas id="ink"></canvas><div id="tip"></div>
<script>{js}</script>
</body></html>
"""
    out = HERE / "index.html"
    out.write_text(page, encoding="utf-8")
    return out


if __name__ == "__main__":
    print(f"wrote {main()}")
