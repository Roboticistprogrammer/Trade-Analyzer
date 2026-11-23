"""settings.py - read the "My settings" block of CLAUDE.md.

CLAUDE.md is the single source of truth. Nothing else hardcodes tickers,
dates, costs or bars per year.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    bar_size: str
    data_start: pd.Timestamp
    data_end: pd.Timestamp
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    study_tickers: list[str]
    market_ticker: str
    engine_candidates: list[str]
    safe_candidates: list[str]
    cash_ticker: str
    never_traded: list[str]
    sleeve_tickers: list[str]
    cost: float            # fraction of traded value, per buy and per sell
    starting_money: float
    bars_per_year: int


def _lines(text: str) -> dict[str, str]:
    block = text.split("## My settings", 1)[1].split("\n## ", 1)[0]
    out = {}
    for line in block.splitlines():
        m = re.match(r"- ([^:]+): (.*)", line)
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out


def _tickers(value: str) -> list[str]:
    value = value.split(". ")[0].rstrip(".")
    return [] if value.lower().startswith("none") else value.split()


def load_settings(path: Path = ROOT / "CLAUDE.md") -> Settings:
    s = _lines(path.read_text(encoding="utf-8"))
    d = re.search(r"from (\d{4}-\d\d-\d\d) through (\d{4}-\d\d-\d\d)", s["Data"])
    t = re.search(
        r"(\d{4}-\d\d-\d\d) to (\d{4}-\d\d-\d\d)\. Locked test: (\d{4}-\d\d-\d\d) to (\d{4}-\d\d-\d\d)",
        s["Training"],
    )
    study = _tickers(s["Study tickers"])
    cash = s["Cash ticker"].split(".")[0].strip()
    never = _tickers(s["Studied but never traded"])
    return Settings(
        bar_size=s["Bar size"].split(".")[0],
        data_start=pd.Timestamp(d.group(1)), data_end=pd.Timestamp(d.group(2)),
        train_start=pd.Timestamp(t.group(1)), train_end=pd.Timestamp(t.group(2)),
        test_start=pd.Timestamp(t.group(3)), test_end=pd.Timestamp(t.group(4)),
        study_tickers=study,
        market_ticker=s["Market ticker"].split(".")[0].strip(),
        engine_candidates=_tickers(s["Engine candidates"]),
        safe_candidates=_tickers(s["Safe candidates"]),
        cash_ticker=cash,
        never_traded=never,
        sleeve_tickers=[x for x in study if x != cash and x not in never],
        cost=float(re.match(r"([\d.]+)%", s["Cost"]).group(1)) / 100,
        starting_money=float(re.sub(r"[^\d.]", "", s["Starting money"].rstrip("."))),
        bars_per_year=int(re.match(r"(\d+)", s["Bars per year"]).group(1)),
    )
