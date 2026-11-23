"""gates.py - the funnel every candidate strategy goes through, in order.

    fits -> profitable -> enough_trades -> profit_factor -> neighbors -> locked_test

Windows and minimums live in config/gates.yaml. A candidate is a dict:
  ticker, family, fits (bool), train{total_return, trades, profit_factor, max_drawdown},
  neighbors[{total_return,...}] (filled lazily for survivors), test{total_return, max_drawdown} (lazily).
Each candidate gets `stopped_at` (the first gate it failed) or None if it passed every gate that ran.
The locked test is only ever computed for candidates that passed everything before it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from src.settings import ROOT

STAGES = ("fits", "profitable", "enough_trades", "profit_factor", "neighbors", "locked_test")


@dataclass
class GateParams:
    min_trades: dict = field(default_factory=lambda: {"dip_buy": 15, "breakout": 6})
    min_profit_factor: float = 1.3
    neighbors_must_be_profitable: bool = True
    locked_must_be_profitable: bool = True
    max_dd_multiple: float = 2.0

    @classmethod
    def from_yaml(cls, path: Path = ROOT / "config" / "gates.yaml") -> "GateParams":
        c = yaml.safe_load(path.read_text())
        return cls(min_trades=c["min_trades"], min_profit_factor=c["min_profit_factor"],
                   neighbors_must_be_profitable=c["neighbors_must_be_profitable"],
                   locked_must_be_profitable=c["locked_test"]["must_be_profitable"],
                   max_dd_multiple=c["locked_test"]["max_drawdown_multiple"])


def _ok(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def fits(c, p) -> bool:
    return bool(c["fits"])


def profitable(c, p) -> bool:
    return _ok(c["train"]["total_return"]) and c["train"]["total_return"] > 0


def enough_trades(c, p) -> bool:
    return c["train"]["trades"] >= p.min_trades[c["family"]]


def profit_factor(c, p) -> bool:
    pf = c["train"]["profit_factor"]
    return _ok(pf) and pf >= p.min_profit_factor


def neighbors(c, p) -> bool:
    if not p.neighbors_must_be_profitable:
        return True
    return len(c["neighbors"]) > 0 and all(_ok(n["total_return"]) and n["total_return"] > 0 for n in c["neighbors"])


def locked_test(c, p) -> bool:
    t = c["test"]
    if p.locked_must_be_profitable and not (_ok(t["total_return"]) and t["total_return"] > 0):
        return False
    return t["max_drawdown"] <= p.max_dd_multiple * c["train"]["max_drawdown"]


GATE_FUNCS = dict(fits=fits, profitable=profitable, enough_trades=enough_trades,
                  profit_factor=profit_factor, neighbors=neighbors, locked_test=locked_test)


def run_gates(cands: list[dict], p: GateParams, *, neighbors_fn=None, locked_fn=None,
              up_to: str = "locked_test") -> list[tuple[str, int]]:
    """Run the gates in order, counting what is left after each. Returns [(stage, count_left)],
    starting with ("candidates", n). neighbors_fn(c) / locked_fn(c) are called only for survivors."""
    alive = list(cands)
    for c in cands:
        c["stopped_at"] = None
    funnel = [("candidates", len(alive))]
    for stage in STAGES:
        if stage == "neighbors":
            for c in alive:
                c["neighbors"] = neighbors_fn(c)
        if stage == "locked_test":
            for c in alive:
                c["test"] = locked_fn(c)
        keep = []
        for c in alive:
            if GATE_FUNCS[stage](c, p):
                keep.append(c)
            else:
                c["stopped_at"] = stage
        alive = keep
        funnel.append((stage, len(alive)))
        if stage == up_to:
            break
    return funnel
