"""Post-hoc analysis of recorded trajectories: replay, curves, tables, plots.

Replay is exact for two cases only, and is used only for them:
  * fixed-budget baseline: the baseline trajectory truncated at the last step
    whose cumulative query count fits the budget (decoding is deterministic, so
    a run with that budget would produce the same state);
  * AQIC *stopping only* (fixed width = the baseline's width): the controller
    is replayed step by step on the baseline trajectory with the real
    ``AQICController``; the trajectory until the stop is identical to the
    baseline's (tests/test_aqic.py checks this equivalence).
Allocation changes the trajectory, so C and D are always run live.
"""
from __future__ import annotations

import json
import os
from statistics import mean
from typing import Dict, List, Optional

import torch

from src.evaluation import metrics as M
from src.inference.beam_search import ExampleState, Hypothesis
from src.inference.query_controller import AQICConfig, AQICController

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]  # fixed order


def read_jsonl(path: str) -> List[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f]


def replay_stopping(example: dict, cfg: AQICConfig) -> dict:
    """Replay stopping-only AQIC on one recorded fixed-width trajectory."""
    assert not cfg.enable_allocation
    assert cfg.query_budget is None, "use truncate_at_budget for budget limits"
    hist = example["history"]
    ctl = AQICController(cfg)
    st = ExampleState(index=0, target=torch.zeros(1))
    for t, h in enumerate(hist):
        st.beams = [Hypothesis([], h["best_text"], torch.zeros(1), h["best_cos"])] * h.get("n_beams", 1)
        st.steps, st.queries = h["step"], h["queries"]
        st.history.append(h)
        if t > 0:
            ctl.update(st)
        w, reason = ctl.decide(st)
        if reason is not None or t == len(hist) - 1:
            return {"text": h["best_text"], "queries": h["queries"], "steps": h["step"],
                    "reason": reason or "end_of_trajectory", "latency_s": h["elapsed"]}
    raise AssertionError("unreachable")


def truncate_at_budget(example: dict, budget: int) -> dict:
    last = example["history"][0]
    for h in example["history"]:
        if h["queries"] > budget:
            break
        last = h
    return {"text": last["best_text"], "queries": last["queries"], "steps": last["step"],
            "latency_s": last["elapsed"]}


def score(outputs: List[dict], refs: List[str]) -> Dict[str, float]:
    rows = [M.per_example(o["text"], r) for o, r in zip(outputs, refs)]
    out = M.aggregate(rows, ["bleu", "token_f1", "exact"])
    out["queries"] = mean(o["queries"] for o in outputs)
    out["steps"] = mean(o["steps"] for o in outputs)
    out["latency_s"] = mean(o["latency_s"] for o in outputs)
    return out


def per_step_curve(examples: List[dict]) -> List[Dict[str, float]]:
    """Mean best-cos / BLEU / exact / queries at each step (examples must share length)."""
    T = min(len(e["history"]) for e in examples)
    curve = []
    for t in range(T):
        rows = [M.per_example(e["history"][t]["best_text"], e["reference"]) for e in examples]
        curve.append({"step": t, "best_cos": mean(e["history"][t]["best_cos"] for e in examples),
                      "bleu": mean(r["bleu"] for r in rows), "exact": mean(r["exact"] for r in rows),
                      "queries": mean(e["history"][t]["queries"] for e in examples)})
    return curve


# --------------------------------------------------------------------------- tables

COLS = [("bleu", "BLEU", 1), ("token_f1", "Token F1", 1), ("exact", "Exact", 1), ("cos", "Cos", 4),
        ("queries", "Queries", 1), ("steps", "Steps", 1), ("latency_s", "Latency (s)", 2)]


def fmt(row: dict, key: str, nd: int) -> str:
    v = row.get(key)
    if v is None:
        return "n/a"
    s = f"{v:.{nd}f}"
    if row.get(key + "_sem") and key in ("bleu", "token_f1", "exact", "cos"):
        s += f" ± {row[key + '_sem']:.{nd}f}"
    return s


def markdown_table(rows: List[dict], cols=COLS) -> str:
    head = "| Method | " + " | ".join(c[1] for c in cols) + " |"
    sep = "|---|" + "|".join("---:" for _ in cols) + "|"
    body = ["| " + r["method"] + " | " + " | ".join(fmt(r, k, nd) for k, _, nd in cols) + " |"
            for r in rows]
    return "\n".join([head, sep, *body])


# --------------------------------------------------------------------------- plots


def _ax_style(ax):
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9c9c9c")
    ax.tick_params(colors="#555555")


def plot_lines(path: str, series: List[dict], xlabel: str, ylabel: str, title: str,
               logx: bool = False, points: Optional[List[dict]] = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    for i, s in enumerate(series):
        c = SERIES[i % len(SERIES)]
        ax.plot(s["x"], s["y"], color=c, linewidth=2, label=s["label"])
        ax.annotate(s["label"], (s["x"][-1], s["y"][-1]), xytext=(4, 0), textcoords="offset points",
                    fontsize=7, color="#333333", va="center")
    for j, p in enumerate(points or []):
        c = SERIES[(len(series) + j) % len(SERIES)]
        ax.scatter([p["x"]], [p["y"]], s=64, color=c, edgecolor="white", linewidth=1.5, zorder=3,
                   label=p["label"])
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10, loc="left")
    _ax_style(ax)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
