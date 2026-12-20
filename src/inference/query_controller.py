"""AQIC controller: per-example stopping and query allocation from progress.

The controller only sees inference-time signals for each example:
  * best cosine similarity to the target after every step (history),
  * improvement_t = best_cos_t - best_cos_{t-1},
  * embedding queries consumed and steps completed,
  * optionally the fraction of unique candidates in the last step (diversity).
It never sees the reference text.

Decision before each step (in this order):
  1. hard limits (always on): max_steps reached -> stop "max_steps";
     no affordable width within the per-example query budget -> stop "budget".
  2. adaptive stopping (if enabled):
       best_cos >= 1 - exact_tol                     -> "exact_embedding_match"
       best_cos >= sim_threshold (val-calibrated)    -> "similarity_threshold"
       `patience` consecutive stalled steps          -> "stalled"
     With allocation enabled a stalled step only counts toward patience if it
     was already run at the widest width (i.e. exploration was tried and failed).
  3. width (if allocation enabled, otherwise ``fixed_width``):
       improvement >= fast_improvement  -> width_low   (cheap greedy progress)
       improvement >= min_improvement   -> width_mid
       otherwise (stalled)              -> width_high  (spend queries exploring)
     then shrink the width until the step's cost fits the remaining budget.
Cost of a step with current beam count B and width w is min(B, w) * w queries.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Optional

from src.inference.beam_search import ExampleState


@dataclass
class AQICConfig:
    enable_stopping: bool = True
    enable_allocation: bool = True
    max_steps: int = 50
    query_budget: Optional[int] = None  # per example, includes the base-hypothesis query
    exact_tol: float = 1e-5
    sim_threshold: Optional[float] = None
    min_improvement: float = 1e-3
    patience: int = 3
    fixed_width: int = 8
    width_low: int = 2
    width_mid: int = 4
    width_high: int = 8
    initial_width: int = 4
    fast_improvement: float = 1e-2
    use_diversity: bool = False
    min_diversity: float = 0.25

    @classmethod
    def from_dict(cls, d: dict) -> "AQICConfig":
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown AQIC options: {sorted(unknown)}")
        return cls(**d)


def step_cost(n_beams: int, width: int) -> int:
    return max(1, min(max(1, n_beams), width)) * width


class AQICController:
    def __init__(self, cfg: AQICConfig):
        self.cfg = cfg
        self._stall = {}  # example index -> consecutive stalled steps

    # -- signals -----------------------------------------------------------
    @staticmethod
    def improvement(st: ExampleState) -> Optional[float]:
        h = st.history
        if len(h) < 2:
            return None
        return max(e["best_cos"] for e in h) - max(e["best_cos"] for e in h[:-1])

    @staticmethod
    def diversity(st: ExampleState) -> Optional[float]:
        last = st.history[-1]
        if last["n_candidates"] <= 1:
            return None
        return last["n_unique"] / last["n_candidates"]

    # -- decisions ---------------------------------------------------------
    def update(self, st: ExampleState) -> None:
        """Update stall counters after a step has been recorded."""
        c = self.cfg
        imp = self.improvement(st)
        if imp is None:
            return
        stalled = imp < c.min_improvement
        if c.enable_allocation:
            last_w = st.history[-1]["width"]
            stalled = stalled and last_w >= c.width_high
            if c.use_diversity and last_w >= c.width_high:
                div = self.diversity(st)
                if div is not None and div < c.min_diversity:
                    stalled = True
        self._stall[st.index] = self._stall.get(st.index, 0) + 1 if stalled else 0

    def choose_width(self, st: ExampleState) -> int:
        c = self.cfg
        if not c.enable_allocation:
            return c.fixed_width
        imp = self.improvement(st)
        if imp is None:
            return c.initial_width
        if imp >= c.fast_improvement:
            return c.width_low
        if imp >= c.min_improvement:
            return c.width_mid
        return c.width_high

    def decide(self, st: ExampleState):
        """Return (width, None) to continue or (0, reason) to stop."""
        c = self.cfg
        if st.steps >= c.max_steps:
            return 0, "max_steps"
        if c.enable_stopping:
            best = st.best.cos
            if best >= 1.0 - c.exact_tol:
                return 0, "exact_embedding_match"
            if c.sim_threshold is not None and best >= c.sim_threshold:
                return 0, "similarity_threshold"
            if self._stall.get(st.index, 0) >= c.patience:
                return 0, "stalled"
        w = self.choose_width(st)
        if c.query_budget is not None:
            remaining = c.query_budget - st.queries
            while w > 1 and step_cost(len(st.beams), w) > remaining:
                w -= 1
            if step_cost(len(st.beams), w) > remaining:
                return 0, "budget_exhausted"
        return w, None
