"""Vec2Text + AQIC (Adaptive Query-Budgeted Iterative Correction).

Uses the *same* trained base and correction models and the same correction
step (``CorrectionEngine.step``) as the baseline. The only difference is the
schedule: before every step the ``AQICController`` decides, per example,
whether to stop and which sequence beam width to spend.

Ablations (docs/aqic_design.md):
  A  baseline fixed 50 steps, sbeam 8            -> src/inference/baseline.py
  B  stopping only    enable_stopping=True,  enable_allocation=False (width 8)
  C  allocation only  enable_stopping=False, enable_allocation=True
  D  full AQIC        both enabled
"""
from __future__ import annotations

from typing import List, Optional

import torch

from src.inference.beam_search import CorrectionEngine, ExampleState
from src.inference.query_controller import AQICConfig, AQICController


def run_aqic(engine: CorrectionEngine, targets: torch.Tensor, cfg: AQICConfig,
             start_index: int = 0, initial_text: Optional[str] = None) -> List[ExampleState]:
    ctl = AQICController(cfg)
    states = engine.initial_states(targets, start_index, initial_text)
    while True:
        widths = {}
        for st in states:
            if st.stopped:
                continue
            w, reason = ctl.decide(st)
            if reason is not None:
                st.stop(reason)
            else:
                widths[st.index] = w
        active = [s for s in states if not s.stopped]
        if not active:
            break
        engine.step(active, widths, greedy_replaces=False)
        for st in active:
            ctl.update(st)
    return states
