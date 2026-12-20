"""Original Vec2Text inference: a fixed number of correction steps.

  num_steps = 0            -> "Base [0 steps]"  (hypothesizer output only)
  num_steps = k, width = 1 -> "Vec2Text [k steps]"  (greedy, newest hypothesis kept)
  num_steps = k, width = b -> "Vec2Text [k steps + sbeam b]"

Every example runs exactly ``num_steps`` steps with the same width; nothing
here looks at progress. AQIC lives in ``aqic.py`` and does not change this file.
"""
from __future__ import annotations

from typing import List, Optional

import torch

from src.inference.beam_search import CorrectionEngine, ExampleState


def run_baseline(engine: CorrectionEngine, targets: torch.Tensor, num_steps: int,
                 sequence_beam_width: int = 1, start_index: int = 0,
                 initial_text: Optional[str] = None) -> List[ExampleState]:
    states = engine.initial_states(targets, start_index, initial_text)
    for _ in range(num_steps):
        engine.step(states, {s.index: sequence_beam_width for s in states}, greedy_replaces=True)
    for s in states:
        s.stop("fixed_steps")
    return states
