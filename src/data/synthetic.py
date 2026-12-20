"""Tiny synthetic corpus for offline smoke tests.

These sentences exist only to check that the whole pipeline executes end to
end on CPU in a minute or two. Nothing measured on them is a research result.
"""
from __future__ import annotations

import random
from typing import List

ADJ = ["red", "small", "old", "quiet", "bright", "cold", "green", "heavy"]
NOUN = ["river", "city", "bird", "teacher", "engine", "garden", "song", "window"]
VERB = ["follows", "finds", "paints", "builds", "watches", "carries", "opens", "visits"]
PLACE = ["paris", "tokyo", "lima", "oslo", "cairo", "delhi"]
DAY = ["monday", "friday", "sunday", "tuesday"]
NUM = [str(n) for n in range(1900, 1916)]

VOCAB: List[str] = sorted(
    set(ADJ + NOUN + VERB + PLACE + DAY + NUM + ["the", "in", "on", "since", "a", "and"])
)


def make_sentences(n: int, seed: int = 0) -> List[str]:
    rng = random.Random(seed)
    out = set()
    while len(out) < n:
        s = (
            f"the {rng.choice(ADJ)} {rng.choice(NOUN)} {rng.choice(VERB)} "
            f"a {rng.choice(ADJ)} {rng.choice(NOUN)} in {rng.choice(PLACE)} "
            f"on {rng.choice(DAY)} since {rng.choice(NUM)}"
        )
        out.add(s)
    out = sorted(out)
    rng.shuffle(out)
    return out
