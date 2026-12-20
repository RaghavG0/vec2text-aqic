"""Shared iterative-correction machinery and sequence-level beam search.

This module implements one *correction step* of Vec2Text exactly once; the
baseline (``baseline.py``) and AQIC (``aqic.py``) only differ in the schedule
that decides, per example and per step, the beam width and whether to stop.

One step for one example with current beams B (|B| <= w) and width w:
  1. for every beam hypothesis x^(t) with embedding e_hat^(t), run the corrector
     on (e, x^(t), e_hat^(t)); token-level decoding is greedy when w == 1 and
     token-level beam search with num_beams = num_return_sequences = w
     otherwise (official code), giving |B| * w candidate texts;
  2. re-embed every candidate with the frozen encoder phi (|B| * w queries);
  3. rank candidates by cos(phi(candidate), e) against the fixed target e;
  4. drop duplicate texts and keep the top w unique candidates as the new beam.

Selection rule details (see docs/reproduction_deviations.md):
  * w == 1 (plain "Vec2Text [k steps]"): the new hypothesis always replaces the
    old one, as in the official code (``return_best_hypothesis`` is False when
    sequence beam width is 0).
  * w > 1 ("+ sbeam"): if ``keep_previous`` is True, the previous beams join
    the candidate pool, implementing the paper's "we only take a new generation
    if it is closer than the previous step"; the official code does not do
    this, so ``keep_previous: false`` reproduces the code instead of the text.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from src.data.preprocessing import normalize_for_exact_match


@dataclass
class Hypothesis:
    ids: List[int]  # generated token ids (no decoder-start token, no padding)
    text: str
    emb: torch.Tensor  # (d,)
    cos: float  # cos(phi(text), target)


@dataclass
class ExampleState:
    index: int
    target: torch.Tensor  # (d,) fixed target embedding e - never modified
    beams: List[Hypothesis] = field(default_factory=list)  # sorted by cos, best first
    queries: int = 0  # texts sent to phi for this example
    steps: int = 0  # correction steps completed
    stopped: bool = False
    stop_reason: Optional[str] = None
    elapsed: float = 0.0  # seconds attributed to this example
    history: List[dict] = field(default_factory=list)  # one entry per step (0 = base)

    @property
    def best(self) -> Hypothesis:
        return self.beams[0]

    def stop(self, reason: str) -> None:
        self.stopped, self.stop_reason = True, reason

    def record(self, width: int, n_candidates: int, n_unique: int) -> None:
        self.history.append({
            "step": self.steps, "best_cos": self.best.cos, "best_text": self.best.text,
            "queries": self.queries, "width": width, "n_candidates": n_candidates,
            "n_unique": n_unique, "n_beams": len(self.beams), "elapsed": self.elapsed,
        })


def cosine_to_target(embs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.cosine_similarity(embs.float(), target.float()[None, :], dim=-1)


def strip_generated(ids: torch.Tensor, pad_id: int) -> List[List[int]]:
    """Remove the decoder-start token and trailing padding from generate() output."""
    out = []
    for row in ids.tolist():
        row = row[1:]  # decoder_start_token
        while row and row[-1] == pad_id:
            row.pop()
        out.append(row)
    return out


def select_beams(pool: Sequence[Hypothesis], width: int) -> Tuple[List[Hypothesis], int]:
    """Top-``width`` unique hypotheses by cosine (stable for ties). Returns (beams, n_unique)."""
    order = sorted(range(len(pool)), key=lambda i: -pool[i].cos)
    seen, keep = set(), []
    for i in order:
        key = normalize_for_exact_match(pool[i].text)
        if key in seen:
            continue
        seen.add(key)
        if len(keep) < width:
            keep.append(pool[i])
    return keep, len(seen)


class CorrectionEngine:
    """Holds the trained models + frozen encoder and executes correction steps."""

    def __init__(self, base_model, corrector, tokenizer, embedder, device: torch.device,
                 max_length: int = 32, gen_batch_size: int = 64, keep_previous: bool = True,
                 extra_gen_kwargs: Optional[dict] = None):
        self.base = base_model.to(device).eval()
        self.corrector = corrector.to(device).eval() if corrector is not None else None
        self.tok = tokenizer
        self.phi = embedder  # QueryCountingEmbedder
        self.device = device
        self.max_length = max_length
        self.gen_batch_size = gen_batch_size
        self.keep_previous = keep_previous
        self.pad_id = tokenizer.pad_token_id
        # Official generation kwargs (trainers/base.py): greedy, no n-gram blocking.
        self.gen_kwargs = {"max_length": max_length, "do_sample": False, "early_stopping": False,
                           "no_repeat_ngram_size": 0, "min_length": 1}
        self.gen_kwargs.update(extra_gen_kwargs or {})

    # -- embedding ---------------------------------------------------------
    def _embed(self, texts: List[str]) -> torch.Tensor:
        return self.phi.embed(texts)

    def _make_hyps(self, ids: List[List[int]], target: torch.Tensor) -> List[Hypothesis]:
        texts = [t.strip() for t in self.tok.batch_decode(ids, skip_special_tokens=True)]
        embs = self._embed(texts)
        cos = cosine_to_target(embs, target).tolist()
        return [Hypothesis(i, t, e, c) for i, t, e, c in zip(ids, texts, embs, cos)]

    # -- step 0: base model ------------------------------------------------
    @torch.no_grad()
    def initial_states(self, targets: torch.Tensor, start_index: int = 0,
                       initial_text: Optional[str] = None) -> List[ExampleState]:
        """x^(0) from the base model (or a fixed string, for the init ablation)."""
        states = []
        for j in range(targets.shape[0]):
            t0 = time.perf_counter()
            tgt = targets[j]
            if initial_text is None:
                gen = self.base.generate(tgt[None].to(self.device), num_beams=1, **self.gen_kwargs)
                ids = strip_generated(gen.cpu(), self.pad_id)
            else:
                ids = [self.tok(initial_text, max_length=self.max_length, truncation=True)["input_ids"]]
            st = ExampleState(index=start_index + j, target=tgt)
            st.beams = self._make_hyps(ids, tgt)
            st.queries += 1
            st.elapsed += time.perf_counter() - t0
            st.record(width=1, n_candidates=1, n_unique=1)
            states.append(st)
        return states

    # -- one correction step for a group of examples -----------------------
    @torch.no_grad()
    def step(self, states: List[ExampleState], widths: Dict[int, int],
             greedy_replaces: bool = True) -> None:
        """Run one sequence-level beam-search step for each state with its width.

        ``greedy_replaces``: when a step uses width 1, the new hypothesis replaces
        the old one unconditionally (official greedy multi-step behaviour). AQIC
        sets it False so that narrowing the width never discards a better beam.
        """
        if self.corrector is None:
            raise RuntimeError("no correction model loaded")
        by_width: Dict[int, List[ExampleState]] = {}
        for st in states:
            by_width.setdefault(widths[st.index], []).append(st)
        for w, group in by_width.items():
            self._step_group(group, w, greedy_replaces)

    def _step_group(self, group: List[ExampleState], w: int, greedy_replaces: bool) -> None:
        t0 = time.perf_counter()
        rows = []  # (state, hypothesis) pairs to expand
        for st in group:
            for h in st.beams[: max(1, min(len(st.beams), w))]:
                rows.append((st, h))
        gen_ids: List[List[int]] = []
        kw = dict(self.gen_kwargs)
        if w > 1:
            kw.update(num_beams=w, num_return_sequences=w)
        else:
            kw.update(num_beams=1)
        bs = max(1, self.gen_batch_size // max(1, w))
        for i in range(0, len(rows), bs):
            chunk = rows[i : i + bs]
            tgt = torch.stack([st.target for st, _ in chunk]).to(self.device)
            hyp_emb = torch.stack([h.emb for _, h in chunk]).to(self.device)
            hyp_ids = [h.ids if h.ids else [self.tok.eos_token_id] for _, h in chunk]
            n = max(len(x) for x in hyp_ids)
            ids = torch.tensor([x + [self.pad_id] * (n - len(x)) for x in hyp_ids], device=self.device)
            mask = torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x in hyp_ids], device=self.device)
            out = self.corrector.generate(tgt, hyp_emb, ids, mask, **kw)
            gen_ids.extend(strip_generated(out.cpu(), self.pad_id))
        per_state: Dict[int, List[List[int]]] = {}
        rows_per_state: Dict[int, int] = {}
        k = 0
        for st, _ in rows:
            rows_per_state[st.index] = rows_per_state.get(st.index, 0) + 1
            per_state.setdefault(st.index, []).extend(gen_ids[k : k + w])
            k += w
        gen_time = time.perf_counter() - t0
        n_rows = len(rows)
        for st in group:
            t1 = time.perf_counter()
            cand = self._make_hyps(per_state[st.index], st.target)
            st.queries += len(cand)
            if w == 1 and greedy_replaces:
                # Official greedy mode: the newest hypothesis replaces the old one.
                st.beams, n_unique = [cand[0]], 1
            else:
                pool = list(cand)
                if self.keep_previous:
                    pool = list(st.beams) + pool  # previous beams cost no new queries
                st.beams, n_unique = select_beams(pool, w)
            st.steps += 1
            share = rows_per_state[st.index] / max(1, n_rows)
            st.elapsed += gen_time * share + (time.perf_counter() - t1)
            st.record(width=w, n_candidates=len(cand), n_unique=n_unique)
