# Architecture

## Overview

```
                 ┌──────────────────────── frozen, black-box ───────────────────────┐
 text x ──────►  │  φ  (GTR-base T5 encoder + mean pool, 768-d; or ada-002 via API) │ ──► e
                 └──────────────────────────────────────────────────────────────────┘
                                          ▲  queries (counted)
                                          │
 e ──► BaseInversionModel ──► x⁽⁰⁾ ──►  φ(x⁽⁰⁾)=ê⁽⁰⁾
        EmbToSeq(e)→T5                      │
                                            ▼
        ┌──────────── CorrectionEngine.step (shared by baseline and AQIC) ────────────┐
        │ for each beam x⁽ᵗ⁾:                                                         │
        │   CorrectionModel( [sep,E₁(e),sep,E₃(ê),sep,E₂(e−ê),sep, tok(x⁽ᵗ⁾)] → T5 )  │
        │   → w candidates (greedy if w=1, token beam search otherwise)               │
        │ re-embed all candidates with φ (|B|·w queries) → cos to fixed e             │
        │ keep top-w unique (+ previous beams if keep_previous)                       │
        └─────────────────────────────────────────────────────────────────────────────┘
               ▲ width, stop?                                   ▲ width, stop?
     baseline.py: fixed T steps, fixed w          aqic.py + query_controller.py:
                                                   per-example stop / width / budget
```

## Components

| Layer | Module | Responsibility |
|---|---|---|
| Config | `src/utils/config.py` | YAML with `extends:` inheritance and `--set a.b=c` overrides; every script takes `--config`. |
| Data | `src/data/dataset.py`, `preprocessing.py`, `synthetic.py` | Download (HF streaming), clean, truncate to N T5 tokens, dedupe, leak-free splits, torch datasets. |
| Embedding cache | `src/data/embedding_cache.py` | `.npy` plus metadata with a SHA-256 fingerprint of the texts, so embeddings are never recomputed or reused stale. |
| Frozen encoder | `src/models/embedder.py` | `embed(texts) → (n, d)` under `no_grad`; parameters have `requires_grad=False`. `QueryCountingEmbedder` counts queries and implements φ_noisy. |
| Models | `src/models/emb_to_seq.py`, `base_inversion.py`, `correction_model.py`, `backbone.py`, `toy.py` | EmbToSeq, base model, corrector, T5 construction, offline toy components for tests. |
| Checkpoints | `src/utils/checkpoint.py` | New models from T5, local save/load, official HF checkpoint loading (key renaming). |
| Training | `src/training/trainer.py`, `stages.py` | Resumable Adam/LM-loss loop; base training, hypothesis generation and caching, corrector training. |
| Inference | `src/inference/beam_search.py` | `CorrectionEngine`: base hypotheses, one correction step, sequence-level beam selection, per-example state and history. |
| Baseline | `src/inference/baseline.py` | Fixed schedule only. |
| AQIC | `src/inference/query_controller.py`, `aqic.py` | Per-example controller and loop. |
| Evaluation | `src/evaluation/metrics.py`, `evaluate.py`, `results.py` | Metrics, shared evaluation driver, replay / curves / tables / plots. |
| Scripts | `scripts/*.py` | Command-line entry points (see README). |

## Tensor shapes (GTR-base + T5-base, s = 16, 32 tokens)

| Tensor | Shape |
|---|---|
| e, ê, e − ê | (B, 768) |
| EmbToSeq W₁ / W₂ | 768×768 / 12288×768 |
| EmbToSeq output | (B, 16, 768) |
| Base encoder input | (B, 16, 768), mask all ones |
| Hypothesis token embeddings | (B, n ≤ 32, 768) |
| Corrector encoder input | (B, 3·16 + 4 + n, 768) = (B, 52 + n, 768) |
| Corrector mask | ones for the 52 prefix positions, hypothesis padding mask after |

## Per-example state

`ExampleState` keeps:

* the fixed target;
* the current beams, each with ids, text, embedding and cosine;
* query and step counters, and attributed latency;
* a `history` entry per step, with best text, best cosine, cumulative queries, width, candidates, unique candidates, beam count and elapsed time.

All tables and curves are computed from these histories. That is also what makes exact prefix rows (k-step results from one T-step run) and exact stopping-only replays possible.

## Determinism

* Decoding is greedy or deterministic beam search, and φ is deterministic.
* Noise uses seeded generators.
* Training seeds Python, NumPy and torch, and resuming restores the RNG state and the data order.
