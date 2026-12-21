# Vec2Text reproduction + AQIC

This repository has three parts:

* a from-scratch PyTorch reimplementation of **"Text Embeddings Reveal (Almost) As Much As Text"** (Morris, Kuleshov, Shmatikov, Rush, EMNLP 2023; [paper](https://aclanthology.org/2023.emnlp-main.765/), [official code](https://github.com/jxmorris12/vec2text));
* an evaluation of the authors' released GTR checkpoints inside this code;
* a separately switchable extension, **AQIC (Adaptive Query-Budgeted Iterative Correction)**, which decides per example when to stop correcting and how many embedding queries to spend.

> **Scope, stated up front.**
> * No model in this repository was retrained at paper scale: that takes 2 × T5-base on 5.3M passages for 100 epochs on 4 GPUs. The training pipeline is complete and tested end to end on synthetic data, and `configs/reduced/` plus `notebooks/colab_runner.ipynb` train on a GPU.
> * The reported numbers come from the **released checkpoints** (`jxm/gtr__nq__32`, `jxm/gtr__nq__32__correct`) run through this repository's own model and inference code, on a **CPU pilot of 30 NQ test passages**. Sequence beam search is capped at 20 steps on CPU.
> * The OpenAI ada-002 and MIMIC-III experiments were not run.
>
> See [docs/reproduction_deviations.md](docs/reproduction_deviations.md) for every difference from the paper.

## Why

RAG systems store embeddings in third-party vector databases on the assumption that vectors do not reveal the text. Vec2Text shows that, with query access to the embedding model, a 32-token passage can be recovered exactly from its GTR embedding 92% of the time (paper). The attack's cost is embedding queries: 1 + 8 + 49 × 64 = 3,145 per embedding for 50 steps with sequence beam 8. AQIC tests whether that cost can be allocated per example instead of fixed.

## Method in one picture

```
e ─► Base model p(x⁰|e) ─► x⁰ ─► φ(x⁰)=ê⁰
         EmbToSeq(e) → T5
                         ┌──────────── one correction step (shared) ─────────────┐
 repeat:                 │ T5( [E₁(e), E₃(ê), E₂(e−ê), tokens(xᵗ)] ) → candidates   │
                         │ re-embed every candidate with φ  → cosine to fixed e     │
                         │ keep top-b unique  (sequence-level beam search)          │
                         └──────────────────────────────────────────────────────────┘
 baseline: fixed T steps, fixed width b          AQIC: per example — stop? which width?
```

* **Original Vec2Text** (`src/inference/baseline.py`): a base T5 model guesses x⁰ from e through EmbToSeq, a small MLP that turns the vector into 16 pseudo-tokens. A corrector T5 sees e, the guess's embedding ê, the difference e − ê (each through its own MLP) and the guess's tokens, and proposes a better guess. The loop runs for a fixed number of steps, optionally with sequence-level beam search (b² candidates per step, ranked by cosine to e).
* **AQIC** (`src/inference/aqic.py`, `query_controller.py`): the same models and the same correction step, but before each step a controller decides per example whether to stop and which beam width to use. It stops on:
  * an exact embedding match;
  * a cosine threshold calibrated on validation;
  * repeated stalls after a wide-beam exploration has already failed;
  * the per-example budget running out.

  It uses a narrow beam while progress is fast and a wide beam when progress stalls. Details are in [docs/aqic_design.md](docs/aqic_design.md).

## Installation

```bash
pip install -r requirements.txt
# token F1 uses nltk.word_tokenize, which needs the punkt_tab data package:
python -m nltk.downloader punkt_tab
```

* Tested with Python 3.13, torch 2.16 and transformers 5.27 on CPU.
* Models and data come from the Hugging Face Hub.
* If your network blocks Xet storage, set `HF_HUB_DISABLE_XET=1`.

## Quick check (offline, about 1 minute on CPU)

```bash
python -m pytest -q        # 38 tests incl. a synthetic end-to-end smoke test
```

The smoke configuration (`configs/smoke/`) uses synthetic sentences and tiny random models. It checks that every stage executes. **Its numbers are meaningless and are never reported.**

## Reproducing the reported pilot (released checkpoints, CPU)

```bash
python scripts/prepare_data.py       --config configs/vec2text_baseline.yaml   # NQ dev slices (no train data)
python scripts/generate_embeddings.py --config configs/vec2text_baseline.yaml --splits val test
# baseline: Base, 1/20/50 greedy steps, 1–20 steps + sbeam 8 (30 test passages)
python scripts/evaluate_baseline.py  --config configs/vec2text_baseline.yaml
# AQIC calibration on VALIDATION trajectories only
python scripts/evaluate_baseline.py  --config configs/vec2text_baseline.yaml --split val --n 20 \
    --run-name gtr_nq32_official_val --only "Vec2Text sbeam 8"
python scripts/calibrate_aqic.py     --config configs/vec2text_aqic.yaml --val-run gtr_nq32_official_val
# AQIC (full) and ablations B/C/D + budget sweep, same test passages
python scripts/evaluate_aqic.py      --config configs/vec2text_aqic.yaml
python scripts/run_ablation.py       --config configs/vec2text_aqic.yaml
python scripts/make_report.py        --config configs/vec2text_aqic.yaml       # tables + figures
# privacy / robustness
python scripts/run_noise.py          --config configs/noise.yaml
python scripts/prepare_data.py       --config configs/beir_quora.yaml && \
python scripts/evaluate_baseline.py  --config configs/beir_quora.yaml
```

On a GPU, `configs/colab_gpu.yaml` and `notebooks/colab_runner.ipynb` run the paper-sized evaluation: 500 passages, 50 steps + sbeam 8.

## Training your own models

```bash
python scripts/prepare_data.py       --config configs/reduced/gtr_nq32_reduced.yaml
python scripts/generate_embeddings.py --config configs/reduced/gtr_nq32_reduced.yaml
python scripts/train_base.py         --config configs/reduced/gtr_nq32_reduced.yaml
python scripts/train_correction.py   --config configs/reduced/gtr_nq32_reduced.yaml   # generates x⁰ with the base model first
python scripts/evaluate_baseline.py  --config configs/reduced/gtr_nq32_reduced.yaml
```

* Checkpoints go to `outputs/checkpoints/<name>/{base,corrector}/{last,best}`.
* `last/` holds the optimizer, scheduler and RNG state, and training resumes from it automatically.
* `configs/gtr_nq32.yaml` holds the full paper-scale settings.
* Configs can be overridden from the command line, e.g. `--set training.base.epochs=3`.

## Expected hardware

| Task | Hardware | Measured / estimated |
|---|---|---|
| Unit + smoke tests | any CPU | about 40 s measured |
| One sbeam-8 correction step, T5-base | 4-core Xeon CPU, fp32 | about 6.5 s per example measured |
| One greedy correction step | same CPU | about 1 s per example measured |
| Pilot (this README's results) | same CPU | several hours |
| Full paper training | 4×A6000 | about 2 days per model (paper) |
| Reduced training (200k, 10 epochs) | 1 GPU | not measured |

## Results

See [docs/experiments.md](docs/experiments.md). All numbers there are read from `outputs/*/summary.json` produced by the commands above.

CPU pilot: released checkpoints, **30 NQ test passages** (32 tokens), ± = standard error. Queries = texts sent to the frozen encoder per passage.

| Method | BLEU | Token F1 | Exact | Cos | Queries | Latency (s) |
|---|---:|---:|---:|---:|---:|---:|
| Base [0 steps] | 25.8 ± 2.9 | 64.6 | 0.0 | 0.903 | 1 | 1.1 |
| Vec2Text [1 step] | 42.7 ± 4.3 | 78.4 | 0.0 | 0.940 | 2 | 2.2 |
| Vec2Text [20 steps] | 83.0 ± 4.5 | 95.1 | 56.7 ± 9.2 | 0.989 | 21 | 24.6 |
| Vec2Text [50 steps] | 83.7 ± 4.4 | 96.0 | 56.7 ± 9.2 | 0.990 | 51 | 60.3 |
| Vec2Text [20 steps + sbeam 8] (A) | 96.0 ± 2.8 | 98.7 | 93.3 ± 4.6 | 0.998 | 1225 | 175.9 |
| AQIC stopping only (B) | 96.0 ± 2.8 | 98.7 | 93.3 ± 4.6 | 0.998 | 166.9 | 26.2 |
| AQIC allocation only (C) | 96.5 ± 2.7 | 99.9 | 93.3 ± 4.6 | 0.9995 | 920.7 | 136.7 |
| **Vec2Text + AQIC (D)** | **96.5 ± 2.7** | **99.9** | **93.3 ± 4.6** | **0.9995** | **74.2** | **18.7** |

Paper (Table 1, 500 passages, its own models): Base 31.9, 1 step 50.7, 20 steps 83.9 (40.2% exact), 50 steps 85.4 (40.6%), 50 steps + sbeam 8 97.3 (92.0%).

What this shows:

* **Reproduction.** The paper's pattern holds: iterative correction lifts BLEU from 26 to 84, and sequence beam search turns near-misses into exact recoveries (57% → 93%). Levels are close to the paper's, but n = 30 is a pilot, not a tight replication.
* **AQIC.** Full AQIC matched the fixed 20-step sbeam schedule's exact match with **16.5× fewer queries** (74 vs 1,225) and about 9× lower latency. A fixed schedule given the same ~73 queries reaches only 40% exact. Most of the saving comes from stopping on an exact embedding match; adaptive widths cut the rest. AQIC did **not** improve quality: it lost one passage that A recovered and recovered one that A missed.
* **Calibration on val only.** No similarity threshold, patience 5. A test-side replay shows that cosine thresholds of 0.99–0.999 would have cost 7–50 exact-match points, and patience 1 or 3 loses 1–3 hard passages.
* **Noise defence.** Adding λ = 0.01 Gaussian noise drops BLEU from 81.6 to 10.4 (paper: 80.4 → 10.3).
* **Out of domain (Quora, 32 tokens, greedy only).** 20 steps reach 31.2 BLEU, far below NQ; not comparable with the paper's Table 2.

![quality vs budget](outputs/gtr_nq32_official/figures/quality_vs_budget.png)

More figures: [similarity vs iterations](outputs/gtr_nq32_official/figures/similarity_vs_iterations.png), [exact match vs iterations](outputs/gtr_nq32_official/figures/exact_vs_iterations.png), [latency vs quality](outputs/gtr_nq32_official/figures/latency_vs_quality.png). Full tables: [outputs/gtr_nq32_official/report.md](outputs/gtr_nq32_official/report.md).

## Limitations

* **No paper-scale training.** The results use the released checkpoints, which were themselves a later retraining with different hyper-parameters from the paper's.
* **Small sample.** With n = 30, one example is 3.3 exact-match points, so use the reported standard errors. On CPU, sequence beam search runs 20 steps, not 50.
* **Not run:** OpenAI ada-002 (needs an API key), MIMIC-III (credentialed access), BEIR retrieval under noise, the bag-of-words and GPT-2 baselines, and the no-feedback model.
* **AQIC is not novel** as a whole idea: plateau-based early stopping and query-reduction schedules exist (see [docs/aqic_design.md](docs/aqic_design.md#literature-notes-brief-check-december-2026-not-a-systematic-review)). Its thresholds were calibrated on a small validation set.

## Repository map

`src/` holds the library (data, models, training, inference, evaluation, utils), `scripts/` the command-line entry points, `configs/` the YAML configs, `tests/` the pytest suite, `docs/` the design and reproduction notes, `notebooks/` the Colab runner, and `outputs/` the run results.

Docs: [methodology](docs/paper_methodology.md) · [paper→code](docs/paper_to_code_mapping.md) · [deviations](docs/reproduction_deviations.md) · [architecture](docs/architecture.md) · [AQIC design](docs/aqic_design.md) · [experiments](docs/experiments.md) · [interview notes](docs/interview_notes.md)
