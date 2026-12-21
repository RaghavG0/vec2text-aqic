# Experiments

Every number in this file is copied from a `summary.json`, `calibration.json` or `report.md` under `outputs/`, written by the commands in the README. Nothing here comes from a smoke test, from synthetic data or from the paper unless a column says "paper".

## Setup shared by all runs

| Item | Value |
|---|---|
| Models | Released checkpoints `jxm/gtr__nq__32` (base) and `jxm/gtr__nq__32__correct` (corrector), loaded into this repository's own modules (key renames only) |
| Encoder φ | `sentence-transformers/gtr-t5-base` T5 encoder, mean pooling, no dense layer or normalisation (as the official code) |
| Data | NQ (`jxm/nq_corpus_dpr`) dev passages truncated to 32 GTR tokens. Test = the first 500 dev passages, val = the next 200. **Only the first 30 test and the first 20 val passages were evaluated.** |
| Hardware | 4-core Xeon CPU, 15 GB RAM, no GPU; Python 3.13, torch 2.16, transformers 5.27; fp32 |
| Decoding | Greedy token decoding inside every correction; sequence beam search as described in `docs/paper_methodology.md` |
| Metrics | BLEU (sacrebleu, per sentence, averaged), token F1 (set-based, `nltk.word_tokenize`), exact match (after whitespace normalisation), cosine of φ(prediction) to the clean target embedding, embedding queries, correction steps, latency |
| Uncertainty | ± is the standard error over examples. With n = 30 one example moves exact match by 3.3 points. |
| Seed | 42 |

**Latency caveats.** Most runs shared the 4 cores between two evaluation processes with 2 torch threads each, and the contention was not identical across runs (the Base, noise and Quora runs overlapped with different jobs). Latencies are comparable within a table only to within roughly ±20%; query counts are exact.

**Peak memory** is the peak resident set size of the whole Python process (`ru_maxrss`): both T5-base models plus the GTR encoder. It was 4.46 to 4.95 GB in every run and does not separate methods, so it is not repeated in the tables below.

**Token F1 rescoring.** The first greedy rows were scored before nltk's `punkt_tab` was installed, so token F1 used a regex fallback tokenizer. `scripts/rescore_text_metrics.py` recomputed BLEU, token F1 and exact match from the saved predictions with `nltk.word_tokenize`; no model was rerun. Token F1 moved by at most 0.7 points (Base 65.3 → 64.6), BLEU and exact match did not change, and a fresh rerun of the Base row gave the rescored value (64.56). Every row now records `token_f1_tokenizer`.

## 1. Baseline reproduction (GTR-base, NQ, 32 tokens)

Run: `outputs/gtr_nq32_official/` (`configs/vec2text_baseline.yaml`). The "1 / 20 / 50 steps" rows are prefixes of one 50-step greedy run, and the sbeam rows are prefixes of one 20-step sbeam-8 run. That is exact because decoding is deterministic.

| Method | BLEU | Token F1 | Exact | Cos | Queries | Latency (s) | Paper BLEU / exact (Table 1) |
|---|---:|---:|---:|---:|---:|---:|---|
| Base [0 steps] | 25.8 ± 2.9 | 64.6 ± 2.2 | 0.0 | 0.903 | 1 | 1.1 | 31.9 / 0 |
| Vec2Text [1 step] | 42.7 ± 4.3 | 78.4 ± 2.4 | 0.0 | 0.940 | 2 | 2.2 | 50.7 / 0 |
| Vec2Text [20 steps] | 83.0 ± 4.5 | 95.1 ± 1.7 | 56.7 ± 9.2 | 0.989 | 21 | 24.6 | 83.9 / 40.2 |
| Vec2Text [50 steps] | 83.7 ± 4.4 | 96.0 ± 1.6 | 56.7 ± 9.2 | 0.990 | 51 | 60.3 | 85.4 / 40.6 |
| Vec2Text [1 step + sbeam 8] | 49.9 ± 5.1 | 81.5 ± 2.4 | 10.0 ± 5.6 | 0.966 | 9 | 4.2 | n/a |
| Vec2Text [5 steps + sbeam 8] | 92.4 ± 3.7 | 98.8 ± 0.9 | 83.3 ± 6.9 | 0.998 | 265 | 40.4 | n/a |
| Vec2Text [10 steps + sbeam 8] | 96.0 ± 2.8 | 98.7 ± 0.9 | 93.3 ± 4.6 | 0.998 | 585 | 85.7 | n/a |
| Vec2Text [20 steps + sbeam 8] | 96.0 ± 2.8 | 98.7 ± 0.9 | 93.3 ± 4.6 | 0.998 | 1225 | 175.9 | n/a |
| (paper) 50 steps + sbeam 8 | not run on CPU | | | | 3145 | | 97.3 / 92.0 |

Reading:

* The shape of the paper's results is reproduced: each correction step helps, most of the gain comes in the first 5 to 10 steps, and sequence beam search is what turns "close" into "exact" (56.7% → 93.3% exact).
* The levels are close to the paper's (BLEU 83.0 vs 83.9 at 20 greedy steps; 96.0 / 93.3% exact at 20 sbeam steps vs 97.3 / 92.0% at 50). The higher greedy exact match (56.7% vs 40.2%) is within about 1.8 standard errors on 30 examples, and the released checkpoints are a later retraining than the paper's models. **This is not a statistically tight replication.**
* On these 30 passages sbeam reaches its final quality at step 7 (393 queries); steps 8–20 add nothing.

Figures: [similarity vs iterations](../outputs/gtr_nq32_official/figures/similarity_vs_iterations.png), [exact match vs iterations](../outputs/gtr_nq32_official/figures/exact_vs_iterations.png), [latency vs quality](../outputs/gtr_nq32_official/figures/latency_vs_quality.png).

## 2. AQIC calibration (validation only)

Run: `outputs/gtr_nq32_official_val/` (20 val passages, 20 steps + sbeam 8), then `scripts/calibrate_aqic.py`. Output: `calibration.json`, `calibration_grid.csv`.

* On val, sbeam 8 reaches **100% exact by step 5** (BLEU 100). Val is easier than the 30 test passages (93.3%), so it gives little signal about hard cases.
* `exact_tolerance_check`: across 366 exactly recovered states, the lowest cosine was 0.99999988; no state within the 1e-5 tolerance was a non-exact text. The exact-embedding stop never fired on a wrong text on val.
* 13.5% of step-to-step changes in best cosine were positive; the median positive step gain was 0.0167. `fast_improvement` = 5e-3 was set a priori at about a third of that.
* Grid: sim_threshold ∈ {none, 0.99, 0.995, 0.999, 0.9999} × min_improvement ∈ {1e-5, 1e-4, 1e-3, 1e-2} × patience ∈ {1, 2, 3, 5}, with constraints BLEU drop ≤ 1.0 and exact drop ≤ 0 against the full run.
* **Chosen: no threshold, min_improvement 1e-5, patience 5** (117.8 val queries per example instead of 1,225).
* **Disclosure.** Many settings tied at 117.8 queries because the exact-match stop always fired first. The first version of the script broke ties towards patience 1; after seeing that, and before any AQIC run on test, I changed the tie-break to the most conservative setting. See `docs/aqic_design.md#calibration-validation-only`. The test patience sweep below is a sensitivity check, not a selection.

## 3. AQIC ablations (same 30 test passages)

Run: `outputs/gtr_nq32_official_ablation/` (`configs/vec2text_aqic.yaml`, `scripts/run_ablation.py`). A is the baseline's 20-step sbeam-8 row. All variants cap at 20 steps and 1,225 queries per example unless the row says otherwise.

| Variant | BLEU | Token F1 | Exact | Cos | Queries (mean) | Steps | Latency (s) | Stop reasons |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| A: fixed 20 steps + sbeam 8 | 96.0 ± 2.8 | 98.7 ± 0.9 | 93.3 ± 4.6 | 0.9984 | 1225 | 20 | 175.9 | fixed |
| B: adaptive stopping only | 96.0 ± 2.8 | 98.7 ± 0.9 | 93.3 ± 4.6 | 0.9984 | 166.9 | 3.5 | 26.2 | 28 exact, 2 stalled |
| C: adaptive allocation only | 96.5 ± 2.7 | 99.9 ± 0.1 | 93.3 ± 4.6 | 0.9995 | 920.7 | 20 | 136.7 | 30 max steps |
| **D: full AQIC** | **96.5 ± 2.7** | **99.9 ± 0.1** | **93.3 ± 4.6** | **0.9995** | **74.2** | 5.4 | **18.7** | 28 exact, 2 stalled |
| D, budget 150 | 91.4 ± 3.9 | 97.9 ± 1.1 | 83.3 ± 6.9 | 0.9966 | 44.6 | 4.8 | 14.9 | 25 exact, 5 budget |
| D, budget 400 | 96.5 ± 2.7 | 99.9 ± 0.1 | 93.3 ± 4.6 | 0.9995 | 73.1 | 5.5 | 20.0 | 28 exact, 1 stalled, 1 budget |
| D, patience 1 | 89.3 ± 4.7 | 97.2 ± 1.3 | 83.3 ± 6.9 | 0.9950 | 33.3 | 4.3 | 11.7 | 25 exact, 5 stalled |
| D, patience 3 | 95.5 ± 2.9 | 99.2 ± 0.6 | 90.0 ± 5.6 | 0.9982 | 63.0 | 5.2 | 17.9 | 27 exact, 3 stalled |

**Command check.** `scripts/evaluate_aqic.py` (the standalone "Vec2Text + AQIC" entry point, same settings as D) was run on the first 3 test passages and gave the same predictions and the same 147.7 mean queries as D on those passages.

**Consistency check.** Replaying stopping-only AQIC on A's recorded trajectories gives exactly the live B result (BLEU 95.98, exact 93.33, 166.87 queries), so the replay used for calibration is faithful.

**Fixed-budget baseline.** Truncating A's trajectory at a query budget (the honest "same queries, no adaptivity" comparison):

| Mean queries per example | BLEU | Exact |
|---:|---:|---:|
| 73 (2 sbeam steps) | 74.9 | 40.0 |
| 137 (3 steps) | 87.2 | 73.3 |
| 265 (5 steps) | 92.4 | 83.3 |
| 393 (7 steps) | 96.0 | 93.3 |

Full AQIC reaches 93.3% exact at **74.2** mean queries; the fixed schedule needs 393 for the same exact match and gets 40.0% at 73. See [quality vs budget](../outputs/gtr_nq32_official/figures/quality_vs_budget.png).

### What the ablations say

1. **Stopping (B) is where most of the saving comes from on this data.** Most passages are recovered exactly within 2–4 sbeam steps, and an exact-embedding match is a safe, reference-free stop signal here (no false positives on val or test). B cuts mean queries from 1,225 to 167 (7.3×) at identical quality.
2. **Allocation alone (C) does not save queries** (920.7) because it never stops, but it changed the outcome on 2 passages (see below).
3. **Full AQIC (D) combines both**: 16.5× fewer queries than A and 2.2× fewer than B, at the same exact match. The median example used 19 queries; the 5 hardest used 269 to 433.
4. **Patience matters.** Patience 1 or 3 stops 1–3 hard examples too early (83.3% / 90.0% exact). The calibrated, conservative patience 5 was the right call on test too, but val could not have shown this.
5. **Budgets bind only when small.** At 150 queries five examples run out (83.3% exact); at 400, one does and quality is unchanged.

### Per-example: where A and D differ

D and A have the same exact-match rate but fail on different passages (D's per-example outputs equal C's on all three):

| Passage | A (fixed sbeam 8) | D (AQIC) | Why |
|---|---|---|---|
| 0, heraldic description | exact | not exact, BLEU 21.4, stalled at cos 0.9923 after 329 queries | Narrow early beams (width 2–4) committed to a reordered phrase; the wide beam later could not escape that local optimum. A cost of saving queries. |
| 5, football rules | BLEU 38.9 | BLEU 74.7 (not exact), stalled at 0.9920 | Different search path, better local optimum. |
| 10, TV review | BLEU 40.5 | exact at step 17 (297 queries) | D sat at a 0.9783 plateau for several steps; patience 5 survived it and a later wide step found the exact text. |

The differences are single examples, so the BLEU / token F1 gain of D over A (96.5 vs 96.0, 99.9 vs 98.7) is **not** evidence that AQIC improves quality. The supported claim is narrower: **on these 30 passages, AQIC matched the fixed schedule's quality with 16.5× fewer embedding queries and about 9× lower latency.**

### Stopping-only sensitivity (replayed on test; not used for selection)

Replaying B with different thresholds on A's test trajectories (exact, no model calls; full table in `outputs/gtr_nq32_official/report.md`):

| sim_threshold | patience 5: BLEU / exact / queries |
|---|---|
| none (chosen on val) | 96.0 / 93.3 / 166.9 |
| 0.9999 | 96.0 / 93.3 / 166.9 |
| 0.999 | 94.6 / 86.7 / 162.6 |
| 0.995 | 87.1 / 56.7 / 141.0 |
| 0.99 | 80.0 / 43.3 / 121.8 |

A cosine threshold saves few queries and loses many exact recoveries: a cosine of 0.99 is still far from the right text. This supports keeping the threshold off by default.

The live threshold sweep for full AQIC (`ablation.thresholds`) was **not run** on CPU; the replay above covers stopping-only AQIC.

## 4. Noise defence (reconstruction side of paper Table 7)

Runs: `outputs/gtr_nq32_official_noise_<λ>/` (`configs/noise.yaml`). Gaussian noise λ·N(0, I) is added to the target embedding **and** to every embedding the attacker queries (the defended API). 10 greedy correction steps, 30 test passages. "Cos (clean)" compares φ(prediction) with the clean target; "cos to target" is what the attacker sees.

| λ | BLEU | Token F1 | Exact | Cos (clean) | Cos to noisy target | Paper BLEU (Table 7) |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 81.6 ± 4.9 | 94.3 ± 2.1 | 56.7 ± 9.2 | 0.987 | 0.987 | 80.4 |
| 0.001 | 62.4 ± 4.7 | 85.7 ± 2.3 | 16.7 ± 6.9 | 0.977 | 0.977 | 72.3 |
| 0.01 | 10.4 ± 1.3 | 46.9 ± 2.8 | 0.0 | 0.814 | 0.763 | 10.3 |
| 0.1 | 2.1 ± 0.2 | 14.3 ± 1.6 | 0.0 | 0.232 | 0.054 | 0.15 |
| 1.0 | 1.5 ± 0.2 | 11.2 ± 1.5 | 0.0 | 0.140 | 0.001 | 0.08 |

* The trend matches the paper: λ = 0.01 already destroys exact recovery and BLEU drops to about 10, as in the paper.
* At λ = 0.001 this run loses more BLEU than the paper (62.4 vs 72.3); with n = 30 and ± 4.7 that gap is about 2 standard errors and may be sample noise.
* At λ ≥ 0.1 our BLEU (1.5–2.1) is above the paper's (0.08–0.15). Sentence-level BLEU with sacrebleu's default smoothing gives small non-zero scores to unrelated text, so these values are effectively zero; the paper's exact BLEU variant at this level is not specified.
* The retrieval side (NDCG@10 on BEIR) was **not run**, so this experiment shows only the attack side of the privacy/utility trade-off.

## 5. Out-of-domain check: BEIR Quora

Run: `outputs/beir_quora32_official/` (`configs/beir_quora.yaml`). The first 200 Quora corpus texts truncated to 32 tokens; the first 30 evaluated with the NQ-trained released models, greedy correction only.

| Method | BLEU | Token F1 | Exact | Cos | Queries |
|---|---:|---:|---:|---:|---:|
| Base [0 steps] | 7.9 ± 1.0 | 42.3 ± 2.9 | 0.0 | 0.798 | 1 |
| Vec2Text [1 step] | 15.5 ± 2.0 | 53.1 ± 3.3 | 0.0 | 0.845 | 2 |
| Vec2Text [20 steps] | 31.2 ± 4.7 | 62.5 ± 3.7 | 3.3 ± 3.3 | 0.886 | 21 |

* Correction still helps a lot out of domain (BLEU ×4 from Base to 20 steps), but quality is far below NQ (83.0 BLEU at 20 steps).
* Looking at the outputs, the NQ-trained models handle short questions poorly: they often drop or reorder the question word ("What is the step by step guide…" → "is the step by step guide to") or run on past the end.
* **Not comparable with the paper's Table 2** (Quora BLEU 95.5): this check used the NQ-32 released models with 20 greedy steps only, on texts truncated to 32 tokens, while the paper's out-of-domain evaluation uses its own setting (see `docs/reproduction_deviations.md`).

## 6. Not run

| Experiment | Why |
|---|---|
| Paper-scale training of base and corrector | 2 × T5-base on 5.3M passages for 100 epochs needs multi-GPU days. The pipeline is implemented and tested on synthetic data; `configs/reduced/` and the Colab notebook run a reduced version. |
| 50 steps + sbeam 8, 500 test passages | Measured 176 s per example for 20 sbeam steps, so about 7.5 s per step: roughly 3.7 CPU-hours per 30 examples at 50 steps and 60 for 500. Use `configs/colab_gpu.yaml` on a GPU. |
| OpenAI ada-002 (32 and 128 tokens) | No API key in this environment. Configs exist (`configs/datasets/openai_msmarco*.yaml`); no substitute model is reported in their place. |
| MIMIC-III | Requires credentialed PhysioNet access; nothing was downloaded. |
| BEIR beyond Quora, retrieval under noise | Compute. |
| Live AQIC threshold sweep | CPU time; stopping-only replay above covers it. |
