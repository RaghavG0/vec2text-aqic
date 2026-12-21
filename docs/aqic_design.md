# AQIC: Adaptive Query-Budgeted Iterative Correction

AQIC is an **engineering extension** that this project tests. It is not part of the paper and is not claimed as a novel research contribution; see the literature notes at the end.

## Motivation

Original Vec2Text spends the same effort on every example. With 50 steps and a sequence beam of 8, that is 1 + 8 + 49 × 64 = **3,145 encoder queries per embedding**, whether the text was recovered exactly at step 3 or is still drifting at step 50.

Against a hosted encoder, each query is billed, rate-limited, and can be logged by the provider. The paper's own curves suggest that effort is unevenly needed: 77% of the final BLEU is reached after 5 rounds, and most later rounds help only part of the examples.

AQIC asks a narrow question: **can per-example decisions based only on observed progress keep reconstruction quality while spending fewer queries, or reach better quality at the same budget?**

## What the controller may look at

Only inference-time signals, per example:

* best cosine similarity to the target after every step, and therefore improvement_t = best_t − best_{t−1};
* queries consumed so far;
* steps completed;
* optionally, candidate diversity: unique candidates divided by generated candidates in the last step.

The controller never sees the reference text. Calibration on the validation split is the only place references are used.

## Controller logic (`src/inference/query_controller.py`)

Before every correction step, for each still-active example, the checks run in order:

1. **Hard limits (always on):**
   * `steps ≥ max_steps` → stop (`max_steps`);
   * if even width 1 does not fit the remaining per-example budget → stop (`budget_exhausted`).
2. **Adaptive stopping** (`enable_stopping`):
   * `best_cos ≥ 1 − exact_tol` → stop (`exact_embedding_match`). With φ deterministic and the reference itself embedded, a perfect reconstruction has cosine 1 up to float error. `exact_tol = 1e-5`, and the calibration script logs how many states within the tolerance were not exact matches (`exact_tolerance_check`).
   * `best_cos ≥ sim_threshold` → stop (`similarity_threshold`). The threshold is off unless calibration on val picks one. High cosine is not treated as proof of recovery.
   * `patience` consecutive *stalled* steps, where a stalled step has improvement < `min_improvement` → stop (`stalled`).
3. **Query allocation** (`enable_allocation`): choose the sequence-beam width for the next step:
   * improvement ≥ `fast_improvement` → `width_low`: cheap steps while greedy-like correction is clearly working;
   * improvement ≥ `min_improvement` → `width_mid`;
   * otherwise (stalled) → `width_high`: spend queries exploring.
   * The first step uses `initial_width`.

   With allocation on, a stalled step counts toward patience **only if it already ran at `width_high`**. AQIC therefore escalates to exploration before giving up, and stops only when exploration also fails. With allocation off, the width is `fixed_width` (8, the paper's sbeam).

4. **Budget fitting:** shrink the width until the step's cost fits the remaining budget.

## Query-budget calculation

A step with B current beams and width w generates min(B, w)·w candidates. Each candidate is one φ query, and previous beams are re-used without re-querying. The initial hypothesis costs 1 query.

The default AQIC budget equals the fixed baseline's cost (1 + 8 + (T−1)·64 for T steps), so AQIC can never spend more than the baseline it is compared with. The budget sweep (`ablation.budgets`) tests tighter budgets.

## What stays identical to the baseline

AQIC uses the same base model, corrector, φ, generation settings, candidate deduplication, cosine ranking and `keep_previous` rule. It calls the same `CorrectionEngine.step` as the baseline. The baseline code (`src/inference/baseline.py`) contains no AQIC logic.

One deliberate difference: AQIC sets `greedy_replaces = False`, so a width-1 step never discards a better earlier beam. This only matters when the width drops to 1; the default `width_low` is 2.

## Calibration (validation only)

`scripts/calibrate_aqic.py` takes recorded fixed-width (sbeam 8) trajectories on the **validation** split and replays **stopping-only** AQIC over a grid of sim_threshold × min_improvement × patience.

The replay uses the real `AQICController` and is exact: decoding is deterministic, so the trajectory up to the stop is the baseline's. `tests/test_aqic.py::test_aqic_stopping_only_matches_baseline_prefix` checks this.

It picks the setting with the fewest queries subject to:

* BLEU ≥ full − `max_bleu_drop` (default 1.0);
* exact ≥ full − `max_exact_drop` (default 0.0).

Ties are broken towards the most conservative setting: no similarity threshold, then larger patience, then smaller `min_improvement`.

**Disclosure.** The first version of the script broke ties towards the *smallest* patience. On the 20-passage CPU val set every sbeam trajectory reaches an exact match by step 5, so the exact-match stop fires before patience matters and every patience value tied at 117.8 queries; the first version therefore picked patience 1. Val cannot tell these settings apart, so I changed the tie-break to the conservative one (patience 5). This change was made after looking at val results and **before any AQIC run on test**. The test patience sweep (`D: full AQIC, patience 1/3`) is reported as a sensitivity analysis, not used to choose the setting.

The allocation thresholds (`fast_improvement`, widths) cannot be replayed, because they change the trajectory. They were set before seeing any test result, from the scale of step improvements on val, which the calibration script reports.

## Ablation design

All rows use the same test examples, checkpoints, encoder and hardware.

| Row | Stopping | Allocation | Width | Budget |
|---|---|---|---|---|
| A | none (fixed T steps) | none | 8 | n/a (fixed cost 1 + 8 + (T−1)·64) |
| B | ✓ | ✗ | 8 | baseline cost |
| C | ✗ (hard limits only) | ✓ | 2 / 4 / 8 | baseline cost |
| D | ✓ | ✓ | 2 / 4 / 8 | baseline cost |
| D-budget-k | ✓ | ✓ | 2 / 4 / 8 | k |

The report also gives a **fixed-budget baseline curve**: the sbeam trajectory cut at the last step that fits a budget Q. This is the fair comparison for "better quality at the same budget": AQIC at Q queries should beat this curve at Q, not just the full-cost baseline.

## Success criteria (fixed before running)

AQIC is useful only if one of these holds on test:

1. **Fewer queries, similar quality:** BLEU within the val tolerance and exact match not lower than A beyond one example's worth (3.3 points at n = 30), with clearly fewer queries.
2. **Better quality at equal budget:** above the fixed-budget baseline curve at the same mean query count.
3. **Lower latency at acceptable quality.**

If none holds, the result is reported as a negative result with an analysis.

## Limitations

* **Cosine is a proxy.** Stopping on a cosine plateau can stop examples that a longer search would have fixed. Patience and exploration reduce, but do not remove, this risk.
* **Few calibration examples.** Calibration on a small val set (20 examples in the CPU pilot) is noisy, and the grid choice can overfit val.
* **Allocation thresholds are hand-set,** not learned or tuned on test, and may not be optimal.
* **Latency is not proportional to queries.** On CPU, latency is dominated by the corrector's beam search, so savings in φ queries translate into latency savings only roughly.
* **Not tested at full scale here.** The controller was tested only with the released GTR checkpoints at 32 tokens, and on CPU only with a 20-step cap.

## Literature notes (brief check, December 2026; not a systematic review)

* The **official vec2text code** contains an early-stop check ("scores stopped increasing"). Because of a bug it never fires (see `reproduction_deviations.md`), but the idea of stopping on a cosine plateau is already there.
* **"How Much Do Modern Embeddings Reveal?"** ([arXiv:2611.05716](https://arxiv.org/pdf/2611.05716)) runs a Vec2Text-style corrector that "halts early if cosine similarity … stops improving", capped at 5 steps. That is close to AQIC's stopping-only component.
* **Zero2Text** ([arXiv:2602.01757](https://arxiv.org/pdf/2602.01757)) reports online query counts. It cites about 3,144 online sentences for Vec2Text with its corrector, and its own method shrinks the number of candidates per iteration by a fixed decay factor γ. That is a fixed schedule, not one driven by per-example progress.
* **ZSInvert** ([arXiv:2504.00147](https://arxiv.org/abs/2504.00147)) uses a fixed number of iterations per dataset and argues for fewer target-encoder queries.

So **plateau-based early stopping is not new**, and query-efficient inversion is an active topic. What AQIC combines is:

* per-example, progress-driven width allocation;
* escalate-before-stop logic;
* a hard per-example budget;
* validation-calibrated stopping.

I did not find this exact combination evaluated against the fixed-budget Vec2Text curve. That is a statement about a short search, not a novelty claim.
