# Results: gtr_nq32_official

Examples: 30 (test split). All numbers below are read from the run outputs in this directory. ± is the standard error of the mean over examples. Latency is wall-clock seconds per example on the recorded hardware (environment.json). Queries = texts sent to the frozen encoder per example.

## Main table

| Method | BLEU | Token F1 | Exact | Cos | Queries | Steps | Latency (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base [0 steps] | 25.8 ± 2.9 | 64.6 ± 2.2 | 0.0 | 0.9025 ± 0.0103 | 1.0 | 0.0 | 1.07 |
| Vec2Text [1 step] | 42.7 ± 4.3 | 78.4 ± 2.4 | 0.0 | 0.9400 ± 0.0086 | 2.0 | 1.0 | 2.22 |
| Vec2Text [20 steps] | 83.0 ± 4.5 | 95.1 ± 1.7 | 56.7 ± 9.2 | 0.9892 ± 0.0039 | 21.0 | 20.0 | 24.58 |
| Vec2Text [50 steps] | 83.7 ± 4.4 | 96.0 ± 1.6 | 56.7 ± 9.2 | 0.9902 ± 0.0038 | 51.0 | 50.0 | 60.27 |
| Vec2Text [20 steps + sbeam 8] | 96.0 ± 2.8 | 98.7 ± 0.9 | 93.3 ± 4.6 | 0.9984 ± 0.0011 | 1225.0 | 20.0 | 175.89 |
| Vec2Text + AQIC (D) | 96.5 ± 2.7 | 99.9 ± 0.1 | 93.3 ± 4.6 | 0.9995 ± 0.0004 | 74.2 | 5.4 | 18.65 |

## Other baseline rows

| Method | BLEU | Token F1 | Exact | Cos | Queries | Steps | Latency (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vec2Text [1 step + sbeam 8] | 49.9 ± 5.1 | 81.5 ± 2.4 | 10.0 ± 5.6 | 0.9655 ± 0.0065 | 9.0 | 1.0 | 4.20 |
| Vec2Text [5 steps + sbeam 8] | 92.4 ± 3.7 | 98.8 ± 0.9 | 83.3 ± 6.9 | 0.9978 ± 0.0012 | 265.0 | 5.0 | 40.41 |
| Vec2Text [10 steps + sbeam 8] | 96.0 ± 2.8 | 98.7 ± 0.9 | 93.3 ± 4.6 | 0.9984 ± 0.0011 | 585.0 | 10.0 | 85.70 |

## AQIC ablations

| Method | BLEU | Token F1 | Exact | Cos | Queries | Steps | Latency (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A: fixed 20 steps + sbeam 8 | 96.0 ± 2.8 | 98.7 ± 0.9 | 93.3 ± 4.6 | 0.9984 ± 0.0011 | 1225.0 | 20.0 | 175.89 |
| B: adaptive stopping only | 96.0 ± 2.8 | 98.7 ± 0.9 | 93.3 ± 4.6 | 0.9984 ± 0.0011 | 166.9 | 3.5 | 26.21 |
| C: adaptive allocation only | 96.5 ± 2.7 | 99.9 ± 0.1 | 93.3 ± 4.6 | 0.9995 ± 0.0004 | 920.7 | 20.0 | 136.72 |
| D: full AQIC | 96.5 ± 2.7 | 99.9 ± 0.1 | 93.3 ± 4.6 | 0.9995 ± 0.0004 | 74.2 | 5.4 | 18.65 |
| D: full AQIC, budget 150 | 91.4 ± 3.9 | 97.9 ± 1.1 | 83.3 ± 6.9 | 0.9966 ± 0.0017 | 44.6 | 4.8 | 14.88 |
| D: full AQIC, budget 400 | 96.5 ± 2.7 | 99.9 ± 0.1 | 93.3 ± 4.6 | 0.9995 ± 0.0004 | 73.1 | 5.5 | 20.00 |
| D: full AQIC, patience 1 | 89.3 ± 4.7 | 97.2 ± 1.3 | 83.3 ± 6.9 | 0.9950 ± 0.0023 | 33.3 | 4.3 | 11.66 |
| D: full AQIC, patience 3 | 95.5 ± 2.9 | 99.2 ± 0.6 | 90.0 ± 5.6 | 0.9982 ± 0.0013 | 63.0 | 5.2 | 17.86 |

Stop reasons: B: adaptive stopping only: {'exact_embedding_match': 28, 'stalled': 2}; C: adaptive allocation only: {'max_steps': 30}; D: full AQIC: {'stalled': 2, 'exact_embedding_match': 28}; D: full AQIC, budget 150: {'budget_exhausted': 5, 'exact_embedding_match': 25}; D: full AQIC, budget 400: {'stalled': 1, 'exact_embedding_match': 28, 'budget_exhausted': 1}; D: full AQIC, patience 1: {'stalled': 5, 'exact_embedding_match': 25}; D: full AQIC, patience 3: {'stalled': 3, 'exact_embedding_match': 27}

## Consistency check: stopping-only replay vs live run

Replaying the controller on the recorded fixed-width trajectories must match the live B run (deterministic decoding).

| | BLEU | Exact | Queries |
|---|---:|---:|---:|
| B live | 95.98 | 93.33 | 166.87 |
| B replayed on A | 95.98 | 93.33 | 166.87 |

## Stopping-only sensitivity (replayed on the test trajectories)

Not used to choose any setting (that was done on val). Rows marked * are the calibrated setting.

| sim_threshold | patience | BLEU | Exact | Queries | Steps |
|---|---:|---:|---:|---:|---:|
| none | 1 | 95.6 | 93.3 | 143.4 | 3.1 |
| none | 2 | 96.0 | 93.3 | 154.1 | 3.3 |
| none | 3 | 96.0 | 93.3 | 158.3 | 3.3 |
| none* | 5 | 96.0 | 93.3 | 166.9 | 3.5 |
| 0.99 | 1 | 79.6 | 43.3 | 98.3 | 2.4 |
| 0.99 | 2 | 80.0 | 43.3 | 109.0 | 2.5 |
| 0.99 | 3 | 80.0 | 43.3 | 113.3 | 2.6 |
| 0.99 | 5 | 80.0 | 43.3 | 121.8 | 2.7 |
| 0.995 | 1 | 86.7 | 56.7 | 117.5 | 2.7 |
| 0.995 | 2 | 87.1 | 56.7 | 128.2 | 2.8 |
| 0.995 | 3 | 87.1 | 56.7 | 132.5 | 2.9 |
| 0.995 | 5 | 87.1 | 56.7 | 141.0 | 3.0 |
| 0.999 | 1 | 94.1 | 86.7 | 139.1 | 3.0 |
| 0.999 | 2 | 94.6 | 86.7 | 149.8 | 3.2 |
| 0.999 | 3 | 94.6 | 86.7 | 154.1 | 3.3 |
| 0.999 | 5 | 94.6 | 86.7 | 162.6 | 3.4 |
| 0.9999 | 1 | 95.6 | 93.3 | 143.4 | 3.1 |
| 0.9999 | 2 | 96.0 | 93.3 | 154.1 | 3.3 |
| 0.9999 | 3 | 96.0 | 93.3 | 158.3 | 3.3 |
| 0.9999 | 5 | 96.0 | 93.3 | 166.9 | 3.5 |

## Fixed-budget baseline (sbeam trajectory truncated at a query budget)

| Budget | Mean queries | BLEU | Exact |
|---:|---:|---:|---:|
| 1 | 1.0 | 25.8 | 0.0 |
| 9 | 9.0 | 49.9 | 10.0 |
| 73 | 73.0 | 74.9 | 40.0 |
| 137 | 137.0 | 87.2 | 73.3 |
| 201 | 201.0 | 90.3 | 80.0 |
| 265 | 265.0 | 92.4 | 83.3 |
| 329 | 329.0 | 94.0 | 86.7 |
| 393 | 393.0 | 96.0 | 93.3 |
| 457 | 457.0 | 96.0 | 93.3 |
| 521 | 521.0 | 96.0 | 93.3 |
| 585 | 585.0 | 96.0 | 93.3 |
| 649 | 649.0 | 96.0 | 93.3 |
| 713 | 713.0 | 96.0 | 93.3 |
| 777 | 777.0 | 96.0 | 93.3 |
| 841 | 841.0 | 96.0 | 93.3 |
| 905 | 905.0 | 96.0 | 93.3 |
| 969 | 969.0 | 96.0 | 93.3 |
| 1033 | 1033.0 | 96.0 | 93.3 |
| 1097 | 1097.0 | 96.0 | 93.3 |
| 1161 | 1161.0 | 96.0 | 93.3 |
| 1225 | 1225.0 | 96.0 | 93.3 |

## Figures

![exact_vs_iterations.png](figures/exact_vs_iterations.png)
![latency_vs_quality.png](figures/latency_vs_quality.png)
![quality_vs_budget.png](figures/quality_vs_budget.png)
![similarity_vs_iterations.png](figures/similarity_vs_iterations.png)
