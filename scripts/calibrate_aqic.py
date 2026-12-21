"""Calibrate AQIC stopping parameters on the VALIDATION split (never test).

Input: a recorded fixed-width baseline run on the val split, e.g.
    python scripts/evaluate_baseline.py --config configs/vec2text_baseline.yaml \
        --split val --n 20 --run-name gtr_nq32_official_val --only "Vec2Text sbeam 8"
Then:
    python scripts/calibrate_aqic.py --config configs/vec2text_aqic.yaml \
        --val-run gtr_nq32_official_val

For every (sim_threshold, min_improvement, patience) in the grid, stopping-only
AQIC is replayed exactly on the val trajectories (src/evaluation/results.py).
The chosen setting minimises mean queries subject to
    BLEU  >= BLEU_full  - max_bleu_drop
    Exact >= Exact_full - max_exact_drop
where *_full is the full fixed-step run on the same val examples.
"""
import _bootstrap  # noqa: F401
import csv
import itertools
import json
import os
from statistics import median

from src.data.preprocessing import normalize_for_exact_match
from src.evaluation.evaluate import slug
from src.evaluation.results import read_jsonl, replay_stopping, score
from src.inference.query_controller import AQICConfig
from src.utils.config import base_arg_parser, load_config, resolve_path


def main():
    p = base_arg_parser(__doc__)
    p.add_argument("--val-run", required=True)
    p.add_argument("--method", default=None, help="jsonl stem of the val trajectories")
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    ccfg = cfg.get("calibration", {})
    run_dir = resolve_path(cfg, os.path.join(cfg.get("output_dir", "outputs"), a.val_run))
    aq = cfg["aqic"]
    method = a.method or slug(f"Vec2Text [{aq['max_steps']} steps + sbeam {aq['fixed_width']}]")
    ex = read_jsonl(os.path.join(run_dir, method + ".jsonl"))
    refs = [e["reference"] for e in ex]
    full = score([{"text": e["history"][-1]["best_text"], "queries": e["history"][-1]["queries"],
                   "steps": e["history"][-1]["step"], "latency_s": e["history"][-1]["elapsed"]}
                  for e in ex], refs)

    # Numerical tolerance check for "exact embedding match".
    exact_cos = [h["best_cos"] for e in ex for h in e["history"]
                 if normalize_for_exact_match(h["best_text"]) == normalize_for_exact_match(e["reference"])]
    near_one_wrong = [h["best_cos"] for e in ex for h in e["history"]
                      if h["best_cos"] >= 1 - float(aq["exact_tol"])
                      and normalize_for_exact_match(h["best_text"]) != normalize_for_exact_match(e["reference"])]
    imps = [max(0.0, e["history"][t]["best_cos"] - e["history"][t - 1]["best_cos"])
            for e in ex for t in range(1, len(e["history"]))]
    pos = [x for x in imps if x > 0]

    grid = itertools.product(ccfg.get("sim_thresholds", [None, 0.99, 0.995, 0.999, 0.9999]),
                             ccfg.get("min_improvements", [1e-5, 1e-4, 1e-3, 1e-2]),
                             ccfg.get("patience", [1, 2, 3, 5]))
    rows = []
    for thr, mi, pat in grid:
        c = AQICConfig.from_dict(dict(aq, enable_allocation=False, enable_stopping=True,
                                      query_budget=None, sim_threshold=thr, min_improvement=mi,
                                      patience=pat))
        outs = [replay_stopping(e, c) for e in ex]
        s = score(outs, refs)
        rows.append({"sim_threshold": thr, "min_improvement": mi, "patience": pat, **s})
    ok = [r for r in rows if r["bleu"] >= full["bleu"] - float(ccfg.get("max_bleu_drop", 1.0))
          and r["exact"] >= full["exact"] - float(ccfg.get("max_exact_drop", 0.0))]
    # Fewest queries; ties (common when the exact-match stop dominates) are broken
    # towards the MOST CONSERVATIVE setting: no threshold, larger patience, smaller
    # min_improvement - val gives no evidence for stopping earlier in those cases.
    best = min(ok, key=lambda r: (round(r["queries"], 6), -round(r["bleu"], 6),
                                  r["sim_threshold"] is not None, -r["patience"],
                                  r["min_improvement"])) if ok else None
    out = {"val_run": a.val_run, "method": method, "n_val": len(ex), "full_run": full,
           "constraints": {"max_bleu_drop": ccfg.get("max_bleu_drop", 1.0),
                           "max_exact_drop": ccfg.get("max_exact_drop", 0.0)},
           "exact_tolerance_check": {
               "exact_tol": aq["exact_tol"], "n_exact_states": len(exact_cos),
               "min_cos_of_exact_text": min(exact_cos) if exact_cos else None,
               "n_states_within_tol_but_not_exact": len(near_one_wrong)},
           "improvement_stats": {"n_steps": len(imps), "frac_positive": len(pos) / max(1, len(imps)),
                                 "median_positive": median(pos) if pos else None},
           "chosen": best}
    with open(os.path.join(run_dir, "calibration.json"), "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(run_dir, "calibration_grid.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps({k: v for k, v in out.items() if k != "full_run"}, indent=2))
    print("full run:", {k: round(v, 3) for k, v in full.items()})


if __name__ == "__main__":
    main()
