"""AQIC ablations A-D plus budget / threshold sweeps (all on the same examples).

    python scripts/run_ablation.py --config configs/vec2text_aqic.yaml
"""
import _bootstrap  # noqa: F401
import copy

from src.evaluation.evaluate import evaluate_methods
from src.utils.config import base_arg_parser, load_config


def ablation_methods(cfg):
    base = cfg["aqic"]
    abl = cfg.get("ablation", {})
    out = [{"name": f"A: fixed {base['max_steps']} steps + sbeam {base['fixed_width']}", "type": "baseline",
            "num_steps": base["max_steps"], "width": base["fixed_width"]}]
    for name, stop, alloc in (("B: adaptive stopping only", True, False),
                              ("C: adaptive allocation only", False, True),
                              ("D: full AQIC", True, True)):
        a = dict(base, enable_stopping=stop, enable_allocation=alloc)
        out.append({"name": name, "type": "aqic", "aqic": a})
    for b in abl.get("budgets", []):
        a = dict(base, query_budget=int(b))
        out.append({"name": f"D: full AQIC, budget {b}", "type": "aqic", "aqic": a})
    for t in abl.get("thresholds", []):
        a = dict(base, sim_threshold=t)
        out.append({"name": f"D: full AQIC, threshold {t}", "type": "aqic", "aqic": a})
    for pat in abl.get("patience", []):
        a = dict(base, patience=int(pat))
        out.append({"name": f"D: full AQIC, patience {pat}", "type": "aqic", "aqic": a})
    return copy.deepcopy(out)


if __name__ == "__main__":
    p = base_arg_parser(__doc__)
    p.add_argument("--run-name", default=None)
    p.add_argument("--split", default=None, help="data split (default: evaluation.split)")
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--only", nargs="*", default=None)
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    methods = [m for m in ablation_methods(cfg) if not a.only or m["name"] in a.only]
    evaluate_methods(cfg, methods, a.run_name or cfg["evaluation"]["run_name"] + "_ablation", split=a.split, n=a.n)
