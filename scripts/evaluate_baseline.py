"""Evaluate original Vec2Text (base, k-step greedy, k-step + sbeam).

    python scripts/evaluate_baseline.py --config configs/vec2text_baseline.yaml
"""
import _bootstrap  # noqa: F401

from src.evaluation.evaluate import evaluate_methods
from src.utils.config import base_arg_parser, load_config

if __name__ == "__main__":
    p = base_arg_parser(__doc__)
    p.add_argument("--run-name", default=None)
    p.add_argument("--split", default=None, help="data split (default: evaluation.split)")
    p.add_argument("--n", type=int, default=None, help="number of examples (default: config)")
    p.add_argument("--only", nargs="*", default=None, help="run only these method names")
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    methods = [m for m in cfg["evaluation"]["baseline_methods"] if not a.only or m["name"] in a.only]
    evaluate_methods(cfg, methods, a.run_name or cfg["evaluation"]["run_name"], split=a.split, n=a.n)
