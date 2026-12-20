"""Evaluate Vec2Text + AQIC (full controller) with the same checkpoints/examples.

    python scripts/evaluate_aqic.py --config configs/vec2text_aqic.yaml
"""
import _bootstrap  # noqa: F401

from src.evaluation.evaluate import evaluate_methods
from src.utils.config import base_arg_parser, load_config

if __name__ == "__main__":
    p = base_arg_parser(__doc__)
    p.add_argument("--run-name", default=None)
    p.add_argument("--split", default=None, help="data split (default: evaluation.split)")
    p.add_argument("--n", type=int, default=None)
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    method = {"name": "Vec2Text + AQIC", "type": "aqic", "aqic": cfg["aqic"]}
    evaluate_methods(cfg, [method], a.run_name or cfg["evaluation"]["run_name"], split=a.split, n=a.n)
