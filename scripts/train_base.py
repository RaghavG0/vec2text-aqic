"""Stage 1: train the base inversion model p(x | e).

    python scripts/train_base.py --config configs/reduced/gtr_nq32_reduced.yaml
"""
import _bootstrap  # noqa: F401

from src.training.stages import train_base
from src.utils.config import base_arg_parser, load_config

if __name__ == "__main__":
    a = base_arg_parser(__doc__).parse_args()
    train_base(load_config(a.config, a.set))
