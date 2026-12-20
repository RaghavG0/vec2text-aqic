"""Stages 2+3: generate base-model hypotheses, then train the corrector.

    python scripts/train_correction.py --config configs/reduced/gtr_nq32_reduced.yaml
"""
import _bootstrap  # noqa: F401

from src.training.stages import train_correction
from src.utils.config import base_arg_parser, load_config

if __name__ == "__main__":
    a = base_arg_parser(__doc__).parse_args()
    train_correction(load_config(a.config, a.set))
