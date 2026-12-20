"""Download, clean, truncate, de-duplicate and split the configured dataset.

    python scripts/prepare_data.py --config configs/vec2text_baseline.yaml
"""
import _bootstrap  # noqa: F401

from src.data.dataset import build_splits, validate_splits, write_splits
from src.models.backbone import load_tokenizer
from src.utils.config import base_arg_parser, load_config, resolve_path
from src.utils.misc import get_logger

log = get_logger()


def main():
    args = base_arg_parser(__doc__).parse_args()
    cfg = load_config(args.config, args.set)
    d = cfg["data"]
    tok_name = "toy" if cfg["model"]["backbone"] == "toy" else cfg["model"]["backbone"]
    tok = load_tokenizer(tok_name)
    out = resolve_path(cfg, d["dir"])
    log.info(f"building splits from {d['source']} -> {out}")
    splits = build_splits(d, tok)
    write_splits(splits, out, {"source": d["source"], "max_seq_length": d["max_seq_length"],
                               "tokenizer": tok_name, "scale": d.get("scale", "unspecified")})
    log.info(f"split sizes (after dedup / leakage removal): {validate_splits(out)}")


if __name__ == "__main__":
    main()
