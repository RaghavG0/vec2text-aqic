"""Embed every prepared split with the frozen encoder and cache to disk.

    python scripts/generate_embeddings.py --config configs/vec2text_baseline.yaml
"""
import _bootstrap  # noqa: F401
import os

from src.data.dataset import read_split, split_path
from src.data.embedding_cache import embed_with_cache
from src.models.embedder import build_embedder
from src.utils.config import base_arg_parser, load_config, resolve_path
from src.utils.misc import get_device, get_logger

log = get_logger()


def main():
    p = base_arg_parser(__doc__)
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = p.parse_args()
    cfg = load_config(args.config, args.set)
    try:
        phi = build_embedder(cfg, get_device(cfg.get("device", "auto")))
    except RuntimeError as e:  # e.g. missing OPENAI_API_KEY
        log.error(str(e))
        raise SystemExit(2)
    data_dir = resolve_path(cfg, cfg["data"]["dir"])
    for split in args.splits:
        if not os.path.exists(split_path(data_dir, split)):
            log.warning(f"no {split} split in {data_dir}; skipping")
            continue
        lim = cfg["data"].get(f"limit_{split}")
        if split == "test":
            lim = cfg.get("evaluation", {}).get("n_examples", lim)
        texts = read_split(data_dir, split, limit=lim)
        if not texts:
            continue
        stem = os.path.join(resolve_path(cfg, cfg["embeddings"]["dir"]), f"{split}_{len(texts)}")
        emb = embed_with_cache(stem, texts, phi.embed, phi.name, int(cfg["data"]["max_seq_length"]),
                               dtype=cfg["embeddings"].get("dtype", "float32"), log=log.info)
        log.info(f"{split}: {tuple(emb.shape)} -> {stem}.npy")


if __name__ == "__main__":
    main()
