"""Training stages: base inversion model, hypothesis generation, corrector.

Stage 1  train p(x | e) on (x, phi(x)) pairs                      -> base/best
Stage 2  generate x^(0) for every train/val text with the trained base model
         (greedy, as the official code), re-embed: e_hat^(0) = phi(x^(0))
         -> hypotheses_<split>.pt (cached; recomputed only if missing)
Stage 3  train p(x | e, x^(0), e_hat^(0)) on the generated hypotheses
         -> corrector/best
Training examples whose hypothesis embedding already equals the target are
dropped from the corrector's training set (official ``filter_correct_examples``).
The corrector backbone is initialised from pretrained T5 (official
``model_name_or_path: t5-base``), not from the base inversion model.
"""
from __future__ import annotations

import os
from functools import partial

import torch

from src.data.dataset import CorrectionDataset, InversionDataset, collate, read_split
from src.data.embedding_cache import embed_with_cache
from src.inference.beam_search import strip_generated
from src.models.embedder import build_embedder
from src.training.trainer import train
from src.utils.checkpoint import load_local, new_model
from src.utils.config import resolve_path
from src.utils.misc import get_device, get_logger, set_seed

log = get_logger()


def _data(cfg, split, embedder):
    data_dir = resolve_path(cfg, cfg["data"]["dir"])
    lim = cfg["data"].get(f"limit_{split}")
    texts = read_split(data_dir, split, limit=lim)
    stem = os.path.join(resolve_path(cfg, cfg["embeddings"]["dir"]), f"{split}_{len(texts)}")
    emb = embed_with_cache(stem, texts, embedder.embed, embedder.name,
                           int(cfg["data"]["max_seq_length"]), log=log.info)
    return texts, emb


def base_forward(model, batch):
    return model(batch["embedding"], labels=batch["labels"])


def corrector_forward(model, batch):
    return model(batch["embedding"], batch["hypothesis_embedding"], batch["hypothesis_input_ids"],
                 batch["hypothesis_attention_mask"], labels=batch["labels"])


def train_base(cfg: dict) -> str:
    set_seed(int(cfg.get("seed", 0)))
    device = get_device(cfg.get("device", "auto"))
    phi = build_embedder(cfg, device)
    model, tok = new_model("base_inversion", cfg, phi.dim)
    L = int(cfg["data"]["max_seq_length"])
    tr_t, tr_e = _data(cfg, "train", phi)
    va_t, va_e = _data(cfg, "val", phi)
    tcfg = dict(cfg["training"]["base"], seed=cfg.get("seed", 0))
    out = resolve_path(cfg, cfg["checkpoints"]["base_dir"]).rstrip("/")
    out = out[: -len("/best")] if out.endswith("/best") else out
    return train(model, InversionDataset(tr_t, tr_e, tok, L), InversionDataset(va_t, va_e, tok, L),
                 partial(collate, pad_id=tok.pad_token_id), base_forward, tcfg, out, device, log)


@torch.no_grad()
def generate_hypotheses(cfg: dict, split: str, phi, base, tok, device) -> dict:
    """x^(0) = greedy decode of the base model; e_hat^(0) = phi(x^(0)). Cached on disk."""
    texts, emb = _data(cfg, split, phi)
    hyp_dir = resolve_path(cfg, cfg["checkpoints"]["hypotheses_dir"])
    os.makedirs(hyp_dir, exist_ok=True)
    path = os.path.join(hyp_dir, f"hypotheses_{split}_{len(texts)}.pt")
    if os.path.exists(path):
        log.info(f"reusing {path}")
        return torch.load(path, weights_only=False)
    base.to(device).eval()
    L = int(cfg["data"]["max_seq_length"])
    bs = int(cfg["training"].get("hypothesis_batch_size", 256))
    ids, hyp_texts = [], []
    for i in range(0, len(texts), bs):
        gen = base.generate(emb[i : i + bs].to(device), max_length=L, num_beams=1, do_sample=False,
                            early_stopping=False, no_repeat_ngram_size=0)
        rows = strip_generated(gen.cpu(), tok.pad_token_id)
        ids += rows
        hyp_texts += [t.strip() for t in tok.batch_decode(rows, skip_special_tokens=True)]
        if (i // bs) % 20 == 0:
            log.info(f"hypotheses {split}: {min(i + bs, len(texts))}/{len(texts)}")
    hyp_emb = torch.cat([phi.embed(hyp_texts[i : i + 1024]) for i in range(0, len(hyp_texts), 1024)])
    out = {"texts": texts, "embeddings": emb, "hyp_ids": ids, "hyp_texts": hyp_texts,
           "hyp_embeddings": hyp_emb}
    torch.save(out, path)
    cos = torch.nn.functional.cosine_similarity(emb, hyp_emb, dim=-1)
    log.info(f"{split}: mean cos(e, phi(x0)) = {cos.mean():.4f} (paper Fig. 4: 0.924 for GTR NQ32)")
    return out


def train_correction(cfg: dict) -> str:
    set_seed(int(cfg.get("seed", 0)))
    device = get_device(cfg.get("device", "auto"))
    phi = build_embedder(cfg, device)
    base, tok = load_local(resolve_path(cfg, cfg["checkpoints"]["base_dir"]))
    hyps = {s: generate_hypotheses(cfg, s, phi, base, tok, device) for s in ("train", "val")}
    base.cpu()
    del base
    L = int(cfg["data"]["max_seq_length"])
    tr = hyps["train"]
    keep = ~torch.isclose(tr["embeddings"], tr["hyp_embeddings"]).all(dim=1)
    log.info(f"filtering already-correct train hypotheses: {int((~keep).sum())} removed")
    idx = keep.nonzero().flatten().tolist()
    train_ds = CorrectionDataset([tr["texts"][i] for i in idx], tr["embeddings"][idx],
                                 [tr["hyp_ids"][i] for i in idx], tr["hyp_embeddings"][idx], tok, L)
    va = hyps["val"]
    val_ds = CorrectionDataset(va["texts"], va["embeddings"], va["hyp_ids"], va["hyp_embeddings"], tok, L)
    model, _ = new_model("correction", cfg, phi.dim)
    tcfg = dict(cfg["training"]["corrector"], seed=cfg.get("seed", 0))
    out = resolve_path(cfg, cfg["checkpoints"]["corrector_dir"]).rstrip("/")
    out = out[: -len("/best")] if out.endswith("/best") else out
    return train(model, train_ds, val_ds, partial(collate, pad_id=tok.pad_token_id),
                 corrector_forward, tcfg, out, device, log)
