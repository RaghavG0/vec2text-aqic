"""On-disk cache of frozen-encoder embeddings.

Each cache is ``<stem>.npy`` (float32 or float16, shape (n, d)) plus
``<stem>.meta.json`` holding the encoder name, max length, n, d and a SHA-256
fingerprint of the exact texts. A cache is only reused when the fingerprint and
encoder match, so changing the data or the encoder can never silently reuse
stale vectors.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Callable, Optional, Sequence

import numpy as np
import torch


def fingerprint(texts: Sequence[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def load_cached(stem: str, texts: Sequence[str], encoder_name: str) -> Optional[torch.Tensor]:
    meta_path, arr_path = stem + ".meta.json", stem + ".npy"
    if not (os.path.exists(meta_path) and os.path.exists(arr_path)):
        return None
    with open(meta_path) as f:
        meta = json.load(f)
    if meta.get("fingerprint") != fingerprint(texts) or meta.get("encoder") != encoder_name:
        return None
    return torch.from_numpy(np.load(arr_path).astype(np.float32))


def save_cached(stem: str, texts: Sequence[str], emb: torch.Tensor, encoder_name: str,
                max_length: int, dtype: str = "float32") -> None:
    os.makedirs(os.path.dirname(os.path.abspath(stem)), exist_ok=True)
    np.save(stem + ".npy", emb.numpy().astype(dtype))
    with open(stem + ".meta.json", "w") as f:
        json.dump(
            {"encoder": encoder_name, "max_length": max_length, "n": int(emb.shape[0]),
             "dim": int(emb.shape[1]), "dtype": dtype, "fingerprint": fingerprint(texts)},
            f, indent=2,
        )


def embed_with_cache(stem: str, texts: Sequence[str], embed_fn: Callable, encoder_name: str,
                     max_length: int, chunk: int = 4096, dtype: str = "float32",
                     log: Optional[Callable] = None) -> torch.Tensor:
    cached = load_cached(stem, texts, encoder_name)
    if cached is not None:
        if log:
            log(f"reusing cached embeddings {stem}.npy {tuple(cached.shape)}")
        return cached
    parts = []
    for i in range(0, len(texts), chunk):
        parts.append(embed_fn(texts[i : i + chunk]))
        if log:
            log(f"embedded {min(i + chunk, len(texts))}/{len(texts)}")
    emb = torch.cat(parts, 0) if parts else torch.zeros((0, 0))
    save_cached(stem, texts, emb, encoder_name, max_length, dtype)
    return emb
