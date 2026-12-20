"""Dataset sources, leak-free splits, and PyTorch datasets for training.

Sources
  nq        jxm/nq_corpus_dpr (the official Vec2Text NQ-Wikipedia corpus;
            5,332,023 train / 849,508 dev passages). train <- 'train',
            val/test <- disjoint slices of 'dev' (the official code evaluates
            on the first 500 'dev' passages).
  msmarco   Tevatron/msmarco-passage-corpus (only a 'train' split exists; the
            official code uses a random 1% split, here a deterministic hash
            split so it is reproducible without storing indices).
  beir:<n>  BeIR/<n> corpus, passage text only (as the official code), test only.
  synthetic offline templated sentences for smoke tests.

Leakage control: after truncation, exact duplicate texts are removed within
each split, val texts that also occur in test are dropped from val, and train
texts that occur in val or test are dropped from train.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset

from src.data.preprocessing import clean_text, truncate_texts


def _stream_texts(repo: str, split: str, n: int, config: Optional[str] = None,
                  skip: int = 0, field: str = "text") -> List[str]:
    import datasets

    ds = datasets.load_dataset(repo, config, split=split, streaming=True)
    out = []
    for ex in itertools.islice(ds, skip, skip + n):
        t = clean_text(ex[field])
        if t:
            out.append(t)
    return out


def _hash_bucket(text: str, mod: int = 1000) -> int:
    return int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16) % mod


def raw_splits(dcfg: dict) -> Dict[str, List[str]]:
    src = dcfg["source"]
    n_tr, n_va, n_te = (int(dcfg.get(k, 0)) for k in ("n_train", "n_val", "n_test"))
    if src == "synthetic":
        from src.data.synthetic import make_sentences

        allx = make_sentences(n_tr + n_va + n_te, seed=int(dcfg.get("seed", 0)))
        return {"test": allx[:n_te], "val": allx[n_te:n_te + n_va], "train": allx[n_te + n_va:]}
    if src == "nq":
        repo = dcfg.get("hf_repo", "jxm/nq_corpus_dpr")
        dev = _stream_texts(repo, "dev", n_te + n_va)
        return {"test": dev[:n_te], "val": dev[n_te:], "train": _stream_texts(repo, "train", n_tr)}
    if src == "msmarco":
        repo = dcfg.get("hf_repo", "Tevatron/msmarco-passage-corpus")
        # Over-read, then route each passage by a hash bucket: 0-4 test, 5-9 val, rest train.
        pool = _stream_texts(repo, "train", int(1.2 * (n_tr + 100 * (n_va + n_te))))
        out = {"train": [], "val": [], "test": []}
        for t in pool:
            b = _hash_bucket(t)
            key = "test" if b < 5 else "val" if b < 10 else "train"
            out[key].append(t)
        return {"train": out["train"][:n_tr], "val": out["val"][:n_va], "test": out["test"][:n_te]}
    if src.startswith("beir:"):
        name = src.split(":", 1)[1]
        return {"train": [], "val": [],
                "test": _stream_texts(f"BeIR/{name}", "corpus", n_te, config="corpus")}
    raise ValueError(f"unknown data source {src}")


def build_splits(dcfg: dict, tokenizer) -> Dict[str, List[str]]:
    max_len = int(dcfg["max_seq_length"])
    raw = raw_splits(dcfg)
    out: Dict[str, List[str]] = {}
    for k, texts in raw.items():
        seen, keep = set(), []
        for t in truncate_texts(texts, tokenizer, max_len) if texts else []:
            if t and t not in seen:
                seen.add(t)
                keep.append(t)
        out[k] = keep
    test = set(out.get("test", []))
    out["val"] = [t for t in out.get("val", []) if t not in test]
    held = test | set(out["val"])
    out["train"] = [t for t in out.get("train", []) if t not in held]
    return out


def split_path(data_dir: str, split: str) -> str:
    return os.path.join(data_dir, f"{split}.jsonl")


def write_splits(splits: Dict[str, List[str]], data_dir: str, meta: dict) -> None:
    os.makedirs(data_dir, exist_ok=True)
    for k, texts in splits.items():
        with open(split_path(data_dir, k), "w") as f:
            for i, t in enumerate(texts):
                f.write(json.dumps({"id": f"{k}-{i}", "text": t}) + "\n")
    meta = dict(meta, sizes={k: len(v) for k, v in splits.items()})
    with open(os.path.join(data_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


def read_split(data_dir: str, split: str, limit: Optional[int] = None) -> List[str]:
    path = split_path(data_dir, split)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing - run scripts/prepare_data.py first")
    out = []
    with open(path) as f:
        for line in f:
            out.append(json.loads(line)["text"])
            if limit is not None and len(out) >= limit:
                break
    return out


def validate_splits(data_dir: str) -> Dict[str, int]:
    """Raise if splits overlap; return sizes."""
    sizes, sets = {}, {}
    for k in ("train", "val", "test"):
        if os.path.exists(split_path(data_dir, k)):
            texts = read_split(data_dir, k)
            sets[k] = set(texts)
            sizes[k] = len(texts)
            if len(sets[k]) != len(texts):
                raise ValueError(f"duplicate texts inside split {k}")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if a in sets and b in sets and sets[a] & sets[b]:
            raise ValueError(f"leakage: {len(sets[a] & sets[b])} texts shared by {a} and {b}")
    return sizes


# ----------------------------------------------------------------------------- torch datasets


class InversionDataset(Dataset):
    """(target embedding e, label ids of x) pairs for the base model."""

    def __init__(self, texts: List[str], embeddings: torch.Tensor, tokenizer, max_length: int):
        assert len(texts) == embeddings.shape[0]
        self.labels = tokenizer(texts, max_length=max_length, truncation=True)["input_ids"]
        self.embeddings = embeddings

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {"embedding": self.embeddings[i], "labels": self.labels[i]}


class CorrectionDataset(Dataset):
    """(e, x^(0), e_hat^(0)) -> x examples for the corrector."""

    def __init__(self, texts, embeddings, hyp_ids, hyp_embeddings, tokenizer, max_length):
        """``hyp_ids`` are the base model's *generated* token ids (decoder-start
        token removed, trailing padding removed), used as-is like the official
        code rather than re-tokenising the decoded hypothesis string."""
        assert len(texts) == len(hyp_ids) == embeddings.shape[0] == hyp_embeddings.shape[0]
        self.labels = tokenizer(texts, max_length=max_length, truncation=True)["input_ids"]
        self.hyp_ids = [list(h) if len(h) else [tokenizer.eos_token_id] for h in hyp_ids]
        self.embeddings = embeddings
        self.hyp_embeddings = hyp_embeddings

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {"embedding": self.embeddings[i], "hypothesis_embedding": self.hyp_embeddings[i],
                "hypothesis_input_ids": self.hyp_ids[i], "labels": self.labels[i]}


def _pad(seqs: List[List[int]], value: int) -> torch.Tensor:
    n = max(len(s) for s in seqs)
    return torch.tensor([s + [value] * (n - len(s)) for s in seqs], dtype=torch.long)


def collate(batch: List[dict], pad_id: int = 0) -> Dict[str, torch.Tensor]:
    out = {"embedding": torch.stack([b["embedding"] for b in batch]).float(),
           "labels": _pad([b["labels"] for b in batch], -100)}  # -100 = ignored by the LM loss
    if "hypothesis_input_ids" in batch[0]:
        ids = _pad([b["hypothesis_input_ids"] for b in batch], pad_id)
        out["hypothesis_input_ids"] = ids
        out["hypothesis_attention_mask"] = (ids != pad_id).long()
        out["hypothesis_embedding"] = torch.stack([b["hypothesis_embedding"] for b in batch]).float()
    return out
