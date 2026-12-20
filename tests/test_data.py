"""1. dataset loading / tokenisation, embedding cache, leakage checks."""
import torch

from src.data.dataset import (CorrectionDataset, InversionDataset, build_splits, collate,
                              read_split, validate_splits, write_splits)
from src.data.embedding_cache import embed_with_cache, load_cached
from src.data.preprocessing import clean_text, truncate_texts


def test_clean_text():
    assert clean_text("  a \n b\t c ") == "a b c"


def test_truncation_respects_token_limit(tok):
    long = " ".join(["the red river"] * 20)
    (t,) = truncate_texts([long], tok, 8)
    assert len(tok(t)["input_ids"]) <= 8  # includes </s>


def test_splits_no_leakage(tmp_path, tok):
    d = {"source": "synthetic", "max_seq_length": 24, "n_train": 50, "n_val": 10, "n_test": 10}
    sp = build_splits(d, tok)
    write_splits(sp, str(tmp_path), {"source": "synthetic"})
    sizes = validate_splits(str(tmp_path))
    assert sizes == {"train": 50, "val": 10, "test": 10}
    assert read_split(str(tmp_path), "test", limit=3) == sp["test"][:3]


def test_validate_detects_leakage(tmp_path):
    write_splits({"train": ["a b", "c"], "val": [], "test": ["a b"]}, str(tmp_path), {})
    try:
        validate_splits(str(tmp_path))
    except ValueError as e:
        assert "leakage" in str(e)
    else:
        raise AssertionError("leakage not detected")


def test_embedding_cache_reuse_and_invalidation(tmp_path, phi):
    texts = ["the red river", "the old city"]
    calls = []

    def f(x):
        calls.append(len(x))
        return phi.embed(x)

    stem = str(tmp_path / "e")
    a = embed_with_cache(stem, texts, f, phi.name, 24)
    b = embed_with_cache(stem, texts, f, phi.name, 24)
    assert torch.allclose(a, b) and calls == [2]
    assert load_cached(stem, texts + ["x"], phi.name) is None  # fingerprint mismatch


def test_datasets_and_collate(tok, phi):
    texts = ["the red river finds a city", "the old bird"]
    e = phi.embed(texts)
    ds = InversionDataset(texts, e, tok, 24)
    b = collate([ds[0], ds[1]], pad_id=0)
    assert b["embedding"].shape == (2, phi.dim)
    assert (b["labels"] == -100).sum() > 0  # padding ignored by the loss
    hyp_ids = [tok(t)["input_ids"] for t in ["the river", "the old"]]
    cds = CorrectionDataset(texts, e, hyp_ids, e.clone(), tok, 24)
    cb = collate([cds[0], cds[1]], pad_id=0)
    assert cb["hypothesis_attention_mask"].shape == cb["hypothesis_input_ids"].shape
