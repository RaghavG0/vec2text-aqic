"""2-6, 15: embedding dims, EmbToSeq, corrector input, base generation, e - e_hat, checkpoints."""
import os

import pytest
import torch

from src.models.emb_to_seq import EmbToSeq
from src.utils.checkpoint import (OFFICIAL_BASE_RENAMES, OFFICIAL_CORRECTOR_RENAMES, load_local)


def test_embedding_dimension_and_frozen(phi):
    e = phi.embed(["the red river", "the old city in paris"])
    assert e.shape == (2, phi.dim) and e.dtype == torch.float32
    assert all(not p.requires_grad for p in phi.encoder.parameters())


def test_embedding_is_deterministic_and_padding_invariant(phi):
    a = phi.embed(["the red river"])
    b = phi.embed(["the red river", "the old city in paris on monday since 1901"])[:1]
    assert torch.nn.functional.cosine_similarity(a, b).item() > 1 - 1e-6


@pytest.mark.skipif(not os.environ.get("V2T_TEST_GTR"), reason="set V2T_TEST_GTR=1 (downloads GTR)")
def test_gtr_dimension():
    from src.models.embedder import T5MeanPoolEmbedder

    g = T5MeanPoolEmbedder.from_pretrained("sentence-transformers/gtr-t5-base", 32, torch.device("cpu"))
    assert g.embed(["hello world"]).shape == (1, 768)


def test_emb_to_seq_shapes():
    m = EmbToSeq(768, 512, 16)
    out = m(torch.randn(3, 768))
    assert out.shape == (3, 16, 512)
    assert m.net[0].weight.shape == (768, 768)  # W1 in R^{d x d}
    assert m.net[3].weight.shape == (16 * 512, 768)  # W2 in R^{(s d_enc) x d}
    with pytest.raises(ValueError):
        m(torch.randn(3, 10))


def test_correction_input_construction(corrector, tok, phi):
    e = phi.embed(["the red river finds a city", "the old bird"])
    eh = phi.embed(["the red river", "the bird"])
    ids = torch.tensor([[5, 6, 7, 1], [5, 6, 1, 0]])
    mask = (ids != 0).long()
    x, m = corrector.encoder_inputs(e, eh, ids, mask)
    s, h = corrector.num_repeat_tokens, corrector.encoder_decoder.config.d_model
    assert x.shape == (2, 3 * s + 4 + 4, h)  # [sep,E(e),sep,E(e_hat),sep,E(diff),sep,w]
    assert m.shape == (2, 3 * s + 4 + 4)
    assert m[:, : 3 * s + 4].all() and m[1, -1] == 0
    corrector.separators = False
    x2, m2 = corrector.encoder_inputs(e, eh, ids, mask)
    assert x2.shape[1] == 3 * s + 4


def test_corrector_blocks_in_paper_order(corrector, phi):
    corrector.layernorm = None
    corrector.separators = False
    e = phi.embed(["the red river"])
    eh = phi.embed(["the old bird"])
    ids = torch.tensor([[5, 1]])
    x, _ = corrector.encoder_inputs(e, eh, ids, torch.ones_like(ids))
    s = corrector.num_repeat_tokens
    assert torch.allclose(x[:, :s], corrector.emb_to_seq_target(e))
    assert torch.allclose(x[:, s:2 * s], corrector.emb_to_seq_hyp(eh))
    assert torch.allclose(x[:, 2 * s:3 * s], corrector.emb_to_seq_diff(e - eh))


def test_embedding_difference_and_no_feedback(corrector, phi):
    seen = {}
    corrector.emb_to_seq_diff.register_forward_hook(lambda m, i, o: seen.__setitem__("d", i[0]))
    e = phi.embed(["the red river"])
    eh = phi.embed(["the old bird"])
    ids = torch.tensor([[5, 1]])
    corrector.encoder_inputs(e, eh, ids, torch.ones_like(ids))
    assert torch.allclose(seen["d"], e - eh)
    corrector.ignore_hypothesis_embedding = True
    corrector.encoder_inputs(e, eh, ids, torch.ones_like(ids))
    assert torch.count_nonzero(seen["d"]) == 0


def test_base_generation(base_model, phi):
    e = phi.embed(["the red river", "the old bird"])
    out = base_model.generate(e, max_length=10, num_beams=1, do_sample=False)
    assert out.shape[0] == 2 and out.shape[1] <= 10
    loss = base_model(e, labels=torch.tensor([[5, 6, 1], [7, 1, -100]])).loss
    assert torch.isfinite(loss)


def test_checkpoint_roundtrip(tmp_path, corrector, base_model):
    for m in (corrector, base_model):
        d = tmp_path / m.kind
        m.save(str(d))
        m2, _ = load_local(str(d))
        for (k1, v1), (k2, v2) in zip(m.state_dict().items(), m2.state_dict().items()):
            assert k1 == k2 and torch.equal(v1, v2)


def test_official_key_renames_cover_our_modules(corrector, base_model):
    ours_c = set(corrector.state_dict())
    for old in ("embedding_transform_1.0.weight", "embedding_transform_2.3.bias",
                "embedding_transform_3.0.bias"):
        new = old
        for a, b in OFFICIAL_CORRECTOR_RENAMES.items():
            if new.startswith(a):
                new = b + new[len(a):]
        assert new in ours_c, new
    new = "embedding_transform.3.weight"
    for a, b in OFFICIAL_BASE_RENAMES.items():
        new = b + new[len(a):] if new.startswith(a) else new
    assert new in set(base_model.state_dict())
    assert "layernorm.weight" in ours_c
