"""7-10: iterative correction, deduplication, sequence-level beam search, cosine ranking."""
import torch

from src.inference.baseline import run_baseline
from src.inference.beam_search import Hypothesis, cosine_to_target, select_beams, strip_generated


def H(text, cos):
    return Hypothesis(ids=[], text=text, emb=torch.zeros(2), cos=cos)


def test_cosine_ranking():
    t = torch.tensor([1.0, 0.0])
    embs = torch.tensor([[0.0, 1.0], [1.0, 0.1], [1.0, 0.0]])
    c = cosine_to_target(embs, t)
    assert c.argmax().item() == 2 and c[0].abs() < 1e-6


def test_select_beams_ranks_by_cosine_and_deduplicates():
    pool = [H("a b", 0.5), H("c", 0.9), H("a  b", 0.95), H("d", 0.7), H("c", 0.9)]
    beams, n_unique = select_beams(pool, 2)
    assert [b.text for b in beams] == ["a  b", "c"]  # "a b" == "a  b" after normalisation
    assert n_unique == 3


def test_strip_generated():
    ids = torch.tensor([[0, 5, 6, 1, 0, 0], [0, 7, 1, 0, 0, 0]])
    assert strip_generated(ids, 0) == [[5, 6, 1], [7, 1]]


def test_base_only_zero_steps(engine, phi):
    tg = phi.embed(["the red river finds a city"])
    st = run_baseline(engine, tg, 0, 1)
    assert st[0].steps == 0 and st[0].queries == 1 and len(st[0].history) == 1


def test_iterative_greedy_correction_counts(engine, phi):
    tg = phi.embed(["the red river finds a city", "the old bird"])
    before = tg.clone()
    st = run_baseline(engine, tg, 3, 1)
    for s in st:
        assert s.steps == 3 and len(s.history) == 4 and s.queries == 1 + 3
        assert len(s.beams) == 1
    assert torch.equal(tg, before)  # the target embedding is never modified


def test_sequence_beam_search_queries_and_width(engine, phi):
    tg = phi.embed(["the red river finds a city"])
    w = 3
    st = run_baseline(engine, tg, 2, w)[0]
    # step 1 expands the single base hypothesis into w candidates, step 2 expands w beams
    assert st.history[1]["n_candidates"] == w and st.history[2]["n_candidates"] == w * w
    assert st.queries == 1 + w + w * w
    assert 1 <= len(st.beams) <= w
    cos = [b.cos for b in st.beams]
    assert cos == sorted(cos, reverse=True)
    assert len({b.text for b in st.beams}) == len(st.beams)


def test_keep_previous_never_decreases_best(engine, phi):
    tg = phi.embed(["the green engine opens a window in oslo"])
    st = run_baseline(engine, tg, 4, 3)[0]
    best = [h["best_cos"] for h in st.history[1:]]
    assert all(b2 >= b1 - 1e-7 for b1, b2 in zip(best, best[1:]))


def test_initial_text_ablation(engine, phi):
    tg = phi.embed(["the red river"])
    st = run_baseline(engine, tg, 1, 1, initial_text="the the the")[0]
    assert st.history[0]["best_text"] == "the the the"
