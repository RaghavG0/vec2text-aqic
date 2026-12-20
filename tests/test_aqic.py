"""11-13: AQIC improvement tracking, stopping conditions, query-budget enforcement."""
import torch

from src.inference.aqic import run_aqic
from src.inference.beam_search import ExampleState, Hypothesis
from src.inference.query_controller import AQICConfig, AQICController, step_cost


def state(cos_hist, widths=None, queries=10, n_beams=1):
    st = ExampleState(index=0, target=torch.zeros(2))
    widths = widths or [1] * len(cos_hist)
    for i, (c, w) in enumerate(zip(cos_hist, widths)):
        st.beams = [Hypothesis([], f"h{i}", torch.zeros(2), c)] * n_beams
        st.steps = i
        st.queries = queries
        st.record(width=w, n_candidates=w, n_unique=w)
    return st


def test_improvement_tracking():
    st = state([0.90, 0.95, 0.951])
    assert abs(AQICController.improvement(st) - 0.001) < 1e-9
    assert AQICController.improvement(state([0.9])) is None


def test_stop_exact_match():
    ctl = AQICController(AQICConfig(exact_tol=1e-5))
    assert ctl.decide(state([0.9, 0.999995]))[1] == "exact_embedding_match"


def test_stop_similarity_threshold_only_when_set():
    assert AQICController(AQICConfig(sim_threshold=None)).decide(state([0.9, 0.995]))[1] is None
    assert AQICController(AQICConfig(sim_threshold=0.99)).decide(state([0.9, 0.995]))[1] == \
        "similarity_threshold"


def test_stop_after_patience_stalled_steps():
    cfg = AQICConfig(enable_allocation=False, min_improvement=1e-3, patience=2)
    ctl = AQICController(cfg)
    st = state([0.90])
    for c in (0.95, 0.9502, 0.9503):
        st.beams = [Hypothesis([], "x", torch.zeros(2), c)]
        st.steps += 1
        st.record(8, 8, 8)
        ctl.update(st)
    assert ctl.decide(st)[1] == "stalled"


def test_allocation_explores_before_stalling():
    cfg = AQICConfig(enable_allocation=True, min_improvement=1e-3, patience=1, width_high=8)
    ctl = AQICController(cfg)
    st = state([0.90, 0.9001], widths=[1, 2])  # stalled but not yet explored at width_high
    ctl.update(st)
    w, reason = ctl.decide(st)
    assert reason is None and w == 8
    st.beams = [Hypothesis([], "x", torch.zeros(2), 0.9002)]
    st.steps += 1
    st.record(8, 64, 64)
    ctl.update(st)  # stalled at width_high -> counts toward patience
    assert ctl.decide(st)[1] == "stalled"


def test_width_follows_progress():
    cfg = AQICConfig(width_low=2, width_mid=4, width_high=8, fast_improvement=1e-2,
                     min_improvement=1e-3, initial_width=4)
    ctl = AQICController(cfg)
    assert ctl.choose_width(state([0.9])) == 4
    assert ctl.choose_width(state([0.9, 0.95])) == 2
    assert ctl.choose_width(state([0.9, 0.905])) == 4
    assert ctl.choose_width(state([0.9, 0.9001])) == 8
    assert AQICController(AQICConfig(enable_allocation=False, fixed_width=8)).choose_width(
        state([0.9, 0.95])) == 8


def test_budget_shrinks_width_then_stops():
    ctl = AQICController(AQICConfig(query_budget=20, enable_stopping=False))
    st = state([0.9, 0.9001], widths=[1, 8], queries=10, n_beams=8)
    w, r = ctl.decide(st)
    assert r is None and step_cost(8, w) <= 10 and w == 3
    st.queries = 20
    assert ctl.decide(st)[1] == "budget_exhausted"


def test_max_steps():
    st = state([0.5, 0.6])
    st.steps = 5
    assert AQICController(AQICConfig(max_steps=5)).decide(st)[1] == "max_steps"


def test_run_aqic_respects_budget(engine, phi):
    tg = phi.embed(["the red river finds a city", "the old bird watches a song", "the cold song"])
    for budget in (5, 13, 40):
        cfg = AQICConfig(query_budget=budget, max_steps=10, width_low=1, width_mid=2, width_high=4,
                         initial_width=2, enable_stopping=False)
        for st in run_aqic(engine, tg, cfg):
            assert st.queries <= budget, (budget, st.queries)
            assert st.stop_reason in {"budget_exhausted", "max_steps"}


def test_aqic_stopping_only_matches_baseline_prefix(engine, phi):
    """Stopping-only AQIC with fixed width replays the baseline trajectory exactly."""
    from src.inference.baseline import run_baseline

    tg = phi.embed(["the green engine opens a window in oslo"])
    base = run_baseline(engine, tg, 4, 3)[0]
    a = run_aqic(engine, tg, AQICConfig(enable_allocation=False, fixed_width=3, max_steps=4,
                                        min_improvement=-1.0))[0]
    assert [h["best_text"] for h in a.history] == [h["best_text"] for h in base.history]
    assert a.queries == base.queries
