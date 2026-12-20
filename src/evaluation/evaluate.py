"""Common evaluation framework for the baseline and AQIC.

Both systems are evaluated by ``evaluate_methods``: same examples, same
checkpoints, same frozen encoder, same preprocessing, same generation settings.
A run directory contains:
  config.yaml        fully resolved config
  environment.json   library versions / hardware
  summary.json       one row of aggregate metrics per method
  <method>.jsonl     per-example predictions, metrics, queries, steps, latency and
                     the per-step trajectory (best text / cosine / queries)

Prefix rows: for a baseline method with ``report_steps`` (e.g. [1, 20, 50]) the
k-step rows are read from step k of the single longest run. This is exact, not
an approximation: decoding is deterministic and step t never depends on the
total number of steps, so running k steps from scratch yields the same state.
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Dict, List, Optional

import torch
import yaml

from src.data.dataset import read_split
from src.data.embedding_cache import embed_with_cache
from src.evaluation import metrics as M
from src.inference.aqic import run_aqic
from src.inference.baseline import run_baseline
from src.inference.beam_search import CorrectionEngine, ExampleState
from src.inference.query_controller import AQICConfig
from src.models.embedder import QueryCountingEmbedder, build_embedder
from src.utils.checkpoint import load_model
from src.utils.config import resolve_path
from src.utils.misc import environment_info, get_logger, peak_memory_mb, set_seed

log = get_logger()


def slug(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()


def build_engine(cfg: dict, device: torch.device, need_corrector: bool = True):
    inner = build_embedder(cfg, device)
    noise = cfg.get("noise", {}) or {}
    phi = QueryCountingEmbedder(
        inner,
        noise_level=float(noise.get("level", 0.0)) if noise.get("on_queries", True) else 0.0,
        noise_seed=int(noise.get("seed", 0)) + 1,
    )
    base, tok = load_model("base_inversion", cfg, inner.dim)
    corr = load_model("correction", cfg, inner.dim)[0] if need_corrector else None
    inf = cfg.get("inference", {})
    engine = CorrectionEngine(
        base, corr, tok, phi, device,
        max_length=int(inf.get("max_length", cfg["data"]["max_seq_length"])),
        gen_batch_size=int(inf.get("gen_batch_size", 64)),
        keep_previous=bool(inf.get("keep_previous", True)),
    )
    return engine, inner, phi


def load_targets(cfg: dict, inner, split: str, n: Optional[int]):
    data_dir = resolve_path(cfg, cfg["data"]["dir"])
    texts = read_split(data_dir, split, limit=n)
    stem = os.path.join(resolve_path(cfg, cfg["embeddings"]["dir"]), f"{split}_{len(texts)}")
    clean = embed_with_cache(stem, texts, inner.embed, inner.name,
                             int(cfg["data"]["max_seq_length"]), log=log.info)
    targets = clean
    noise = cfg.get("noise", {}) or {}
    lam = float(noise.get("level", 0.0))
    if lam > 0:  # defended embeddings phi_noisy(x) = phi(x) + lambda * eps
        g = torch.Generator().manual_seed(int(noise.get("seed", 0)))
        targets = clean + lam * torch.randn(clean.shape, generator=g)
    return texts, clean, targets


def _summarize(states: List[ExampleState], refs: List[str], clean: torch.Tensor, inner,
               step: Optional[int] = None) -> Dict[str, object]:
    """Aggregate metrics using each example's best hypothesis at ``step`` (None = final)."""
    preds, rows = [], []
    for st in states:
        h = st.history[-1] if step is None else st.history[min(step, len(st.history) - 1)]
        preds.append(h["best_text"])
        rows.append({"queries": h["queries"], "steps": h["step"], "latency_s": h["elapsed"],
                     "cos_to_target": h["best_cos"]})
    with torch.no_grad():
        pe = inner.embed(preds)  # evaluation-only embedding; not counted as attack queries
    cos = torch.nn.functional.cosine_similarity(pe, clean[: len(preds)], dim=-1)
    for r, p, ref, c in zip(rows, preds, refs, cos.tolist()):
        r.update(M.per_example(p, ref))
        r["cos"] = c
    agg = M.aggregate(rows, ["bleu", "token_f1", "exact", "cos", "cos_to_target", "queries",
                             "steps", "latency_s"])
    agg["n"] = len(rows)
    return {"summary": agg, "preds": preds, "rows": rows}


def _state_from_record(rec: dict, target: torch.Tensor) -> ExampleState:
    st = ExampleState(index=rec["index"], target=target)
    st.history, st.stop_reason, st.stopped = rec["history"], rec["stop_reason"], True
    st.steps, st.queries = rec["history"][-1]["step"], rec["history"][-1]["queries"]
    st.elapsed = rec["history"][-1]["elapsed"]
    return st


def run_method(engine: CorrectionEngine, method: dict, targets: torch.Tensor, batch_size: int,
               partial_path: Optional[str] = None):
    """Run a method over all targets. Finished examples are appended to ``partial_path``
    after every batch, so an interrupted run resumes where it stopped (decoding is
    deterministic, so resumed results equal an uninterrupted run; latency is per example)."""
    states: List[ExampleState] = []
    done: Dict[int, dict] = {}
    if partial_path and os.path.exists(partial_path):
        with open(partial_path) as f:
            for line in f:
                rec = json.loads(line)
                done[rec["index"]] = rec
        if done:
            log.info(f"  resuming {method['name']}: {len(done)} examples already done")
    for i in range(0, targets.shape[0], batch_size):
        idx = list(range(i, min(i + batch_size, targets.shape[0])))
        if all(j in done for j in idx):
            states += [_state_from_record(done[j], targets[j]) for j in idx]
            continue
        tb = targets[i : i + batch_size]
        if method["type"] == "baseline":
            states += run_baseline(engine, tb, int(method["num_steps"]), int(method.get("width", 1)),
                                   start_index=i, initial_text=method.get("initial_text"))
        elif method["type"] == "aqic":
            states += run_aqic(engine, tb, AQICConfig.from_dict(method["aqic"]), start_index=i,
                               initial_text=method.get("initial_text"))
        else:
            raise ValueError(method["type"])
        if partial_path:
            os.makedirs(os.path.dirname(partial_path), exist_ok=True)
            with open(partial_path, "a") as f:
                for st in states[-len(idx):]:
                    f.write(json.dumps({"index": st.index, "stop_reason": st.stop_reason,
                                        "history": st.history}) + "\n")
        log.info(f"  {method['name']}: {len(states)}/{targets.shape[0]} examples")
    return states


def evaluate_methods(cfg: dict, methods: List[dict], run_name: str, split: Optional[str] = None,
                     n: Optional[int] = None) -> dict:
    set_seed(int(cfg.get("seed", 0)))
    from src.utils.misc import get_device

    if cfg.get("evaluation", {}).get("torch_threads"):
        torch.set_num_threads(int(cfg["evaluation"]["torch_threads"]))

    device = get_device(cfg.get("device", "auto"))
    ecfg = cfg.get("evaluation", {})
    split = split or ecfg.get("split", "test")
    n = n if n is not None else ecfg.get("n_examples")
    out_dir = resolve_path(cfg, os.path.join(cfg.get("output_dir", "outputs"), run_name))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.yaml"), "w") as f:
        yaml.safe_dump({k: v for k, v in cfg.items() if not k.startswith("_")}, f, sort_keys=False)
    with open(os.path.join(out_dir, "environment.json"), "w") as f:
        json.dump(environment_info(), f, indent=2)

    need_corr = any(m["type"] == "aqic" or int(m.get("num_steps", 0)) > 0 for m in methods)
    engine, inner, phi = build_engine(cfg, device, need_corrector=need_corr)
    refs, clean, targets = load_targets(cfg, inner, split, n)
    log.info(f"evaluating {len(refs)} {split} examples, methods={[m['name'] for m in methods]}")
    bs = int(ecfg.get("batch_size", 1))
    summary_path = os.path.join(out_dir, "summary.json")
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {"rows": []}
    done = {r["method"] for r in summary["rows"]}
    for method in methods:
        if method["name"] in done and not ecfg.get("overwrite", False):
            log.info(f"skipping {method['name']} (already in {summary_path})")
            continue
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        partial = os.path.join(out_dir, "partial", f"{slug(method['name'])}_n{len(refs)}.jsonl")
        states = run_method(engine, method, targets, bs, partial_path=partial)
        wall = time.perf_counter() - t0
        report = method.get("report_steps") or [None]
        for k in report:
            res = _summarize(states, refs, clean, inner, step=k)
            label = method["name"] if k is None or len(report) == 1 else method.get(
                "report_names", {}).get(k, f"{method['name']} @ {k} steps")
            row = {"method": label, "split": split, **res["summary"],
                   "wall_time_s": wall if k in (None, report[-1]) else None,
                   "peak_memory_mb": peak_memory_mb(device),
                   "derived_from_prefix": k is not None and k != report[-1],
                   "token_f1_tokenizer": M.TOKENIZER_NAME}
            if method["type"] == "aqic":
                reasons: Dict[str, int] = {}
                for st in states:
                    reasons[st.stop_reason] = reasons.get(st.stop_reason, 0) + 1
                row["stop_reasons"] = reasons
            # re-read before writing so parallel runs into the same directory do not clobber rows
            if os.path.exists(summary_path):
                summary = json.load(open(summary_path))
            summary["rows"] = [r for r in summary["rows"] if r["method"] != label] + [row]
            with open(summary_path, "w") as f:
                json.dump(summary, f, indent=2)
            with open(os.path.join(out_dir, slug(label) + ".jsonl"), "w") as f:
                for st, p, r, ref in zip(states, res["preds"], res["rows"], refs):
                    f.write(json.dumps({"index": st.index, "reference": ref, "prediction": p, **r,
                                        "stop_reason": st.stop_reason,
                                        "history": [{kk: v for kk, v in h.items()}
                                                    for h in st.history]}) + "\n")
            log.info(f"{label}: " + ", ".join(f"{kk}={row[kk]:.3f}" for kk in
                                                ("bleu", "token_f1", "exact", "cos", "queries",
                                                 "latency_s")))
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
    return summary
