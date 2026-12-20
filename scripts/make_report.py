"""Build result tables and figures from recorded runs (never from hand-typed numbers).

    python scripts/make_report.py --config configs/vec2text_aqic.yaml

Reads outputs/<run>/summary.json, outputs/<run>_ablation/summary.json and the
per-example trajectories, writes outputs/<run>/report.md and figures/*.png.
Rows whose run is missing are reported as missing, not filled in.
"""
import _bootstrap  # noqa: F401
import json
import os

from src.evaluation.evaluate import slug
from src.evaluation.results import (markdown_table, per_step_curve, plot_lines, read_jsonl,
                                    score, truncate_at_budget)
from src.utils.config import base_arg_parser, load_config, resolve_path


def load_summary(d):
    p = os.path.join(d, "summary.json")
    return {r["method"]: r for r in json.load(open(p))["rows"]} if os.path.exists(p) else {}


def main():
    p = base_arg_parser(__doc__)
    p.add_argument("--run", default=None)
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    run = a.run or cfg["evaluation"]["run_name"]
    out_root = resolve_path(cfg, cfg.get("output_dir", "outputs"))
    base_dir, abl_dir = os.path.join(out_root, run), os.path.join(out_root, run + "_ablation")
    fig_dir = os.path.join(base_dir, "figures")
    S, A = load_summary(base_dir), load_summary(abl_dir)
    aq = cfg["aqic"]
    T, W = aq["max_steps"], aq["fixed_width"]
    sbeam_final = f"Vec2Text [{T} steps + sbeam {W}]"
    lines = [f"# Results: {run}", "",
             f"Examples: {next(iter(S.values()))['n'] if S else 'n/a'} ({cfg['evaluation'].get('split', 'test')} split). "
             "All numbers below are read from the run outputs in this directory. "
             "± is the standard error of the mean over examples. Latency is wall-clock seconds per "
             "example on the recorded hardware (environment.json). Queries = texts sent to the "
             "frozen encoder per example.", ""]

    main_names = ["Base [0 steps]", "Vec2Text [1 step]", "Vec2Text [20 steps]", "Vec2Text [50 steps]",
                  sbeam_final, "D: full AQIC"]
    rows, missing = [], []
    for n in main_names:
        r = S.get(n) or A.get(n)
        if r is None:
            missing.append(n)
            continue
        r = dict(r, method="Vec2Text + AQIC (D)" if n == "D: full AQIC" else n)
        rows.append(r)
    lines += ["## Main table", "", markdown_table(rows), ""]
    if missing:
        lines += ["Missing (not run): " + ", ".join(missing), ""]
    extra = [r for n, r in S.items() if n not in main_names]
    if extra:
        lines += ["## Other baseline rows", "", markdown_table(extra), ""]
    if A:
        abl = [dict(S[sbeam_final], method=f"A: fixed {T} steps + sbeam {W}")] if sbeam_final in S else []
        abl += [r for n, r in A.items() if not n.startswith("A:")]
        lines += ["## AQIC ablations", "", markdown_table(abl), "",
                  "Stop reasons: " + "; ".join(f"{r['method']}: {r.get('stop_reasons')}"
                                               for r in abl if r.get("stop_reasons")), ""]

    # ---- curves from trajectories
    sb = os.path.join(base_dir, slug(sbeam_final) + ".jsonl")
    gr = os.path.join(base_dir, slug("Vec2Text [50 steps]") + ".jsonl")
    series_cos, series_em, budget_series, points = [], [], [], []
    if os.path.exists(gr):
        ge = read_jsonl(gr)
        c = per_step_curve(ge)
        series_cos.append({"label": "greedy", "x": [x["step"] for x in c], "y": [x["best_cos"] for x in c]})
        series_em.append({"label": "greedy", "x": [x["step"] for x in c], "y": [x["exact"] for x in c]})
        budget_series.append({"label": "fixed greedy", "x": [x["queries"] for x in c], "y": [x["exact"] for x in c]})
    if os.path.exists(sb):
        se = read_jsonl(sb)
        c = per_step_curve(se)
        series_cos.append({"label": f"sbeam {W}", "x": [x["step"] for x in c], "y": [x["best_cos"] for x in c]})
        series_em.append({"label": f"sbeam {W}", "x": [x["step"] for x in c], "y": [x["exact"] for x in c]})
        refs = [e["reference"] for e in se]
        qs = sorted({h["queries"] for e in se for h in e["history"]})
        bud = [(q, score([truncate_at_budget(e, q) for e in se], refs)) for q in qs]
        budget_series.append({"label": f"fixed-budget sbeam {W}", "x": [q for q, _ in bud],
                              "y": [s["exact"] for _, s in bud]})
        lines += ["## Fixed-budget baseline (sbeam trajectory truncated at a query budget)", "",
                  "| Budget | Mean queries | BLEU | Exact |", "|---:|---:|---:|---:|"]
        lines += [f"| {q} | {s['queries']:.1f} | {s['bleu']:.1f} | {s['exact']:.1f} |" for q, s in bud]
        lines += [""]
    short = {"B: adaptive stopping only": "B stopping only", "C: adaptive allocation only":
             "C allocation only", "D: full AQIC": "D full AQIC"}
    for n, lab in short.items():
        if n in A:
            points.append({"label": lab, "x": A[n]["queries"], "y": A[n]["exact"]})
    if series_cos:
        plot_lines(os.path.join(fig_dir, "similarity_vs_iterations.png"), series_cos, "correction step",
                   "mean best cos(φ(x̂), e)", "Similarity across correction iterations")
        plot_lines(os.path.join(fig_dir, "exact_vs_iterations.png"), series_em, "correction step",
                   "exact match (%)", "Exact match vs correction iterations")
    if budget_series:
        plot_lines(os.path.join(fig_dir, "quality_vs_budget.png"), budget_series,
                   "embedding queries per example (log)", "exact match (%)",
                   "Reconstruction quality vs query budget", logx=True, points=points[:4])
    lat = [r for r in rows if r.get("latency_s")]
    if lat:
        plot_lines(os.path.join(fig_dir, "latency_vs_quality.png"), [], "latency per example (s)",
                   "BLEU", "Latency vs reconstruction quality",
                   points=[{"label": r["method"], "x": r["latency_s"], "y": r["bleu"]} for r in lat][:6])
    lines += ["## Figures", ""] + [f"![{f}](figures/{f})" for f in sorted(os.listdir(fig_dir))] \
        if os.path.isdir(fig_dir) else []
    with open(os.path.join(base_dir, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
