"""Recompute the text metrics (BLEU, token F1, exact match) of finished runs from their
per-example jsonl files, without re-running any model.

Use it when a metric implementation or its tokenizer changed after a run (for example when
nltk's ``punkt_tab`` was missing during an earlier run and token F1 fell back to a regex
tokenizer). Cosine, queries, steps, latency and memory are left untouched, because they do
not depend on the text metrics.

    python scripts/rescore_text_metrics.py outputs/gtr_nq32_official [more run dirs]
"""
import json
import os
import sys

import _bootstrap  # noqa: F401

from src.evaluation import metrics as M
from src.evaluation.evaluate import slug
from src.utils.misc import get_logger

log = get_logger("v2t")


def rescore(run_dir: str) -> None:
    path = os.path.join(run_dir, "summary.json")
    summary = json.load(open(path))
    for row in summary["rows"]:
        jl = os.path.join(run_dir, slug(row["method"]) + ".jsonl")
        if not os.path.exists(jl):
            log.warning(f"{run_dir}: no per-example file for {row['method']!r}; left as is")
            continue
        recs = [json.loads(line) for line in open(jl)]
        per = []
        for rec in recs:
            rec.update(M.per_example(rec["prediction"], rec["reference"]))
            per.append(rec)
        agg = M.aggregate(per, ["bleu", "token_f1", "exact"])
        old = {k: row.get(k) for k in ("bleu", "token_f1", "exact")}
        row.update(agg)
        row["token_f1_tokenizer"] = M.TOKENIZER_NAME
        with open(jl, "w") as f:
            for rec in per:
                f.write(json.dumps(rec) + "\n")
        log.info(f"{row['method']}: " + ", ".join(
            f"{k} {old[k]:.2f} -> {row[k]:.2f}" for k in ("bleu", "token_f1", "exact")))
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for d in sys.argv[1:]:
        rescore(d)
