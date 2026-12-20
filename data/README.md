# Data

Nothing in this folder is versioned. It is created by:

    python scripts/prepare_data.py --config <config>        # text splits (jsonl)
    python scripts/generate_embeddings.py --config <config>  # cached embeddings (.npy + .meta.json)

| Config | Source | Notes |
|---|---|---|
| `configs/smoke/*` | synthetic templated sentences (offline) | smoke test only |
| `configs/vec2text_baseline.yaml`, `vec2text_aqic.yaml`, `colab_gpu.yaml` | `jxm/nq_corpus_dpr` 'dev' (NQ Wikipedia passages, the official Vec2Text corpus) | test = first 500 passages, val = next 200, 32 T5 tokens |
| `configs/reduced/gtr_nq32_reduced.yaml` | same + 200k 'train' passages | reduced-scale training |
| `configs/gtr_nq32.yaml` | full 5,332,023 'train' passages | paper scale, ~3.3 GB text + ~16 GB fp32 embeddings |
| `configs/datasets/openai_msmarco*.yaml` | `Tevatron/msmarco-passage-corpus` | needs OPENAI_API_KEY to embed |
| `configs/beir_quora.yaml` | `BeIR/quora` corpus | out-of-domain check, test only |

**MIMIC-III is not supported.** It requires credentialed PhysioNet access and a
data-use agreement; this repository never downloads or processes it.

Leakage control: within-split duplicates are removed, val texts that also occur in
test are dropped from val, and train texts that occur in val or test are dropped
from train (`src/data/dataset.py::build_splits`, checked by `validate_splits`).
Each `<split>_<n>.meta.json` stores the encoder name and a SHA-256 fingerprint of
the texts; mismatching caches are recomputed instead of reused.
