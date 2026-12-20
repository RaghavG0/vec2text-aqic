# Paper → code mapping

The left column of each table names a section of the paper. The right columns name the code that implements it, so a reader can go from the paper to the implementation directly.

## Method

| Paper component | File | Class / function | Config keys |
|---|---|---|---|
| Frozen encoder φ, black-box queries (Sec. 2) | `src/models/embedder.py` | `T5MeanPoolEmbedder` (GTR), `OpenAIEmbedder` (ada-002), `QueryCountingEmbedder` (counts queries, adds noise) | `embedder.*` |
| Objective x̂ = argmax cos(φ(x), e) (Eq. 1) | `src/inference/beam_search.py` | `cosine_to_target`, `select_beams` | none |
| Base model p(x⁽⁰⁾ \| e) (Sec. 3.1) | `src/models/base_inversion.py` | `BaseInversionModel` | `model.backbone`, `model.num_repeat_tokens` |
| EmbToSeq(e) = W₂σ(W₁e) (Sec. 3.2) | `src/models/emb_to_seq.py` | `EmbToSeq` (`net[0]`=W₁, `net[3]`=W₂, GELU) | `model.num_repeat_tokens` (s = 16) |
| Corrector p(x⁽ᵗ⁺¹⁾ \| e, x⁽ᵗ⁾, ê⁽ᵗ⁾) (Sec. 3.2) | `src/models/correction_model.py` | `CorrectionModel.encoder_inputs`, `forward`, `generate` | `model.corrector.*` |
| Separate MLPs for e, ê, e − ê | same | `emb_to_seq_target`, `emb_to_seq_hyp`, `emb_to_seq_diff` | none |
| Encoder input concat(…, w₁…wₙ), length 3s(+4)+n | same | `encoder_inputs` | `model.corrector.separators`, `.layernorm` |
| "No feedback" ablation (Fig. 3) | same | `ignore_hypothesis_embedding=True` | `model.corrector.ignore_hypothesis_embedding` |
| LM-loss training (Sec. 3.1, 3.2) | `src/training/trainer.py` | `train` (Adam, warmup + linear decay, grad-clip 1.0, resumable) | `training.base.*`, `training.corrector.*` |
| Train base model | `src/training/stages.py`, `scripts/train_base.py` | `train_base` | none |
| Generate x⁽⁰⁾ with the base model and re-embed to get ê⁽⁰⁾ | `src/training/stages.py` | `generate_hypotheses` (cached `hypotheses_<split>_<n>.pt`) | `checkpoints.hypotheses_dir` |
| Train corrector on generated hypotheses | `src/training/stages.py`, `scripts/train_correction.py` | `train_correction` (drops already-correct examples) | none |
| Greedy token decoding | `src/inference/beam_search.py` | `CorrectionEngine.gen_kwargs` | `inference.max_length` |
| One correction step: re-embed, compare to e, keep best | same | `CorrectionEngine.step`, `_step_group` | none |
| Sequence-level beam search (b × b candidates, top-b unique by cosine) | same | `_step_group` + `select_beams` | method `width` |
| "Only take a new generation if closer than the previous step" | same | `keep_previous` | `inference.keep_previous` |
| Fixed 1 / 20 / 50 steps, ± sbeam | `src/inference/baseline.py` | `run_baseline` | `evaluation.baseline_methods` |
| Initialisation ablation (Table 5) | `baseline.py`, `beam_search.py` | `initial_text` argument | method `initial_text` |

## Data and evaluation

| Paper component | File | Class / function | Config keys |
|---|---|---|---|
| NQ-Wikipedia passages, 32 tokens (Sec. 4) | `src/data/dataset.py` | `raw_splits` (`source: nq`), `build_splits` | `data.*` |
| MSMARCO 32 / 128 tokens | same | `source: msmarco` | `configs/datasets/openai_msmarco*.yaml` |
| BEIR out-of-domain (Table 2) | same | `source: beir:<name>` | `configs/beir_quora.yaml` |
| Truncation to max tokens | `src/data/preprocessing.py` | `truncate_texts` | `data.max_seq_length` |
| Embedding pre-computation and caching | `src/data/embedding_cache.py`, `scripts/generate_embeddings.py` | `embed_with_cache` | `embeddings.dir` |
| BLEU, token F1, exact match, cosine (Sec. 4 "Metrics") | `src/evaluation/metrics.py`, `src/evaluation/evaluate.py` | `bleu`, `token_f1`, `exact_match`, `_summarize` | none |
| Main table (Table 1) | `scripts/evaluate_baseline.py`, `scripts/make_report.py` | `evaluate_methods` | `evaluation.*` |
| Gaussian-noise defence (Sec. 6, Table 7) | `scripts/run_noise.py` | `QueryCountingEmbedder(noise_level)`, `load_targets` | `configs/noise.yaml` |
| Loading the released checkpoints | `src/utils/checkpoint.py` | `load_official` (key renames only) | `checkpoints.source: official` |

## Not in the paper: the AQIC extension

| Component | File | Class / function | Config keys |
|---|---|---|---|
| Per-example controller (stopping, width, budget) | `src/inference/query_controller.py` | `AQICConfig`, `AQICController` | `aqic.*` |
| AQIC inference loop (reuses `CorrectionEngine.step`) | `src/inference/aqic.py` | `run_aqic` | none |
| Validation calibration | `scripts/calibrate_aqic.py`, `src/evaluation/results.py` | `replay_stopping` | `calibration.*` |
| Ablations A–D, budget sweep | `scripts/run_ablation.py` | `ablation_methods` | `ablation.*` |
