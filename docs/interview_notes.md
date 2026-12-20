# Interview notes: Vec2Text reproduction + AQIC

Every number quoted here comes either from the paper (labelled "paper") or from `docs/experiments.md` (labelled "our run"). Do not quote anything else.

## 2-minute explanation

"Vector databases store text embeddings rather than the text itself, and people often assume that a vector is safe to share. The Vec2Text paper from Cornell (EMNLP 2023) shows that this is not true. Given only a 768-dimensional GTR embedding of a 32-token passage, plus the ability to query the same embedding model, you can recover the exact passage 92% of the time.

The trick is to treat inversion as controlled generation with feedback. A T5 model makes a first guess from the embedding. You embed that guess, and a second T5 model sees the target embedding, the guess's embedding, their difference, and the guess's tokens, and proposes a correction. You repeat this up to 50 times, with a sequence-level beam search that keeps the candidates whose embeddings are closest to the target.

I reimplemented the full method in PyTorch: data pipeline, both models, training, beam search and metrics. The released checkpoints load into my code unchanged, and I evaluated them on Natural Questions passages. Then I added an extension called AQIC, which decides per example when to stop and how many embedding queries to spend, because the fixed schedule spends about 3,100 queries on every embedding even when the text was recovered in three steps. I evaluate it against the baseline on the same examples, including a fixed-budget baseline curve, and report it honestly whether it helps or not."

## 5-minute explanation (add to the 2-minute version)

1. **Threat model.** The attacker has e and black-box query access to φ: no weights, no gradients. Success is cos(φ(x̂), e) = 1, which in practice means x̂ = x.
2. **Base model.** EmbToSeq is a two-layer MLP that turns one 768-d vector into 16 pseudo-token vectors for the T5 encoder. Trained alone with LM loss, it gets only about 32 BLEU and 0% exact (paper).
3. **Corrector.**
   * Its input is [E₁(e), E₃(ê), E₂(e − ê), tokens(x⁽ᵗ⁾)], with three separate MLPs. The official code also adds separator tokens and a LayerNorm.
   * It is trained on the base model's real mistakes. Those hypotheses average 0.924 cosine to the target (paper Fig. 4), so the model learns to fix both near and far guesses.
4. **Inference.** Token decoding is greedy. Sequence beam search expands b hypotheses into b² candidates, re-embeds all of them, and keeps the top b unique ones by cosine. With b = 8 this lifts exact match from 40.6% to 92% (paper).
5. **Engineering.**
   * There is no GPU here, so I verified the full training code on a synthetic end-to-end smoke test and ran the evaluation on CPU with the released checkpoints.
   * I documented every deviation. For example, the paper says it keeps a new generation only if it is closer than the previous step, but the official code does not do this, and its early-stop check never fires because of a bug.
6. **AQIC.**
   * Stop on an exact embedding match, on a cosine threshold calibrated on validation, or after `patience` steps without improvement.
   * Allocate a narrow beam while progress is fast and a wide beam when progress stalls, and stop only after a wide-beam exploration also fails.
   * Never exceed a per-example query budget.
   * Thresholds are calibrated on validation by replaying recorded trajectories, never on test.
7. **Results.** Quote `docs/experiments.md`, including the sample size (30 test passages on CPU) and the standard errors.

## Why iterative correction?

A single conditional generation p(x | e) has to get all 32 tokens right at once from a compressed vector, and it reaches only 31.9 BLEU (paper). Re-embedding the guess tells you how wrong it is and in which direction. Each round is a much easier local editing problem. With feedback the model reaches 52% exact after 50 greedy rounds; without feedback it reaches 4.2% (paper, Fig. 3).

## Why are embedding differences useful?

e − ê is a direction in embedding space that says what the current text is missing or has in excess. It works like a gradient, but you get it with a forward query, which matters because φ is a black box. A separate MLP for the difference lets the model learn its own reading of the residual, distinct from the absolute positions of e and ê.

## Why is the encoder frozen?

* The attack is meant to work against a black-box API, so it cannot fine-tune or backpropagate through φ.
* The goal is to invert *this* encoder's embeddings; changing φ would change the target.
* In the code, φ runs under `no_grad` with `requires_grad=False`, and the trainer optimises only the generator models.

## Why is EmbToSeq needed?

A T5 encoder consumes a sequence of d_enc-dimensional vectors, while φ gives one d-dimensional vector. A single prefix vector gives attention very little to work with. Projecting it to s = 16 positions gives the encoder a short "sentence" to attend over. The paper found diminishing returns beyond 16.

## Why sequence-level beam search?

Token-level beam search optimises the model's likelihood, not the actual goal, which is cosine to e. Sequence-level beam search scores *whole candidate texts* with φ, the true objective, and keeps several alternatives alive across rounds, so a temporarily worse edit can still lead to the exact text. Deduplication stops the beam from collapsing onto copies of one candidate. The cost is b² queries per step.

## Why AQIC?

* The fixed schedule is query-blind. Examples that are already exact keep burning 64 queries per step, and hard examples get no extra exploration when they stall.
* Query counts matter in the threat model: API cost, rate limits, and the provider's ability to notice abuse.
* Adapting effort per example is a cheap, interpretable controller, with no second neural network.

## Why AQIC might fail

* **Cosine plateaus are not convergence.** The beam can sit at 0.995 for several steps and then jump to the exact text, and patience-based stopping would cut that off.
* **Narrow beams lose diversity.** Fast early progress with width 2 can lock in a slightly wrong prefix that a width-8 beam would have avoided.
* **Little calibration data.** Calibrating on a small validation set is noisy, and thresholds may not transfer to other domains or lengths.
* **Latency.** On CPU, latency is dominated by corrector decoding, so fewer φ queries do not translate one-to-one into lower latency.
* **Ceiling effects.** With a strong model, most examples become exact quickly. Then the exact-match stop alone gives almost all the savings, and allocation adds little.

## Quality vs query-cost trade-off

* Queries grow as b² per step, while exact match grows sub-linearly in steps and has diminishing returns (paper: 77% of BLEU after 5 rounds).
* The honest comparison is against the **fixed-budget baseline curve**, i.e. the baseline cut at the same query budget, not only against the full 50-step run.
* The relevant operating points are "same quality, fewer queries" and "more quality at the same queries".

## Limitations and future work

* **No retraining at paper scale here.** The results use the released checkpoints, and the pilot is small (n = 30, 20 sbeam steps on CPU). The Colab runner scales to 500 examples and 50 steps.
* **Not reproduced:** the OpenAI ada-002 rows, MIMIC-III, and BEIR retrieval under noise.
* **Possible extensions:**
  * learn the controller from trajectories, e.g. a value estimate of the chance of reaching exact;
  * use an imitation embedder to pre-screen candidates before spending real queries (suggested by the paper);
  * defences that adapt to the attack, and attacks trained on noisy embeddings.
