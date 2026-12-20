# Paper methodology: "Text Embeddings Reveal (Almost) As Much As Text"

Morris, Kuleshov, Shmatikov, Rush. EMNLP 2023, pp. 12448–12460.
[ACL Anthology](https://aclanthology.org/2023.emnlp-main.765/) · [official code](https://github.com/jxmorris12/vec2text)

This file explains the method in my own words and separates what the paper says from what only the official code shows. Where a detail comes from the code rather than the paper, it says so.

## 1. Problem and threat model

A text encoder φ maps a token sequence x ∈ Vⁿ to a vector e = φ(x) ∈ R^d. Vector databases store e and not x. Embedding inversion asks whether x can be recovered from e alone:

    x̂ = argmax_x cos(φ(x), e)                                   (paper Eq. 1)

The attacker:
* has the target embedding e;
* can **query** φ on any text it chooses (a black box). It has no weights and no gradients, so it cannot optimise through φ;
* can build (text, embedding) training pairs by querying φ on public text.

If cos(φ(x̂), e) = 1 then x̂ = x in practice. The paper argues that collisions are rare and ignores them.

Enumerating Vⁿ is impossible, and φ gives no gradients. The paper therefore amortises the search into a learned conditional generator and then refines the generator's guesses using φ queries as feedback.

## 2. Base inversion model p(x⁽⁰⁾ | e) (Sec. 3.1)

This is a conditional language model trained by maximum likelihood on pairs (x, φ(x)):

    θ = argmax_θ E_{x∼D} [ log p(x | φ(x); θ) ]

The backbone is T5-base (encoder-decoder). The encoder does not see tokens. It sees the target embedding, turned into a short pseudo-token sequence by **EmbToSeq** (Sec. 3 below). The decoder is trained with ordinary token-level cross-entropy to emit x.

Alone, this model is weak: on GTR/NQ-32 it reaches 31.9 BLEU and 0% exact match (Table 1, "Base [0 steps]"). It is mainly used to produce the first hypothesis x⁽⁰⁾.

## 3. EmbToSeq (Sec. 3.2, "Parameterization")

A transformer encoder needs a sequence of d_enc-dimensional vectors, but φ produces a single d-dimensional vector. Following ClipCap, a small MLP projects the vector and reshapes it:

    EmbToSeq(e) = W₂ σ(W₁ e),   W₁ ∈ R^{d×d},   W₂ ∈ R^{(s·d_enc)×d}

The output, of size s·d_enc, is reshaped to (s, d_enc), which is s "tokens". The paper uses s = 16 because more tokens gave diminishing returns.

The paper does not name the activation σ. The official code uses GELU, with dropout between W₁ and σ.

For GTR-base and T5-base, d = d_enc = 768, so each EmbToSeq maps (B, 768) to (B, 16, 768).

## 4. Iterative correction model (Sec. 3.2)

Vec2Text treats inversion as **controlled generation with feedback**. It keeps a current hypothesis x⁽ᵗ⁾, queries φ to get ê⁽ᵗ⁾ = φ(x⁽ᵗ⁾), and asks a second model for a better hypothesis:

    p(x⁽ᵗ⁺¹⁾ | e) = Σ_{x⁽ᵗ⁾} p(x⁽ᵗ⁾ | e) · p(x⁽ᵗ⁺¹⁾ | e, x⁽ᵗ⁾, ê⁽ᵗ⁾),     ê⁽ᵗ⁾ = φ(x⁽ᵗ⁾)

The base case is p(x⁽⁰⁾ | e) = p(x⁽⁰⁾ | e, ∅, φ(∅)), which in practice is the base model.

The corrector is also a T5-base encoder-decoder. Its encoder input has length 3s + n:

    concat( EmbToSeq₁(e), EmbToSeq₂(ê⁽ᵗ⁾), EmbToSeq₃(e − ê⁽ᵗ⁾), w₁ … wₙ )

The three vectors each get a **separate** MLP. The w's are the ordinary T5 word embeddings of the hypothesis tokens. The decoder is trained with the standard LM loss to output the true x.

The difference e − ê acts like a gradient obtained by querying instead of by backpropagation. It tells the model in which direction its last guess was wrong.

Two details appear only in the official code, and the released checkpoints need both:
* an EOS-token embedding is placed before each of the four blocks, giving length 3s + 4 + n;
* a LayerNorm is applied over the whole concatenated input.

## 5. Training procedure (Sec. 3.2, Sec. 4)

1. Train the base model on (x, φ(x)).
2. Run the trained base model over the training texts (greedy decoding in the code) to get x⁽⁰⁾. Then query φ to get ê⁽⁰⁾ = φ(x⁽⁰⁾).
3. Train the corrector on (e, x⁽⁰⁾, ê⁽⁰⁾) → x with the LM loss.

The corrector is therefore trained on the base model's **real error distribution**: hypotheses with a mean cosine of 0.924 and a wide spread (Fig. 4). It is not trained on synthetic corruptions or teacher-forced ground truth. In the official code, training examples whose hypothesis embedding already equals the target are dropped, and the corrector is initialised from pretrained T5-base rather than from the base model.

At test time the same single-step corrector is applied repeatedly. The paper argues this stays in-distribution because training already covered hypotheses at many distances from the target.

Hyper-parameters stated in the paper: T5-base initialisation, about 235M parameters per model including the projection, s = 16, Adam, lr 2·10⁻⁴ with warmup and linear decay, 100 epochs, batch 128, and 4×A6000 GPUs. The slowest model trains in about two days. The released checkpoints were trained with different settings (see `reproduction_deviations.md`).

## 6. Inference (Sec. 3.2 "Inference", Sec. 4 "Models and Inference")

* **Token level:** greedy decoding.
* **Multi-step:** the sum over x⁽ᵗ⁾ is intractable, so it is approximated.
  * With **no sequence beam**, each step takes the greedy correction of the current hypothesis.
  * With **sequence-level beam search** (sbeam) of width b, each of the b current hypotheses proposes b corrections (the code uses token-level beam search with b beams returning b sequences). That gives b·b candidates. Each candidate is re-embedded with φ and scored by cosine to e, and the top b **unique** candidates become the next beam.
* The paper adds: "we only take a new generation if it is closer than the previous step in cosine similarity to the ground-truth embedding."
* The target e stays fixed for the whole search.
* The final output is the best hypothesis by cosine.

In the paper's main settings (1, 20 and 50 steps, and 50 steps + sbeam 8), the number of steps is fixed in advance and no per-example adaptivity is described.

## 7. Experimental setup (Sec. 4)

| Setting | Encoder | Training data | Max length |
|---|---|---|---|
| GTR | GTR-base (T5-based, open) | 5M Wikipedia passages from Natural Questions | 32 tokens |
| OpenAI-32 | text-embedding-ada-002 (API) | MSMARCO | 32 tokens |
| OpenAI-128 | text-embedding-ada-002 (API) | MSMARCO | 128 tokens |

**Evaluation data:**
* NQ and MSMARCO in-domain;
* 15 BEIR corpora out-of-domain;
* MIMIC-III clinical notes, using the pseudo re-identified version with fake names.

**Baselines:**
* bag-of-words (Song & Raghunathan 2020);
* GPT-2 decoder (Li et al. 2023);
* the base model with 0 steps;
* the base model with beam search or nucleus sampling (p = 0.9), with top-N reranked by cosine to match the query count.

**Metrics:**
* BLEU;
* token F1, i.e. F1 between the sets of predicted and true tokens;
* exact match;
* cosine between φ(x̂) and e.

## 8. Main results (numbers quoted from the paper, not reproduced here)

**Table 1, GTR/NQ-32:**

| Method | BLEU | Token F1 | Exact | Cosine |
|---|---:|---:|---:|---:|
| Base | 31.9 | 67 | 0 | 0.91 |
| 1 step | 50.7 | 80 | 0 | 0.96 |
| 20 steps | 83.9 | 96 | 40.2 | 0.99 |
| 50 steps | 85.4 | 97 | 40.6 | 0.99 |
| 50 steps + sbeam | 97.3 | 99 | 92.0 | 0.99 |

* **OpenAI:** 83.4 BLEU and 60.9% exact at 32 tokens, but only 55.0 BLEU and 8.0% exact at 128 tokens.
* **Sequence beam search** multiplies exact match by 2 to 6×.
* **5 rounds** of correction already recover 77% of the final BLEU.
* **Out of domain (Table 2):** BLEU falls as text gets longer, from 95.5 on Quora (15.7 tokens) to 14.5 on TREC-News (128 tokens). Every corpus keeps token F1 ≥ 41 and cosine ≥ 0.95.
* **MIMIC-III (Table 3):** 94.2% of first names, 95.3% of last names and 89.2% of full names recovered; 26% of notes recovered exactly.

## 9. Analysis (Sec. 7)

* **Feedback matters (Fig. 3):** after 50 greedy rounds, the corrector that sees φ(x⁽ᵗ⁾) reaches 52.0% exact. A corrector trained without feedback reaches 4.2%.
* **Initialisation barely matters (Table 5):** after 20 steps, random tokens, "the "×32, an unrelated sentence, and the base model all end at about 50% exact.
* **Cosine and BLEU are strongly correlated (Fig. 5).** That is why ranking candidates by cosine works.
* **No evidence of harmful collisions** was found.

## 10. Privacy defence (Sec. 6, App. A.2)

The defence adds Gaussian noise to stored embeddings: φ_noisy(x) = φ(x) + λ·ε with ε ∼ N(0, I). The attack is GTR-base with 10 correction steps against φ_noisy, and retrieval is measured as mean NDCG@10 over 15 BEIR tasks (Table 7):

| λ | NDCG@10 | BLEU |
|---|---:|---:|
| 0 | 0.302 | 80.4 |
| 10⁻³ | 0.302 | 72.3 |
| 10⁻² | 0.296 | 10.3 |
| 10⁻¹ | 0.002 | 0.15 |
| 1 | 0.001 | 0.08 |

The prose says that at λ = 10⁻¹ retrieval is preserved while BLEU drops by 10%. Table 7 shows that pattern at λ = 10⁻³ instead, so the text and the table disagree. The attacker in this experiment was never trained on noise.

## 11. Limitations stated by the authors (Sec. 10)

* Attacks and defences are not adaptive to each other.
* The search is limited: no more than 50 rounds or a sequence beam width of 8. More search keeps helping.
* Only inputs up to 128 tokens are studied.
* The attack needs one φ query per refinement. The authors suggest that an imitation embedder could save queries.
