"""Correction model p(x^(t+1) | e, x^(t), e_hat^(t))  (paper Sec. 3.2).

Encoder input (paper):
    concat(EmbToSeq_1(e), EmbToSeq_3(e_hat), EmbToSeq_2(e - e_hat), w_1..w_n)
with a *separate* MLP for each of the three vectors, length 3s + n.

Official-code details the paper does not mention, both enabled by default
(``separators``, ``layernorm``) because the released checkpoints need them:
  * an EOS-token embedding is inserted before each block, giving
    [sep, E(e), sep, E(e_hat), sep, E(e - e_hat), sep, w_1..w_n]
    i.e. length 3s + 4 + n;
  * a LayerNorm over the concatenated input embeddings.
The three MLPs have no dropout in the official corrector.

Tensor shapes for GTR-base + T5-base (d = 768, s = 16, n <= 32):
    e, e_hat, e - e_hat:      (B, 768)
    each EmbToSeq output:     (B, 16, 768)
    hypothesis token embeds:  (B, n, 768)
    encoder input:            (B, 52 + n, 768)  with separators, (B, 48 + n, 768) without
"""
from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
from transformers import T5ForConditionalGeneration

from src.models.base_inversion import SavableMixin
from src.models.emb_to_seq import EmbToSeq


class CorrectionModel(nn.Module, SavableMixin):
    kind = "correction"

    def __init__(
        self,
        encoder_decoder: T5ForConditionalGeneration,
        embedder_dim: int,
        num_repeat_tokens: int = 16,
        separators: bool = True,
        layernorm: bool = True,
        mlp_dropout: float = 0.0,
        ignore_hypothesis_embedding: bool = False,
        tokenizer_name: str = "t5-base",
    ):
        super().__init__()
        self.encoder_decoder = encoder_decoder
        self.embedder_dim = embedder_dim
        self.num_repeat_tokens = num_repeat_tokens
        self.separators = separators
        self.use_layernorm = layernorm
        self.mlp_dropout = float(mlp_dropout)
        self.ignore_hypothesis_embedding = ignore_hypothesis_embedding
        self.tokenizer_name = tokenizer_name
        h = encoder_decoder.config.d_model
        s = num_repeat_tokens
        # Official naming: transform_1 <- e, transform_2 <- e - e_hat, transform_3 <- e_hat
        self.emb_to_seq_target = EmbToSeq(embedder_dim, h, s, self.mlp_dropout)
        self.emb_to_seq_diff = EmbToSeq(embedder_dim, h, s, self.mlp_dropout)
        self.emb_to_seq_hyp = EmbToSeq(embedder_dim, h, s, self.mlp_dropout)
        self.layernorm = nn.LayerNorm(h) if layernorm else None

    def model_config(self) -> Dict[str, Any]:
        return {
            "embedder_dim": self.embedder_dim,
            "num_repeat_tokens": self.num_repeat_tokens,
            "separators": self.separators,
            "layernorm": self.use_layernorm,
            "mlp_dropout": self.mlp_dropout,
            "ignore_hypothesis_embedding": self.ignore_hypothesis_embedding,
            "tokenizer_name": self.tokenizer_name,
        }

    def encoder_inputs(
        self,
        target_embedding: torch.Tensor,
        hypothesis_embedding: torch.Tensor,
        hypothesis_input_ids: torch.Tensor,
        hypothesis_attention_mask: torch.Tensor,
    ):
        """Build the (B, 3s[+4] + n, h) encoder input and its attention mask."""
        B = target_embedding.shape[0]
        dtype = self.emb_to_seq_target.net[0].weight.dtype
        e = target_embedding.to(dtype)
        e_hat = hypothesis_embedding.to(dtype)
        if self.ignore_hypothesis_embedding:  # "no feedback" ablation (paper Fig. 3)
            e_hat = e
        diff = e - e_hat
        embed_tokens = self.encoder_decoder.get_input_embeddings()
        parts = [
            self.emb_to_seq_target(e),
            self.emb_to_seq_hyp(e_hat),
            self.emb_to_seq_diff(diff),
            embed_tokens(hypothesis_input_ids),
        ]
        ones = torch.ones((B, 1), dtype=torch.long, device=e.device)
        if self.separators:
            sep = embed_tokens(ones * self.encoder_decoder.config.eos_token_id)
            seq = [sep, parts[0], sep, parts[1], sep, parts[2], sep, parts[3]]
            n_prefix = 4 + 3 * self.num_repeat_tokens
        else:
            seq = parts
            n_prefix = 3 * self.num_repeat_tokens
        inputs_embeds = torch.cat(seq, dim=1)
        if self.layernorm is not None:
            inputs_embeds = self.layernorm(inputs_embeds)
        mask = torch.cat(
            [ones.repeat(1, n_prefix), hypothesis_attention_mask.to(torch.long)], dim=1
        )
        return inputs_embeds, mask

    def forward(self, target_embedding, hypothesis_embedding, hypothesis_input_ids,
                hypothesis_attention_mask, labels):
        inputs_embeds, mask = self.encoder_inputs(
            target_embedding, hypothesis_embedding, hypothesis_input_ids, hypothesis_attention_mask
        )
        return self.encoder_decoder(inputs_embeds=inputs_embeds, attention_mask=mask, labels=labels)

    @torch.no_grad()
    def generate(self, target_embedding, hypothesis_embedding, hypothesis_input_ids,
                 hypothesis_attention_mask, **gen_kwargs) -> torch.Tensor:
        inputs_embeds, mask = self.encoder_inputs(
            target_embedding, hypothesis_embedding, hypothesis_input_ids, hypothesis_attention_mask
        )
        return self.encoder_decoder.generate(
            inputs_embeds=inputs_embeds, attention_mask=mask, **gen_kwargs
        )
