"""Base inversion model p(x^(0) | e)  (paper Sec. 3.1).

A T5 encoder-decoder whose encoder input is EmbToSeq(e): s pseudo-token vectors
produced from the frozen target embedding. Trained with the standard
token-level cross-entropy (language modelling) loss to reproduce x.

Encoder input shape: (B, s, d_enc), attention mask all ones.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from transformers import T5ForConditionalGeneration

from src.models.emb_to_seq import EmbToSeq


class SavableMixin:
    kind: str

    def model_config(self) -> Dict[str, Any]:
        raise NotImplementedError

    def save(self, out_dir: str) -> None:
        os.makedirs(out_dir, exist_ok=True)
        cfg = dict(self.model_config())
        cfg["kind"] = self.kind
        cfg["t5_config"] = self.encoder_decoder.config.to_dict()
        with open(os.path.join(out_dir, "model_config.json"), "w") as f:
            json.dump(cfg, f, indent=2)
        torch.save(self.state_dict(), os.path.join(out_dir, "model.pt"))


class BaseInversionModel(nn.Module, SavableMixin):
    kind = "base_inversion"

    def __init__(
        self,
        encoder_decoder: T5ForConditionalGeneration,
        embedder_dim: int,
        num_repeat_tokens: int = 16,
        mlp_dropout: Optional[float] = None,
        tokenizer_name: str = "t5-base",
    ):
        super().__init__()
        self.encoder_decoder = encoder_decoder
        self.embedder_dim = embedder_dim
        self.num_repeat_tokens = num_repeat_tokens
        self.tokenizer_name = tokenizer_name
        hidden = encoder_decoder.config.d_model
        if mlp_dropout is None:  # official: dropout = backbone dropout_rate
            mlp_dropout = encoder_decoder.config.dropout_rate
        self.mlp_dropout = float(mlp_dropout)
        self.emb_to_seq = EmbToSeq(embedder_dim, hidden, num_repeat_tokens, self.mlp_dropout)

    def model_config(self) -> Dict[str, Any]:
        return {
            "embedder_dim": self.embedder_dim,
            "num_repeat_tokens": self.num_repeat_tokens,
            "mlp_dropout": self.mlp_dropout,
            "tokenizer_name": self.tokenizer_name,
        }

    def encoder_inputs(self, embeddings: torch.Tensor):
        embeddings = embeddings.to(self.emb_to_seq.net[0].weight.dtype)
        inputs_embeds = self.emb_to_seq(embeddings)  # (B, s, h)
        mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=inputs_embeds.device)
        return inputs_embeds, mask

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor):
        inputs_embeds, mask = self.encoder_inputs(embeddings)
        return self.encoder_decoder(inputs_embeds=inputs_embeds, attention_mask=mask, labels=labels)

    @torch.no_grad()
    def generate(self, embeddings: torch.Tensor, **gen_kwargs) -> torch.Tensor:
        inputs_embeds, mask = self.encoder_inputs(embeddings)
        return self.encoder_decoder.generate(
            inputs_embeds=inputs_embeds, attention_mask=mask, **gen_kwargs
        )
