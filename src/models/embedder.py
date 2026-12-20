"""Frozen text encoders phi(x) used as black boxes.

The inversion system only ever calls ``embed(texts)``. It never takes gradients
through the encoder: every call is wrapped in ``torch.no_grad()`` and all
encoder parameters have ``requires_grad=False``.

``GTREmbedder`` reproduces the official Vec2Text GTR setup exactly: the T5
encoder of ``sentence-transformers/gtr-t5-base`` followed by attention-masked
mean pooling. Like the official code it does NOT apply the sentence-transformers
Dense(768->768) layer or L2 normalisation, so embeddings are 768-d and
unnormalised. Cosine similarity is unaffected by normalisation, but the
difference vector e - e_hat that the corrector sees is, which is why this
matters for loading the official checkpoints.
"""
from __future__ import annotations

import os
import time
from typing import List, Optional, Sequence

import torch
import torch.nn as nn


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(hidden.dtype)
    return (hidden * mask[..., None]).sum(1) / mask.sum(1).clamp(min=1)[:, None]


class Embedder:
    """Interface: a frozen black-box text encoder."""

    dim: int
    name: str

    def embed(self, texts: Sequence[str]) -> torch.Tensor:  # (n, dim) float32, cpu
        raise NotImplementedError


class T5MeanPoolEmbedder(Embedder):
    """Frozen T5-style encoder + mean pooling (GTR-base in the paper's setup)."""

    def __init__(
        self,
        encoder: nn.Module,
        tokenizer,
        max_length: int,
        device: torch.device,
        batch_size: int = 128,
        pad_to_max_length: bool = True,
        name: str = "t5_meanpool",
    ):
        self.encoder = encoder.to(device).eval()
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.device = device
        self.batch_size = batch_size
        self.pad_to_max_length = pad_to_max_length
        self.name = name
        self.dim = int(encoder.config.d_model)

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        max_length: int,
        device: torch.device,
        batch_size: int = 128,
        name: Optional[str] = None,
    ) -> "T5MeanPoolEmbedder":
        from transformers import AutoTokenizer, T5EncoderModel

        encoder = T5EncoderModel.from_pretrained(model_name, torch_dtype=torch.float32)
        tok = AutoTokenizer.from_pretrained(model_name)
        return cls(encoder, tok, max_length, device, batch_size, name=name or model_name)

    @torch.no_grad()
    def embed(self, texts: Sequence[str]) -> torch.Tensor:
        outs = []
        texts = list(texts)
        for i in range(0, len(texts), self.batch_size):
            chunk = texts[i : i + self.batch_size]
            enc = self.tokenizer(
                chunk,
                max_length=self.max_length,
                truncation=True,
                padding="max_length" if self.pad_to_max_length else True,
                return_tensors="pt",
            ).to(self.device)
            hidden = self.encoder(
                input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]
            ).last_hidden_state
            outs.append(mean_pool(hidden, enc["attention_mask"]).float().cpu())
        if not outs:
            return torch.zeros((0, self.dim))
        return torch.cat(outs, 0)


class OpenAIEmbedder(Embedder):
    """OpenAI embeddings API (text-embedding-ada-002 in the paper).

    Requires the ``OPENAI_API_KEY`` environment variable; the key is never read
    from a config file. Inputs are truncated to ``max_tokens`` cl100k tokens
    (requires ``tiktoken``) before the request, matching the paper's 32/128-token
    settings.
    """

    def __init__(self, model: str, max_tokens: int, batch_size: int = 512, dim: int = 1536):
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. The OpenAI configurations cannot run "
                "without an API key; see docs/reproduction_deviations.md."
            )
        try:
            import tiktoken  # noqa: F401
            from openai import OpenAI
        except ImportError as e:  # pragma: no cover - optional dependency
            raise RuntimeError("pip install openai tiktoken to use OpenAIEmbedder") from e
        import tiktoken

        self.client = OpenAI(api_key=key)
        self.enc = tiktoken.get_encoding("cl100k_base")
        self.model = model
        self.max_tokens = max_tokens
        self.batch_size = batch_size
        self.dim = dim
        self.name = model

    def truncate(self, text: str) -> str:
        return self.enc.decode(self.enc.encode(text)[: self.max_tokens])

    def embed(self, texts: Sequence[str]) -> torch.Tensor:  # pragma: no cover - network
        out: List[List[float]] = []
        texts = [self.truncate(t) or " " for t in texts]
        for i in range(0, len(texts), self.batch_size):
            chunk = texts[i : i + self.batch_size]
            for attempt in range(6):
                try:
                    resp = self.client.embeddings.create(model=self.model, input=chunk)
                    out.extend(d.embedding for d in resp.data)
                    break
                except Exception:  # rate limits / transient errors
                    if attempt == 5:
                        raise
                    time.sleep(2**attempt)
        return torch.tensor(out, dtype=torch.float32)


class QueryCountingEmbedder(Embedder):
    """Wraps an embedder, counts every text sent to phi, optionally adds noise.

    ``queries`` counts texts embedded (one query per text), which is the unit of
    cost an API provider would bill or rate-limit.

    If ``noise_level`` > 0 the wrapper implements the paper's defended encoder
    phi_noisy(x) = phi(x) + lambda * eps, eps ~ N(0, I), with a seeded generator.
    """

    def __init__(self, inner: Embedder, noise_level: float = 0.0, noise_seed: int = 0):
        self.inner = inner
        self.dim = inner.dim
        self.name = inner.name
        self.queries = 0
        self.noise_level = float(noise_level)
        self._gen = torch.Generator().manual_seed(noise_seed)

    def reset(self) -> None:
        self.queries = 0

    def embed(self, texts: Sequence[str]) -> torch.Tensor:
        self.queries += len(texts)
        e = self.inner.embed(texts)
        if self.noise_level > 0:
            e = e + self.noise_level * torch.randn(e.shape, generator=self._gen)
        return e


def build_embedder(cfg: dict, device: torch.device) -> Embedder:
    """Build the frozen encoder described by ``cfg['embedder']``."""
    ecfg = cfg["embedder"]
    kind = ecfg["type"]
    max_len = int(ecfg.get("max_length", cfg["data"]["max_seq_length"]))
    bs = int(ecfg.get("batch_size", 128))
    if kind == "gtr":
        return T5MeanPoolEmbedder.from_pretrained(
            ecfg.get("model_name", "sentence-transformers/gtr-t5-base"), max_len, device, bs,
            name="gtr-base",
        )
    if kind == "openai":
        return OpenAIEmbedder(ecfg.get("model_name", "text-embedding-ada-002"), max_len, bs)
    if kind == "toy":
        from src.models.toy import build_toy_embedder

        return build_toy_embedder(cfg, device)
    raise ValueError(f"unknown embedder type {kind}")
