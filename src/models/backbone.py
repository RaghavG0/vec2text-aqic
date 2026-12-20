"""Encoder-decoder backbone + tokenizer construction and serialisation helpers."""
from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
from transformers import AutoTokenizer, T5Config, T5ForConditionalGeneration


def build_backbone(model_cfg: Dict[str, Any]) -> Tuple[T5ForConditionalGeneration, Any]:
    """Return (T5 model, tokenizer) for ``model_cfg['backbone']``.

    ``toy`` builds a tiny randomly initialised T5 with the offline toy tokenizer.
    Anything else is treated as a Hugging Face model id (paper: ``t5-base``).
    """
    name = model_cfg["backbone"]
    if name == "toy":
        from src.models.toy import build_toy_tokenizer, toy_t5_config

        tok = build_toy_tokenizer()
        cfg = toy_t5_config(len(tok), d_model=int(model_cfg.get("toy_d_model", 64)))
        return T5ForConditionalGeneration(cfg), tok
    if model_cfg.get("pretrained", True):
        model = T5ForConditionalGeneration.from_pretrained(name, torch_dtype=torch.float32)
    else:
        model = T5ForConditionalGeneration(T5Config.from_pretrained(name))
    tok = AutoTokenizer.from_pretrained(name)
    return model, tok


def backbone_from_config_dict(cfg_dict: Dict[str, Any]) -> T5ForConditionalGeneration:
    """Rebuild an (uninitialised) backbone from a saved T5Config dict."""
    return T5ForConditionalGeneration(T5Config.from_dict(cfg_dict))


def load_tokenizer(name: str):
    if name == "toy":
        from src.models.toy import build_toy_tokenizer

        return build_toy_tokenizer()
    return AutoTokenizer.from_pretrained(name)
