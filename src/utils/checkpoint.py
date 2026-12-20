"""Model construction, saving and loading (our checkpoints and the official ones).

Three sources of weights are supported:
  1. ``new``      - fresh model from the backbone (t5-base) for training;
  2. ``local``    - a directory written by ``SavableMixin.save`` (our training);
  3. ``official`` - the authors' released Hugging Face checkpoints
                    (jxm/gtr__nq__32, jxm/gtr__nq__32__correct), whose state
                    dicts are renamed into our module layout. Their bundled GTR
                    encoder weights (``embedder.*``) are dropped: the frozen
                    encoder is always loaded separately.
"""
from __future__ import annotations

import glob
import json
import os
from typing import Any, Dict, Tuple

import torch

from src.models.backbone import backbone_from_config_dict, build_backbone, load_tokenizer
from src.models.base_inversion import BaseInversionModel
from src.models.correction_model import CorrectionModel

OFFICIAL_BASE_RENAMES = {"embedding_transform.": "emb_to_seq.net."}
OFFICIAL_CORRECTOR_RENAMES = {
    "embedding_transform_1.": "emb_to_seq_target.net.",
    "embedding_transform_2.": "emb_to_seq_diff.net.",
    "embedding_transform_3.": "emb_to_seq_hyp.net.",
}


def new_model(kind: str, cfg: Dict[str, Any], embedder_dim: int):
    mcfg = cfg["model"]
    t5, tok = build_backbone(mcfg)
    tok_name = "toy" if mcfg["backbone"] == "toy" else mcfg["backbone"]
    s = int(mcfg.get("num_repeat_tokens", 16))
    if kind == "base_inversion":
        m = BaseInversionModel(t5, embedder_dim, s, mcfg.get("base_mlp_dropout"), tok_name)
    else:
        c = mcfg.get("corrector", {})
        m = CorrectionModel(
            t5, embedder_dim, s,
            separators=c.get("separators", True),
            layernorm=c.get("layernorm", True),
            mlp_dropout=c.get("mlp_dropout", 0.0),
            ignore_hypothesis_embedding=c.get("ignore_hypothesis_embedding", False),
            tokenizer_name=tok_name,
        )
    return m, tok


def load_local(path: str, map_location="cpu"):
    with open(os.path.join(path, "model_config.json")) as f:
        mc = json.load(f)
    t5 = backbone_from_config_dict(mc["t5_config"])
    if mc["kind"] == "base_inversion":
        m = BaseInversionModel(t5, mc["embedder_dim"], mc["num_repeat_tokens"],
                               mc["mlp_dropout"], mc["tokenizer_name"])
    else:
        m = CorrectionModel(
            t5, mc["embedder_dim"], mc["num_repeat_tokens"], mc["separators"],
            mc["layernorm"], mc["mlp_dropout"], mc["ignore_hypothesis_embedding"],
            mc["tokenizer_name"],
        )
    state = torch.load(os.path.join(path, "model.pt"), map_location=map_location)
    missing, unexpected = m.load_state_dict(state, strict=False)
    _check_keys(missing, unexpected, path)
    return m, load_tokenizer(mc["tokenizer_name"])


def _check_keys(missing, unexpected, src):
    # Tied T5 weights can legitimately be absent from a state dict.
    tied = {"encoder_decoder.encoder.embed_tokens.weight",
            "encoder_decoder.decoder.embed_tokens.weight",
            "encoder_decoder.lm_head.weight"}
    bad_missing = [k for k in missing if k not in tied]
    if bad_missing or unexpected:
        raise RuntimeError(
            f"checkpoint {src}: missing={bad_missing[:10]} unexpected={list(unexpected)[:10]}"
        )


def _read_hf_state_dict(repo_id: str) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    from huggingface_hub import snapshot_download

    path = snapshot_download(repo_id, allow_patterns=["*.json", "*.bin", "*.safetensors"])
    with open(os.path.join(path, "config.json")) as f:
        hf_cfg = json.load(f)
    state: Dict[str, torch.Tensor] = {}
    files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    if files:
        from safetensors.torch import load_file

        for fp in files:
            state.update(load_file(fp))
    else:
        for fp in sorted(glob.glob(os.path.join(path, "pytorch_model*.bin"))):
            state.update(torch.load(fp, map_location="cpu", weights_only=True))
    return state, hf_cfg


def load_official(kind: str, repo_id: str, embedder_dim: int = 768):
    """Load an official Vec2Text checkpoint into our module layout."""
    state, hf_cfg = _read_hf_state_dict(repo_id)
    backbone = hf_cfg.get("model_name_or_path", "t5-base")
    backbone = {"t5-base": "google-t5/t5-base"}.get(backbone, backbone)
    t5, tok = build_backbone({"backbone": backbone, "pretrained": False})
    s = int(hf_cfg.get("num_repeat_tokens", 16))
    if kind == "base_inversion":
        m = BaseInversionModel(t5, embedder_dim, s, None, backbone)
        renames = OFFICIAL_BASE_RENAMES
    else:
        m = CorrectionModel(t5, embedder_dim, s, separators=True, layernorm=True,
                            mlp_dropout=0.0,
                            ignore_hypothesis_embedding=bool(
                                hf_cfg.get("corrector_ignore_hypothesis_embedding", False)),
                            tokenizer_name=backbone)
        renames = OFFICIAL_CORRECTOR_RENAMES
    new_state = {}
    for k, v in state.items():
        if k.startswith("embedder."):
            continue  # frozen GTR weights; loaded separately as phi
        for old, new in renames.items():
            if k.startswith(old):
                k = new + k[len(old):]
        new_state[k] = v.float()
    missing, unexpected = m.load_state_dict(new_state, strict=False)
    _check_keys(missing, unexpected, repo_id)
    m.encoder_decoder.tie_weights()
    return m, tok


def load_model(kind: str, cfg: Dict[str, Any], embedder_dim: int):
    """Load the base or correction model according to ``cfg['checkpoints']``."""
    ck = cfg["checkpoints"]
    src = ck.get("source", "local")
    if src == "official":
        repo = ck["official_base"] if kind == "base_inversion" else ck["official_corrector"]
        return load_official(kind, repo, embedder_dim)
    from src.utils.config import resolve_path

    path = ck["base_dir"] if kind == "base_inversion" else ck["corrector_dir"]
    return load_local(resolve_path(cfg, path))
