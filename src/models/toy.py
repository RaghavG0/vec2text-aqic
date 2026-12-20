"""Offline toy components (tokenizer, tiny T5, tiny frozen encoder).

Used only by the smoke configuration and the unit tests so that the complete
pipeline can be exercised without network access or a GPU.
"""
from __future__ import annotations

import torch
from transformers import PreTrainedTokenizerFast, T5Config, T5EncoderModel

from src.data.synthetic import VOCAB


def build_toy_tokenizer() -> PreTrainedTokenizerFast:
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2}
    for w in VOCAB:
        vocab[w] = len(vocab)
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.post_processor = processors.TemplateProcessing(
        single="$A </s>", special_tokens=[("</s>", 1)]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token="<pad>", eos_token="</s>", unk_token="<unk>"
    )


def toy_t5_config(vocab_size: int, d_model: int = 64) -> T5Config:
    return T5Config(
        vocab_size=vocab_size,
        d_model=d_model,
        d_kv=16,
        d_ff=2 * d_model,
        num_layers=2,
        num_decoder_layers=2,
        num_heads=4,
        dropout_rate=0.0,
        decoder_start_token_id=0,
        pad_token_id=0,
        eos_token_id=1,
        tie_word_embeddings=True,
    )


def build_toy_embedder(cfg: dict, device: torch.device):
    from src.models.embedder import T5MeanPoolEmbedder

    tok = build_toy_tokenizer()
    g = torch.random.fork_rng()
    with g:
        torch.manual_seed(int(cfg["embedder"].get("seed", 1234)))
        enc = T5EncoderModel(toy_t5_config(len(tok), d_model=int(cfg["embedder"].get("dim", 48))))
    return T5MeanPoolEmbedder(
        enc, tok, int(cfg["data"]["max_seq_length"]), device, name="toy-random-t5"
    )
