"""Text cleaning, token-level truncation and normalisation.

Reconstruction targets follow the official code: each passage is tokenised with
the generator's T5 tokenizer, truncated to ``max_seq_length`` tokens (the
count includes the final </s>), and decoded back to a string. That decoded
string is (a) the text that is embedded to obtain the target e and (b) the
reference for BLEU / token F1 / exact match. Embedding the decoded string
(rather than the raw passage) guarantees that a perfect reconstruction has
cosine similarity exactly 1.
"""
from __future__ import annotations

import re
import unicodedata
from typing import List, Sequence

_WS = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Unicode NFC normalisation + whitespace collapsing. No lower-casing."""
    text = unicodedata.normalize("NFC", text or "")
    return _WS.sub(" ", text).strip()


def truncate_texts(texts: Sequence[str], tokenizer, max_length: int) -> List[str]:
    enc = tokenizer(list(texts), max_length=max_length, truncation=True)
    return [
        clean_text(t)
        for t in tokenizer.batch_decode(enc["input_ids"], skip_special_tokens=True)
    ]


def normalize_for_exact_match(text: str) -> str:
    """Normalisation used by exact match: whitespace only.

    Both prediction and reference pass through the same T5 decode, so the only
    systematic difference is spacing; case and punctuation are kept, so an
    exact match means the text was recovered character for character.
    """
    return _WS.sub(" ", text).strip()
