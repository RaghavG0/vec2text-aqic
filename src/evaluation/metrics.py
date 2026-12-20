"""Reconstruction metrics (definitions follow the official vec2text code).

BLEU         sacrebleu BLEU computed per example on (prediction, reference) and
             averaged over examples (official: evaluate's "sacrebleu" called with
             one prediction at a time). 0-100.
Token F1     F1 between the *sets* of word tokens (nltk word_tokenize) of
             prediction and reference, averaged over examples. Reported 0-100.
Exact match  % of examples whose prediction equals the reference after
             whitespace normalisation (no lower-casing, punctuation kept).
Cosine       cos(phi(prediction), e). For noisy-embedding runs we report the
             cosine to the clean embedding (``cos``) and to the noisy target
             the attacker saw (``cos_to_target``).
"""
from __future__ import annotations

import math
from statistics import mean
from typing import Dict, List, Sequence

import sacrebleu

from src.data.preprocessing import normalize_for_exact_match

_word_tokenize = None
TOKENIZER_NAME = None  # recorded in every summary row


def word_tokenize(text: str) -> List[str]:
    """nltk.word_tokenize when its punkt data is available, else the same
    Treebank-style tokenizer without sentence splitting (documented fallback)."""
    global _word_tokenize, TOKENIZER_NAME
    if _word_tokenize is None:
        try:
            import nltk

            nltk.word_tokenize("a b.")  # needs the punkt_tab data package
            _word_tokenize, TOKENIZER_NAME = nltk.word_tokenize, "nltk.word_tokenize"
        except Exception:
            import warnings

            warnings.warn("nltk punkt_tab unavailable; token F1 uses a fallback tokenizer "
                          "(see README: python -m nltk.downloader punkt_tab)")
            try:
                from nltk.tokenize import NLTKWordTokenizer

                _word_tokenize = NLTKWordTokenizer().tokenize
                TOKENIZER_NAME = "NLTKWordTokenizer (no sentence split)"
            except Exception:
                import re

                _word_tokenize = lambda s: re.findall(r"\w+|[^\w\s]", s)  # noqa: E731
                TOKENIZER_NAME = "regex fallback"
    return _word_tokenize(text)


def bleu(pred: str, ref: str) -> float:
    return sacrebleu.corpus_bleu([pred], [[ref]]).score


def token_f1(pred: str, ref: str) -> float:
    p, r = set(word_tokenize(pred)), set(word_tokenize(ref))
    tp = len(p & r)
    if tp == 0:
        return 0.0
    prec, rec = tp / len(p), tp / len(r)
    return 2 * prec * rec / (prec + rec)


def exact_match(pred: str, ref: str) -> bool:
    return normalize_for_exact_match(pred) == normalize_for_exact_match(ref)


def sem(xs: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) / math.sqrt(n)


def per_example(pred: str, ref: str) -> Dict[str, float]:
    return {"bleu": bleu(pred, ref), "token_f1": 100.0 * token_f1(pred, ref),
            "exact": 100.0 * float(exact_match(pred, ref))}


def aggregate(rows: List[Dict[str, float]], keys: Sequence[str]) -> Dict[str, float]:
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if r.get(k) is not None]
        if vals:
            out[k] = mean(vals)
            out[k + "_sem"] = sem(vals)
    return out
