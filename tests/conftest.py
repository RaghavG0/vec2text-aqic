import os
import sys

import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.models.base_inversion import BaseInversionModel  # noqa: E402
from src.models.correction_model import CorrectionModel  # noqa: E402
from src.models.embedder import QueryCountingEmbedder  # noqa: E402
from src.models.toy import build_toy_embedder, build_toy_tokenizer, toy_t5_config  # noqa: E402
from transformers import T5ForConditionalGeneration  # noqa: E402

TOY_CFG = {"data": {"max_seq_length": 24}, "embedder": {"type": "toy", "dim": 48, "seed": 1234}}


@pytest.fixture(scope="session")
def tok():
    return build_toy_tokenizer()


@pytest.fixture(scope="session")
def phi():
    return build_toy_embedder(TOY_CFG, torch.device("cpu"))


def _t5(tok, seed):
    torch.manual_seed(seed)
    return T5ForConditionalGeneration(toy_t5_config(len(tok), d_model=32))


@pytest.fixture()
def base_model(tok, phi):
    return BaseInversionModel(_t5(tok, 0), phi.dim, num_repeat_tokens=4, tokenizer_name="toy").eval()


@pytest.fixture()
def corrector(tok, phi):
    return CorrectionModel(_t5(tok, 1), phi.dim, num_repeat_tokens=4, tokenizer_name="toy").eval()


@pytest.fixture()
def engine(base_model, corrector, tok, phi):
    from src.inference.beam_search import CorrectionEngine

    return CorrectionEngine(base_model, corrector, tok, QueryCountingEmbedder(phi), torch.device("cpu"),
                            max_length=12, gen_batch_size=64, keep_previous=True)
