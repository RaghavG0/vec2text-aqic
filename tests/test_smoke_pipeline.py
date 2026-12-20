"""Synthetic end-to-end smoke test: prepare -> embed -> train base -> train corrector
-> evaluate baseline -> evaluate AQIC. Checks execution only; the numbers are
meaningless and are never reported."""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@pytest.mark.slow
def test_smoke_pipeline(tmp_path):
    over = [f"--set", f"project_root={tmp_path}", "--set", "training.base.epochs=1",
            "--set", "training.corrector.epochs=1", "--set", "evaluation.n_examples=4",
            "--set", "data.n_train=64", "--set", "aqic.max_steps=2", "--set", "evaluation.batch_size=2"]
    cfg = os.path.join(ROOT, "configs/smoke/vec2text_aqic.yaml")
    for script in ("prepare_data", "generate_embeddings", "train_base", "train_correction",
                   "evaluate_baseline", "evaluate_aqic"):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", script + ".py"),
                            "--config", cfg, *over], capture_output=True, text=True, cwd=ROOT)
        assert r.returncode == 0, (script, r.stdout[-2000:], r.stderr[-2000:])
    summary = json.load(open(tmp_path / "outputs/smoke/smoke/summary.json"))
    names = {row["method"] for row in summary["rows"]}
    assert {"Base [0 steps]", "Vec2Text + AQIC"} <= names
