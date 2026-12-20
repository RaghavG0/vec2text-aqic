"""Gaussian-noise defence (paper Sec. 6): phi_noisy(x) = phi(x) + lambda * eps.

    python scripts/run_noise.py --config configs/noise.yaml

For each lambda the target embeddings are perturbed (seeded) and, as in the
paper ("given the noisy embedder phi_noisy"), every attacker query is perturbed
too (``noise.on_queries``). Reconstruction uses the paper's 10 correction
steps. Metrics: BLEU / token F1 / exact match vs the true text, cosine to the
CLEAN embedding (``cos``) and to the noisy target (``cos_to_target``), queries.
The paper's retrieval side (BEIR NDCG@10 under noise) is NOT reproduced here.
Clean (lambda = 0) results are written to their own run so they never mix with
the clean-embedding experiments.
"""
import _bootstrap  # noqa: F401
import copy

from src.evaluation.evaluate import evaluate_methods
from src.utils.config import base_arg_parser, load_config

if __name__ == "__main__":
    p = base_arg_parser(__doc__)
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--with-aqic", action="store_true", help="also run full AQIC at each level")
    a = p.parse_args()
    cfg = load_config(a.config, a.set)
    nc = cfg["noise_experiment"]
    for lam in nc["levels"]:
        c = copy.deepcopy(cfg)
        c["noise"] = {"level": float(lam), "on_queries": nc.get("on_queries", True), "seed": nc.get("seed", 0)}
        methods = [{"name": f"Vec2Text [{nc['steps']} steps]", "type": "baseline",
                    "num_steps": int(nc["steps"]), "width": int(nc.get("width", 1))}]
        if a.with_aqic:
            methods.append({"name": "Vec2Text + AQIC", "type": "aqic", "aqic": cfg["aqic"]})
        evaluate_methods(c, methods, f"{cfg['evaluation']['run_name']}_noise_{lam:g}", n=a.n)
