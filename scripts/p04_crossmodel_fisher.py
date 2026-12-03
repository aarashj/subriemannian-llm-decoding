"""P04 cross-model Fisher spectra: r_eff(G) per model from cached y + W_U.

Per model: sample 100 points, compute p(h) from the cached logits at the
ORIGINAL point (y-cache holds the logits of the exact hlast), build G(h)
via the exact rank-M form, effective rank r_eff; also LDA/MD axis angles
against the active subspace (as in the MiniCPM experiment C12).

Inputs per model: mrpc_<slug>_hlast.npy (shell states), mrpc_<slug>_y.f16
(logits), W_U_<slug>.npy (unembedding, extracted by p04_save_wu.py).

Usage:  .venv\\Scripts\\python.exe scripts/p04_crossmodel_fisher.py --slug <slug> --model <name>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from token_topology.paths import resolve_paraphrase, resolve_phase2

OUT = ROOT / "results" / "P04_phase2_quotient"
SEED = 20261103
N = 5344
M_TOP = 64
N_POINTS = 100


def r_eff_of(h: np.ndarray, logits: np.ndarray, W: np.ndarray, M: int = M_TOP) -> tuple[float, float, np.ndarray]:
    z = logits.astype(np.float64)
    z = np.exp(z - z.max())
    z /= z.sum()
    order = np.argsort(-z)[:M]
    pm = z[order]
    pm /= pm.sum()
    Wm = W[order].astype(np.float64)
    bar = pm @ Wm
    Z = np.sqrt(pm)[:, None] * (Wm - bar[None, :])
    # Tangent projection onto h^perp: h must be UNIT norm.
    # (P = I - h h^T with ||h||^2 = d is NOT a projection: it amplifies the
    #  radial direction by (1-d) and drowns the true spectrum -> r_eff ~= 1.0.)
    hh = h / np.linalg.norm(h)
    P = np.eye(h.shape[0]) - np.outer(hh, hh)
    Z = Z @ P
    _, s, Vt = np.linalg.svd(Z, full_matrices=False)
    lam = (s ** 2).astype(np.float64)
    r_eff = float(lam.sum() ** 2 / (lam ** 2).sum()) if lam.sum() > 0 else 0.0
    return r_eff, float(lam[0]), Vt[0]


HLAST_FILES = {
    "olmoe_1b_7b": "mrpc_allenai_OLMoE-1B-7B-0924_hlast.npy",
    "qwen2.5_0.5b": "mrpc_Qwen_Qwen2.5-0.5B_hlast.npy",
    "qwen2.5_1.5b": "mrpc_Qwen_Qwen2.5-1.5B_hlast.npy",
    "qwen2.5_3b": "mrpc_Qwen_Qwen2.5-3B_hlast.npy",
    "glm_edge_1.5b": "mrpc_THUDM_glm-edge-1.5b-chat_hlast.npy",
    "tinyllama_1.1b": "mrpc_TinyLlama_TinyLlama_v1.1_hlast.npy",
    "ds_r1_llama_8b": "mrpc_deepseek-ai_DeepSeek-R1-Distill-Llama-8B_hlast.npy",
    "smollm2_1.7b": "mrpc_HuggingFaceTB_SmolLM2-1.7B_hlast.npy",
    "opt_1.3b": "mrpc_facebook_opt-1.3b_hlast.npy",
    "gpt2_medium": "mrpc_openai-community_gpt2-medium_hlast.npy",
    "mistral_7b": "mrpc_mistralai_Mistral-7B-v0.1_hlast.npy",
    "pythia_1.4b": "mrpc_EleutherAI_pythia-1.4b_hlast.npy",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--mtop", type=int, default=M_TOP, help="top-M truncation for the rank-M form (64 = original, 512 = v2 robustness)")
    args = ap.parse_args()
    t0 = time.time()

    hlast_file = HLAST_FILES.get(args.slug, f"mrpc_{args.slug}_hlast.npy")
    OUT.mkdir(parents=True, exist_ok=True)
    X = np.asarray(np.load(resolve_paraphrase(hlast_file), mmap_mode="r")[:N], dtype=np.float32)
    d = X.shape[-1]
    rms = np.sqrt((X * X).mean(axis=1, keepdims=True)) + 1e-12
    Xs = X / rms * np.sqrt(d)
    y = np.load(resolve_paraphrase(f"mrpc_{args.slug}_y.npy"), mmap_mode="r")
    W = np.load(resolve_phase2(f"W_U_{args.slug}.npy")).astype(np.float32)

    rng = np.random.default_rng(SEED)
    idx = rng.choice(N, size=N_POINTS, replace=False)
    r_effs, lam1s = [], []
    for i in idx:
        re, l1, _ = r_eff_of(Xs[i], y[i], W, M=args.mtop)
        r_effs.append(re)
        lam1s.append(l1)
    r_effs = np.array(r_effs)

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_crossmodel_fisher.py",
        "projector": "P = I - hh^T with ||h|| = 1 (unit tangent projection; pre-fix outputs with radial-amplified P are suffixed _P_buggy_20261105)",
        "m_top": args.mtop,
        "slug": args.slug, "n_points": N_POINTS, "d": d,
        "r_eff": {"mean": float(r_effs.mean()), "median": float(np.median(r_effs)), "p90": float(np.quantile(r_effs, 0.9))},
        "lam1": {"mean": float(np.mean(lam1s)), "median": float(np.median(lam1s))},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_name = f"fisher_{args.slug}.json" if args.mtop == M_TOP else f"fisher_{args.slug}_m{args.mtop}.json"
    (OUT / out_name).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


def y_vocab(slug: str) -> int:
    import json as _json

    m = _json.loads(resolve_paraphrase(f"mrpc_{slug}_y_manifest.json").read_text(encoding="utf-8"))
    return int(m["vocab_size"])


if __name__ == "__main__":
    main()
