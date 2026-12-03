"""P04 cross-model torsion round (Saeule 1a/1c): tau_rel, top-3 null, lambda3/lambda2,
|cos(v3, v3_SVD)| for ALL 12 families (n=200 points each) + PAWS domain check (MiniCPM).

Per family: frames from cached raw logits (softmax once, top-64) + raw W_U (verified
unembedding), unit-norm projector, 4-point projector torsion at eps=1e-4. For PAWS:
no raw-logits cache exists, but the logit map is linear in the cached states
(logits = W_U @ h_cache, KL~1e-4 verified) - p(h) = softmax(W_U @ h) directly.

Output: results/P04_phase2_quotient/crossmodel_torsion.json
"""
from __future__ import annotations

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
N_POINTS = 200
EPS = 1e-4

MODELS = {
    "qwen2.5_0.5b": ("mrpc_Qwen_Qwen2.5-0.5B_hlast.npy", "mrpc_qwen2.5_0.5b_y.npy", "W_U_qwen2.5_0.5b.npy"),
    "qwen2.5_1.5b": ("mrpc_Qwen_Qwen2.5-1.5B_hlast.npy", "mrpc_qwen2.5_1.5b_y.npy", "W_U_qwen2.5_1.5b.npy"),
    "qwen2.5_3b": ("mrpc_Qwen_Qwen2.5-3B_hlast.npy", "mrpc_qwen2.5_3b_y.npy", "W_U_qwen2.5_3b.npy"),
    "glm_edge_1.5b": ("mrpc_THUDM_glm-edge-1.5b-chat_hlast.npy", "mrpc_glm_edge_1.5b_y.npy", "W_U_glm_edge_1.5b.npy"),
    "tinyllama_1.1b": ("mrpc_TinyLlama_TinyLlama_v1.1_hlast.npy", "mrpc_tinyllama_1.1b_y.npy", "W_U_tinyllama_1.1b.npy"),
    "ds_r1_llama_8b": ("mrpc_deepseek-ai_DeepSeek-R1-Distill-Llama-8B_hlast.npy", "mrpc_ds_r1_llama_8b_y.npy", "W_U_ds_r1_llama_8b.npy"),
    "smollm2_1.7b": ("mrpc_HuggingFaceTB_SmolLM2-1.7B_hlast.npy", "mrpc_smollm2_1.7b_y.npy", "W_U_smollm2_1.7b.npy"),
    "opt_1.3b": ("mrpc_facebook_opt-1.3b_hlast.npy", "mrpc_opt_1.3b_y.npy", "W_U_opt_1.3b.npy"),
    "mistral_7b": ("mrpc_mistralai_Mistral-7B-v0.1_hlast.npy", "mrpc_mistral_7b_y.npy", "W_U_mistral_7b.npy"),
    "pythia_1.4b": ("mrpc_EleutherAI_pythia-1.4b_hlast.npy", "mrpc_pythia_1.4b_y.npy", "W_U_pythia_1.4b.npy"),
    "gpt2_medium": ("mrpc_openai-community_gpt2-medium_hlast.npy", "mrpc_gpt2_medium_y.npy", "W_U_gpt2_medium.npy"),
    "minicpm5_2b": ("mrpc_openbmb_MiniCPM5-2B_hlast.npy", "mrpc_minicpm5_2b_y.npy", "W_U_minicpm.npy"),
    "olmoe_1b_7b": ("mrpc_allenai_OLMoE-1B-7B-0924_hlast.npy", "mrpc_olmoe_1b_7b_y.npy", "W_U_olmoe_1b_7b.npy"),
}


def softmax_once(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z = np.exp(z - z.max())
    return z / z.sum()


def frame_of(h: np.ndarray, h_scale: float, W: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Wm = W[idx]
    z = Wm @ (h * h_scale)
    z = np.exp(z - z.max())
    p = z / z.sum()
    bar = p @ Wm
    Z = np.sqrt(p)[:, None] * (Wm - bar[None, :])
    Z = Z - np.outer(Z @ h, h)
    _, s, Vt = np.linalg.svd(Z, full_matrices=False)
    return Vt[:2].T, s


def proj_vert(u: np.ndarray, h0: np.ndarray, V0: np.ndarray) -> np.ndarray:
    u_tan = u - (h0 @ u) * h0
    return u_tan - V0 @ (V0.T @ u_tan)


def torsion_at(h0: np.ndarray, h_scale: float, W: np.ndarray, idx: np.ndarray, eps: float) -> tuple[float, float]:
    V0, S0 = frame_of(h0, h_scale, W, idx)
    x, y = V0[:, 0], V0[:, 1]
    c, s = float(np.cos(eps)), float(np.sin(eps))
    V_px, _ = frame_of(c * h0 + s * x, h_scale, W, idx)
    V_mx, _ = frame_of(c * h0 - s * x, h_scale, W, idx)
    V_py, _ = frame_of(c * h0 + s * y, h_scale, W, idx)
    V_my, _ = frame_of(c * h0 - s * y, h_scale, W, idx)
    dx_Pi_y = (V_px @ (V_px.T @ y) - V_mx @ (V_mx.T @ y)) / (2.0 * eps)
    dy_Pi_x = (V_py @ (V_py.T @ x) - V_my @ (V_my.T @ x)) / (2.0 * eps)
    w_dx = proj_vert(dx_Pi_y, h0, V0)
    w_dy = proj_vert(dy_Pi_x, h0, V0)
    tvec = w_dx - w_dy
    tau_abs = float(np.linalg.norm(tvec))
    tau_rel = tau_abs / (float(np.linalg.norm(w_dx)) + float(np.linalg.norm(w_dy)) + 1e-15)
    return tau_abs, tau_rel


def family_stats(X: np.ndarray, ylog_or_none, W: np.ndarray, n: int) -> dict:
    rng = np.random.default_rng(SEED)
    idx = rng.choice(n, size=N_POINTS, replace=False)
    tau_rel, tau_abs, null3_abs, l32, cos_v3 = [], [], [], [], []
    for k, i in enumerate(idx):
        h_raw = X[i].astype(np.float64)
        h_scale = float(np.linalg.norm(h_raw))
        h0 = h_raw / h_scale
        if ylog_or_none is not None:
            p_full = softmax_once(ylog_or_none[i])
        else:
            z = W.astype(np.float64) @ h_raw
            z = np.exp(z - z.max())
            p_full = z / z.sum()
        order = np.argsort(-p_full)[:M_TOP]
        ta, tr = torsion_at(h0, h_scale, W, order, EPS)
        tau_abs.append(ta)
        tau_rel.append(tr)
        idx3 = order[:3]
        ta3, _ = torsion_at(h0, h_scale, W, idx3, EPS)
        null3_abs.append(ta3)
        # lambda3/lambda2 + v3 vs v3_SVD
        pm = p_full[order]
        pm = pm / pm.sum()
        Wm = W[order].astype(np.float64)
        bar = pm @ Wm
        Z = np.sqrt(pm)[:, None] * (Wm - bar[None, :])
        Z = Z - np.outer(Z @ h0, h0)
        _, s, Vt = np.linalg.svd(Z, full_matrices=False)
        lam = s ** 2
        l32.append(float(lam[2] / lam[1]) if lam[1] > 0 else float("inf"))
        V0 = Vt[:2].T
        x, y = V0[:, 0], V0[:, 1]
        c, e = float(np.cos(EPS)), float(np.sin(EPS))
        V_px, _ = frame_of(c * h0 + e * x, h_scale, W, order)
        V_mx, _ = frame_of(c * h0 - e * x, h_scale, W, order)
        V_py, _ = frame_of(c * h0 + e * y, h_scale, W, order)
        V_my, _ = frame_of(c * h0 - e * y, h_scale, W, order)
        dx_Pi_y = (V_px @ (V_px.T @ y) - V_mx @ (V_mx.T @ y)) / (2 * EPS)
        dy_Pi_x = (V_py @ (V_py.T @ x) - V_my @ (V_my.T @ x)) / (2 * EPS)
        tvec = proj_vert(dx_Pi_y, h0, V0) - proj_vert(dy_Pi_x, h0, V0)
        v3 = tvec / (np.linalg.norm(tvec) + 1e-30)
        v3svd = Vt[2]
        v3svd = v3svd - (v3svd @ h0) * h0
        v3svd = v3svd / (np.linalg.norm(v3svd) + 1e-30)
        cos_v3.append(float(np.abs(v3 @ v3svd)))
    return {
        "tau_rel_median": float(np.median(tau_rel)),
        "tau_rel_mean": float(np.mean(tau_rel)),
        "tau_abs_median": float(np.median(tau_abs)),
        "null_top3_tau_abs_max": float(np.max(null3_abs)),
        "null_top3_tau_abs_median": float(np.median(null3_abs)),
        "lambda3_lambda2_median": float(np.median(l32)),
        "abs_cos_v3_v3svd_median": float(np.median(cos_v3)),
        "abs_cos_v3_v3svd_mean": float(np.mean(cos_v3)),
        "n_points": N_POINTS,
    }


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {}
    for slug, (hlast_fn, y_fn, wu_fn) in MODELS.items():
        X = np.asarray(np.load(resolve_paraphrase(hlast_fn), mmap_mode="r"), dtype=np.float32)
        n = X.shape[0]
        W = np.load(resolve_phase2(wu_fn)).astype(np.float32)
        yp = resolve_paraphrase(y_fn)
        ylog = np.load(yp, mmap_mode="r") if yp.exists() else None
        rows[slug] = family_stats(X, ylog, W, n)
        print(f"{slug:16s} tau_rel={rows[slug]['tau_rel_median']:.3f} "
              f"null3_max={rows[slug]['null_top3_tau_abs_max']:.1e} "
              f"l3/l2={rows[slug]['lambda3_lambda2_median']:.2f} "
              f"cos_v3={rows[slug]['abs_cos_v3_v3svd_median']:.2f} ({time.time()-t0:.0f}s)", flush=True)

    # PAWS domain check (MiniCPM, no raw logits cache -> p from W_U @ h)
    Xp = np.asarray(np.load(resolve_paraphrase("paws_hlast.npy"), mmap_mode="r"), dtype=np.float32)
    Wm = np.load(resolve_phase2("W_U_minicpm.npy")).astype(np.float32)
    paws = family_stats(Xp, None, Wm, Xp.shape[0])
    print(f"paws (MiniCPM)   tau_rel={paws['tau_rel_median']:.3f} null3_max={paws['null_top3_tau_abs_max']:.1e} "
          f"l3/l2={paws['lambda3_lambda2_median']:.2f} cos_v3={paws['abs_cos_v3_v3svd_median']:.2f} ({time.time()-t0:.0f}s)", flush=True)

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_crossmodel_torsion.py",
        "spec": "Argon Saeule 1a/1c: tau_rel + top-3 null + lambda3/lambda2 + |cos(v3,v3_SVD)| per family (n=200, eps=1e-4, top-64, unit projector, raw W_U)",
        "families": rows,
        "paws_minicpm_domain_check": paws,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "crossmodel_torsion.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("written", flush=True)


if __name__ == "__main__":
    main()
