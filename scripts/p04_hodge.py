"""P04 B4: discrete Helmholtz-Hodge potential of the steering field F = sigma1 * v1+ (Argon B4).

k-NN graph over d_FR (k=22, sigma = median r_k, weights exp(-d^2/sigma^2)); edge flow
f_ij = 1/2 <F_i + F_j, h_j - h_i>; graph Poisson system L_w Phi = div_w f; R2_Hodge =
b^T L_w^+ b / f^T W f. Null (Argon B4.4): E[R2] = (n-1)/m ~ 0.055, SD ~ 0.0012,
99% threshold ~0.058; expected real: 0.45-0.75 (coupled to the global entropy function).

Also: in-plane vorticity Omega_12 (Argon B4.7) on 200 points via finite differences of
sigma1 and the rank-1 projector Pi1 along v1+, v2 at eps=1e-4; relative vorticity
varpi_rel in [0,1].

Output: results/P04_phase2_quotient/hodge.json (+ cached frames_minicpm.npy, sigma1_minicpm.npy)
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from token_topology.paths import resolve_paraphrase, resolve_phase2

OUT = ROOT / "results" / "P04_phase2_quotient"
SEED = 20261103
N = 5344
M_TOP = 64
K = 22
N_VORT = 200
EPS = 1e-4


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
    return Vt[:2].T, s  # V (d,2), s


MODELS = {
    "qwen2.5_0.5b": ("mrpc_Qwen_Qwen2.5-0.5B_hlast.npy", "mrpc_qwen2.5_0.5b_y.npy", "W_U_qwen2.5_0.5b.npy", "fisher_d_qwen2.5_0.5b.npy"),
    "qwen2.5_1.5b": ("mrpc_Qwen_Qwen2.5-1.5B_hlast.npy", "mrpc_qwen2.5_1.5b_y.npy", "W_U_qwen2.5_1.5b.npy", "fisher_d_qwen2.5_1.5b.npy"),
    "qwen2.5_3b": ("mrpc_Qwen_Qwen2.5-3B_hlast.npy", "mrpc_qwen2.5_3b_y.npy", "W_U_qwen2.5_3b.npy", "fisher_d_qwen2.5_3b.npy"),
    "glm_edge_1.5b": ("mrpc_THUDM_glm-edge-1.5b-chat_hlast.npy", "mrpc_glm_edge_1.5b_y.npy", "W_U_glm_edge_1.5b.npy", "fisher_d_glm_edge_1.5b.npy"),
    "tinyllama_1.1b": ("mrpc_TinyLlama_TinyLlama_v1.1_hlast.npy", "mrpc_tinyllama_1.1b_y.npy", "W_U_tinyllama_1.1b.npy", "fisher_d_tinyllama_1.1b.npy"),
    "ds_r1_llama_8b": ("mrpc_deepseek-ai_DeepSeek-R1-Distill-Llama-8B_hlast.npy", "mrpc_ds_r1_llama_8b_y.npy", "W_U_ds_r1_llama_8b.npy", "fisher_d_ds_r1_llama_8b.npy"),
    "smollm2_1.7b": ("mrpc_HuggingFaceTB_SmolLM2-1.7B_hlast.npy", "mrpc_smollm2_1.7b_y.npy", "W_U_smollm2_1.7b.npy", "fisher_d_smollm2_1.7b.npy"),
    "opt_1.3b": ("mrpc_facebook_opt-1.3b_hlast.npy", "mrpc_opt_1.3b_y.npy", "W_U_opt_1.3b.npy", "fisher_d_opt_1.3b.npy"),
    "mistral_7b": ("mrpc_mistralai_Mistral-7B-v0.1_hlast.npy", "mrpc_mistral_7b_y.npy", "W_U_mistral_7b.npy", "fisher_d_mistral_7b.npy"),
    "pythia_1.4b": ("mrpc_EleutherAI_pythia-1.4b_hlast.npy", "mrpc_pythia_1.4b_y.npy", "W_U_pythia_1.4b.npy", "fisher_d_pythia_1.4b.npy"),
    "gpt2_medium": ("mrpc_openai-community_gpt2-medium_hlast.npy", "mrpc_gpt2_medium_y.npy", "W_U_gpt2_medium.npy", "fisher_d_gpt2_medium.npy"),
    "minicpm5_2b": ("mrpc_openbmb_MiniCPM5-2B_hlast.npy", "mrpc_minicpm5_2b_y.npy", "W_U_minicpm.npy", "fisher_d_minicpm5_2b.npy"),
}


def main() -> None:
    import argparse as _ap
    _a = _ap.ArgumentParser()
    _a.add_argument("--slug", default="minicpm5_2b")
    _a.add_argument("--skip-vorticity", action="store_true")
    _a.add_argument("--save-frames", action="store_true", help="Save per-model frames_<slug>.npy and sigma1_<slug>.npy")
    args = _a.parse_args()
    t0 = time.time()
    hlast_fn, y_fn, wu_fn, d_fr_fn = MODELS[args.slug]
    X = np.asarray(np.load(resolve_paraphrase(hlast_fn), mmap_mode="r")[:N], dtype=np.float32)
    ylog = np.load(resolve_paraphrase(y_fn), mmap_mode="r")
    W = np.load(resolve_phase2(wu_fn)).astype(np.float32)
    d = X.shape[-1]

    # per-point F = sigma1 * v1+ (entropy-gauged)
    V = np.zeros((N, d, 2), dtype=np.float32) if args.save_frames else None
    F = np.zeros((N, d), dtype=np.float32)
    sigma1 = np.zeros(N, dtype=np.float32)
    for i in range(N):
        p_full = softmax_once(ylog[i])
        order = np.argsort(-p_full)[:M_TOP]
        pm = p_full[order]
        pm = pm / pm.sum()
        Wm = W[order].astype(np.float64)
        bar = pm @ Wm
        Z = np.sqrt(pm)[:, None] * (Wm - bar[None, :])
        h = X[i].astype(np.float64)
        h_scale = float(np.linalg.norm(h))
        h0 = h / h_scale
        Z = Z - np.outer(Z @ h0, h0)
        _, s, Vt = np.linalg.svd(Z, full_matrices=False)
        if V is not None:
            V[i] = Vt[:2].T.astype(np.float32)
        v1 = Vt[0]
        # entropy gauge
        logp = np.log(pm + 1e-30)
        H = -float(pm @ logp)
        gH = - (Wm.T @ (pm * (logp + H)))
        gH = gH - (gH @ h0) * h0
        sign = 1.0 if float(v1 @ gH) >= 0 else -1.0
        v1p = sign * v1
        sigma1[i] = float(s[0])
        F[i] = (float(s[0]) * v1p).astype(np.float32)
        if (i + 1) % 1000 == 0:
            print(f"  fields {i + 1}/{N} ({time.time()-t0:.0f}s)", flush=True)
    if args.save_frames and V is not None:
        tag = "minicpm" if args.slug == "minicpm5_2b" else args.slug
        np.save(OUT / f"frames_{tag}.npy", V)
        np.save(OUT / f"sigma1_{tag}.npy", sigma1)
    print(f"frames + fields ready ({time.time()-t0:.0f}s)", flush=True)

    # Symmetric-union k-NN graph over d_Fr (fixes C20/C20b directed i < j edge loss)
    D_fr = np.load(resolve_phase2(d_fr_fn)).astype(np.float32)
    kth = np.partition(D_fr, K, axis=1)[:, K]
    sigma = float(np.median(kth))
    edge_set: set[tuple[int, int]] = set()
    nn_idx = np.argpartition(D_fr, K + 1, axis=1)[:, : K + 1]
    for i in range(N):
        for j in nn_idx[i]:
            jj = int(j)
            if jj != i:
                edge_set.add((min(i, jj), max(i, jj)))
    edges = sorted(edge_set)
    e_arr = np.asarray(edges, dtype=np.int64)
    ei, ej = e_arr[:, 0], e_arr[:, 1]
    print(f"graph: {len(edges)} symmetric-union edges, sigma={sigma:.4f} ({time.time()-t0:.0f}s)", flush=True)

    # Vectorized edge flows + weights
    hhat = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    d_ij = D_fr[ei, ej].astype(np.float64)
    w_arr = np.exp(-(d_ij ** 2) / (sigma ** 2))
    f_vec = 0.5 * np.sum((F[ei] + F[ej]) * (hhat[ej] - hhat[ei]), axis=1, dtype=np.float64)
    m_edges = len(edges)
    rows = np.concatenate([np.arange(m_edges), np.arange(m_edges)])
    cols = np.concatenate([ei, ej])
    vals = np.concatenate([np.ones(m_edges), -np.ones(m_edges)])
    B = sp.coo_matrix((vals, (rows, cols)), shape=(m_edges, N)).tocsr()
    Wm = sp.diags(w_arr)
    Lw = (B.T @ Wm @ B).tocsr()
    M_pre = sp.diags(1.0 / np.maximum(Lw.diagonal(), 1e-12))
    b = B.T @ (w_arr * f_vec)
    Phi, _ = spla.minres(Lw, b, M=M_pre, rtol=1e-10)
    f_sq = float(np.sum(w_arr * (f_vec ** 2)))
    resid = f_vec - B @ Phi
    res_sq = float(np.sum(w_arr * (resid ** 2)))
    r2_hodge = 1.0 - res_sq / max(f_sq, 1e-30)

    # null: shuffle edge flows (permute f over edges)
    rng = np.random.default_rng(SEED)
    nulls = []
    for _ in range(200):
        perm = rng.permutation(m_edges)
        fn = f_vec[perm]
        bn = B.T @ (w_arr * fn)
        Phin, _ = spla.minres(Lw, bn, M=M_pre, rtol=1e-10)
        rn = fn - B @ Phin
        nulls.append(1.0 - float(np.sum(w_arr * (rn ** 2))) / max(float(np.sum(w_arr * (fn ** 2))), 1e-30))
    nulls = np.array(nulls)

    # in-plane vorticity on 200 points (Argon B4.7)
    vort = []
    if not args.skip_vorticity:
        idx = rng.choice(N, size=N_VORT, replace=False)
        for k, i in enumerate(idx):
            h_raw = X[i].astype(np.float64)
            h_scale = float(np.linalg.norm(h_raw))
            h0 = h_raw / h_scale
            p_full = softmax_once(ylog[i])
            order = np.argsort(-p_full)[:M_TOP]
            V0, s = frame_of(h0, h_scale, W, order)
            x = V0[:, 0]
            y = V0[:, 1]
            s1 = float(s[0])
            c, e = float(np.cos(EPS)), float(np.sin(EPS))
            _, s_py = frame_of(c * h0 + e * y, h_scale, W, order)
            _, s_my = frame_of(c * h0 - e * y, h_scale, W, order)
            D_y_s1 = (float(s_py[0]) - float(s_my[0])) / (2 * EPS)
            # rank-1 projector derivatives
            def Pi1(hpt):
                Vh, _ = frame_of(hpt, h_scale, W, order)
                return Vh[:, :1] @ Vh[:, :1].T
            P0 = Pi1(h0)
            P_px = Pi1(c * h0 + e * x)
            P_mx = Pi1(c * h0 - e * x)
            P_py = Pi1(c * h0 + e * y)
            P_my = Pi1(c * h0 - e * y)
            DxP_x = (P_px @ x - P_mx @ x) / (2 * EPS)
            DyP_y = (P_py @ y - P_my @ y) / (2 * EPS)
            Omega = -D_y_s1 + s1 * float(y @ DxP_x) + s1 * float(x @ DyP_y)
            denom = abs(D_y_s1) + s1 * (abs(float(y @ DxP_x)) + abs(float(x @ DyP_y))) + 1e-15
            vort.append({"i": int(i), "Omega12": float(Omega), "varpi_rel": float(abs(Omega) / denom)})
            if (k + 1) % 50 == 0:
                print(f"  vort {k + 1}/{N_VORT} ({time.time()-t0:.0f}s)", flush=True)

    varpi = np.array([v["varpi_rel"] for v in vort])
    vort_block = (
        {"varpi_rel_mean": float(varpi.mean()), "varpi_rel_median": float(np.median(varpi)), "n": int(len(varpi))}
        if len(varpi)
        else None
    )
    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_hodge.py",
        "slug": args.slug,
        "graph_symmetrization": "symmetric_union",
        "spec": "Argon B4: L_w Phi = div_w f on symmetric-union k-NN graph over d_FR; R2_Hodge = b^T L^+ b / f^T W f; edge-flow shuffle null",
        "n": N, "k": K, "sigma": sigma, "n_edges": len(edges),
        "r2_hodge": float(r2_hodge),
        "null_shuffle": {"mean": float(nulls.mean()), "sd": float(nulls.std()),
                         "p99": float(np.quantile(nulls, 0.99)), "n": int(len(nulls))},
        "expected_null_analytic": {"mean": 2.0 / (2 * len(edges) / N), "sd_approx": None,
                                   "note": "E[R2]=(n-1)/m~0.055 (symmetric k=22); expected real 0.45-0.75"},
        "vorticity_omega12": vort_block,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_txt = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    (OUT / f"hodge_{args.slug}.json").write_text(out_txt, encoding="utf-8")
    if args.slug == "minicpm5_2b":
        (OUT / "hodge.json").write_text(out_txt, encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    print("written", flush=True)


if __name__ == "__main__":
    main()
