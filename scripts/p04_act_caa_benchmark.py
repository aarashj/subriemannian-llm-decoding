"""P04 Application C (C27): Active-Subspace Preconditioned CAA (Act-CAA) benchmark.

Offline causal benchmark from the caches (logits = W_U @ h_cache, verified): on a strict
train/test split (4000/1000), learn a global certainty contrast v_CAA = normalize(mean_hi
- mean_lo) between high- and low-entropy states (top-64 entropy proxy), then compare the
per-point causal response along rand / standard CAA (v_CAA) / Act-CAA (normalize(V_r V_r^T
v_CAA), r=4) at alpha in {0.005, 0.01, 0.02, 0.05}:
  response(v) = H(p(h + alpha*||h||*v)) - H(p(h - alpha*||h||*v))   (entropy channel)
  margin(v)   = Delta12(h + alpha*||h||*v) - Delta12(h - alpha*||h||*v)  (margin channel)
All 12 families + PAWS domain check (MiniCPM). CPU-only.

Performance note (2026-11-06): the first run was stopped after 9.3 h for 1/12 families
(~48 Vxd matmuls + 48 full-vocab sorts per point). This revision uses the exact linearity
W @ (h + a*||h||*v) = W @ h + a*||h||*(W @ v) (one base and one per-direction matmul per
point), np.partition/argpartition instead of full sorts, and reuses each z vector for both
the entropy and the margin channel. The computed z vectors are algebraically identical to
the first run up to float64 rounding (~1e-16); seeds, splits, and statistics are unchanged.

Output: results/P04_phase2_quotient/act_caa_benchmark.json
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
R_ACT = 4
ALPHAS = (0.005, 0.01, 0.02, 0.05)
N_TRAIN = 4000
N_TEST = 1000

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
}


def softmax_top64_fast(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """top-M renormalized probabilities of softmax(z) + descending top-M indices.
    O(V) via argpartition; identical result to the argsort version."""
    z = z.astype(np.float64, copy=False)
    e = np.exp(z - z.max())
    p = e / e.sum()
    k = min(M_TOP, len(z))
    idx = np.argpartition(z, -k)[-k:]
    idx = idx[np.argsort(z[idx])[::-1]]
    pm = p[idx]
    pm = pm / pm.sum()
    return pm, idx


def entropy_of(pm: np.ndarray) -> float:
    return float(-(pm * np.log(pm + 1e-300)).sum())


def main() -> None:
    t0 = time.time()
    rows = {}
    for slug, (hlast_fn, y_fn, wu_fn) in MODELS.items():
        X = np.asarray(np.load(resolve_paraphrase(hlast_fn), mmap_mode="r")[:N], dtype=np.float32)
        ylog = np.load(resolve_paraphrase(y_fn), mmap_mode="r")
        W = np.load(resolve_phase2(wu_fn)).astype(np.float32)
        W64 = W.astype(np.float64)
        d = X.shape[-1]
        rms = np.sqrt((X * X).mean(axis=1, keepdims=True)) + 1e-12
        Xs = X / rms * np.sqrt(d)

        # top-64 entropy on train (cheap certainty proxy)
        H_train = np.zeros(N_TRAIN)
        for i in range(N_TRAIN):
            pm, _ = softmax_top64_fast(ylog[i])
            H_train[i] = entropy_of(pm)
        lo = np.quantile(H_train, 0.25)
        hi = np.quantile(H_train, 0.75)
        mu_hi = Xs[:N_TRAIN][H_train >= hi].astype(np.float64).mean(axis=0)
        mu_lo = Xs[:N_TRAIN][H_train <= lo].astype(np.float64).mean(axis=0)
        v_caa = mu_hi - mu_lo
        v_caa = v_caa / np.linalg.norm(v_caa)

        rng = np.random.default_rng(SEED + 7)
        v_rand = rng.normal(size=d).astype(np.float64)
        v_rand = v_rand / np.linalg.norm(v_rand)

        # global per-family directional transport Wv (exact linearity: W(h+a*n*v) = Wh + a*n*Wv)
        Wv_caa = W64 @ v_caa
        Wv_rand = W64 @ v_rand

        resp = {name: {a: [] for a in ALPHAS} for name in ("rand", "standard_caa", "act_caa")}
        margin = {name: {a: [] for a in ALPHAS} for name in ("rand", "standard_caa", "act_caa")}
        for i in range(N_TRAIN, N_TRAIN + N_TEST):
            h_raw = X[i].astype(np.float64)  # raw cache state (logits = W @ h_cache)
            h_norm = float(np.linalg.norm(h_raw))
            z_base = W64 @ h_raw
            pm, order = softmax_top64_fast(ylog[i])
            Wm = W64[order]
            bar = pm @ Wm
            Z = np.sqrt(pm)[:, None] * (Wm - bar[None, :])
            hh = h_raw / h_norm
            Z = Z - np.outer(Z @ hh, hh)
            _, _, Vt = np.linalg.svd(Z, full_matrices=False)
            Vr = Vt[:R_ACT]  # (r, d)
            v_act = Vr.T @ (Vr @ v_caa)
            v_act = v_act / (np.linalg.norm(v_act) + 1e-12)
            Wv_act = W64 @ v_act
            dirs = {"rand": (v_rand, Wv_rand), "standard_caa": (v_caa, Wv_caa), "act_caa": (v_act, Wv_act)}
            for name, (v, Wv) in dirs.items():
                for a in ALPHAS:
                    sc = a * h_norm
                    zp = z_base + sc * Wv
                    zm = z_base - sc * Wv
                    pm_p, _ = softmax_top64_fast(zp)
                    pm_m, _ = softmax_top64_fast(zm)
                    resp[name][a].append(entropy_of(pm_p) - entropy_of(pm_m))
                    top2p = np.sort(np.partition(zp, -2)[-2:])[::-1]
                    top2m = np.sort(np.partition(zm, -2)[-2:])[::-1]
                    margin[name][a].append(float((top2p[0] - top2p[1]) - (top2m[0] - top2m[1])))

        row = {}
        for name in ("rand", "standard_caa", "act_caa"):
            row[name] = {
                "mean_abs_entropy_response_by_alpha": {str(a): float(np.mean(np.abs(resp[name][a]))) for a in ALPHAS},
                "mean_abs_margin_response_by_alpha": {str(a): float(np.mean(np.abs(margin[name][a]))) for a in ALPHAS},
            }
        row["ratio_act_caa_over_standard_at_alpha_0.01"] = {
            "entropy": float(np.mean(np.abs(resp["act_caa"][0.01])) / max(np.mean(np.abs(resp["standard_caa"][0.01])), 1e-12)),
            "margin": float(np.mean(np.abs(margin["act_caa"][0.01])) / max(np.mean(np.abs(margin["standard_caa"][0.01])), 1e-12)),
        }
        rows[slug] = row
        print(f"{slug:16s} ratio@0.01: H={row['ratio_act_caa_over_standard_at_alpha_0.01']['entropy']:.1f}x "
              f"margin={row['ratio_act_caa_over_standard_at_alpha_0.01']['margin']:.1f}x ({time.time()-t0:.0f}s)", flush=True)

    # PAWS domain check (MiniCPM): v_caa learned on MRPC train, applied to PAWS points
    OUT.mkdir(parents=True, exist_ok=True)
    Xp = np.asarray(np.load(resolve_paraphrase("paws_hlast.npy"), mmap_mode="r"), dtype=np.float32)
    Wm = np.load(resolve_phase2("W_U_minicpm.npy")).astype(np.float32)
    Wm64 = Wm.astype(np.float64)
    Xs_m = np.asarray(np.load(resolve_paraphrase(MODELS["minicpm5_2b"][0]), mmap_mode="r")[:N], dtype=np.float32)
    rms_m = np.sqrt((Xs_m * Xs_m).mean(axis=1, keepdims=True)) + 1e-12
    Xs_m = Xs_m / rms_m * np.sqrt(Xs_m.shape[-1])
    ylog_m = np.load(resolve_paraphrase(MODELS["minicpm5_2b"][1]), mmap_mode="r")
    H_tr = np.zeros(N_TRAIN)
    for i in range(N_TRAIN):
        pm, _ = softmax_top64_fast(ylog_m[i])
        H_tr[i] = entropy_of(pm)
    v_paws_caa = Xs_m[:N_TRAIN][H_tr >= np.quantile(H_tr, 0.75)].astype(np.float64).mean(axis=0) - Xs_m[:N_TRAIN][H_tr <= np.quantile(H_tr, 0.25)].astype(np.float64).mean(axis=0)
    v_paws_caa = v_paws_caa / np.linalg.norm(v_paws_caa)
    rng2 = np.random.default_rng(SEED + 9)
    v_prand = rng2.normal(size=Xp.shape[-1])
    v_prand = v_prand / np.linalg.norm(v_prand)
    Wvp_caa = Wm64 @ v_paws_caa
    Wvp_rand = Wm64 @ v_prand
    presp = {n: [] for n in ("rand", "standard_caa", "act_caa")}
    for i in range(min(1000, Xp.shape[0])):
        h_rawp = Xp[i].astype(np.float64)
        z_base_p = Wm64 @ h_rawp
        pm, order = softmax_top64_fast(z_base_p)
        Wt = Wm64[order]
        bar = pm @ Wt
        Z = np.sqrt(pm)[:, None] * (Wt - bar[None, :])
        hh = h_rawp / (np.linalg.norm(h_rawp) + 1e-12)
        Z = Z - np.outer(Z @ hh, hh)
        _, _, Vt = np.linalg.svd(Z, full_matrices=False)
        Vr = Vt[:R_ACT]
        v_act = Vr.T @ (Vr @ v_paws_caa)
        v_act = v_act / (np.linalg.norm(v_act) + 1e-12)
        Wvp_act = Wm64 @ v_act
        for name, Wv in (("rand", Wvp_rand), ("standard_caa", Wvp_caa), ("act_caa", Wvp_act)):
            sc = 0.01 * float(np.linalg.norm(h_rawp))
            pm_p, _ = softmax_top64_fast(z_base_p + sc * Wv)
            pm_m, _ = softmax_top64_fast(z_base_p - sc * Wv)
            presp[name].append(entropy_of(pm_p) - entropy_of(pm_m))
    paws = {
        "ratio_act_caa_over_standard_at_alpha_0.01": float(np.mean(np.abs(presp["act_caa"])) / max(np.mean(np.abs(presp["standard_caa"])), 1e-12)),
        "n": int(len(presp["act_caa"])),
    }
    print(f"paws ratio@0.01: {paws['ratio_act_caa_over_standard_at_alpha_0.01']:.1f}x", flush=True)

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_act_caa_benchmark.py",
        "spec": "Argon Anwendung C: Act-CAA preconditioning (certainty contrast, train/test 4000/1000, offline linear logit map)",
        "optimization_note": "2026-11-06 revision: exact linearity W(h+a||h||v)=Wh+a||h||Wv, argpartition/partition instead of full sorts, z reuse for entropy+margin; algebraically identical to the stopped slow first run up to float64 rounding; same seeds/splits",
        "families": rows,
        "paws_domain_check": paws,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "act_caa_benchmark.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("written", flush=True)


if __name__ == "__main__":
    main()
