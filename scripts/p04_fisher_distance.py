"""P04 bilateral Fisher-distance matrices D_ij + cross-model Spearman comparison (Picozzi test).

Per model: D_fr[i,j] = 2 arccos(sum_k sqrt(p_ik p_jk)) - the canonical Fisher-Rao/Hellinger
geodesic between next-token distributions (computed from cached RAW logits, softmax once).
Also D_euc[i,j] = ||h_i - h_j|| on the raw pre-norm hidden states (reference metric).

Cross-model comparison: Spearman rank correlation between D matrices (subsampled pairs),
FR-vs-FR across model pairs vs Euc-vs-Euc across model pairs - tests the Picozzi claim
that the Fisher-Rao geometry is shared/invariant across model families while the
Euclidean activation geometry is not.

GPU-chunked: A = sqrt(p) (N x V); D = arccos(clip(A A^T, 0, 1)) * 2, chunked over rows.

Output: results/P04_phase2_quotient/fisher_distance.json (matrices saved as
fisher_d_<slug>.npy / eucl_d_<slug>.npy in the same dir).
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "results" / "paraphrase_classes"
OUT = ROOT / "results" / "P04_phase2_quotient"
SEED = 20261103
N = 5344
N_PAIRS = 4000  # subsampled pairs for the Spearman comparison

MODELS = {
    "qwen2.5_0.5b": ("mrpc_Qwen_Qwen2.5-0.5B_hlast.npy", "mrpc_qwen2.5_0.5b_y.npy"),
    "qwen2.5_1.5b": ("mrpc_Qwen_Qwen2.5-1.5B_hlast.npy", "mrpc_qwen2.5_1.5b_y.npy"),
    "qwen2.5_3b": ("mrpc_Qwen_Qwen2.5-3B_hlast.npy", "mrpc_qwen2.5_3b_y.npy"),
    "glm_edge_1.5b": ("mrpc_THUDM_glm-edge-1.5b-chat_hlast.npy", "mrpc_glm_edge_1.5b_y.npy"),
    "tinyllama_1.1b": ("mrpc_TinyLlama_TinyLlama_v1.1_hlast.npy", "mrpc_tinyllama_1.1b_y.npy"),
    "ds_r1_llama_8b": ("mrpc_deepseek-ai_DeepSeek-R1-Distill-Llama-8B_hlast.npy", "mrpc_ds_r1_llama_8b_y.npy"),
    "smollm2_1.7b": ("mrpc_HuggingFaceTB_SmolLM2-1.7B_hlast.npy", "mrpc_smollm2_1.7b_y.npy"),
    "opt_1.3b": ("mrpc_facebook_opt-1.3b_hlast.npy", "mrpc_opt_1.3b_y.npy"),
    "mistral_7b": ("mrpc_mistralai_Mistral-7B-v0.1_hlast.npy", "mrpc_mistral_7b_y.npy"),
    "pythia_1.4b": ("mrpc_EleutherAI_pythia-1.4b_hlast.npy", "mrpc_pythia_1.4b_y.npy"),
    "gpt2_medium": ("mrpc_openai-community_gpt2-medium_hlast.npy", "mrpc_gpt2_medium_y.npy"),
    "minicpm5_2b": ("mrpc_openbmb_MiniCPM5-2B_hlast.npy", "mrpc_minicpm5_2b_y.npy"),
}


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(SEED)
    i_idx = rng.choice(N, size=N_PAIRS, replace=True)
    j_idx = rng.choice(N, size=N_PAIRS, replace=True)

    fr_mats, euc_mats = {}, {}
    for slug, (hlast_fn, y_fn) in MODELS.items():
        ylog = np.load(BASE / y_fn, mmap_mode="r")
        X = np.asarray(np.load(BASE / hlast_fn, mmap_mode="r")[:N], dtype=np.float32)
        d = X.shape[-1]

        # --- D_fr: build A = sqrt(p) (N x V) on CPU, one GPU matmul ---
        A = np.empty((N, ylog.shape[1]), dtype=np.float32)
        for r in range(N):
            z = ylog[r].astype(np.float32)
            z = np.exp(z - z.max())
            p = z / z.sum()
            A[r] = np.sqrt(p)
        At = torch.from_numpy(A).to(dev)
        D = (At @ At.t()).cpu().numpy()
        del At
        torch.cuda.empty_cache()
        D = np.clip(D, 0.0, 1.0)
        D = 2.0 * np.arccos(D)
        D = (D + D.T) / 2
        np.save(OUT / f"fisher_d_{slug}.npy", D)

        # --- D_euc on hlast (chunked; full matrix against all columns) ---
        chunk = 512
        Xall = torch.from_numpy(X.astype(np.float32)).to(dev)  # (N, d) fits VRAM (~44MB for d=2048)
        n2_all = (Xall * Xall).sum(axis=1, keepdims=True)  # (N, 1)
        E = np.zeros((N, N), dtype=np.float32)
        for s in range(0, N, chunk):
            e = min(s + chunk, N)
            n2_s = n2_all[s:e]  # (c, 1)
            E[s:e] = (n2_s + n2_all.t() - 2 * Xall[s:e] @ Xall.t()).cpu().numpy()
        del Xall, n2_all
        torch.cuda.empty_cache()
        E = np.sqrt(np.clip(E, 0, None))
        np.save(OUT / f"eucl_d_{slug}.npy", E)

        fr_mats[slug] = D[i_idx, j_idx].astype(np.float64)
        euc_mats[slug] = E[i_idx, j_idx].astype(np.float64)
        print(f"{slug:16s} D_fr range [{D.min():.3f},{D.max():.3f}] D_euc range [{E.min():.0f},{E.max():.0f}] ({time.time()-t0:.0f}s)", flush=True)

    # --- Spearman comparisons: FR vs FR across model pairs; Euc vs Euc ---
    slugs = list(MODELS.keys())

    def spearman(a, b):
        ra = np.argsort(np.argsort(a))
        rb = np.argsort(np.argsort(b))
        return float(np.corrcoef(ra, rb)[0, 1])

    fr_cross, euc_cross = [], []
    for i in range(len(slugs)):
        for j in range(i + 1, len(slugs)):
            fr_cross.append(spearman(fr_mats[slugs[i]], fr_mats[slugs[j]]))
            euc_cross.append(spearman(euc_mats[slugs[i]], euc_mats[slugs[j]]))
    fr_cross = np.array(fr_cross)
    euc_cross = np.array(euc_cross)

    # null: FR vs FR with shuffled pairing (breaks the shared-point structure)
    nulls = []
    for _ in range(200):
        a = fr_mats[slugs[0]]
        b = fr_mats[slugs[1]]
        b = b[rng.permutation(len(b))]
        nulls.append(spearman(a, b))
    nulls = np.array(nulls)

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_fisher_distance.py",
        "protocol": "D_fr = 2 arccos(sum sqrt(p_i p_j)) from cached raw logits (softmax once); D_euc on raw pre-norm hlast; N=5344; Spearman on 4000 subsampled pairs",
        "spearman_fr_across_model_pairs": {"mean": float(fr_cross.mean()), "min": float(fr_cross.min()),
                                            "max": float(fr_cross.max())},
        "spearman_euc_across_model_pairs": {"mean": float(euc_cross.mean()), "min": float(euc_cross.min()),
                                             "max": float(euc_cross.max())},
        "null_shuffled_fr_spearman": {"mean": float(nulls.mean()), "p95": float(np.quantile(nulls, 0.95))},
        "n_model_pairs": int(len(fr_cross)),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "fisher_distance.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    print("written", flush=True)


if __name__ == "__main__":
    main()
