"""P04 cross-model per-BASIN r_eff (completes the C12 generalisation; Argon section D).

For each of the 12 families: group the 5344 points by greedy basin (basin_ids_<slug>
_T50.npy), take the top-6 basins (<=200 points each), and compute the effective rank of
the basin-mean pullback-Fisher metric Gbar = (1/n) sum Z_i^T Z_i via one stacked thin SVD
(Gbar = (1/n) Z_stack^T Z_stack, so eigenvalues = singular values^2 / n).

Per point: p = softmax(cached RAW logits) once, top-64 renormalised; Z = sqrt(p)(W[idx]-bar)
projected with the UNIT-norm tangent projector (P04-D-017 fix); raw W_U (empirically
verified unembedding, no final norm - p04_unembed_calibration.py).

Output: results/P04_phase2_quotient/crossmodel_basin_ref.json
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
N_PER_BASIN = 200
N_BASINS = 6

MODELS = {
    "qwen2.5_0.5b": ("mrpc_Qwen_Qwen2.5-0.5B_hlast.npy", "mrpc_qwen2.5_0.5b_y.npy", "basin_ids_qwen2.5_0.5b_T50.npy"),
    "qwen2.5_1.5b": ("mrpc_Qwen_Qwen2.5-1.5B_hlast.npy", "mrpc_qwen2.5_1.5b_y.npy", "basin_ids_qwen2.5_1.5b_T50.npy"),
    "qwen2.5_3b": ("mrpc_Qwen_Qwen2.5-3B_hlast.npy", "mrpc_qwen2.5_3b_y.npy", "basin_ids_qwen2.5_3b_T50.npy"),
    "glm_edge_1.5b": ("mrpc_THUDM_glm-edge-1.5b-chat_hlast.npy", "mrpc_glm_edge_1.5b_y.npy", "basin_ids_glm_edge_1.5b_T50.npy"),
    "tinyllama_1.1b": ("mrpc_TinyLlama_TinyLlama_v1.1_hlast.npy", "mrpc_tinyllama_1.1b_y.npy", "basin_ids_tinyllama_1.1b_T50.npy"),
    "ds_r1_llama_8b": ("mrpc_deepseek-ai_DeepSeek-R1-Distill-Llama-8B_hlast.npy", "mrpc_ds_r1_llama_8b_y.npy", "basin_ids_ds_r1_llama_8b_T50.npy"),
    "smollm2_1.7b": ("mrpc_HuggingFaceTB_SmolLM2-1.7B_hlast.npy", "mrpc_smollm2_1.7b_y.npy", "basin_ids_smollm2_1.7b_T50.npy"),
    "opt_1.3b": ("mrpc_facebook_opt-1.3b_hlast.npy", "mrpc_opt_1.3b_y.npy", "basin_ids_opt_1.3b_T50.npy"),
    "mistral_7b": ("mrpc_mistralai_Mistral-7B-v0.1_hlast.npy", "mrpc_mistral_7b_y.npy", "basin_ids_mistral_7b_T50.npy"),
    "pythia_1.4b": ("mrpc_EleutherAI_pythia-1.4b_hlast.npy", "mrpc_pythia_1.4b_y.npy", "basin_ids_pythia_1.4b_T50.npy"),
    "gpt2_medium": ("mrpc_openai-community_gpt2-medium_hlast.npy", "mrpc_gpt2_medium_y.npy", "basin_ids_gpt2_medium_T50.npy"),
    "minicpm5_2b": ("mrpc_openbmb_MiniCPM5-2B_hlast.npy", "mrpc_minicpm5_2b_y.npy", "basin_ids_minicpm5_2b_T50.npy"),
}

WU = {s: f"W_U_{s}.npy" for s in MODELS}
WU["minicpm5_2b"] = "W_U_minicpm.npy"


def softmax_once(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z = np.exp(z - z.max())
    return z / z.sum()


def _eval_partition(
    X: np.ndarray,
    ylog: np.ndarray,
    W: np.ndarray,
    ids: np.ndarray,
    min_basin_size: int = 1,
) -> dict:
    d = int(X.shape[-1])
    counts = np.bincount(ids)
    order_basins = [int(c) for c in np.argsort(-counts) if counts[c] >= min_basin_size][:N_BASINS]
    if not order_basins:
        order_basins = [int(c) for c in np.argsort(-counts)[:N_BASINS]]
    basin_rows = []
    for b in order_basins:
        bidx = np.nonzero(ids == b)[0]
        if len(bidx) > N_PER_BASIN:
            rng = np.random.default_rng(SEED + b)
            bidx = rng.choice(bidx, size=N_PER_BASIN, replace=False)
        blocks = []
        for i in bidx:
            p_full = softmax_once(ylog[i])
            order = np.argsort(-p_full)[:M_TOP]
            pm = p_full[order]
            pm = pm / pm.sum()
            Wm = W[order].astype(np.float64)
            bar = pm @ Wm
            Z = np.sqrt(pm)[:, None] * (Wm - bar[None, :])
            h = X[i].astype(np.float64)
            h_norm = np.linalg.norm(h)
            if h_norm > 0:
                h = h / h_norm
            Z = Z - np.outer(Z @ h, h)
            blocks.append(Z)
        Zs = np.concatenate(blocks, axis=0)  # (n*M, d)
        if Zs.shape[0] <= Zs.shape[1]:
            gram = (Zs @ Zs.T) / len(bidx)
        else:
            gram = (Zs.T @ Zs) / len(bidx)
        lam = np.linalg.eigvalsh(gram)[::-1]
        lam_pos = np.clip(lam, 0, None)
        r_eff = float(lam_pos.sum() ** 2 / (lam_pos ** 2).sum()) if lam_pos.sum() > 0 else 0.0
        basin_rows.append({
            "basin": b, "n": int(len(bidx)), "r_eff": r_eff,
            "rho12": float(lam[0] / (lam[0] + lam[1])) if lam[0] + lam[1] > 0 else None,
            "lambda3_over_lambda2": float(lam[2] / lam[1]) if lam[1] > 0 else None,
            "frac_top2_trace": float((lam[0] + lam[1]) / lam_pos.sum()) if lam_pos.sum() > 0 else None,
        })
    r_effs = [r["r_eff"] for r in basin_rows]
    multi_r_effs = [r["r_eff"] for r in basin_rows if r["n"] >= 2]
    return {
        "d": d,
        "basins": basin_rows,
        "n_multi_point_basins": int(len(multi_r_effs)),
        "mean_r_eff": float(np.mean(r_effs)) if r_effs else 0.0,
        "median_r_eff": float(np.median(r_effs)) if r_effs else 0.0,
        "mean_r_eff_multi_only": float(np.mean(multi_r_effs)) if multi_r_effs else None,
    }


def main() -> None:
    t0 = time.time()
    rows = {}
    rows_last_attractor = {}
    rows_voronoi_t0 = {}
    for slug, (hlast_fn, y_fn, basin_fn) in MODELS.items():
        X = np.asarray(np.load(resolve_paraphrase(hlast_fn), mmap_mode="r")[:N], dtype=np.float32)
        ylog = np.asarray(np.load(resolve_paraphrase(y_fn), mmap_mode="r")[:N], dtype=np.float32)
        W = np.load(resolve_phase2(WU[slug])).astype(np.float32)
        ids_t50 = np.load(resolve_phase2(basin_fn))[:N]
        rows[slug] = _eval_partition(X, ylog, W, ids_t50, min_basin_size=1)

        last_fn = basin_fn.replace("_T50.npy", "_last.npy")
        try:
            ids_last = np.load(resolve_phase2(last_fn))[:N]
            rows_last_attractor[slug] = _eval_partition(X, ylog, W, ids_last, min_basin_size=2)
        except FileNotFoundError:
            pass

        ids_voronoi = np.argmax(ylog, axis=1).astype(np.int64)
        rows_voronoi_t0[slug] = _eval_partition(X, ylog, W, ids_voronoi, min_basin_size=2)

        r_effs = [r["r_eff"] for r in rows[slug]["basins"]]
        vor_mean = rows_voronoi_t0[slug]["mean_r_eff"]
        last_mean = rows_last_attractor.get(slug, {}).get("mean_r_eff")
        print(
            f"{slug:16s} T50={np.mean(r_effs):.1f} (multi={rows[slug]['n_multi_point_basins']}/6) | "
            f"last_attr={last_mean if last_mean is not None else float('nan'):.1f} | "
            f"voronoi_t0={vor_mean:.1f} ({time.time()-t0:.0f}s)",
            flush=True,
        )

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_crossmodel_basin_ref.py",
        "protocol": (
            "per-basin mean pullback-Fisher Gbar via Gram/covariance eigvalsh; "
            "p = softmax(cached raw logits) once, top-64 renormalised; unit-norm tangent projector; "
            "raw W_U (verified unembedding); reports T50 (rows), last-token attractor (rows_last_attractor), "
            "and t=0 greedy Voronoi cells (rows_voronoi_t0)"
        ),
        "n_basins": N_BASINS, "n_per_basin": N_PER_BASIN, "m_top": M_TOP,
        "rows": rows,
        "rows_last_attractor": rows_last_attractor,
        "rows_voronoi_t0": rows_voronoi_t0,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "crossmodel_basin_ref.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("written", flush=True)


if __name__ == "__main__":
    main()
