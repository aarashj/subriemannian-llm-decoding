"""P04 experiment 1 v3 (C12 definitive recompute).

v1 (fisher_nullspace.json) had THREE defects:
  1. P = I - h h^T with ||h|| = d (radial amplification ~d^2) -> r_eff ~= 1.6.
  2. mrpc_y.f16 holds softmax(logits) (save_all_sources.py:50), but the script
     softmaxed it AGAIN -> p near-uniform.
  3. raw W_U without the final-RMSNorm gain g (and without checking muP).
v2 (fisher_nullspace_v2.json) fixed only (1); its r_eff=362 is dominated by
the double-softmax artifact and must not be used.

v3: p = mrpc_y.f16 directly (true probabilities, top-64 per point,
renormalised); W_eff = sqrt(d) * W_U * diag(g) / s* with the final-RMSNorm
gain g and s* calibrated against the cached true p (settles muP); unit-norm
tangent projection P = I - hh^T, ||h|| = 1.

Output: results/P04_phase2_quotient/fisher_nullspace_v3.json
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from token_topology.paths import resolve_paraphrase, resolve_phase2

OUT = ROOT / "results" / "P04_phase2_quotient"
SEED = 20261103
N = 5344
M_TOP = 64
N_SAMPLE_PER_BASIN = 200
VOCAB = 130560


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    OUT.mkdir(parents=True, exist_ok=True)
    X = np.asarray(np.load(resolve_paraphrase("mrpc_openbmb_MiniCPM5-2B_hlast.npy"), mmap_mode="r")[:N], dtype=np.float32)
    d = X.shape[-1]
    rms = np.sqrt((X * X).mean(axis=1, keepdims=True)) + 1e-12
    Xs = X / rms * np.sqrt(d)
    W = np.load(resolve_phase2("W_U_minicpm.npy")).astype(np.float32)
    # Empirical calibration 2026-11-05 (p04_unembed_calibration.py): in the pinned
    # environment (transformers 5.20.2) logits = W_U @ h_pre for ALL 12 models -
    # NO final RMSNorm, NO gain (KL 2.4e-5 vs cached true logits for MiniCPM).
    Wt = torch.from_numpy(W.astype(np.float32)).to(dev)  # raw W_U is the true unembedding
    # fresh cache (p04_extract_logits.py, 2026-11-05): RAW logits (pre softmax)
    ylog = np.load(resolve_paraphrase("mrpc_minicpm5_2b_y.npy"), mmap_mode="r")  # (N, V) f16

    def p_of_logits(logits: np.ndarray) -> np.ndarray:
        z = logits.astype(np.float32)
        z = np.exp(z - z.max())
        return z / z.sum()

    # ---- V0: validation of raw-W logits against the cached TRUE logits ----
    rng = np.random.default_rng(SEED)
    idx200 = rng.choice(N, size=200, replace=False)
    val = []
    for i in idx200[:3]:
        h_raw = X[i].astype(np.float64)  # unnormalised pre-norm state (~300 scale)
        manual = W.astype(np.float64) @ h_raw
        cached = ylog[i].astype(np.float64)
        pm = p_of_logits(manual)
        pc = p_of_logits(cached)
        kl = float((pc * np.log((pc + 1e-300) / (pm + 1e-300))).sum())
        top_agree = float(np.mean(np.argsort(-pm)[:10] == np.argsort(-pc)[:10]))
        val.append({"i": int(i), "kl_raw_w_vs_cached": kl, "top10_agree": top_agree})
        print(f"V0 point {i}: KL={kl:.2e} top10 agree={top_agree:.2f}", flush=True)

    def point_G(i: int) -> np.ndarray:
        """G(h_i) = P (W_U^T (diag p - p p^T) W_U) P, unit-norm P; p = softmax(cached raw logits) once, top-64."""
        p_full = p_of_logits(ylog[i])
        order = np.argsort(-p_full)[:M_TOP]
        pm = p_full[order].astype(np.float64)
        pm = pm / pm.sum()
        pw = torch.from_numpy(np.sqrt(pm.astype(np.float32))).to(dev)
        M = Wt[order] * pw[:, None]
        G = M.t() @ M - torch.outer(M.t() @ pw, M.t() @ pw)
        G = G.to(torch.float64)
        hh = torch.from_numpy(Xs[i]).to(dev).to(torch.float64)
        hh = hh / hh.norm()
        G1 = G - torch.outer(G @ hh, hh)
        G2 = G1 - torch.outer(hh, hh @ G1)
        return G2.cpu().numpy()

    ids = np.load(resolve_phase2("basin_ids_minicpm5_2b_T50.npy"))
    counts = np.bincount(ids)
    basins = [int(c) for c in np.argsort(-counts)[:6]]

    basins_G = {}
    for b in basins:
        bidx = np.nonzero(ids == b)[0]
        if len(bidx) > N_SAMPLE_PER_BASIN:
            rngb = np.random.default_rng(SEED + b)
            bidx = rngb.choice(bidx, size=N_SAMPLE_PER_BASIN, replace=False)
        Gsum = np.zeros((d, d), dtype=np.float64)
        for i in bidx:
            Gsum += point_G(i)
        Gm = Gsum / len(bidx)
        lam = np.linalg.eigvalsh((Gm + Gm.T) / 2)[::-1]
        lam_pos = np.clip(lam, 0, None)
        r_eff = float((lam_pos.sum() ** 2) / (lam_pos ** 2).sum()) if lam_pos.sum() > 0 else 0.0
        basins_G[b] = {"n": len(bidx), "r_eff": r_eff, "lam_top5": [float(x) for x in lam[:5]],
                       "lam_bottom5": [float(x) for x in lam[-5:]], "G": Gm}
        print(f"basin {b} (n={len(bidx)}): r_eff={r_eff:.1f}, lam1={lam[0]:.4g} ({time.time()-t0:.0f}s)", flush=True)

    Gtot = sum(basins_G[b]["G"] * basins_G[b]["n"] for b in basins)
    Gtot /= sum(basins_G[b]["n"] for b in basins)
    lam_tot = np.linalg.eigvalsh((Gtot + Gtot.T) / 2)[::-1]
    r_eff_tot = float((np.clip(lam_tot, 0, None).sum() ** 2) / (np.clip(lam_tot, 0, None) ** 2).sum())

    def mdist(a, b):
        return float(np.sqrt((a - b) @ Gtot @ (a - b)))

    within, between = [], []
    rng2 = np.random.default_rng(SEED + 99)
    for _ in range(4000):
        b = int(rng2.choice(basins))
        i, j = rng2.choice(np.nonzero(ids == b)[0], size=2, replace=False)
        within.append(mdist(Xs[i], Xs[j]))
    for _ in range(4000):
        b1, b2 = rng2.choice(basins, size=2, replace=False)
        i = rng2.choice(np.nonzero(ids == b1)[0])
        j = rng2.choice(np.nonzero(ids == b2)[0])
        between.append(mdist(Xs[i], Xs[j]))
    mahal_dom = float((np.array(within)[:, None] < np.array(between)[None, :]).mean())
    euc_dom = 0.5229

    _, V = np.linalg.eigh((Gtot + Gtot.T) / 2)
    # sanity: top eigenvector must NOT be the mean-state (radial) direction
    mean_dir = Xs.astype(np.float64).mean(axis=0)
    mean_dir = mean_dir / np.linalg.norm(mean_dir)
    cos_top_vs_mean = float(np.abs(V[:, -1] @ mean_dir))
    axes_lda = np.load(resolve_phase2("discriminant_axes_minicpm5_2b_T50.npy"))
    v_lda = axes_lda[:, 0]
    cents = np.stack([Xs[ids == b].mean(axis=0) for b in basins])
    Cc = cents - cents.mean(axis=0)
    _, _, vh = np.linalg.svd(Cc, full_matrices=False)
    v_md = vh[0]
    r_top = max(2, int(round(r_eff_tot)))

    def cos_with(axis, k):
        Hk = V[:, -k:]
        return float(np.linalg.norm(Hk.T @ axis) / (np.linalg.norm(axis) + 1e-12))

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_fisher_nullspace_v3.py",
        "protocol": "true cached p (fresh raw logits, softmax once, top-64 per point, renormalised); raw W_U (empirically verified unembedding, KL~2e-5); unit-norm tangent projection",
        "predecessors": "fisher_nullspace.json (v1: P-bug + double-softmax) and fisher_nullspace_v2.json (v2: fixed P only, still double-softmax - void)",
        "validation": val,
        "m_top": M_TOP,
        "top6_basins": {str(b): {"n": basins_G[b]["n"], "r_eff": basins_G[b]["r_eff"],
                                 "lam_top1": basins_G[b]["lam_top5"][0],
                                 "lam_last": basins_G[b]["lam_bottom5"][-1]} for b in basins},
        "global": {"r_eff": r_eff_tot, "lam_top1": float(lam_tot[0]), "lam_last": float(lam_tot[-1]), "d": d},
        "sanity": {"cos_top_eig_vs_mean_state_dir": cos_top_vs_mean, "note": "must be << 1 (P-bug would give ~1)"},
        "separation": {"mahalanobis_within_lt_between": mahal_dom,
                       "euclidean_within_lt_between_reference": euc_dom},
        "axis_angles": {
            "cos_lda_vs_active_rank2": cos_with(v_lda, 2),
            "cos_md_vs_active_rank2": cos_with(v_md, 2),
            "cos_lda_vs_active_r_top": cos_with(v_lda, r_top),
            "cos_md_vs_active_r_top": cos_with(v_md, r_top),
            "r_top": r_top,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "fisher_nullspace_v3.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("top6_basins",)}, indent=2), flush=True)
    print("written", flush=True)


if __name__ == "__main__":
    main()
