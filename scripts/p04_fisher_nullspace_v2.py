"""P04 experiment 1 v2 (C12 recompute): per-basin pullback-Fisher spectrum
with the CORRECT unit-norm tangent projection.

v1 (p04_fisher_nullspace.py, committed, result fisher_nullspace.json) used
P = I - h h^T with ||h||^2 = d (RMS-shell norm): NOT a projection onto h^perp
- it amplifies the radial direction by (1-d) twice (~d^2), so the basin-mean
G was dominated by the mean-state direction and all v1 numbers (r_eff 1.6,
cos LDA 0.0007, cos MD 0.24, Mahalanobis 0.496) are artifacts. See deviation
P04-D-0xx.

v2: identical pipeline, but P = I - hh^T with ||h|| = 1 (unit tangent
projection). Output: results/P04_phase2_quotient/fisher_nullspace_v2.json.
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
K_TOP = 3000
N_SAMPLE_PER_BASIN = 200
VOCAB = 130560


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    X = np.asarray(np.load(BASE / "mrpc_openbmb_MiniCPM5-2B_hlast.npy", mmap_mode="r")[:N], dtype=np.float32)
    d = X.shape[-1]
    rms = np.sqrt((X * X).mean(axis=1, keepdims=True)) + 1e-12
    Xs = X / rms * np.sqrt(d)
    W = np.load(OUT / "W_U_minicpm.npy").astype(np.float32)  # (V, d)
    Wt = torch.from_numpy(W).to(dev)

    y = np.memmap(BASE / "mrpc_y.f16", dtype=np.float16, mode="r", shape=(N, VOCAB))
    acc = np.zeros(VOCAB, dtype=np.float64)
    for i in range(0, N, 256):
        b = np.exp(y[i : i + 256].astype(np.float32) - y[i : i + 256].max(axis=1, keepdims=True))
        b /= b.sum(axis=1, keepdims=True)
        acc += b.sum(axis=0)
    top = np.argsort(-acc)[:K_TOP]

    ids = np.load(OUT / "basin_ids_minicpm5_2b_T50.npy")
    counts = np.bincount(ids)
    basins = [int(c) for c in np.argsort(-counts)[:6]]  # top-6 basins (incl. giant)

    def basin_G(basin: int) -> tuple[np.ndarray, np.ndarray]:
        idx = np.nonzero(ids == basin)[0]
        if len(idx) > N_SAMPLE_PER_BASIN:
            rng = np.random.default_rng(SEED + basin)
            idx = rng.choice(idx, size=N_SAMPLE_PER_BASIN, replace=False)
        Gsum = np.zeros((d, d), dtype=np.float64)
        for i in idx:
            block = np.exp(y[i : i + 1].astype(np.float32) - y[i].max()).flatten()
            block /= block.sum()
            p = block[top]
            pw = torch.from_numpy(np.sqrt(p.astype(np.float32))).to(dev)  # (K,)
            M = Wt[top] * pw[:, None]  # (K, d)
            hh = torch.from_numpy(Xs[i]).to(dev)
            G = M.t() @ M - torch.outer(M.t() @ pw, M.t() @ pw)
            G = G.to(torch.float64)
            # v2 fix: UNIT-norm tangent projection P = I - hh^T with ||h|| = 1
            hh64 = hh.to(torch.float64)
            hh64 = hh64 / hh64.norm()
            G1 = G - torch.outer(G @ hh64, hh64)
            G2 = G1 - torch.outer(hh64, hh64 @ G1)
            Gsum += G2.cpu().numpy()
        Gmean = Gsum / len(idx)
        return Gmean, Xs[idx]

    basins_G = {}
    for b in basins:
        Gm, Xb = basin_G(b)
        lam = np.linalg.eigvalsh((Gm + Gm.T) / 2)[::-1]
        lam_pos = np.clip(lam, 0, None)
        r_eff = float((lam_pos.sum() ** 2) / (lam_pos ** 2).sum()) if lam_pos.sum() > 0 else 0.0
        basins_G[b] = {"n": len(Xb), "r_eff": r_eff, "lam_top5": [float(x) for x in lam[:5]],
                       "lam_bottom5": [float(x) for x in lam[-5:]], "G": Gm}
        print(f"basin {b} (n={len(Xb)}): r_eff={r_eff:.1f}, lam1={lam[0]:.4g}, lam_last={lam[-1]:.4g} ({time.time()-t0:.0f}s)", flush=True)

    Gtot = sum(basins_G[b]["G"] * basins_G[b]["n"] for b in basins)
    ntot = sum(basins_G[b]["n"] for b in basins)
    Gtot /= ntot
    lam_tot = np.linalg.eigvalsh((Gtot + Gtot.T) / 2)[::-1]
    r_eff_tot = float((np.clip(lam_tot, 0, None).sum() ** 2) / (np.clip(lam_tot, 0, None) ** 2).sum())

    def mdist(a, b):
        delta = a - b
        return float(np.sqrt(delta @ Gtot @ delta))

    within, between = [], []
    rng = np.random.default_rng(SEED + 99)
    for _ in range(4000):
        b = int(rng.choice(basins))
        i, j = rng.choice(np.nonzero(ids == b)[0], size=2, replace=False)
        within.append(mdist(Xs[i], Xs[j]))
    for _ in range(4000):
        b1, b2 = rng.choice(basins, size=2, replace=False)
        i = rng.choice(np.nonzero(ids == b1)[0])
        j = rng.choice(np.nonzero(ids == b2)[0])
        between.append(mdist(Xs[i], Xs[j]))
    within = np.array(within)
    between = np.array(between)
    mahal_dom = float((within[:, None] < between[None, :]).mean())
    euc_dom = 0.5229  # P04-E-C9 reference

    # angles vs active subspace: BOTH rank-2 (Argon H2) and rank-r_top (v1 convention)
    _, V = np.linalg.eigh((Gtot + Gtot.T) / 2)
    axes_lda = np.load(OUT / "discriminant_axes_minicpm5_2b_T50.npy")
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
        "script": "scripts/p04_fisher_nullspace_v2.py",
        "projector": "P = I - hh^T with ||h|| = 1 (unit tangent projection; v2 fix of the P-bug in v1)",
        "predecessor": "fisher_nullspace.json (v1, P-bug contaminated - kept as evidence)",
        "hypothesis": "Argon/FishBack diagnosis: Euclidean within/between dominated by the behavioural nullspace",
        "top6_basins": {str(b): {"n": basins_G[b]["n"], "r_eff": basins_G[b]["r_eff"],
                                 "lam_top1": basins_G[b]["lam_top5"][0],
                                 "lam_last": basins_G[b]["lam_bottom5"][-1]} for b in basins},
        "global": {"r_eff": r_eff_tot, "lam_top1": float(lam_tot[0]), "lam_last": float(lam_tot[-1]),
                   "d": d},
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
    (OUT / "fisher_nullspace_v2.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("top6_basins",)}, indent=2), flush=True)
    print("written", flush=True)


if __name__ == "__main__":
    main()
