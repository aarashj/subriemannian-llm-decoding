"""P04 novel method: LABEL-FREE semantic axes from the LLM's own decoding
basins (round 2, main candidate).

Pipeline per model (NO human labels anywhere in the construction):
  1. basin IDs from greedy decoding (results/P04_phase2_quotient/
     basin_ids_<slug>_{T50,last}.npy) = the model's OWN classes
  2. hlast -> shell (RMS-normalised, GATE-08 test 1)
  3. generalized discriminant between basin classes:
     maximise between/within via the generalised eigenproblem
     S_b v = lam S_w v (top directions = label-free semantic axes);
     regularisation on S_w; only basins with >= 2 members used
  4. evaluate: dominance on the top-k discriminant projection vs
     (a) the shell baseline (universal weak signal) and
     (b) random k-dim directions (matched spectra)

Output: results/P04_phase2_quotient/discriminant_<slug>.json

Usage:  .venv\\Scripts\\python.exe scripts/p04_semantic_discriminant.py --slug <slug> --hlast <file> [--k 4]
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
N_RAND = 100_000
K_DEFAULT = 4


def dominance_from_dmat_blocks(X: np.ndarray, ph: np.ndarray, pr: np.ndarray) -> float:
    def pd_(pairs):
        return np.linalg.norm(
            np.asarray(X[pairs[:, 0]], dtype=np.float32) - np.asarray(X[pairs[:, 1]], dtype=np.float32),
            axis=1,
        )

    dh = pd_(ph)
    dt = 0
    for c in range(0, len(pr), 10_000):
        dr = pd_(pr[c : c + 10_000])
        for r0 in range(0, len(dh), 2000):
            dt += int((dh[r0 : r0 + 2000, None] < dr[None, :]).sum())
    return float(dt / (len(pr) * len(ph)))


def _fit_shrunk_subspace_lda(Xv: np.ndarray, ids_v: np.ndarray, k_out: int, shrink: float = 0.05) -> tuple[np.ndarray, np.ndarray, int]:
    """Fit regularized Fisher LDA inside a non-degenerate PCA subspace (prevents rank-deficient blow-up).

    Returns (V_orth (d, k_out), lam_top (k_out,), pca_dim).
    """
    from scipy.linalg import eigh as sp_eigh

    uniq_c, inv_c = np.unique(ids_v, return_inverse=True)
    n_pts = len(Xv)
    n_cls = len(uniq_c)
    mu = Xv.mean(axis=0, keepdims=True)
    Xc = (Xv - mu).astype(np.float64)
    # Truncate PCA subspace well below rank(Sw) <= n_pts - n_cls to avoid Sw nullspace blow-up
    max_pca = max(k_out + 4, min(128, (n_pts - n_cls) // 4, Xv.shape[1]))
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    P_pca = Vt[:max_pca].T  # (d, r)
    Z = Xc @ P_pca  # (n_pts, r)

    r = Z.shape[1]
    Sb = np.zeros((r, r), dtype=np.float64)
    Sw = np.zeros((r, r), dtype=np.float64)
    for ci in range(n_cls):
        members = Z[inv_c == ci]
        mc = members.mean(axis=0)
        Sb += len(members) * np.outer(mc, mc)
        dev = members - mc
        Sw += dev.T @ dev
    tr_scale = float(np.trace(Sw)) / max(r, 1)
    Sw_reg = (1.0 - shrink) * Sw + shrink * tr_scale * np.eye(r)
    lam, W_r = sp_eigh(Sb, Sw_reg)
    order = np.argsort(-lam)
    top_r = W_r[:, order[:k_out]]
    Q_r, _ = np.linalg.qr(top_r)  # Orthonormalize axes before Euclidean dominance evaluation
    top = P_pca @ Q_r
    return top, lam[order[:k_out]], r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--hlast", required=True)
    ap.add_argument("--k", type=int, default=K_DEFAULT)
    args = ap.parse_args()
    t0 = time.time()

    X = np.asarray(np.load(resolve_paraphrase(args.hlast), mmap_mode="r")[:N], dtype=np.float32)
    d = X.shape[-1]
    rms = np.sqrt((X * X).mean(axis=1, keepdims=True)) + 1e-12
    Xs = X / rms * np.sqrt(d)  # shell
    del X

    rng = np.random.default_rng(SEED)
    pr = rng.integers(0, N, size=(N_RAND, 2))
    pr = pr[pr[:, 0] != pr[:, 1]]
    texts = json.loads(resolve_paraphrase("mrpc_texts.json").read_text(encoding="utf-8"))
    ph = np.array([(int(i), int(j)) for i, j in texts["pairs"] if int(i) < N and int(j) < N], dtype=np.int64)

    # Disjoint sentence split for out-of-sample evaluation (no leakage across human pairs sharing sentences)
    train_mask_all = np.arange(N) < (N // 2)
    test_mask_all = ~train_mask_all
    ph_test = ph[(ph[:, 0] >= N // 2) & (ph[:, 1] >= N // 2)] - (N // 2)
    rng_te = np.random.default_rng(SEED + 11)
    pr_test = rng_te.integers(0, N - N // 2, size=(50_000, 2))
    pr_test = pr_test[pr_test[:, 0] != pr_test[:, 1]]
    X_test = Xs[test_mask_all]
    dom_shell_full = dominance_from_dmat_blocks(Xs, ph, pr)
    dom_shell_test = dominance_from_dmat_blocks(X_test, ph_test, pr_test)

    result = {
        "slug": args.slug,
        "k": args.k,
        "fix_note": "C10 resolved: PCA-subspace + Ledoit-Wolf-style shrinkage (alpha=0.05) + QR orthonormal axes + 50/50 out-of-sample evaluation",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    for basin_name in ("T50", "last"):
        idfile = resolve_phase2(f"basin_ids_{args.slug}_{basin_name}.npy")
        if not idfile.exists():
            idfile = resolve_phase2(f"basin_ids_{basin_name}.npy")
        if not idfile.exists():
            result[basin_name] = {"status": "IDS_MISSING"}
            continue
        ids = np.load(idfile)
        counts = np.bincount(ids)
        valid = np.nonzero(counts >= 2)[0]
        mask = np.isin(ids, valid)
        ids_v = ids[mask]
        Xv = Xs[mask]

        top_full, lam_top, pca_dim = _fit_shrunk_subspace_lda(Xv, ids_v, args.k)
        proj_full = (Xs @ top_full).astype(np.float32)
        dom_proj = dominance_from_dmat_blocks(proj_full, ph, pr)

        # Out-of-sample fit strictly on train half (< N//2) and evaluation strictly on test half (>= N//2)
        ids_tr_all = ids[train_mask_all]
        c_tr = np.bincount(ids_tr_all)
        v_tr = np.nonzero(c_tr >= 2)[0]
        m_tr = np.isin(ids_tr_all, v_tr)
        top_cv, _, pca_dim_cv = _fit_shrunk_subspace_lda(Xs[train_mask_all][m_tr], ids_tr_all[m_tr], args.k)
        dom_proj_oos = dominance_from_dmat_blocks((X_test @ top_cv).astype(np.float32), ph_test, pr_test)

        # random directions (matched spectra): k random orthonormal dirs
        dom_rand, dom_rand_oos = [], []
        for _ in range(5):
            Q = rng.normal(size=(d, args.k)).astype(np.float32)
            Q, _ = np.linalg.qr(Q)
            dom_rand.append(dominance_from_dmat_blocks((Xs @ Q).astype(np.float32), ph, pr))
            dom_rand_oos.append(dominance_from_dmat_blocks((X_test @ Q).astype(np.float32), ph_test, pr_test))

        result[basin_name] = {
            "n_basins_used": int(len(valid)),
            "n_points_used": int(len(ids_v)),
            "pca_subspace_dim": int(pca_dim),
            "pca_subspace_dim_oos": int(pca_dim_cv),
            "top_eigenvalues": [float(x) for x in lam_top],
            "eigenvalue_ratio_top1": float(lam_top[0] / (lam_top[-1] + 1e-30)),
            "dominance_shell": dom_shell_full,
            "dominance_projection": dom_proj,
            "dominance_random_dirs_mean": float(np.mean(dom_rand)),
            "delta_projection_vs_shell": dom_proj - dom_shell_full,
            "delta_projection_vs_random": dom_proj - float(np.mean(dom_rand)),
            "oos_test_dominance_shell": dom_shell_test,
            "oos_test_dominance_projection": dom_proj_oos,
            "oos_test_dominance_random_dirs_mean": float(np.mean(dom_rand_oos)),
            "oos_delta_projection_vs_random": dom_proj_oos - float(np.mean(dom_rand_oos)),
            "n_human_pairs_test": int(len(ph_test)),
        }
        print(f"{args.slug}/{basin_name}: shell={dom_shell_full:.3f} proj={dom_proj:.3f} oos={dom_proj_oos:.3f} "
              f"rand={np.mean(dom_rand):.3f} oos_rand={np.mean(dom_rand_oos):.3f} "
              f"(pca_r={pca_dim}, lam1={lam_top[0]:.3f})", flush=True)
        np.save(OUT / f"discriminant_axes_{args.slug}_{basin_name}.npy", top_full.astype(np.float32))

    result["elapsed_sec"] = round(time.time() - t0, 1)
    (OUT / f"discriminant_{args.slug}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("written", flush=True)


if __name__ == "__main__":
    main()
