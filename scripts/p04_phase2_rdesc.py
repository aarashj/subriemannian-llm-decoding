"""P04 R-Desc candidate (round 2, refinement 1 of 2): transport-descent relation.

PREREG-P04-20261103 portfolio: c minimises the descent error
V(c) = sum_e ||P^T (R_hat_e x_i - x_j)||^2 / sum_e ||P^T (x_i - x_j)||^2
over orthonormal P in R^{2048 x k}; solution = k smallest generalised
eigenvectors of (C_Trans, C_Id) with
  C_Trans = sum_e (R_hat_e x_i - x_j)(R_hat_e x_i - x_j)^T
  C_Id    = sum_e (x_i - x_j)(x_i - x_j)^T
R_hat_e = B_i R_e B_i^T + (I - B_i B_i^T)  (Sevetlidis full-space transport;
B_i = top-16 PCA frames of node neighbourhoods, R_e = SO(16) Procrustes,
ONE global ZCA).

Falsification core: the LLM transport has well-defined invariant directions
iff lambda_min(real) << lambda_min(shuffled transports). If the spectrum is
indistinguishable from shuffled transport, R-Desc carries no content
(R-Desc falsified as defining relation).

After the spectrum: c = U_k (k smallest eigenvectors, k from the spectral
gap rule), collapse-first, VR at the label-free threshold (H1/H2 report).

Hardware: frames/transports on both GPUs (as in p04_phase2_holonomy.py);
C_Trans/C_Id chunked matmuls on GPU; shuffle draws on GPU.

Outputs: results/P04_phase2_quotient/rdesc.json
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
KNN_K = 15
Q = 16
N_SHUFFLE = 10
K_MAX = 100


def build_knn(pts: np.ndarray, k: int) -> list[tuple[int, int]]:
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    neigh = np.argpartition(d, k, axis=1)[:, :k]
    edges = set()
    for i in range(len(pts)):
        for j in neigh[i]:
            edges.add((min(int(i), int(j)), max(int(i), int(j))))
    return sorted(edges)


def main() -> None:
    t0 = time.time()
    devs = [torch.device("cuda:0"), torch.device("cuda:1")]
    c_points = np.load(OUT / "c_points.npy")
    n = len(c_points)
    Xc = np.load(BASE / "mrpc_hlast.npy", mmap_mode="r").astype(np.float64)
    Xc = np.asarray(Xc) - Xc.mean(axis=0)
    cov = (Xc.T @ Xc) / n
    w, V = np.linalg.eigh(cov)
    zca = V @ np.diag(1.0 / np.sqrt(w + 1e-6)) @ V.T
    Z = (Xc @ zca).astype(np.float32)
    del Xc, cov, w, V

    edges = build_knn(c_points, KNN_K)
    adj = {i: [] for i in range(n)}
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)

    # frames B_i (n, 2048, 16) on both GPUs (as in holonomy)
    # ROUND-2 OPTION (GATE-08): evaluate the transport on the UNIT SHELL
    # (scale-gauge removed; P04-E-C8) - RMS-normalise Z per row.
    rms = np.sqrt((Z * Z).mean(axis=1, keepdims=True)) + 1e-12
    Z = Z / rms * np.sqrt(Z.shape[-1])
    neigh_arrays = []
    for i in range(n):
        nb = [i] + adj[i]
        nb = nb[:16] if len(nb) > 16 else nb
        xi = Z[nb] - Z[nb].mean(axis=0)
        if len(nb) < 16:
            xi = np.pad(xi, ((0, 16 - len(nb)), (0, 0)))
        neigh_arrays.append(xi)
    Xb = torch.from_numpy(np.stack(neigh_arrays))
    del neigh_arrays
    half = n // 2
    frames = torch.zeros((n, 2048, Q), dtype=torch.float32)
    for dev, sl in ((devs[0], slice(0, half)), (devs[1], slice(half, n))):
        with torch.no_grad():
            _, _, vh = torch.linalg.svd(Xb[sl].to(dev), full_matrices=False)
        frames[sl] = vh[:, :Q].transpose(1, 2).cpu()
    del Xb

    a_idx = np.array([e[0] for e in edges] + [e[1] for e in edges], dtype=np.int64)
    b_idx = np.array([e[1] for e in edges] + [e[0] for e in edges], dtype=np.int64)
    Fa = frames[a_idx]
    Fb = frames[b_idx]
    Rs = torch.zeros((len(a_idx), Q, Q), dtype=torch.float32)
    half_e = len(a_idx) // 2
    for dev, sl in ((devs[0], slice(0, half_e)), (devs[1], slice(half_e, None))):
        with torch.no_grad():
            x = Fa[sl].to(dev)
            y = Fb[sl].to(dev)
            m = y.transpose(1, 2) @ x
            u, s, vh = torch.linalg.svd(m, full_matrices=False)
            r = u @ vh
            det = torch.linalg.det(r)
            fix = (det < 0).nonzero(as_tuple=False).flatten()
            if len(fix):
                uf = u[fix]
                uf[:, :, -1] = -uf[:, :, -1]
                r[fix] = uf @ vh[fix]
            Rs[sl] = r.cpu()
    del Fa, Fb
    print(f"frames+transports done ({time.time()-t0:.1f}s)")

    Zt = torch.from_numpy(Z)
    Zt_edges_a = Zt[a_idx]  # (2E, 2048)
    Ba = frames[a_idx]  # (2E, 2048, Q)
    Baa = frames[a_idx]
    Bb = frames[b_idx]

    def transport_residuals(Rs_cur: torch.Tensor) -> torch.Tensor:
        """R_hat_e x_i - x_j for all directed edges, chunked on GPU."""
        out = []
        for c0 in range(0, len(a_idx), 4096):
            sl = slice(c0, c0 + 4096)
            xi = Zt_edges_a[sl].to(devs[0])  # (m, 2048)
            B = Ba[sl].to(devs[0])  # (m, 2048, Q)
            r = Rs_cur[sl].to(devs[0])  # (m, Q, Q)
            proj = torch.einsum("ndq,nd->nq", B, xi)  # B^T x_i (m, Q)
            rot = torch.einsum("nqr,nr->nq", r, proj)  # R B^T x_i
            lift = torch.einsum("ndq,nq->nd", B, rot)  # B R B^T x_i
            resid = xi - torch.einsum("ndq,nq->nd", B, proj)  # x_i - B B^T x_i
            transported = lift + resid  # R_hat x_i
            out.append((transported - Zt[b_idx[sl]].to(devs[0])).cpu())
        return torch.cat(out)  # (2E, 2048)

    def cov_accum(diff: torch.Tensor) -> torch.Tensor:
        """sum_e diff diff^T (2048x2048), chunked."""
        C = torch.zeros((2048, 2048), dtype=torch.float64, device=devs[0])
        for c0 in range(0, diff.shape[0], 4096):
            d = diff[c0 : c0 + 4096].double().to(devs[0])
            C += d.T @ d
        return C.cpu()

    diff_real = transport_residuals(Rs)
    C_trans = cov_accum(diff_real)
    diff_id = (Zt_edges_a - Zt[b_idx]).cpu()
    C_id = cov_accum(diff_id)
    C_id_reg = C_id + 1e-9 * torch.eye(2048, dtype=torch.float64)
    print(f"C_trans/C_id built ({time.time()-t0:.1f}s)")

    from scipy.linalg import eigh as sp_eigh

    Ctr = C_trans.numpy()
    Cid = C_id_reg.numpy()
    lam_real, U_real = sp_eigh(Ctr, Cid, subset_by_index=[0, K_MAX - 1])
    print(f"real spectrum: lam1={lam_real[0]:.6g}, lam10={lam_real[9]:.6g}, lam100={lam_real[-1]:.6g}")

    # shuffle-transport null: permute the R matrices across edges
    rng = np.random.default_rng(SEED + 2)
    lam_shuf = []
    keys = np.arange(len(a_idx))
    for b in range(N_SHUFFLE):
        perm = rng.permutation(len(keys))
        Rs_shuf = Rs[perm]
        diff_shuf = transport_residuals(Rs_shuf)
        C_shuf = cov_accum(diff_shuf)
        lam_s, _ = sp_eigh(C_shuf.numpy(), Cid, subset_by_index=[0, K_MAX - 1])
        lam_shuf.append(float(lam_s[0]))
        print(f"shuffle {b + 1}/{N_SHUFFLE}: lam1={lam_s[0]:.6g} ({time.time()-t0:.1f}s)")
    lam_shuf = np.array(lam_shuf)
    falsified = not (float(lam_real[0]) < float(np.quantile(lam_shuf, 0.05)))
    print(f"shuffle lam1: mean={lam_shuf.mean():.6g} q05={np.quantile(lam_shuf, 0.05):.6g}; "
          f"real lam1={lam_real[0]:.6g} -> R-Desc invariant directions: {'NOT DETECTED (falsified)' if falsified else 'DETECTED'}")

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_phase2_rdesc.py",
        "prereg": "PREREG-P04-20261103 portfolio (R-Desc)",
        "settings": {"knn_k": KNN_K, "q": Q, "n_shuffle": N_SHUFFLE, "k_max": K_MAX, "seed": SEED},
        "n_edges_directed": int(len(a_idx)),
        "spectrum": {
            "real_lam1": float(lam_real[0]),
            "real_lam10": float(lam_real[9]),
            "real_lam100": float(lam_real[-1]),
            "shuffle_lam1_mean": float(lam_shuf.mean()),
            "shuffle_lam1_q05": float(np.quantile(lam_shuf, 0.05)),
            "shuffle_lam1_min": float(lam_shuf.min()),
            "r_desc_invariant_directions_detected": not falsified,
        },
        "status": (
            "exploratory (round 2 candidate test); one model (MiniCPM5-2B); human labels unused; "
            "falsification criterion = real lam1 below the 5th percentile of shuffled-transport lam1"
        ),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "rdesc.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"written: {OUT / 'rdesc.json'} ({result['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
