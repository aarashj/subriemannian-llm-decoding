"""P04 B1: connection Laplacian of the H2 bundle over the 5344 states (Argon spec).

Frames V_i (rank-2, corrected pipeline); k-NN graph over d_FR with k=22 (sweep 16/22/32),
sigma = median of k-th-neighbour distances; weights exp(-d^2/sigma^2); O(2) transport
Q_ij = Polar(V_i^T V_j - (V_i^T h_j)(h_i^T V_j)/(1+h_i.h_j)) (tangential parallel transport
on S^{d-1}, Argon B1.4); L_conn (2n x 2n sparse); smallest eigenvalues of D^{-1/2} L D^{-1/2};
Haar-O(2) shuffle null; triangle holonomy curvature Phi_tri = 1/2 ||I - Q_ij Q_jk Q_ki||_F^2.

Decision (Argon B1): involutive bundle -> mu1,mu2 ~ 1e-4..1e-3; frustrated bundle ->
mu1 ~ 0.08-0.25 (our tau_rel = 0.55); Haar null at k=22 -> mu1_null ~ 0.58.

Output: results/P04_phase2_quotient/connection_laplacian.json
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "results" / "paraphrase_classes"
OUT = ROOT / "results" / "P04_phase2_quotient"
SEED = 20261103
N = 5344
M_TOP = 64
K_SWEEP = [16, 22, 32]
N_NULL = 20
N_TRI = 5000


def softmax_once(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z = np.exp(z - z.max())
    return z / z.sum()


def build_frames() -> np.ndarray:
    """V: (N, d, 2) orthonormal frames of H2 at every cached state."""
    X = np.asarray(np.load(BASE / "mrpc_openbmb_MiniCPM5-2B_hlast.npy", mmap_mode="r")[:N], dtype=np.float32)
    ylog = np.load(BASE / "mrpc_minicpm5_2b_y.npy", mmap_mode="r")
    W = np.load(OUT / "W_U_minicpm.npy").astype(np.float32)
    d = X.shape[-1]
    V = np.zeros((N, d, 2), dtype=np.float32)
    for i in range(N):
        p_full = softmax_once(ylog[i])
        order = np.argsort(-p_full)[:M_TOP]
        pm = p_full[order]
        pm = pm / pm.sum()
        Wm = W[order].astype(np.float64)
        bar = pm @ Wm
        Z = np.sqrt(pm)[:, None] * (Wm - bar[None, :])
        h = X[i].astype(np.float64)
        h = h / np.linalg.norm(h)
        Z = Z - np.outer(Z @ h, h)
        _, _, Vt = np.linalg.svd(Z, full_matrices=False)
        V[i] = Vt[:2].T.astype(np.float32)
        if (i + 1) % 1000 == 0:
            print(f"  frames {i + 1}/{N}", flush=True)
    return V, X.astype(np.float32)


def polar2(M: np.ndarray) -> np.ndarray:
    U, _, Wt = np.linalg.svd(M)
    return U @ Wt


def connection_mu1(D_fr: np.ndarray, V: np.ndarray, X: np.ndarray, k: int, seed: int | None,
                   null_haar: bool = False) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed if seed is not None else 0)
    n, d = X.shape
    # k-th neighbour distances + symmetrised kNN
    kth = np.empty(n)
    for i in range(n):
        kth[i] = np.partition(D_fr[i], k)[k]
    sigma = float(np.median(kth))
    edges = set()
    for i in range(n):
        nn = np.argpartition(D_fr[i], k)[:k]
        for j in nn:
            if j != i:
                edges.add((min(i, int(j)), max(i, int(j))))
    edges = sorted(edges)
    rows, cols, vals = [], [], []
    deg = np.zeros(n)
    hhat = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    for (i, j) in edges:
        w = float(np.exp(-(D_fr[i, j] ** 2) / sigma ** 2))
        # tangential parallel transport on S^{d-1} (Argon B1.3/B1.4)
        M = V[i].T @ V[j] - np.outer(V[i].T @ hhat[j], hhat[i] @ V[j]) / (1.0 + float(hhat[i] @ hhat[j]))
        Q = polar2(M)
        if null_haar:
            theta = rng.uniform(0, 2 * np.pi)
            R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
            if rng.random() < 0.5:
                R[1] *= -1.0  # det = -1 half of the time
            Q = R
        for a in range(2):
            for b in range(2):
                rows.append(2 * i + a)
                cols.append(2 * j + b)
                vals.append(-w * Q[a, b])
                rows.append(2 * j + a)
                cols.append(2 * i + b)
                vals.append(-w * Q[b, a])
        deg[i] += w
        deg[j] += w
    # diagonal blocks + symmetrised Laplacian
    L = sp.coo_matrix((np.array(vals), (np.array(rows), np.array(cols))), shape=(2 * n, 2 * n)).tocsr()
    dg = np.repeat(deg, 2)
    L = L + sp.diags(dg)
    Dinv_sqrt = sp.diags(1.0 / np.sqrt(dg))
    Lsym = Dinv_sqrt @ L @ Dinv_sqrt
    evals = spla.eigsh(Lsym, k=3, which="SM", return_eigenvectors=False)
    evals = np.sort(evals)
    return float(evals[0]), float(evals[1]), float(evals[2])


def main() -> None:
    t0 = time.time()
    V, X = build_frames()
    D_fr = np.load(OUT / "fisher_d_minicpm5_2b.npy").astype(np.float32)
    print(f"frames + D_fr ready ({time.time()-t0:.0f}s)", flush=True)

    real = {}
    for k in K_SWEEP:
        mu1, mu2, mu3 = connection_mu1(D_fr, V, X, k, seed=SEED)
        real[k] = {"mu1": mu1, "mu2": mu2, "mu3": mu3, "gap_mu3_mu2": mu3 / max(mu2, 1e-12)}
        print(f"k={k}: mu1={mu1:.4f} mu2={mu2:.4f} mu3={mu3:.4f} ({time.time()-t0:.0f}s)", flush=True)

    nulls = []
    for b in range(N_NULL):
        mu1n, mu2n, _ = connection_mu1(D_fr, V, X, 22, seed=SEED + 1000 + b, null_haar=True)
        nulls.append((mu1n, mu2n))
        print(f"  null {b + 1}/{N_NULL}: mu1={mu1n:.4f} ({time.time()-t0:.0f}s)", flush=True)
    nulls = np.array(nulls)

    # triangle holonomy curvature on the k=22 graph (sampled triangles via common neighbours)
    rng = np.random.default_rng(SEED)
    k = 22
    kth = np.empty(N)
    for i in range(N):
        kth[i] = np.partition(D_fr[i], k)[k]
    sigma = float(np.median(kth))
    nbrs = [np.argpartition(D_fr[i], k)[:k] for i in range(N)]
    hhat = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)

    def Q_of(i: int, j: int) -> np.ndarray:
        M = V[i].T @ V[j] - np.outer(V[i].T @ hhat[j], hhat[i] @ V[j]) / (1.0 + float(hhat[i] @ hhat[j]))
        return polar2(M)

    tris = []
    for _ in range(N_TRI):
        i = int(rng.integers(N))
        cands = [int(c) for c in nbrs[i]]
        j = int(rng.choice(cands))
        cands_k = [int(c) for c in nbrs[j]]
        common = [c for c in cands_k if c in cands and c != i]
        if not common:
            continue
        kk = int(rng.choice(common))
        Qprod = Q_of(i, j) @ Q_of(j, kk) @ Q_of(kk, i)
        tris.append(0.5 * float(np.linalg.norm(np.eye(2) - Qprod, "fro") ** 2))
    tris = np.array(tris)

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_connection_laplacian.py",
        "spec": "Argon B1: k-NN over d_FR, sigma = median r_k, tangential transport (B1.4), Polar O(2), D^{-1/2} L_conn D^{-1/2}, smallest eigenvalues",
        "n": N, "k_sweep": K_SWEEP,
        "real": real,
        "null_haar_k22": {"mu1_mean": float(nulls[:, 0].mean()), "mu1_p05": float(np.quantile(nulls[:, 0], 0.05)),
                          "mu1_p95": float(np.quantile(nulls[:, 0], 0.95)),
                          "mu2_mean": float(nulls[:, 1].mean()), "n": int(len(nulls))},
        "triangle_holonomy_curvature": {"mean": float(tris.mean()), "median": float(np.median(tris)),
                                        "n_triangles": int(len(tris))},
        "decision": "involutive: mu1~1e-4..1e-3; frustrated (tau_rel=0.55): mu1~0.08-0.25; Haar null ~0.58; 0 < mu1 << null => no smooth foliation + coherent local holonomy",
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "connection_laplacian.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    print("written", flush=True)


if __name__ == "__main__":
    main()
