"""Spectral and Cheeger-bottleneck audit utilities for P04 connection Laplacians.

Verifies the bottleneck phenomenon formalized in formal/P04_SubRiemannian.lean (P04-L19g):
a low-conductance bottleneck in the scalar weighted kNN graph upper-bounds both the true
O(2) connection Laplacian gap mu_1 and its Haar-random null mu_1^null, driving both -> 0
when outlier pockets or sparse bridges are present.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components


def polar2(M: np.ndarray) -> np.ndarray:
    """Project a 2x2 matrix onto its closest orthogonal matrix in O(2)."""
    U, _, Wt = np.linalg.svd(M)
    return U @ Wt


def build_scalar_and_connection(
    n_nodes: int,
    edges: list[tuple[int, int]] | np.ndarray,
    D_fr: np.ndarray,
    U_basis: np.ndarray,
    hhat: np.ndarray,
    sigma: float,
    *,
    null_haar: bool = False,
    seed: int = 0,
    reweight_mutual: bool = False,
    knn_adj: list[set[int]] | None = None,
) -> tuple[sp.csc_matrix, sp.csc_matrix, sp.csr_matrix, np.ndarray]:
    """Assemble symmetric normalized scalar & connection Laplacians.

    Uses the exact sphere parallel-transport formula from p04_connection_laplacian_dense.py:
        M_ij = V_i^T V_j - (V_i^T h_j)(h_i^T V_j) / (1 + h_i . h_j),  Q_ij = polar2(M_ij).
    Returns (L_scalar_norm_csc, L_conn_norm_csc, W_scalar_csr, weights).
    """
    edge_arr = np.asarray(edges, dtype=np.int64)
    if reweight_mutual and knn_adj is not None and len(edge_arr):
        keep = [idx for idx, (i, j) in enumerate(edge_arr) if (int(j) in knn_adj[int(i)] and int(i) in knn_adj[int(j)])]
        edge_arr = edge_arr[keep] if keep else np.zeros((0, 2), dtype=np.int64)

    n_edges = len(edge_arr)
    if n_edges == 0:
        empty = sp.csc_matrix((n_nodes, n_nodes), dtype=np.float64)
        empty2 = sp.csc_matrix((2 * n_nodes, 2 * n_nodes), dtype=np.float64)
        return empty, empty2, sp.csr_matrix((n_nodes, n_nodes), dtype=np.float64), np.zeros(0, dtype=np.float64)

    u = edge_arr[:, 0]
    v = edge_arr[:, 1]
    d2 = (D_fr[u, v].astype(np.float64)) ** 2
    w = np.exp(-d2 / max(float(sigma) ** 2, 1e-24))

    # Scalar weight matrix W_s and weighted degree d_s
    s_rows = np.concatenate([u, v])
    s_cols = np.concatenate([v, u])
    s_vals = np.concatenate([w, w])
    W_s = sp.csr_matrix((s_vals, (s_rows, s_cols)), shape=(n_nodes, n_nodes), dtype=np.float64)
    deg_s = np.asarray(W_s.sum(axis=1)).ravel()
    inv_sqrt_s = 1.0 / np.sqrt(np.maximum(deg_s, 1e-12))
    Dinv_s = sp.diags(inv_sqrt_s)
    L_s_unnorm = sp.diags(deg_s) - W_s
    L_s_norm = Dinv_s @ L_s_unnorm @ Dinv_s
    L_s_norm = (0.5 * (L_s_norm + L_s_norm.T)).tocsc()

    # Connection Laplacian (2N x 2N)
    rng = np.random.default_rng(seed) if null_haar else None
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    deg2 = np.zeros(2 * n_nodes, dtype=np.float64)
    V64 = U_basis.astype(np.float64)
    H64 = hhat.astype(np.float64)

    for e_idx in range(n_edges):
        i = int(u[e_idx])
        j = int(v[e_idx])
        we = float(w[e_idx])
        deg2[2 * i] += we
        deg2[2 * i + 1] += we
        deg2[2 * j] += we
        deg2[2 * j + 1] += we
        if null_haar and rng is not None:
            ang = float(rng.uniform(0.0, 2.0 * np.pi))
            c, s = float(np.cos(ang)), float(np.sin(ang))
            Oij = np.array([[c, -s], [s, c]], dtype=np.float64)
            if float(rng.random()) < 0.5:
                Oij[1] *= -1.0
        else:
            denom = max(1.0 + float(H64[i] @ H64[j]), 1e-8)
            M = V64[i].T @ V64[j] - np.outer(V64[i].T @ H64[j], H64[i] @ V64[j]) / denom
            Oij = polar2(M)
        for a in range(2):
            for b in range(2):
                val = -we * float(Oij[a, b])
                rows.append(2 * i + a)
                cols.append(2 * j + b)
                vals.append(val)
                rows.append(2 * j + b)
                cols.append(2 * i + a)
                vals.append(val)

    rows.extend(range(2 * n_nodes))
    cols.extend(range(2 * n_nodes))
    vals.extend(deg2.tolist())
    L_conn = sp.csr_matrix((vals, (rows, cols)), shape=(2 * n_nodes, 2 * n_nodes), dtype=np.float64)
    Dinv2 = sp.diags(1.0 / np.sqrt(np.maximum(deg2, 1e-12)))
    L_conn_norm = Dinv2 @ L_conn @ Dinv2
    L_conn_norm = (0.5 * (L_conn_norm + L_conn_norm.T)).tocsc()
    return L_s_norm, L_conn_norm, W_s, w


def sparse_bottom_eigs(
    L_csc: sp.csc_matrix,
    k: int = 4,
    *,
    tol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute smallest eigenvalues via residual-verified shift-invert eigsh."""
    n = L_csc.shape[0]
    if n <= 400:
        evals, evecs = np.linalg.eigh(L_csc.toarray())
        order = np.argsort(evals)[:k]
        ev = evals[order]
        vec = evecs[:, order]
    else:
        last_exc: Exception | None = None
        ev = np.array([])
        vec = np.zeros((n, 0))
        for sigma in (-1e-4, -1e-3, -1e-2):
            try:
                evals, evecs = spla.eigsh(L_csc, k=min(k, n - 2), sigma=sigma, which="LM", tol=tol, maxiter=5000)
                order = np.argsort(evals)
                ev = evals[order]
                vec = evecs[:, order]
                break
            except Exception as exc:
                last_exc = exc
        if len(ev) == 0:
            raise RuntimeError(f"sparse_bottom_eigs failed for n={n}: {last_exc}")

    # Residual check ||L v - lam v||_2
    max_res = 0.0
    for idx in range(len(ev)):
        v = vec[:, idx]
        res = float(np.linalg.norm(L_csc @ v - ev[idx] * v))
        if res > max_res:
            max_res = res
    return ev, vec, max_res


def fiedler_cheeger_sweep(W_s: sp.csr_matrix, fiedler_vec: np.ndarray) -> dict[str, Any]:
    """Evaluate all threshold cuts along fiedler_vec in O(|E| + N log N) time."""
    n = W_s.shape[0]
    deg = np.asarray(W_s.sum(axis=1)).ravel()
    total_vol = float(deg.sum())
    if total_vol <= 0.0 or n < 2:
        return {
            "cheeger_phi": 0.0,
            "small_side_size": 0,
            "small_side_vol": 0.0,
            "small_side_indices": [],
        }

    order = np.argsort(fiedler_vec)
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n)

    coo = sp.triu(W_s, k=1).tocoo()
    ru = rank[coo.row]
    rv = rank[coo.col]
    lo = np.minimum(ru, rv)
    hi = np.maximum(ru, rv)
    # Edge (lo, hi) contributes to boundary cut for prefix t in [lo, hi - 1]
    diff = np.zeros(n + 1, dtype=np.float64)
    np.add.at(diff, lo, coo.data)
    np.add.at(diff, hi, -coo.data)
    cut_after = np.cumsum(diff)[: n - 1]  # prefix sizes 1..n-1

    vol_prefix = np.cumsum(deg[order])[: n - 1]
    denom = np.minimum(vol_prefix, total_vol - vol_prefix)
    valid = denom > 1e-12
    phi = np.full(n - 1, np.inf, dtype=np.float64)
    phi[valid] = cut_after[valid] / denom[valid]

    best_t = int(np.argmin(phi))
    best_phi = float(phi[best_t])
    if vol_prefix[best_t] <= total_vol - vol_prefix[best_t]:
        side_indices = order[: best_t + 1]
        side_vol = float(vol_prefix[best_t])
    else:
        side_indices = order[best_t + 1 :]
        side_vol = float(total_vol - vol_prefix[best_t])

    return {
        "cheeger_phi": best_phi,
        "small_side_size": int(len(side_indices)),
        "small_side_vol": side_vol,
        "small_side_vol_frac": side_vol / total_vol,
        "small_side_indices": side_indices.tolist(),
    }


def _restrict_subgraph(
    keep_mask: np.ndarray,
    edges: list[tuple[int, int]],
    D_fr: np.ndarray,
    U_basis: np.ndarray,
    hhat: np.ndarray,
    sigma: float,
) -> tuple[int, list[tuple[int, int]], np.ndarray, np.ndarray, np.ndarray, int]:
    """Restrict graph to largest positive-weight connected component of keep_mask vertices."""
    kept_orig = np.flatnonzero(keep_mask)
    m = len(kept_orig)
    remap = np.full(len(keep_mask), -1, dtype=np.int64)
    remap[kept_orig] = np.arange(m, dtype=np.int64)
    inv_sig2 = 1.0 / max(float(sigma) ** 2, 1e-24)
    sub_edges: list[tuple[int, int]] = []
    rows, cols = [], []
    for i, j in edges:
        ni, nj = int(remap[i]), int(remap[j])
        if ni >= 0 and nj >= 0:
            w_ij = float(np.exp(-(float(D_fr[i, j]) ** 2) * inv_sig2))
            if w_ij > 0.0:
                sub_edges.append((ni, nj))
                rows.extend((ni, nj))
                cols.extend((nj, ni))
    adj = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(m, m))
    n_cc, labels = connected_components(adj, directed=False)
    sizes = np.bincount(labels)
    lcc_label = int(np.argmax(sizes))
    lcc_mask_local = labels == lcc_label
    lcc_orig = kept_orig[lcc_mask_local]
    m2 = len(lcc_orig)
    remap2 = np.full(m, -1, dtype=np.int64)
    remap2[np.flatnonzero(lcc_mask_local)] = np.arange(m2, dtype=np.int64)
    lcc_edges = [
        (int(remap2[a]), int(remap2[b]))
        for a, b in sub_edges
        if remap2[a] >= 0 and remap2[b] >= 0
    ]
    return m2, lcc_edges, D_fr[np.ix_(lcc_orig, lcc_orig)], U_basis[lcc_orig], hhat[lcc_orig], int(n_cc)


def audit_connection_bottleneck(
    slug: str,
    D_fr: np.ndarray,
    U_basis: np.ndarray,
    hhat: np.ndarray,
    k: int,
    sigma: float,
    edges: list[tuple[int, int]],
    *,
    n_null: int = 3,
    max_prune_frac: float = 0.05,
) -> dict[str, Any]:
    """Run full Cheeger + sparse shift-invert spectral audit for one model."""
    t0 = time.time()
    n = D_fr.shape[0]
    L_s, L_c, W_s, w = build_scalar_and_connection(n, edges, D_fr, U_basis, hhat, sigma, null_haar=False)

    # Connectivity & degree statistics (strictly positive-weight edges)
    n_cc, cc_labels = connected_components(W_s > 0, directed=False)
    cc_sizes = sorted(np.bincount(cc_labels).tolist(), reverse=True)
    deg_w = np.asarray(W_s.sum(axis=1)).ravel()
    deg_u = np.diff(W_s.indptr)

    ev_s, vec_s, res_s = sparse_bottom_eigs(L_s, k=min(8, n - 2))
    # Find first strictly-positive scalar eigenvalue or index n_cc
    fiedler_idx = min(n_cc, len(ev_s) - 1) if n_cc < len(ev_s) else len(ev_s) - 1
    lambda2_scalar = float(ev_s[fiedler_idx])
    sweep = fiedler_cheeger_sweep(W_s, vec_s[:, fiedler_idx]) if n_cc == 1 else {
        "cheeger_phi": 0.0,
        "small_side_size": cc_sizes[-1],
        "small_side_vol": 0.0,
        "small_side_vol_frac": 0.0,
        "small_side_indices": np.flatnonzero(cc_labels != int(np.argmax(np.bincount(cc_labels)))).tolist(),
    }

    ev_c, _, res_c = sparse_bottom_eigs(L_c, k=4)
    haar_vals: list[float] = []
    haar_res = 0.0
    for s in range(n_null):
        _, L_null, _, _ = build_scalar_and_connection(n, edges, D_fr, U_basis, hhat, sigma, null_haar=True, seed=s)
        ev_n, _, res_n = sparse_bottom_eigs(L_null, k=4)
        haar_vals.append(float(ev_n[0]))
        haar_res = max(haar_res, res_n)

    full_block = {
        "n_nodes": n,
        "n_edges": len(edges),
        "n_components": int(n_cc),
        "top_component_sizes": cc_sizes[:5],
        "sigma": float(sigma),
        "weight_quantiles": {
            "min": float(w.min()) if len(w) else 0.0,
            "p01": float(np.quantile(w, 0.01)) if len(w) else 0.0,
            "p05": float(np.quantile(w, 0.05)) if len(w) else 0.0,
            "median": float(np.median(w)) if len(w) else 0.0,
            "frac_below_1e-3": float(np.mean(w < 1e-3)) if len(w) else 0.0,
            "frac_below_1e-6": float(np.mean(w < 1e-6)) if len(w) else 0.0,
            "frac_exact_zero": float(np.mean(w == 0.0)) if len(w) else 0.0,
        },
        "weighted_degree": {
            "min": float(deg_w.min()),
            "p01": float(np.quantile(deg_w, 0.01)),
            "p05": float(np.quantile(deg_w, 0.05)),
            "median": float(np.median(deg_w)),
            "max": float(deg_w.max()),
        },
        "unweighted_degree": {
            "min": int(deg_u.min()),
            "p05": float(np.quantile(deg_u, 0.05)),
            "median": float(np.median(deg_u)),
            "max": int(deg_u.max()),
        },
        "scalar_evals_top4": [float(x) for x in ev_s[:4]],
        "lambda2_scalar": lambda2_scalar,
        "scalar_residual_max": res_s,
        "cheeger_phi": sweep["cheeger_phi"],
        "cheeger_small_side_size": sweep["small_side_size"],
        "cheeger_small_side_vol_frac": sweep["small_side_vol_frac"],
        "conn_evals_top4": [float(x) for x in ev_c],
        "mu1_real": float(ev_c[0]),
        "conn_residual_max": res_c,
        "mu1_haar_values": haar_vals,
        "mu1_haar_mean": float(np.mean(haar_vals)),
        "mu1_haar_sd": float(np.std(haar_vals)),
        "haar_residual_max": haar_res,
    }

    # Diagnostic 2: Pruned bulk LCC (remove bottom 5% weighted-degree vertices)
    deg_thresh = float(np.quantile(deg_w, max_prune_frac))
    keep_bulk = deg_w > deg_thresh
    m_b, e_b, D_b, U_b, H_b, n_cc_b = _restrict_subgraph(keep_bulk, edges, D_fr, U_basis, hhat, sigma)
    L_sb, L_cb, W_sb, _ = build_scalar_and_connection(m_b, e_b, D_b, U_b, H_b, sigma, null_haar=False)
    ev_sb, vec_sb, _ = sparse_bottom_eigs(L_sb, k=4)
    ev_cb, _, res_cb = sparse_bottom_eigs(L_cb, k=4)
    haar_b: list[float] = []
    for s in range(n_null):
        _, L_nb, _, _ = build_scalar_and_connection(m_b, e_b, D_b, U_b, H_b, sigma, null_haar=True, seed=100 + s)
        ev_nb, _, _ = sparse_bottom_eigs(L_nb, k=4)
        haar_b.append(float(ev_nb[0]))
    sweep_b = fiedler_cheeger_sweep(W_sb, vec_sb[:, 1])

    # Diagnostic 3: Iterative Fiedler small-pocket stripping (<= max_prune_frac total removed)
    keep_f = np.ones(n, dtype=bool)
    f_steps: list[dict[str, int | float]] = []
    inv_sig2 = 1.0 / max(float(sigma) ** 2, 1e-24)
    for _ in range(5):
        m_f, e_f, D_f, U_f, H_f, n_cc_f = _restrict_subgraph(keep_f, edges, D_fr, U_basis, hhat, sigma)
        if m_f < int((1.0 - max_prune_frac) * n):
            break
        L_sf, _, W_sf, _ = build_scalar_and_connection(m_f, e_f, D_f, U_f, H_f, sigma)
        ev_sf, vec_sf, _ = sparse_bottom_eigs(L_sf, k=3)
        lam2_f = float(ev_sf[1])
        sw_f = fiedler_cheeger_sweep(W_sf, vec_sf[:, 1])
        f_steps.append({"n": m_f, "lambda2": lam2_f, "phi": sw_f["cheeger_phi"], "side": sw_f["small_side_size"]})
        if lam2_f > 0.05 or sw_f["small_side_size"] > max(200, int(max_prune_frac * n)):
            break
        kept_orig = np.flatnonzero(keep_f)
        rem_budget = int(max_prune_frac * n) - int((~keep_f).sum())
        if sw_f["small_side_size"] > rem_budget or sw_f["small_side_size"] == 0:
            break
        remap = np.full(n, -1, dtype=np.int64)
        remap[kept_orig] = np.arange(len(kept_orig))
        rows, cols = [], []
        for a, b in edges:
            na, nb = int(remap[a]), int(remap[b])
            if na >= 0 and nb >= 0 and float(np.exp(-(float(D_fr[a, b]) ** 2) * inv_sig2)) > 0.0:
                rows.extend((na, nb)); cols.extend((nb, na))
        _, labs = connected_components(sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(kept_orig), len(kept_orig))), directed=False)
        lcc_orig = kept_orig[labs == int(np.argmax(np.bincount(labs)))]
        if len(lcc_orig) != m_f:
            break
        drop_orig = lcc_orig[np.asarray(sw_f["small_side_indices"], dtype=np.int64)]
        keep_f[drop_orig] = False

    m_f, e_f, D_f, U_f, H_f, n_cc_f = _restrict_subgraph(keep_f, edges, D_fr, U_basis, hhat, sigma)
    L_sf, L_cf, W_sf, _ = build_scalar_and_connection(m_f, e_f, D_f, U_f, H_f, sigma, null_haar=False)
    ev_sf, vec_sf, _ = sparse_bottom_eigs(L_sf, k=4)
    ev_cf, _, res_cf = sparse_bottom_eigs(L_cf, k=4)
    haar_f: list[float] = []
    for s in range(n_null):
        _, L_nf, _, _ = build_scalar_and_connection(m_f, e_f, D_f, U_f, H_f, sigma, null_haar=True, seed=200 + s)
        ev_nf, _, _ = sparse_bottom_eigs(L_nf, k=4)
        haar_f.append(float(ev_nf[0]))

    return {
        "slug": slug,
        "full_graph": full_block,
        "deg95_bulk_lcc": {
            "n_nodes": m_b,
            "n_edges": len(e_b),
            "n_components_before_lcc": int(n_cc_b),
            "lambda2_scalar": float(ev_sb[1]),
            "cheeger_phi": sweep_b["cheeger_phi"],
            "mu1_real": float(ev_cb[0]),
            "conn_residual_max": res_cb,
            "mu1_haar_values": haar_b,
            "mu1_haar_mean": float(np.mean(haar_b)),
        },
        "fiedler_pocket_pruned_lcc": {
            "n_nodes": m_f,
            "n_nodes_removed": n - m_f,
            "n_edges": len(e_f),
            "trace": f_steps,
            "lambda2_scalar": float(ev_sf[1]),
            "mu1_real": float(ev_cf[0]),
            "conn_residual_max": res_cf,
            "mu1_haar_values": haar_f,
            "mu1_haar_mean": float(np.mean(haar_f)),
        },
        "elapsed_sec": time.time() - t0,
    }
