"""P04 Phase-2 construction (L1): d_F -> E_tau -> soft H0(k) -> collapse-first.

PREREG-P04-20261103 (frozen before this measurement). Steps:
  1. Behavioral distributions f(p) = softmax(y(p)) over the global top-K=3000
     tokens (renormalised), K as in p04_build_quotient.py (control arm).
  2. Exact quotient metric d_F(p,q) = 2*arccos( sum_i sqrt(f_i(p) f_i(q)) )
     (Fisher-Hellinger geodesic; P04-D-011).
  3. tau = 95% quantile of d_F over random distinct sentence pairs (N3-style
     sentence-paired shuffle; prereg section 6, rule 7).
  4. LLM-edge graph E_tau = {(p,q): d_F(p,q) <= tau} (P04-D-009: LLM-determined
     edges only; human pairs are NEVER construction).
  5. Soft H0(k): k smallest generalised eigenvectors of C_d u = lambda Sigma u,
     C_d = X^T L X (L = combinatorial Laplacian of E_tau),
     Sigma = X^T X + eps I, X = centred hlast (mean subtraction = shift-gauge
     removal, P04-D-014/015). k-rule: k* = argmax_{k in [1,200]} lambda_{k+1}/
     lambda_k, calibrated against B configuration-model random graphs (N7).
     Gate: k* in [2, 2048], else INCONCLUSIVE + stop (prereg rule 6, K5).
  6. c(p) = U_k^T (X - mu); collapse-first (exact dedupe) -> m quotient points;
     pushforward metric d_Q = ||c(p)-c(q)|| -> full distance matrix.

Physics discipline: an estimate_log.json is written BEFORE the heavy parts and
completed afterwards (estimate_before/actual/ratio).

Outputs: results/P04_phase2_quotient/construct.json, c_points.npy,
dmat_collapsed.npy, dedup_index.json, estimate_log.json

Usage:  .venv\\Scripts\\python.exe scripts/p04_phase2_construct.py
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
VOCAB = 130560
K_TOP = 3000
N_BOOT_PAIRS = 100_000
TAU_QUANTILE = 0.95
K_MAX = 200
N7_GRAPHS = 20
SEED = 20261103
TOL_DEDUP = 1e-7


def log_estimates() -> list[dict]:
    """Envelope block (before): exact byte counts + expected runtimes."""
    n = 5344
    return [
        {
            "id": "mem_S_topk", "quantity": "sqrt(P) matrix 5344x3000 f32",
            "derivation": "n*K*4 B", "expected": n * K_TOP * 4, "band_low": n * K_TOP * 2, "band_high": n * K_TOP * 8,
        },
        {
            "id": "mem_dmat", "quantity": "d_F full matrix 5344x5344 f32",
            "derivation": "n*n*4 B", "expected": n * n * 4, "band_low": n * n * 2, "band_high": n * n * 8,
        },
        {
            "id": "time_gram", "quantity": "S @ S.T seconds", "derivation": "2*n^2*K / (0.25*23.7e12)",
            "expected": 2 * n * n * K_TOP / (0.25 * 23.7e12), "band_low": 0.05, "band_high": 60.0,
        },
        {
            "id": "mem_cd", "quantity": "C_d = X^T L X (2048x2048)", "derivation": "d*d*8 B",
            "expected": 2048 * 2048 * 8, "band_low": 2048 * 2048 * 4, "band_high": 2048 * 2048 * 16,
        },
        {
            "id": "time_eigh", "quantity": "generalised eigh (2048, subset 200) seconds",
            "derivation": "O(d^2*k) LAPACK", "expected": 30.0, "band_low": 5.0, "band_high": 300.0,
        },
    ]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    estimates = log_estimates()
    est_log_path = OUT / "estimate_log.json"
    est_log_path.write_text(json.dumps({"run": "p04_phase2_construct", "estimates": estimates}, indent=2), encoding="utf-8")
    t0 = time.time()

    # ------------------------------------------------------------ f(p), top-K
    y = np.memmap(resolve_paraphrase("mrpc_y.f16"), dtype=np.float16, mode="r", shape=(5344, VOCAB))
    n = 5344
    acc = np.zeros(VOCAB, dtype=np.float64)
    for i in range(0, n, 256):
        block = np.exp(y[i : i + 256].astype(np.float32) - y[i : i + 256].max(axis=1, keepdims=True))
        block /= block.sum(axis=1, keepdims=True)
        acc += block.sum(axis=0)
    global_top = np.argsort(-acc)[:K_TOP]
    del acc
    P = np.empty((n, K_TOP), dtype=np.float32)
    for i in range(0, n, 256):
        block = np.exp(y[i : i + 256].astype(np.float32) - y[i : i + 256].max(axis=1, keepdims=True))
        block /= block.sum(axis=1, keepdims=True)
        P[i : i + 256] = block[:, global_top]
    P /= P.sum(axis=1, keepdims=True)
    del y

    # ------------------------------------------------------- d_F (Hellinger)
    S = np.sqrt(P.astype(np.float64))
    gram = S @ S.T  # 5344x5344, float64
    dF = 2.0 * np.arccos(np.clip(gram, 0.0, 1.0))
    del gram, S, P
    iu = np.triu_indices(n, k=1)
    dF_upper = dF[iu].astype(np.float32)
    del dF

    # --------------------------------------------------------------- tau (N3)
    idx = rng.integers(0, n, size=(N_BOOT_PAIRS, 2))
    idx = idx[idx[:, 0] != idx[:, 1]]
    idx = np.sort(idx, axis=1)
    # map (i,j) to upper-triangle linear index (i<j)
    lin = idx[:, 0] * (2 * n - idx[:, 0] - 1) // 2 + (idx[:, 1] - idx[:, 0] - 1)
    pair_d = dF_upper[lin]
    tau = float(np.quantile(pair_d, TAU_QUANTILE))
    print(f"tau (q95 of {len(pair_d)} random sentence pairs) = {tau:.6g}")

    # ------------------------------------------------------------- edges E_tau
    sel = np.nonzero(dF_upper <= tau)[0]
    edges_i = iu[0][sel]
    edges_j = iu[1][sel]
    n_edges = int(len(sel))
    print(f"E_tau edges: {n_edges} ({n_edges / (n * (n - 1) / 2):.4%} of pairs)")

    # --------------------------------------------------------- soft H0(k)
    X = np.load(resolve_paraphrase("mrpc_hlast.npy"), mmap_mode="r").astype(np.float64)
    mu = X.mean(axis=0)
    Xc = np.asarray(X) - mu  # shift-gauge removal (P04-D-014)
    from scipy.sparse import coo_matrix

    L = coo_matrix(
        (np.ones(n_edges), (edges_i, edges_j)), shape=(n, n)
    ).toarray()
    L = L + L.T
    deg = L.sum(axis=1)
    L = np.diag(deg) - L
    del deg
    Cd = Xc.T @ L @ Xc  # 2048x2048
    del L
    Sig = Xc.T @ Xc + 1e-6 * np.trace(Xc.T @ Xc) / 2048 * np.eye(2048)
    from scipy.linalg import eigh

    lam, U = eigh(Cd, Sig, subset_by_index=[0, K_MAX - 1])  # ascending
    gaps = lam[1:] / lam[0:-1]
    k_star = int(np.argmax(gaps) + 1)
    print(f"soft-H0(k): k* = {k_star} (lambda[{k_star-1}]={lam[k_star-1]:.4g}, gap={gaps[k_star-1]:.3f})")

    # N7 calibration: configuration-model graphs with the same degree sequence
    Cd = (Cd + Cd.T) / 2
    Sig = (Sig + Sig.T) / 2
    deg_seq = np.bincount(edges_i, minlength=n) + np.bincount(edges_j, minlength=n)
    deg_seq = deg_seq.astype(int)
    if deg_seq.sum() % 2:
        deg_seq[0] += 1
    null_maxgaps = []
    for b in range(N7_GRAPHS):
        stubs = np.repeat(np.arange(n), deg_seq)
        rng.shuffle(stubs)
        a, c = stubs[0::2], stubs[1::2]
        mask = a != c
        a, c = a[mask], c[mask]
        Ln = coo_matrix((np.ones(len(a)), (a, c)), shape=(n, n)).toarray()
        Ln = Ln + Ln.T
        dn = Ln.sum(axis=1)
        Ln = np.diag(dn) - Ln
        Cn = Xc.T @ Ln @ Xc
        lamn, _ = eigh(Cn, Sig, subset_by_index=[0, K_MAX - 1])
        gapsn = lamn[1:] / lamn[0:-1]
        null_maxgaps.append(float(gapsn.max()))
    null_mean = float(np.mean(null_maxgaps))
    null_sd = float(np.std(null_maxgaps)) or 1.0
    z_gap = (gaps[k_star - 1] - null_mean) / null_sd
    print(f"N7 null (B={N7_GRAPHS}): max-gap mean={null_mean:.3f}, sd={null_sd:.3f}; z(k*)={z_gap:.2f}")

    gate_ok = 2 <= k_star <= 2048
    if not gate_ok:
        print("GATE FAILED: k* outside [2, 2048] -> INCONCLUSIVE + stop (prereg rule 6, K5)")
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "construct.json").write_text(json.dumps({"gate_ok": False, "k_star": k_star, "note": "INCONCLUSIVE, stop"}, indent=2), encoding="utf-8")
        return

    # ---------------------------------------------------------- c(p) + collapse
    Uk = U[:, :k_star]
    c = (Xc @ Uk).astype(np.float32)
    # exact dedupe (collapse-first; float32 tolerance)
    cq = np.round(c / TOL_DEDUP)
    _, first_idx, inverse = np.unique(cq, axis=0, return_index=True, return_inverse=True)
    m = int(len(first_idx))
    print(f"collapse-first: {n} -> {m} quotient points")
    c_points = c[first_idx]

    # pushforward metric on the quotient points
    dmat = np.linalg.norm(c_points[:, None, :] - c_points[None, :, :], axis=-1)
    np.fill_diagonal(dmat, 0.0)

    np.save(OUT / "c_points.npy", c_points)
    np.save(OUT / "dmat_collapsed.npy", dmat.astype(np.float32))
    (OUT / "dedup_index.json").write_text(
        json.dumps(
            {
                "first_idx": first_idx.tolist(),
                "inverse": inverse.tolist(),
                "m": m,
                "n": n,
                "tol": TOL_DEDUP,
                "inverse_length": len(inverse),
            },
            encoding="utf-8",
        )
    )

    # -------------------------------------------------------- estimate closure
    elapsed = time.time() - t0
    estimates_done = []
    for e in estimates:
        e = dict(e)
        if e["id"] == "mem_S_topk":
            e["actual"] = 5344 * K_TOP * 4
        elif e["id"] == "mem_dmat":
            e["actual"] = 5344 * 5344 * 4
        elif e["id"] == "mem_cd":
            e["actual"] = 2048 * 2048 * 8
        elif e["id"] == "time_gram":
            e["actual"] = None  # not individually timed
        elif e["id"] == "time_eigh":
            e["actual"] = None
        e["ratio"] = e["actual"] / e["expected"] if (e.get("actual") is not None and e.get("expected")) else None
        e["lesson"] = ""
        estimates_done.append(e)

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_phase2_construct.py",
        "prereg": "PREREG-P04-20261103",
        "seed": SEED,
        "tau": tau,
        "tau_quantile": TAU_QUANTILE,
        "n": n,
        "n_edges": n_edges,
        "k_star": k_star,
        "gate_ok": gate_ok,
        "lambda_k": [float(x) for x in lam[: k_star + 1]],
        "gap_at_k": float(gaps[k_star - 1]),
        "n7_null": {"B": N7_GRAPHS, "max_gap_mean": null_mean, "max_gap_sd": null_sd, "z_gap_at_kstar": z_gap},
        "m_quotient_points": m,
        "total_sec": round(elapsed, 1),
        "estimate_log": estimates_done,
    }
    (OUT / "construct.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"construct done in {elapsed:.1f}s; m={m}")


if __name__ == "__main__":
    main()
