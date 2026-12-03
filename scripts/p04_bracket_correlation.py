"""P04 A6: bracket direction vs basin boundary / third Fisher eigenvector (Argon A6 tests).

Per point (same 200 as frobenius v2): v3 = T_Frob/||T_Frob|| (4-point projector torsion,
eps=1e-4), v3_SVD = third right singular vector of Z, n12 = P_h(w_i1 - w_i2) normalised
(top-2 tokens), Delta12 = logit margin log(p1/p2), lambda3/lambda2, H.
Predictions (Argon A6.1): |cos(v3, v3_SVD)| ~ 0.55-0.80 (vs random null ~0.018);
|cos(v3, n12)| ~ 0.05-0.20 with an inverted-U over Delta12 (peak at small margin AND
lambda3/lambda2 > 0.7).

Output: results/P04_phase2_quotient/bracket_correlation.json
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
N_POINTS = 200
EPS = 1e-4


def softmax_once(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z = np.exp(z - z.max())
    return z / z.sum()


def frame_of(h: np.ndarray, h_scale: float, W: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Wm = W[idx]
    z = Wm @ (h * h_scale)
    z = np.exp(z - z.max())
    p = z / z.sum()
    bar = p @ Wm
    Z = np.sqrt(p)[:, None] * (Wm - bar[None, :])
    Z = Z - np.outer(Z @ h, h)
    _, s, Vt = np.linalg.svd(Z, full_matrices=False)
    return Vt[:2].T, s, p  # V (d,2), s, p


def proj_vert(u: np.ndarray, h0: np.ndarray, V0: np.ndarray) -> np.ndarray:
    u_tan = u - (h0 @ u) * h0
    return u_tan - V0 @ (V0.T @ u_tan)


def torsion_vector(h0: np.ndarray, h_scale: float, W: np.ndarray, idx: np.ndarray, eps: float) -> np.ndarray:
    V0, S0, _ = frame_of(h0, h_scale, W, idx)
    x, y = V0[:, 0], V0[:, 1]
    c, s = float(np.cos(eps)), float(np.sin(eps))
    V_px, _, _ = frame_of(c * h0 + s * x, h_scale, W, idx)
    V_mx, _, _ = frame_of(c * h0 - s * x, h_scale, W, idx)
    V_py, _, _ = frame_of(c * h0 + s * y, h_scale, W, idx)
    V_my, _, _ = frame_of(c * h0 - s * y, h_scale, W, idx)
    dx_Pi_y = (V_px @ (V_px.T @ y) - V_mx @ (V_mx.T @ y)) / (2.0 * eps)
    dy_Pi_x = (V_py @ (V_py.T @ x) - V_my @ (V_my.T @ x)) / (2.0 * eps)
    return proj_vert(dx_Pi_y, h0, V0) - proj_vert(dy_Pi_x, h0, V0)


def main() -> None:
    t0 = time.time()
    X = np.asarray(np.load(resolve_paraphrase("mrpc_openbmb_MiniCPM5-2B_hlast.npy"), mmap_mode="r")[:N], dtype=np.float32)
    ylog = np.load(resolve_paraphrase("mrpc_minicpm5_2b_y.npy"), mmap_mode="r")
    W = np.load(resolve_phase2("W_U_minicpm.npy")).astype(np.float32)
    d = X.shape[-1]

    rng = np.random.default_rng(SEED)
    idx = rng.choice(N, size=N_POINTS, replace=False)

    rows = []
    for k, i in enumerate(idx):
        h_raw = X[i].astype(np.float64)
        h_scale = float(np.linalg.norm(h_raw))
        h0 = h_raw / h_scale
        p_full = softmax_once(ylog[i])
        order = np.argsort(-p_full)[:M_TOP]
        pm = p_full[order]
        pm = pm / pm.sum()
        i1, i2 = int(order[0]), int(order[1])
        delta12 = float(np.log(p_full[i1] / p_full[i2]))
        H = float(-(p_full * np.log(p_full + 1e-300)).sum())
        V0, s, _ = frame_of(h0, h_scale, W, order)
        lam = s ** 2
        lam3_lam2 = float(lam[2] / lam[1]) if lam[1] > 0 else float("inf")
        # v3_SVD: third right singular vector of the full rank-M Z (same construction as frame_of)
        Wm = W[order].astype(np.float64)
        bar = pm @ Wm
        Z3 = np.sqrt(pm)[:, None] * (Wm - bar[None, :])
        Z3 = Z3 - np.outer(Z3 @ h0, h0)
        _, _, Vt3 = np.linalg.svd(Z3, full_matrices=False)
        v3_svd = Vt3[2]
        v3_svd = v3_svd - (v3_svd @ h0) * h0
        v3_svd = v3_svd / (np.linalg.norm(v3_svd) + 1e-30)
        tv = torsion_vector(h0, h_scale, W, order, EPS)
        v3 = tv / (np.linalg.norm(tv) + 1e-30)
        n12 = W[i1].astype(np.float64) - W[i2].astype(np.float64)
        n12 = n12 - (n12 @ h0) * h0
        n12 = n12 / (np.linalg.norm(n12) + 1e-30)
        rows.append({
            "i": int(i), "delta12": delta12, "H": H, "lam3_lam2": lam3_lam2,
            "abs_cos_v3_v3svd": float(np.abs(v3 @ v3_svd)),
            "abs_cos_v3_n12": float(np.abs(v3 @ n12)),
            "tau_abs": float(np.linalg.norm(tv)),
        })
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{N_POINTS} ({time.time()-t0:.0f}s)", flush=True)

    rows_arr = {key: np.array([r[key] for r in rows]) for key in rows[0]}

    def stats(a):
        return {"mean": float(np.mean(a)), "median": float(np.median(a)),
                "p10": float(np.quantile(a, 0.1)), "p90": float(np.quantile(a, 0.9))}

    # bins: tertiles of delta12 and of lam3_lam2
    d12 = rows_arr["delta12"]
    l32 = rows_arr["lam3_lam2"]
    c_v3_svd = rows_arr["abs_cos_v3_v3svd"]
    c_v3_n12 = rows_arr["abs_cos_v3_n12"]
    d12_tert = np.quantile(d12, [1 / 3, 2 / 3])
    l32_tert = np.quantile(l32, [1 / 3, 2 / 3])

    def by_tert(x, a, t):
        lo = a <= t[0]
        mid = (a > t[0]) & (a <= t[1])
        hi = a > t[1]
        return {"low": stats(x[lo]), "mid": stats(x[mid]), "high": stats(x[hi])}

    # null: expectation of |cos(v3, random direction)| on S^{d-1} is sqrt(2/(pi d))
    null_expect = float(np.sqrt(2.0 / (np.pi * d)))

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_bracket_correlation.py",
        "spec": "Argon A6: v3 = T_Frob/||T_Frob|| (eps=1e-4), v3_SVD = 3rd singular vector, n12 = top-2 boundary normal",
        "n_points": N_POINTS,
        "abs_cos_v3_v3svd": stats(c_v3_svd),
        "abs_cos_v3_n12": stats(c_v3_n12),
        "abs_cos_v3_v3svd_by_delta12_tertiles": by_tert(c_v3_svd, d12, d12_tert),
        "abs_cos_v3_n12_by_delta12_tertiles": by_tert(c_v3_n12, d12, d12_tert),
        "abs_cos_v3_v3svd_by_lam32_tertiles": by_tert(c_v3_svd, l32, l32_tert),
        "abs_cos_v3_n12_by_lam32_tertiles": by_tert(c_v3_n12, l32, l32_tert),
        "null_random_dir_cos_expectation": null_expect,
        "predictions": "|cos(v3,v3_SVD)| ~ 0.55-0.80 vs null 0.018; |cos(v3,n12)| ~ 0.05-0.20 with inverted-U over delta12 and lam3/lam2",
        "delta12_tertiles": [float(x) for x in d12_tert],
        "lam32_tertiles": [float(x) for x in l32_tert],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "bracket_correlation.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    print("written", flush=True)


if __name__ == "__main__":
    main()
