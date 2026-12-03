"""P04 Frobenius integrability v2 (C14 recompute): basis-free PROJECTOR torsion.

v1 (p04_frobenius_test.py, result frobenius.json) had four defects:
  1. P = I - h h^T with ||h||^2 = d (not a projection; radial amplification) ->
     the tested 'bundle' was (approximately) the radial field - trivially
     integrable; the tau=0.0026 vs linear-null 0.9999 comparison was void.
  2. Manual logits W @ h without the final RMSNorm gain g (factor ~220 range)
     and without checking MiniCPM muP logit scaling -> wrong p at stencil pts.
  3. Lie bracket of the BASIS (v1, v2) - diverges when sigma1 ~ sigma2.
  4. Euclidean perturbations h +- eps*v (leaves the shell) instead of
     great-circle points cos(eps) h +- sin(eps) v.

v2 implements Argon's reference protocol (basis-free projector torsion,
O(2)-gauge invariant, fixed top-M indices at the base point, eps sweep,
top-3-fiber null test, linear-field null in projector form):
  Pi(h) = V_{1:2}(h) V_{1:2}(h)^T;  x,y frozen at h0;
  T_Frob = Pi^perp(h0)[(D_x Pi)(h0) y - (D_y Pi)(h0) x].
  tau_abs = ||w_dx - w_dy||, tau_rel = tau_abs / (||w_dx|| + ||w_dy||).

W_U raw is the true unembedding in the pinned environment (empirical calibration
2026-11-05: logits = W_U @ h_pre, NO final norm, for all 12 models; KL~2e-5 vs
cached true logits). States: unit-norm sphere with the true temperature scale
h_scale = ||h_pre|| in the logit computation.

Output: results/P04_phase2_quotient/frobenius_v2.json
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
VOCAB = 130560
M_TOP = 64
N_POINTS = 200
EPS_SWEEP = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
N_NULL_LIN = 30


def build_weff(W: np.ndarray, g: np.ndarray, d: int) -> np.ndarray:
    return (W.astype(np.float64) * g.astype(np.float64)[None, :]) * np.sqrt(d)


def frame_of(h_unit: np.ndarray, h_scale: float, Wraw: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Top-2 right singular vectors of Z = sqrt(p) (W[idx] - bar) P, P = I - u u^T (unit u).

    logits = W @ (h_scale * h_unit) - the true temperature scale (h_scale = ||h_pre||,
    empirically: logits = W_U @ h_pre with NO final norm for all 12 pinned models).
    """
    Wm = Wraw[idx]  # (M, d)
    z = Wm @ (h_unit * h_scale)
    z = np.exp(z - z.max())
    p = z / z.sum()
    bar = p @ Wm
    Z = np.sqrt(p)[:, None] * (Wm - bar[None, :])
    Z = Z - np.outer(Z @ h_unit, h_unit)
    _, s, Vt = np.linalg.svd(Z, full_matrices=False)
    V = Vt[:2].T  # (d, 2)
    return V, s, p


def proj_vert(u: np.ndarray, h0: np.ndarray, V0: np.ndarray) -> np.ndarray:
    u_tan = u - (h0 @ u) * h0
    return u_tan - V0 @ (V0.T @ u_tan)


def torsion_at(h0: np.ndarray, h_scale: float, Wraw: np.ndarray, idx: np.ndarray, eps: float) -> tuple[float, float, np.ndarray, np.ndarray]:
    V0, S0, p0 = frame_of(h0, h_scale, Wraw, idx)
    x, y = V0[:, 0], V0[:, 1]
    c, s = float(np.cos(eps)), float(np.sin(eps))
    h_px, h_mx = c * h0 + s * x, c * h0 - s * x
    h_py, h_my = c * h0 + s * y, c * h0 - s * y
    V_px, _, _ = frame_of(h_px, h_scale, Wraw, idx)
    V_mx, _, _ = frame_of(h_mx, h_scale, Wraw, idx)
    V_py, _, _ = frame_of(h_py, h_scale, Wraw, idx)
    V_my, _, _ = frame_of(h_my, h_scale, Wraw, idx)
    dx_Pi_y = (V_px @ (V_px.T @ y) - V_mx @ (V_mx.T @ y)) / (2.0 * eps)
    dy_Pi_x = (V_py @ (V_py.T @ x) - V_my @ (V_my.T @ x)) / (2.0 * eps)
    w_dx = proj_vert(dx_Pi_y, h0, V0)
    w_dy = proj_vert(dy_Pi_x, h0, V0)
    tvec = w_dx - w_dy
    tau_abs = float(np.linalg.norm(tvec))
    tau_rel = tau_abs / (float(np.linalg.norm(w_dx)) + float(np.linalg.norm(w_dy)) + 1e-15)
    return tau_abs, tau_rel, S0, p0


def linear_null_torsion(h0: np.ndarray, A1: np.ndarray, A2: np.ndarray, eps: float) -> float:
    """Projector-form torsion of the linear-field bundle span(normalize(A1 h), normalize(A2 h))."""
    def orthonormal_pair(h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a = A1 @ h
        a = a - (a @ h) * h  # tangent
        a /= np.linalg.norm(a) + 1e-30
        b = A2 @ h
        b = b - (b @ h) * h - (b @ a) * a
        b /= np.linalg.norm(b) + 1e-30
        return a, b

    def V_of(h: np.ndarray) -> np.ndarray:
        a, b = orthonormal_pair(h)
        return np.stack([a, b], axis=1)

    V0 = V_of(h0)
    x, y = V0[:, 0], V0[:, 1]
    c, s = float(np.cos(eps)), float(np.sin(eps))
    V_px = V_of(c * h0 + s * x)
    V_mx = V_of(c * h0 - s * x)
    V_py = V_of(c * h0 + s * y)
    V_my = V_of(c * h0 - s * y)
    dx_Pi_y = (V_px @ (V_px.T @ y) - V_mx @ (V_mx.T @ y)) / (2.0 * eps)
    dy_Pi_x = (V_py @ (V_py.T @ x) - V_my @ (V_my.T @ x)) / (2.0 * eps)
    w_dx = proj_vert(dx_Pi_y, h0, V0)
    w_dy = proj_vert(dy_Pi_x, h0, V0)
    return float(np.linalg.norm(w_dx - w_dy) / (np.linalg.norm(w_dx) + np.linalg.norm(w_dy) + 1e-15))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate-only", action="store_true", help="only check manual vs cached logits at 3 base points")
    args = ap.parse_args()
    t0 = time.time()

    X = np.asarray(np.load(resolve_paraphrase("mrpc_openbmb_MiniCPM5-2B_hlast.npy"), mmap_mode="r")[:N], dtype=np.float32)
    d = X.shape[-1]
    W = np.load(resolve_phase2("W_U_minicpm.npy")).astype(np.float32)
    # raw W_U is the true unembedding (empirical calibration 2026-11-05, KL~2e-5)
    ylog = np.load(resolve_paraphrase("mrpc_minicpm5_2b_y.npy"), mmap_mode="r")  # RAW logits f16

    def p_of_logits(logits: np.ndarray) -> np.ndarray:
        z = logits.astype(np.float64)
        z = np.exp(z - z.max())
        return z / z.sum()

    rng = np.random.default_rng(SEED)
    idx = rng.choice(N, size=N_POINTS, replace=False)

    # ---- V0: validation of raw-W manual logits against cached TRUE logits ----
    vals = []
    for k, i in enumerate(idx[:3]):
        h_raw = X[i].astype(np.float64)  # unnormalised pre-norm state
        manual = W.astype(np.float64) @ h_raw
        cached = ylog[i].astype(np.float64)
        pm = p_of_logits(manual)
        pc = p_of_logits(cached)
        kl = float((pc * np.log((pc + 1e-300) / (pm + 1e-300))).sum())
        top_agree = float(np.mean(np.argsort(-pm)[:10] == np.argsort(-pc)[:10]))
        vals.append({"i": int(i), "kl_raw_w_vs_cached": kl, "top10_agree": top_agree})
        print(f"V0 point {i}: KL={kl:.2e} top10 agree={top_agree:.2f}", flush=True)
    if args.validate_only:
        return

    # ---- main: projector torsion per point per eps ----
    tau_real = {e: [] for e in EPS_SWEEP}
    tau_abs_real = {e: [] for e in EPS_SWEEP}
    tau_rel_per_point_1e_4 = []
    r_effs, gaps32 = [], []
    for k, i in enumerate(idx):
        h_raw = X[i].astype(np.float64)
        h_scale = float(np.linalg.norm(h_raw))
        h0 = h_raw / h_scale
        p0 = p_of_logits(ylog[i])
        idx_m = np.argsort(-p0)[:M_TOP]
        idx_3 = idx_m[:3]
        for eps in EPS_SWEEP:
            ta, tr, S0, _ = torsion_at(h0, h_scale, W, idx_m, eps)
            tau_abs_real[eps].append(ta)
            tau_real[eps].append(tr)
            if eps == 1e-4:
                lam = (S0 ** 2)
                r_effs.append(float(lam.sum() ** 2 / (lam ** 2).sum()) if lam.sum() > 0 else 0.0)
                gaps32.append(float(lam[2] / lam[1]) if lam[1] > 0 else float("inf"))
                tau_rel_per_point_1e_4.append(tr)
        if (k + 1) % 25 == 0:
            print(f"  {k + 1}/{N_POINTS} (tau_rel@1e-4 median {np.median(tau_real[1e-4]):.4f}) ({time.time() - t0:.0f}s)", flush=True)

    # top-3-fiber null (must be ~0 in float64; the meaningful statistic is tau_ABS -
    #  tau_rel is ill-conditioned when |w_dx|, |w_dy| are at float noise)
    null3_abs = {e: [] for e in EPS_SWEEP}
    null3_rel = {e: [] for e in EPS_SWEEP}
    for k, i in enumerate(idx[:20]):
        h_raw = X[i].astype(np.float64)
        h_scale = float(np.linalg.norm(h_raw))
        h0 = h_raw / h_scale
        p0 = p_of_logits(ylog[i])
        idx_3 = np.argsort(-p0)[:3]
        for eps in EPS_SWEEP:
            ta, tr, _, _ = torsion_at(h0, h_scale, W, idx_3, eps)
            null3_abs[eps].append(ta)
            null3_rel[eps].append(tr)

    # linear-field null in projector form (preregistered reference)
    lin = {e: [] for e in EPS_SWEEP}
    for k in range(N_NULL_LIN):
        A1 = rng.normal(size=(d, d))
        A2 = rng.normal(size=(d, d))
        h_raw = X[idx[k]].astype(np.float64)
        h0 = h_raw / np.linalg.norm(h_raw)
        for eps in EPS_SWEEP:
            lin[eps].append(linear_null_torsion(h0, A1, A2, eps))

    def stats(a):
        a = np.array(a)
        return {"mean": float(a.mean()), "median": float(np.median(a)), "p90": float(np.quantile(a, 0.9))}

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_frobenius_v2.py",
        "protocol": "basis-free projector torsion (Argon reference implementation); unit-norm h0 with TRUE temperature scale (logits = raw W_U @ h_pre, empirically verified, no final norm); fixed top-M indices at h0 from cached true p; great-circle stencil; float64",
        "predecessor": "frobenius.json (v1, P-bug + basis-form bracket + euclidean stencil - void)",
        "validation_vs_cached_logits": vals,
        "n_points": N_POINTS, "m_top": M_TOP,
        "eps_sweep": EPS_SWEEP,
        "tau_real_by_eps": {f"{e:g}": stats(tau_real[e]) for e in EPS_SWEEP},
        "tau_abs_real_by_eps": {f"{e:g}": stats(tau_abs_real[e]) for e in EPS_SWEEP},
        "null_top3_tau_abs_by_eps": {f"{e:g}": stats(null3_abs[e]) for e in EPS_SWEEP},
        "null_top3_tau_rel_by_eps": {f"{e:g}": stats(null3_rel[e]) for e in EPS_SWEEP},
        "null_top3_note": "tau_abs is the valid statistic for the exactly-involutive top-3 null (criterion <1e-6); tau_rel is noise/noise and meaningless here",
        "null_linear_fields_by_eps": {f"{e:g}": stats(lin[e]) for e in EPS_SWEEP},
        "r_eff_at_eps_1e-4": stats(r_effs),
        "lambda3_over_lambda2_at_eps_1e-4": stats(gaps32),
        "tau_rel_per_point_eps_1e-4": [float(x) for x in tau_rel_per_point_1e_4],
        "interpretation": (
            "tau_real << null_linear and null_top3 ~ 0 => bundle (near-)involutive; "
            "tau_real ~ null_linear => non-involutive: no quotient manifold, only the "
            "holonomy groupoid / Carnot-Caratheodory geometry (Argon section E, Fall 2)."
        ),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "frobenius_v2.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if "by_eps" not in k}, indent=2), flush=True)
    print("written", flush=True)


if __name__ == "__main__":
    main()
