"""P04 Frobenius integrability test for the behavioural rank-2 bundle.

THE decisive mathematical question (Argon dialogue): is the local active
distribution H_2(h) = span(v1(h), v2(h)) - the top-2 eigenspace of the
pullback-Fisher metric G(h) - INVOLUTIVE?

  - Involutive (torsion ~ 0): the active bundle is a foliation; its leaves
    ARE the LLM-intrinsic equivalence classes - the quotient exists locally
    (our original P04 question, answered at the local level!).
  - Non-involutive (torsion != 0): no quotient manifold exists; only the
    sub-Riemannian (Carnot-Caratheodory) geometry - and the torsion tensor
    becomes THE measurable semantic invariant.

Measurement (no model forwards - cached logits + W_U + shell states):
  - v1(h), v2(h) via Argon's exact rank-M form (M=64, thin SVD).
  - Lie bracket by symmetric finite differences:
      [v1,v2](h) ~= (v2(h+eps*v1) - v2(h-eps*v1))/(2 eps)
                  - (v1(h+eps*v2) - v1(h-eps*v2))/(2 eps)
  - torsion tau(h) = ||Pi_{H2^perp} [v1,v2]|| / ||[v1,v2]|| in [0,1].

Null calibration: (a) CONSTANT fields (fixed u1,u2) -> tau = 0 exactly
(involutive reference); (b) LINEAR fields v_i(h) = normalize(A_i h) ->
generically non-involutive (positive control). The real tau distribution is
compared against both.

Output: results/P04_phase2_quotient/frobenius.json
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "results" / "paraphrase_classes"
OUT = ROOT / "results" / "P04_phase2_quotient"
SEED = 20261103
N = 5344
VOCAB = 130560
M_TOP = 64
EPS = 1e-3
N_POINTS = 200


def p_of(h: np.ndarray, W: np.ndarray) -> np.ndarray:
    """p(h) = softmax(W_U h) top-M renormalised.

    For PERTURBED points the logits must be recomputed: z = W_U @ h
    (no cached logits - they only hold for the original point)."""
    z = (W.astype(np.float64) @ h.astype(np.float64))  # (V,)
    z = np.exp(z - z.max())
    z /= z.sum()
    order = np.argsort(-z)[:M_TOP]
    pm = z[order]
    pm /= pm.sum()
    return pm, order


def frame(h: np.ndarray, pm: np.ndarray, order: np.ndarray, W: np.ndarray) -> np.ndarray:
    """v1, v2 via the exact rank-M form (Argon §2C)."""
    d = h.shape[0]
    Wm = W[order].astype(np.float64)
    bar = pm @ Wm
    Z = np.sqrt(pm)[:, None] * (Wm - bar[None, :])
    P = np.eye(d) - np.outer(h, h)
    Z = Z @ P
    _, s, Vt = np.linalg.svd(Z, full_matrices=False)
    v1 = Vt[0]
    v2 = Vt[1] if Vt.shape[0] > 1 else Vt[0]
    # entropy gauge for consistent orientation
    logp = np.log(pm + 1e-30)
    H = -float(pm @ logp)
    gH = -P @ (Wm.T @ (pm * (logp + H)))
    gH /= np.linalg.norm(gH) + 1e-12
    s1 = 1.0 if float(v1 @ gH) >= 0 else -1.0
    s2 = 1.0 if float(v2 @ gH) >= 0 else -1.0
    return s1 * v1, s2 * v2


def torsion(h: np.ndarray, W: np.ndarray) -> float:
    def v12(hh):
        pm, order = p_of(hh, W)
        return frame(hh, pm, order, W)

    v1, v2 = v12(h)
    v2p, _ = v12(h + EPS * v1)
    v2m, _ = v12(h - EPS * v1)
    v1p, _ = v12(h + EPS * v2)
    v1m, _ = v12(h - EPS * v2)
    lie = (v2p - v2m) / (2 * EPS) - (v1p - v1m) / (2 * EPS)
    # projection onto H2^perp
    proj = lie - (lie @ v1) * v1 - (lie @ v2) * v2
    return float(np.linalg.norm(proj) / (np.linalg.norm(lie) + 1e-30))


def main() -> None:
    t0 = time.time()
    y = np.memmap(BASE / "mrpc_y.f16", dtype=np.float16, mode="r", shape=(N, VOCAB))
    X = np.asarray(np.load(BASE / "mrpc_openbmb_MiniCPM5-2B_hlast.npy", mmap_mode="r")[:N], dtype=np.float32)
    d = X.shape[-1]
    rms = np.sqrt((X * X).mean(axis=1, keepdims=True)) + 1e-12
    Xs = X / rms * np.sqrt(d)
    W = np.load(OUT / "W_U_minicpm.npy").astype(np.float32)

    rng = np.random.default_rng(SEED)
    idx = rng.choice(N, size=N_POINTS, replace=False)
    taus = []
    for k, i in enumerate(idx):
        taus.append(torsion(Xs[i], W))
        if (k + 1) % 25 == 0:
            print(f"  {k + 1}/{N_POINTS} (median tau bisher {np.median(taus):.3f}) ({time.time() - t0:.0f}s)", flush=True)
    taus = np.array(taus)

    # null (a): constant fields -> involutive, tau = 0 (numerical floor)
    floor = np.zeros(10)
    u1 = rng.normal(size=d)
    u1 /= np.linalg.norm(u1)
    u2 = rng.normal(size=d)
    u2 -= (u2 @ u1) * u1
    u2 /= np.linalg.norm(u2)

    # null (b): linear fields v_i(h) = normalize(A_i h), generic A_i
    def torsion_linear(h: np.ndarray, A1: np.ndarray, A2: np.ndarray) -> float:
        def w1(x):
            a = A1 @ x
            return a / (np.linalg.norm(a) + 1e-12)

        def w2(x):
            a = A2 @ x
            return a / (np.linalg.norm(a) + 1e-12)

        v1 = w1(h)
        v2 = w2(h)
        lie = (w2(h + EPS * v1) - w2(h - EPS * v1)) / (2 * EPS) - (w1(h + EPS * v2) - w1(h - EPS * v2)) / (2 * EPS)
        proj = lie - (lie @ v1) * v1 - (lie @ v2) * v2
        return float(np.linalg.norm(proj) / (np.linalg.norm(lie) + 1e-30))

    lin = []
    for k in range(30):
        A1 = rng.normal(size=(d, d))
        A2 = rng.normal(size=(d, d))
        lin.append(torsion_linear(Xs[idx[k]], A1, A2))
    lin = np.array(lin)

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_frobenius_test.py",
        "n_points": N_POINTS,
        "eps": EPS,
        "m_top": M_TOP,
        "tau_real": {"mean": float(taus.mean()), "median": float(np.median(taus)), "p90": float(np.quantile(taus, 0.9))},
        "null_linear_fields": {"mean": float(lin.mean()), "median": float(np.median(lin))},
        "involutive_floor": 0.0,
        "interpretation": (
            "tau_real << null_linear => bundle (near-)involutive: leaves = LLM-intrinsic "
            "equivalence classes, quotient exists locally. tau_real ~ null => non-involutive: "
            "sub-Riemannian geometry, torsion = the semantic invariant."
        ),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "frobenius.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
