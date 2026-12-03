"""P04 cross-model connection Laplacian (mu1) for selected families (Saeule 1a completion).

Same spec as p04_connection_laplacian.py (Argon B1): k=22 k-NN over d_FR, sigma = median
r_k, tangential O(2) transport (B1.4), Polar, Haar-O(2) shuffle null (B=10), triangle
holonomy curvature. Frames from cached raw logits + raw W_U, unit projector.

Usage: p04_crossmodel_connection.py --slug <slug> [--slugs a,b,c]

Output: results/P04_phase2_quotient/connection_laplacian_<slug>.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from token_topology.paths import resolve_paraphrase, resolve_phase2

OUT = ROOT / "results" / "P04_phase2_quotient"
SEED = 20261103
N = 5344
M_TOP = 64
K = 22
N_NULL = 10
N_TRI = 3000

MODELS = {
    "gpt2_medium": ("mrpc_openai-community_gpt2-medium_hlast.npy", "mrpc_gpt2_medium_y.npy", "W_U_gpt2_medium.npy"),
    "qwen2.5_1.5b": ("mrpc_Qwen_Qwen2.5-1.5B_hlast.npy", "mrpc_qwen2.5_1.5b_y.npy", "W_U_qwen2.5_1.5b.npy"),
    "mistral_7b": ("mrpc_mistralai_Mistral-7B-v0.1_hlast.npy", "mrpc_mistral_7b_y.npy", "W_U_mistral_7b.npy"),
    "pythia_1.4b": ("mrpc_EleutherAI_pythia-1.4b_hlast.npy", "mrpc_pythia_1.4b_y.npy", "W_U_pythia_1.4b.npy"),
}


def softmax_once(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z = np.exp(z - z.max())
    return z / z.sum()


def polar2(M: np.ndarray) -> np.ndarray:
    U, _, Wt = np.linalg.svd(M)
    return U @ Wt


def run_slug(slug: str, out_path: Path) -> None:
    t0 = time.time()
    hlast_fn, y_fn, wu_fn = MODELS[slug]
    X = np.asarray(np.load(resolve_paraphrase(hlast_fn), mmap_mode="r")[:N], dtype=np.float32)
    ylog = np.load(resolve_paraphrase(y_fn), mmap_mode="r")
    W = np.load(resolve_phase2(wu_fn)).astype(np.float32)
    d = X.shape[-1]
    n = N

    V = np.zeros((n, d, 2), dtype=np.float32)
    for i in range(n):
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
            print(f"  frames {i + 1}/{n} ({time.time()-t0:.0f}s)", flush=True)

    D_fr = np.load(resolve_phase2(f"fisher_d_{slug}.npy")).astype(np.float32)
    hhat = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)

    def mu1_null(seed, null_haar):
        rng = np.random.default_rng(seed)
        kth = np.empty(n)
        for i in range(n):
            kth[i] = np.partition(D_fr[i], K)[K]
        sigma = float(np.median(kth))
        edges = set()
        for i in range(n):
            for j in np.argpartition(D_fr[i], K)[:K]:
                if j != i:
                    edges.add((min(i, int(j)), max(i, int(j))))
        edges = sorted(edges)
        rows, cols, vals = [], [], []
        deg = np.zeros(n)
        for (i, j) in edges:
            w = float(np.exp(-(D_fr[i, j] ** 2) / sigma ** 2))
            M = V[i].T @ V[j] - np.outer(V[i].T @ hhat[j], hhat[i] @ V[j]) / (1.0 + float(hhat[i] @ hhat[j]))
            Q = polar2(M)
            if null_haar:
                theta = rng.uniform(0, 2 * np.pi)
                R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
                if rng.random() < 0.5:
                    R[1] *= -1.0
                Q = R
            for a in range(2):
                for b in range(2):
                    rows.append(2 * i + a); cols.append(2 * j + b); vals.append(-w * Q[a, b])
                    rows.append(2 * j + a); cols.append(2 * i + b); vals.append(-w * Q[b, a])
            deg[i] += w
            deg[j] += w
        L = sp.coo_matrix((np.array(vals), (np.array(rows), np.array(cols))), shape=(2 * n, 2 * n)).tocsr()
        dg = np.repeat(deg, 2)
        L = L + sp.diags(dg)
        Dinv = sp.diags(1.0 / np.sqrt(dg))
        M_sym = (Dinv @ L @ Dinv).tocsc()
        evals = spla.eigsh(M_sym, k=3, sigma=-1e-5, which="LM", return_eigenvectors=False)
        return np.sort(evals)[:3], sigma

    real, sigma = mu1_null(SEED, False)
    nulls = []
    for b in range(N_NULL):
        ev, _ = mu1_null(SEED + 1000 + b, True)
        nulls.append(ev[:2])
    nulls = np.array(nulls)

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_crossmodel_connection.py",
        "slug": slug, "n": n, "k": K, "sigma": sigma,
        "mu1": float(real[0]), "mu2": float(real[1]), "mu3": float(real[2]),
        "null_haar_mu1_mean": float(nulls[:, 0].mean()),
        "null_haar_mu1_p05": float(np.quantile(nulls[:, 0], 0.05)),
        "null_haar_mu1_p95": float(np.quantile(nulls[:, 0], 0.95)),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", default=None)
    ap.add_argument("--slugs", default="gpt2_medium,qwen2.5_1.5b,mistral_7b,pythia_1.4b")
    args = ap.parse_args()
    slugs = [args.slug] if args.slug else [s.strip() for s in args.slugs.split(",")]
    for slug in slugs:
        print(f"=== {slug} ===", flush=True)
        run_slug(slug, OUT / f"connection_laplacian_{slug}.json")


if __name__ == "__main__":
    main()
