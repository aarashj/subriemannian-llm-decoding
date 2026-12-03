"""P04 connection Laplacian with DENSE eigensolve (fixes the eigsh('SM') shift-invert artifact).

Debug finding 2026-11-06: scipy eigsh(which='SM') on D^{-1/2} L_conn D^{-1/2} returns
spurious tiny eigenvalues that are Q-independent (real == Haar null to 4 digits in the
cross-model runs - impossible for random O(2) lifts). Dense eigvalsh on the symmetrised
matrix gives the true spectrum: on 400 gpt2 points REAL mu1 = 0.004 vs Haar null 0.53-0.60.
The earlier MiniCPM result (mu1 0.0129, null 0.3602 +- 0.0001) used eigsh('SM') and is
therefore ALSO suspect - recomputed here with the dense solver.

n=5344 -> 10688 x 10688 dense float64 (~913 MB), eigvalsh ~30-90s each.

Usage: p04_connection_laplacian_dense.py --slug minicpm5_2b|gpt2_medium|qwen2.5_1.5b|mistral_7b|pythia_1.4b [--n-null 20]
Output: results/P04_phase2_quotient/connection_dense_<slug>.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from token_topology.connection_audit import audit_connection_bottleneck
from token_topology.paths import resolve_paraphrase, resolve_phase2

OUT = ROOT / "results" / "P04_phase2_quotient"
SEED = 20261103
N = 5344
M_TOP = 64
K = 22
N_TRI = 3000

MODELS = {
    "minicpm5_2b": ("mrpc_openbmb_MiniCPM5-2B_hlast.npy", "mrpc_minicpm5_2b_y.npy", "W_U_minicpm.npy", "fisher_d_minicpm5_2b.npy"),
    "gpt2_medium": ("mrpc_openai-community_gpt2-medium_hlast.npy", "mrpc_gpt2_medium_y.npy", "W_U_gpt2_medium.npy", "fisher_d_gpt2_medium.npy"),
    "qwen2.5_1.5b": ("mrpc_Qwen_Qwen2.5-1.5B_hlast.npy", "mrpc_qwen2.5_1.5b_y.npy", "W_U_qwen2.5_1.5b.npy", "fisher_d_qwen2.5_1.5b.npy"),
    "mistral_7b": ("mrpc_mistralai_Mistral-7B-v0.1_hlast.npy", "mrpc_mistral_7b_y.npy", "W_U_mistral_7b.npy", "fisher_d_mistral_7b.npy"),
    "pythia_1.4b": ("mrpc_EleutherAI_pythia-1.4b_hlast.npy", "mrpc_pythia_1.4b_y.npy", "W_U_pythia_1.4b.npy", "fisher_d_pythia_1.4b.npy"),
}


def softmax_once(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z = np.exp(z - z.max())
    return z / z.sum()


def polar2(M: np.ndarray) -> np.ndarray:
    U, _, Wt = np.linalg.svd(M)
    return U @ Wt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", default=None, choices=sorted(MODELS))
    ap.add_argument("--n-null", type=int, default=15)
    ap.add_argument("--bottleneck-audit", action="store_true")
    ap.add_argument("--all", action="store_true", help="With --bottleneck-audit, audit all 5 MODELS and write connection_bottleneck_audit.json")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.bottleneck_audit and args.all:
        t_all = time.time()
        per_model = {}
        for slug in MODELS:
            subprocess.run(
                [sys.executable, __file__, "--bottleneck-audit", "--slug", slug, "--n-null", str(min(args.n_null, 5))],
                check=True,
            )
            per_model[slug] = json.loads((OUT / f"connection_bottleneck_{slug}.json").read_text(encoding="utf-8"))
        summary = {
            "experiment": "P04_connection_bottleneck_audit",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "lean_theorem": "P04-L19g (normLaplacian_rayleigh_le_scalar_cut)",
            "models": per_model,
            "elapsed_sec": time.time() - t_all,
        }
        out_path = OUT / "connection_bottleneck_audit.json"
        out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote {out_path} ({summary['elapsed_sec']:.1f}s)", flush=True)
        return
    if not args.slug:
        ap.error("--slug is required unless --bottleneck-audit --all is specified")
    t0 = time.time()
    hlast_fn, y_fn, wu_fn, d_fr_fn = MODELS[args.slug]

    X = np.asarray(np.load(resolve_paraphrase(hlast_fn), mmap_mode="r")[:N], dtype=np.float32)
    ylog = np.load(resolve_paraphrase(y_fn), mmap_mode="r")
    W = np.load(resolve_phase2(wu_fn)).astype(np.float32)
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
            print(f"  frames {i + 1}/{N} ({time.time()-t0:.0f}s)", flush=True)

    D_fr = np.load(resolve_phase2(d_fr_fn)).astype(np.float32)
    hhat = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    kth = np.empty(N)
    for i in range(N):
        kth[i] = np.partition(D_fr[i], K)[K]
    sigma = float(np.median(kth))
    edges = set()
    for i in range(N):
        for j in np.argpartition(D_fr[i], K)[:K]:
            if j != i:
                edges.add((min(i, int(j)), max(i, int(j))))
    edges = sorted(edges)
    print(f"graph: {len(edges)} edges, sigma={sigma:.4f} ({time.time()-t0:.0f}s)", flush=True)

    if args.bottleneck_audit:
        audit_res = audit_connection_bottleneck(
            args.slug, D_fr, V, hhat, K, sigma, edges, n_null=min(args.n_null, 5)
        )
        out_path = OUT / f"connection_bottleneck_{args.slug}.json"
        out_path.write_text(json.dumps(audit_res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({
            "slug": args.slug,
            "full_lambda2": audit_res["full_graph"]["lambda2_scalar"],
            "full_phi": audit_res["full_graph"]["cheeger_phi"],
            "full_mu1_real": audit_res["full_graph"]["mu1_real"],
            "full_mu1_haar": audit_res["full_graph"]["mu1_haar_mean"],
            "bulk95_mu1_real": audit_res["deg95_bulk_lcc"]["mu1_real"],
            "bulk95_mu1_haar": audit_res["deg95_bulk_lcc"]["mu1_haar_mean"],
            "elapsed_sec": audit_res["elapsed_sec"],
        }, indent=2), flush=True)
        return

    def build_and_solve(null_haar: bool, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        rows, cols, vals = [], [], []
        deg = np.zeros(N)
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
        L = sp.coo_matrix((np.array(vals), (np.array(rows), np.array(cols))), shape=(2 * N, 2 * N)).tocsr()
        L = L + sp.diags(np.repeat(deg, 2))
        dg = np.repeat(deg, 2)
        Dinv = np.diag(1.0 / np.sqrt(dg))
        S = Dinv @ L.toarray() @ Dinv
        S = (S + S.T) / 2
        return np.linalg.eigvalsh(S)[:5]

    real = build_and_solve(False, SEED)
    nulls = []
    for b in range(args.n_null):
        ev = build_and_solve(True, SEED + 1000 + b)
        nulls.append(ev[:2])
        print(f"  null {b + 1}/{args.n_null}: mu1={ev[0]:.4f} mu2={ev[1]:.4f} ({time.time()-t0:.0f}s)", flush=True)
    nulls = np.array(nulls)

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_connection_laplacian_dense.py",
        "note": "dense eigvalsh (fixes the eigsh('SM') shift-invert artifact of the earlier runs)",
        "slug": args.slug, "n": N, "k": K, "sigma": sigma, "n_edges": len(edges),
        "mu": [float(x) for x in real],
        "null_haar": {"mu1_mean": float(nulls[:, 0].mean()), "mu1_sd": float(nulls[:, 0].std()),
                      "mu1_p05": float(np.quantile(nulls[:, 0], 0.05)),
                      "mu1_p95": float(np.quantile(nulls[:, 0], 0.95)),
                      "mu2_mean": float(nulls[:, 1].mean()), "n": args.n_null},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / f"connection_dense_{args.slug}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    print("written", flush=True)


if __name__ == "__main__":
    main()
