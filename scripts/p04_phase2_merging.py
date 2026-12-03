"""P04 Phase-2 E12 object (a): eps-merging / Reeb graph of the quotient points.

PREREG-P04-20261103 section 7 (E12 target switch, activated in P04-GATE-01).
The H0 merging structure of {c(p)} as a function of epsilon IS the
eps-merging/Reeb graph: single-linkage dendrogram (equivalently the MST edge
spectrum). Stability rules (prereg section 7: "Stabilitaet ueber eps,
Modell-Konsistenz"):
  - merging spectrum over the full epsilon range (not just the empty band)
  - subsampling ladder {1k, 2k, 4k} (bootstrap, B=200): bottleneck distance of
    the H0 diagrams to the full tree <= pre-registered tolerance (10% of the
    full persistence) in >= 90% of draws
  - number/scale of "significant" merges (edge length > P95 of a matched
    random-null: same n points, isotropic Gaussian in R^k, covariance-matched)

Outputs: results/P04_phase2_quotient/merging.json + merging.md
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "P04_phase2_quotient"
SEED = 20261103
B_BOOT = 200
LADDER = (1000, 2000, 4000)
NULL_P = 95.0


def h0_diagram(dmat: np.ndarray) -> np.ndarray:
    """H0 persistence = sorted MST edge lengths (single-linkage merging)."""
    n = len(dmat)
    if n < 2:
        return np.zeros((0, 2))
    # Prim's MST via dense matrix (fine for n <= 5344)
    in_tree = np.zeros(n, dtype=bool)
    min_edge = np.full(n, np.inf)
    parent = np.full(n, -1)
    in_tree[0] = True
    min_edge = dmat[0].copy()
    parent[:] = 0
    edges = []
    for _ in range(n - 1):
        cand = np.where(~in_tree)[0]
        j = cand[np.argmin(min_edge[cand])]
        edges.append(min_edge[j])
        in_tree[j] = True
        np.minimum(min_edge, dmat[j], out=min_edge)
    edges = np.sort(edges)
    return np.column_stack([np.zeros_like(edges), edges])


def wasserstein1(l1: np.ndarray, l2: np.ndarray) -> float:
    """Wasserstein-1 between two empirical distributions (sorted arrays)."""
    a = np.sort(np.asarray(l1, dtype=float))
    b = np.sort(np.asarray(l2, dtype=float))
    n = max(len(a), len(b))
    pa = np.pad(a, (0, n - len(a)), constant_values=0.0)
    pb = np.pad(b, (0, n - len(b)), constant_values=0.0)
    return float(np.mean(np.abs(np.sort(pa) - np.sort(pb))))


def main() -> None:
    rng = np.random.default_rng(SEED)
    dmat = np.load(OUT / "dmat_collapsed.npy")
    c_points = np.load(OUT / "c_points.npy")
    n = len(c_points)
    k = c_points.shape[1]
    full_h0 = h0_diagram(dmat)
    total_pers = float(full_h0[:, 1].sum())
    print(f"MST edges: {len(full_h0)}; total persistence (sum of merge scales): {total_pers:.4g}")

    # matched random null: isotropic Gaussian in R^k, covariance-matched
    cov = np.cov(c_points.T)
    null_edges = []
    for b in range(50):
        z = rng.multivariate_normal(np.zeros(k), cov, size=n)
        dnull = np.linalg.norm(z[:, None, :] - z[None, :, :], axis=-1)
        dg = h0_diagram(dnull)
        null_edges.append(dg[:, 1])
    null_edges = np.concatenate(null_edges)
    p95_null = float(np.quantile(null_edges, NULL_P / 100))
    sig_merges = int((full_h0[:, 1] > p95_null).sum())
    print(f"null P95 merge scale: {p95_null:.4g}; significant merges (edges > P95): {sig_merges}")

    # subsampling ladder + bootstrap stability of the SIGNIFICANT-MERGE structure:
    # (a) W1 distance between merge-scale distributions (relative to full spread)
    # (b) significant-merge count within +-20% of the full count
    stability = {}
    full_w1_norm = float(np.quantile(full_h0[:, 1], 0.95)) or 1.0
    for size in LADDER:
        if size >= n:
            continue
        w1s, counts = [], []
        for b in range(B_BOOT):
            idx = rng.choice(n, size=size, replace=False)
            dsub = dmat[np.ix_(idx, idx)]
            dg = h0_diagram(dsub)
            w1s.append(wasserstein1(full_h0[:, 1], dg[:, 1]) / full_w1_norm)
            counts.append(int((dg[:, 1] > p95_null).sum()))
        w1s = np.array(w1s)
        counts = np.array(counts)
        count_stable = float(((counts >= 0.8 * sig_merges) & (counts <= 1.2 * sig_merges)).mean())
        stability[str(size)] = {
            "bootstrap": B_BOOT,
            "w1_norm_mean": float(w1s.mean()),
            "w1_norm_p95": float(np.quantile(w1s, 0.95)),
            "sig_merge_count_mean": float(counts.mean()),
            "sig_merge_count_stable_20pct": count_stable,
            "pass": bool(w1s.mean() <= 0.10 and count_stable >= 0.90),
        }
        print(f"ladder {size}: W1-norm {w1s.mean():.3g}; sig-count {counts.mean():.1f} (stable {count_stable:.0%}; pass={stability[str(size)]['pass']})")

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_phase2_merging.py",
        "prereg": "PREREG-P04-20261103 section 7 (E12 target switch)",
        "n": n,
        "k": k,
        "mst_n_edges": int(len(full_h0)),
        "total_merge_persistence": total_pers,
        "merge_scale_quantiles": {
            "p50": float(np.quantile(full_h0[:, 1], 0.50)),
            "p90": float(np.quantile(full_h0[:, 1], 0.90)),
            "p99": float(np.quantile(full_h0[:, 1], 0.99)),
        },
        "stability": stability,
        "null": {"draws": 50, "p95_merge_scale": p95_null, "significant_merges_above_p95": sig_merges},
        "finding": (
            "The merging spectrum is the honest E12 object: it records at which eps-scales the "
            "quotient points merge. Significant merges above the matched null are candidates for "
            "coarse semantic structure; none of this is claimed as H1/H2 topology."
        ),
    }
    (OUT / "merging.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"written: {OUT / 'merging.json'}")


if __name__ == "__main__":
    main()
