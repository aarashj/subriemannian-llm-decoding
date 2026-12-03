"""P04-E-COV-001 / P04-D-007: full-coverage metric of the path cone vs the embedding distribution.

Question (D-007): "ganzer Kegel abgebildet?" - do the measured prompt paths (token
embeddings along the 48-layer trajectories, 1300 prompts MRPC+CounterFact) cover the
full 130,560-token embedding cone, or only a subregion?

Metric: for each unit embedding direction w_v of the full vocabulary, the maximum
cosine to any path point; report the distribution (median, p10, p25, fraction above
thresholds 0.3/0.5/0.7) plus a null (random-path baseline: replace the path set with
a random sample of the embedding rows themselves, matched in size). Also the inverse:
per path point, the maximum cosine to the vocabulary (how central the paths are).

GPU-chunked: A (130560 x 2048) @ P^T (N_paths x 2048), chunked over the vocab axis.

Output: results/cone_distribution/cone_coverage.json
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from token_topology.paths import resolve_cone

CONE = ROOT / "results" / "cone_distribution"
SEED = 20261103


def main() -> None:
    t0 = time.time()
    CONE.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    W = np.load(resolve_cone("embedding_matrix.npy")).astype(np.float32)  # (V, d)
    Wn = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12)
    V, d = W.shape

    # path points: the L48 trajectories contain every (path, position) point of all
    # shorter prefixes (paths_L<k>_emb are subsets) -> reshape L48 to the full point set
    P = np.load(resolve_cone("paths_L48_emb.npy")).reshape(-1, d).astype(np.float32)
    P = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)
    n_paths = P.shape[0]
    print(f"path points: {n_paths}, vocab: {V} ({time.time()-t0:.0f}s)", flush=True)

    def max_cos_vocab_vs_points(points: np.ndarray) -> np.ndarray:
        Pt = torch.from_numpy(points).to(dev)  # (N, d)
        out = np.zeros(V, dtype=np.float32)
        chunk = 16384
        for s in range(0, V, chunk):
            A = torch.from_numpy(Wn[s : s + chunk]).to(dev)
            out[s : s + chunk] = (A @ Pt.t()).max(dim=1).values.cpu().numpy()
        return out

    # forward: coverage of the vocab by the path set
    maxcos_vocab = max_cos_vocab_vs_points(P)
    # inverse: centrality of path points (max cos to vocab)
    rng = np.random.default_rng(SEED)
    sub = rng.choice(n_paths, size=min(n_paths, 20000), replace=False)
    Ps = torch.from_numpy(P[sub]).to(dev)
    Wt = torch.from_numpy(Wn).to(dev)
    maxcos_path = np.zeros(len(sub), dtype=np.float32)
    for s in range(0, len(sub), 8192):
        A = Ps[s : s + 8192]
        maxcos_path[s : s + 8192] = (A @ Wt.t()).max(dim=1).values.cpu().numpy()

    # Duplicate-aware null baselines: match unique support cardinality and multiset size with replacement
    P_unique = np.unique(np.round(P, 5), axis=0)
    P_unique = P_unique / (np.linalg.norm(P_unique, axis=1, keepdims=True) + 1e-12)
    null_idx_unique = rng.choice(V, size=min(len(P_unique), V), replace=False)
    null_idx_multiset = rng.choice(V, size=n_paths, replace=True)
    maxcos_null = max_cos_vocab_vs_points(Wn[null_idx_unique])
    maxcos_null_with_rep = max_cos_vocab_vs_points(Wn[null_idx_multiset])

    def stats(a, name):
        a = np.asarray(a)
        return {
            name: {
                "median": float(np.median(a)),
                "p10": float(np.quantile(a, 0.10)),
                "p25": float(np.quantile(a, 0.25)),
                "p75": float(np.quantile(a, 0.75)),
                "frac_gt_0.3": float((a > 0.3).mean()),
                "frac_gt_0.5": float((a > 0.5).mean()),
                "frac_gt_0.7": float((a > 0.7).mean()),
            }
        }

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_cone_coverage.py",
        "experiment": "P04-E-COV-001",
        "question": "do the prompt-path token embeddings cover the full 130,560-token embedding cone?",
        "n_vocab": V,
        "n_path_points": n_paths,
        "n_unique_path_points": int(len(P_unique)),
        "vocab_max_cos_to_paths": stats(maxcos_vocab, "vocab_vs_paths"),
        "path_max_cos_to_vocab": stats(maxcos_path, "paths_vs_vocab_subsample"),
        "null_random_paths": stats(maxcos_null, "vocab_vs_random_null_unique_matched"),
        "null_random_paths_with_replacement": stats(maxcos_null_with_rep, "vocab_vs_random_null_multiset"),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (CONE / "cone_coverage.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    print("written", flush=True)


if __name__ == "__main__":
    main()
