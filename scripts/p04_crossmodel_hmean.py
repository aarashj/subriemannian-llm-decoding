"""P04 cross-model preliminary: representation-space dominance on CACHED hmean.

Runs NOW with zero network/GPU: the nine hmean caches from the 31.10.-02.11.
session give 7 INDEPENDENT model families (MiniCPM variants excluded per
D-023/S-009). Signal replicated: human-vs-random distance dominance
P(d(human pair) < d(random pair)) - the hidden-state analogue of the d_F
dominance (0.78 at K=3000 for MiniCPM behavioural space).

NOTE (K23): hmean = mean-pooled hidden states, NOT hlast; results are
PRELIMINARY and will be superseded by the hlast extractions. Human pairs
are a validation score only, never a construction input.

Usage:  .venv\\Scripts\\python.exe scripts/p04_crossmodel_hmean.py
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
N_RAND = 100_000

# independent families only; MiniCPM Grassmann/LM-only variants excluded
MODELS = [
    ("mrpc_hmean.npy", "minicpm5_2b", 2048),
    ("mrpc_gpt2_medium_hmean.npy", "gpt2_medium", 1024),
    ("mrpc_mistral_7b_hmean.npy", "mistral_7b", 4096),
    ("mrpc_pythia_2.8b_hmean.npy", "pythia_2.8b", 2560),
    ("mrpc_qwen2.5_7b_hmean.npy", "qwen2.5_7b", 3584),
    ("mrpc_smollm_1.7b_hmean.npy", "smollm_1.7b", 2048),
    ("mrpc_tinyllama_1.1b_hmean.npy", "tinyllama_1.1b", 2048),
]


def worker(args) -> tuple[str, dict]:
    """One process per model.

    MEMORY DISCIPLINE (2026-11-04, after the 127/128 GB incident): float32
    instead of float64, chunked pair distances, explicit del. Each worker must
    stay below ~2 GB resident."""
    fname, slug, d, pairs_human, pairs_rand = args
    p = BASE / fname
    if not p.exists():
        import os

        return slug, {"status": "MISSING", "path": str(p), "cwd": os.getcwd(), "root": str(ROOT)}
    X = np.load(p, mmap_mode="r")
    # hmean caches are (n, 43, d): per-layer mean pools. Use the FINAL layer
    # (index -1) — the preliminary cross-model signal, not the layer stack.
    if X.ndim == 3:
        X = np.asarray(X[:N, -1, :], dtype=np.float32)
    else:
        X = np.asarray(X[:N], dtype=np.float32)
    norms = np.linalg.norm(X, axis=1)

    def pair_dist(pairs: np.ndarray) -> np.ndarray:
        a = np.asarray(X[pairs[:, 0]], dtype=np.float32)
        b = np.asarray(X[pairs[:, 1]], dtype=np.float32)
        out = np.linalg.norm(a - b, axis=1)
        del a, b
        return out

    d_h = pair_dist(pairs_human)
    chunk = 10_000
    dom_total = 0
    med_r_parts = []
    for c in range(0, len(pairs_rand), chunk):
        dr = pair_dist(pairs_rand[c : c + chunk])
        # dominance in small row-blocks to bound temporaries
        for r0 in range(0, len(d_h), 2000):
            block = d_h[r0 : r0 + 2000, None] < dr[None, :]
            dom_total += int(block.sum())
            del block
        med_r_parts.append(np.median(dr) * len(dr))
        del dr
    dominance = float(dom_total / (len(pairs_rand) * len(pairs_human)))
    med_r = float(np.sum(med_r_parts) / len(pairs_rand))
    del X
    return slug, {
        "dim": d,
        "mean_norm": float(norms.mean()),
        "median_norm": float(np.median(norms)),
        "median_d_human": float(np.median(d_h)),
        "median_d_random": med_r,
        "dominance_P_human_lt_random": dominance,
    }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--slugs", default="", help="comma-separated subset of model slugs")
    ap.add_argument("--out", default=str(OUT / "hmean_crossmodel.json"))
    args = ap.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(SEED)
    pairs_rand = rng.integers(0, N, size=(N_RAND, 2))
    pairs_rand = pairs_rand[pairs_rand[:, 0] != pairs_rand[:, 1]]
    texts = json.loads((BASE / "mrpc_texts.json").read_text(encoding="utf-8"))
    pairs_human = np.array(
        [(int(i), int(j)) for i, j in texts["pairs"] if int(i) < N and int(j) < N], dtype=np.int64
    )

    todo = MODELS
    if args.slugs:
        wanted = {s.strip() for s in args.slugs.split(",") if s.strip()}
        todo = [(f, s, d) for f, s, d in MODELS if s in wanted]

    import multiprocessing as mp

    # 2 workers (after the 127/128 GB RAM incident 2026-11-04): f32 workers
    # stay ~1-2 GB resident each; extraction + downloads run in parallel.
    with mp.Pool(processes=min(len(todo), 2)) as pool:
        items = pool.map(worker, [(f, s, d, pairs_human, pairs_rand) for f, s, d in todo])

    results = {slug: res for slug, res in items}
    for slug, res in items:
        if "dominance_P_human_lt_random" in res:
            print(f"{slug} (d={res['dim']}): dom={res['dominance_P_human_lt_random']:.3f}, "
                  f"med_h={res['median_d_human']:.3f}, med_r={res['median_d_random']:.3f}", flush=True)
        else:
            print(f"{slug}: MISSING", flush=True)

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_crossmodel_hmean.py",
        "status": "PRELIMINARY (hmean not hlast, K23); human pairs = validation score only; 7 independent families; 7 parallel worker processes",
        "seed": SEED,
        "n_models_independent": sum(1 for v in results.values() if "dominance_P_human_lt_random" in v),
        "results": results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (Path(args.out)).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
