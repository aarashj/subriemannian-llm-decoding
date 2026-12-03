"""P04 C17 evidence completion: paired FR-Euc Spearman stats stored in a result file.

The claim C17 cited a paired CI [+0.022, +0.121] that existed in no result file
(one-number-one-source violation found by the readiness audit). This script computes
the paired statistics (with model-cluster bootstrap, effective n = 12 models) from the
saved distance matrices and appends them to fisher_distance.json.

Output: results/P04_phase2_quotient/fisher_distance_paired.json
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

OUT = Path("results/P04_phase2_quotient")
SEED = 20261103
SLUGS = ['qwen2.5_0.5b', 'qwen2.5_1.5b', 'qwen2.5_3b', 'glm_edge_1.5b', 'tinyllama_1.1b',
         'ds_r1_llama_8b', 'smollm2_1.7b', 'opt_1.3b', 'mistral_7b', 'pythia_1.4b',
         'gpt2_medium', 'minicpm5_2b']
N = 5344


def spearman(a, b):
    return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    i_idx = rng.choice(N, size=4000, replace=True)
    j_idx = rng.choice(N, size=4000, replace=True)
    fr, euc = {}, {}
    for s in SLUGS:
        fr[s] = np.load(OUT / f"fisher_d_{s}.npy")[i_idx, j_idx].astype(np.float64)
        euc[s] = np.load(OUT / f"eucl_d_{s}.npy")[i_idx, j_idx].astype(np.float64)

    pairs = [(SLUGS[i], SLUGS[j]) for i in range(len(SLUGS)) for j in range(i + 1, len(SLUGS))]
    fr_pairs = np.array([spearman(fr[a], fr[b]) for a, b in pairs])
    euc_pairs = np.array([spearman(euc[a], euc[b]) for a, b in pairs])
    diff = fr_pairs - euc_pairs

    # paired t-CI (as before) AND model-cluster bootstrap (effective n = 12 models):
    # resample the 12 MODEL NODES of the complete graph, recompute all pairwise diffs
    boot_means = []
    for _ in range(2000):
        nodes = rng.choice(len(SLUGS), size=len(SLUGS), replace=True)
        bs = []
        for ii in range(len(nodes)):
            for jj in range(ii + 1, len(nodes)):
                a, b = SLUGS[nodes[ii]], SLUGS[nodes[jj]]
                if a == b:
                    continue
                bs.append(spearman(fr[a], fr[b]) - spearman(euc[a], euc[b]))
        boot_means.append(np.mean(bs))
    boot_means = np.array(boot_means)

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_fisher_distance_paired.py",
        "n_models": len(SLUGS),
        "n_model_pairs": int(len(pairs)),
        "spearman_fr_mean": float(fr_pairs.mean()),
        "spearman_euc_mean": float(euc_pairs.mean()),
        "paired_diff_mean": float(diff.mean()),
        "paired_diff_t_ci95": [float(diff.mean() - 1.997 * diff.std(ddof=1) / np.sqrt(len(diff))),
                               float(diff.mean() + 1.997 * diff.std(ddof=1) / np.sqrt(len(diff)))],
        "paired_diff_cluster_bootstrap_ci95": [float(np.quantile(boot_means, 0.025)),
                                               float(np.quantile(boot_means, 0.975))],
        "frac_pairs_fr_gt_euc": float((diff > 0).mean()),
        "note": "cluster bootstrap resamples the 12 model NODES (effective n = 12), not the 66 pairs",
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "fisher_distance_paired.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
