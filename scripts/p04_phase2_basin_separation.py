"""P04 round-2 candidate test 2: do greedy basins separate (C1 criterion)?

Uses the exported basin IDs (basin_ids_T50.npy, basin_ids_last.npy) and the
MiniCPM hlast. For each basin partition: median within-basin distance vs
median between-basin distance + dominance P(d_within < d_between) — the
C1-separation statistic. Evaluated on RAW and on RMS-normalised (shell)
states (yardstick refinement from GATE-08, test 1).

Also reported: the same statistics with the giant attractor basin excluded
(its 1130 sentences dominate the within-statistics).

Output: results/P04_phase2_quotient/basin_separation.json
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
N_SAMPLE = 50_000


def _sample_all_within_pairs(ids_m: np.ndarray, rng: np.random.Generator, max_sample: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Enumerate clusters of size >= 2 cleanly and sample up to max_sample unordered pairs."""
    order = np.argsort(ids_m, kind="stable")
    sorted_ids = ids_m[order]
    uniq, start, counts = np.unique(sorted_ids, return_index=True, return_counts=True)
    pair_i: list[np.ndarray] = []
    pair_j: list[np.ndarray] = []
    for st, cnt in zip(start, counts):
        if cnt < 2:
            continue
        members = order[st : st + cnt]
        iu, ju = np.triu_indices(cnt, k=1)
        pair_i.append(members[iu])
        pair_j.append(members[ju])
    if not pair_i:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), 0
    all_i = np.concatenate(pair_i)
    all_j = np.concatenate(pair_j)
    total_within = int(len(all_i))
    if total_within > max_sample:
        pick = rng.choice(total_within, size=max_sample, replace=False)
        return all_i[pick], all_j[pick], total_within
    return all_i, all_j, total_within


def _sample_between_pairs(ids_m: np.ndarray, rng: np.random.Generator, target: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(ids_m)
    bi: list[np.ndarray] = []
    bj: list[np.ndarray] = []
    total = 0
    tries = 0
    while total < target and tries < 200:
        tries += 1
        cand_i = rng.integers(0, n, size=target * 2)
        cand_j = rng.integers(0, n, size=target * 2)
        keep = (cand_i != cand_j) & (ids_m[cand_i] != ids_m[cand_j])
        if keep.any():
            bi.append(cand_i[keep])
            bj.append(cand_j[keep])
            total += int(keep.sum())
    if not bi:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.concatenate(bi)[:target], np.concatenate(bj)[:target]


def _batched_pair_norms(X_m: np.ndarray, idx_i: np.ndarray, idx_j: np.ndarray, chunk: int = 8192) -> np.ndarray:
    out = np.empty(len(idx_i), dtype=np.float32)
    for s in range(0, len(idx_i), chunk):
        e = min(s + chunk, len(idx_i))
        diff = X_m[idx_i[s:e]] - X_m[idx_j[s:e]]
        out[s:e] = np.linalg.norm(diff, axis=1)
    return out


def med_and_dom(X: np.ndarray, ids: np.ndarray, rng: np.random.Generator, exclude_giant: bool) -> dict:
    if exclude_giant:
        counts = np.bincount(ids)
        giant = int(np.argmax(counts))
        mask = ids != giant
        # Preserve true cluster assignments across remaining basins (fixes C9 singleton idmap bug)
        ids_m = ids[mask]
        X_m = X[mask]
    else:
        ids_m = ids
        X_m = X

    wi, wj, total_within = _sample_all_within_pairs(ids_m, rng, N_SAMPLE)
    bi, bj = _sample_between_pairs(ids_m, rng, N_SAMPLE)
    within = _batched_pair_norms(X_m, wi, wj)
    between = _batched_pair_norms(X_m, bi, bj)
    if len(within) and len(between):
        gt_count = 0
        for r0 in range(0, len(within), 2000):
            gt_count += int((within[r0 : r0 + 2000, None] < between[None, :]).sum())
        dom = float(gt_count / (len(within) * len(between)))
    else:
        dom = float("nan")
    return {
        "median_within": float(np.median(within)) if len(within) else float("nan"),
        "median_between": float(np.median(between)) if len(between) else float("nan"),
        "dominance_within_lt_between": dom,
        "n_within_sampled": int(len(within)),
        "total_within_pairs_available": total_within,
        "n_between_sampled": int(len(between)),
    }


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    X = np.asarray(np.load(resolve_paraphrase("mrpc_openbmb_MiniCPM5-2B_hlast.npy"), mmap_mode="r")[:N], dtype=np.float32)
    d = X.shape[-1]
    rms = np.sqrt((X * X).mean(axis=1, keepdims=True)) + 1e-12
    Xn = X / rms * np.sqrt(d)  # shell (test-1 refinement)

    result = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
              "script": "scripts/p04_phase2_basin_separation.py",
              "status": "round-2 test 2 (GATE-08); MiniCPM5-2B; basin partition = greedy decoder classes; C9 giant_excluded bug fixed"}
    for name, idfile, fallback in (
        ("T50", "basin_ids_minicpm5_2b_T50.npy", "basin_ids_T50.npy"),
        ("last_token", "basin_ids_minicpm5_2b_last.npy", "basin_ids_last.npy"),
    ):
        p = resolve_phase2(idfile)
        if not p.exists():
            p = resolve_phase2(fallback)
        if not p.exists():
            result[name] = {"status": "IDS_MISSING"}
            continue
        ids = np.load(p)
        entry = {}
        for xname, Xm in (("raw", X), ("shell", Xn)):
            entry[xname] = {
                "all_basins": med_and_dom(Xm, ids, rng, exclude_giant=False),
                "giant_excluded": med_and_dom(Xm, ids, rng, exclude_giant=True),
            }
        result[name] = entry
        print(f"{name}:", flush=True)
        for xname, sub in entry.items():
            print(f"  {xname}: all={sub['all_basins']}", flush=True)
            print(f"  {xname}: no_giant={sub['giant_excluded']}", flush=True)
    result["elapsed_sec"] = round(time.time() - t0, 1)
    (OUT / "basin_separation.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("written")


if __name__ == "__main__":
    main()
