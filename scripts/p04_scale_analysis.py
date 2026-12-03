"""P04 scale analysis (K22, pre-freeze): two-NN intrinsic dimension.

Measures k-hat on the cached representations BEFORE the construction freeze
(preregistration §4): determines eps_min_stat = n^(-1/k-hat) and therefore
whether the statistical support band [eps_min_stat, eps_overlap] is empty -
which triggers the pre-registered E12 target switch.

Inputs (cached, no forwards):
  - results/paraphrase_classes/mrpc_hlast.npy   (5344 x 2048, f32)
  - results/paraphrase_classes/mrpc_y.f16?      (next-token logits; used for
    the behavioral d_F/Hellinger space if present)

Outputs: results/P04_phase2_scale/khat.json + khat.md

Usage:  .venv\\Scripts\\python.exe scripts/p04_scale_analysis.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "results" / "paraphrase_classes"
OUT = ROOT / "results" / "P04_phase2_scale"
HLAST = BASE / "mrpc_hlast.npy"
SEED = 20261103


def twonn_khat(x: np.ndarray, max_points: int = 4000, seed: int = SEED) -> float:
    """Two-NN intrinsic-dimension estimate (Facco et al. 2017).

    k-hat = ln(2) / mean(ln(mu_i)) with mu_i = r2/r1 per point.
    Subsamples to max_points for cost.
    """
    rng = np.random.default_rng(seed)
    n = len(x)
    if n > max_points:
        idx = rng.choice(n, size=max_points, replace=False)
        x = x[idx]
    # exact pairwise distances in blocks (memory-safe)
    r1 = np.empty(len(x))
    r2 = np.empty(len(x))
    block = 512
    for i in range(0, len(x), block):
        chunk = x[i : i + block]
        d = np.linalg.norm(chunk[:, None, :] - x[None, :, :], axis=-1)
        d.sort(axis=1)
        r1[i : i + block] = d[:, 1]
        r2[i : i + block] = d[:, 2]
    mus = r2 / r1
    khat = np.log(2.0) / float(np.mean(np.log(mus)))
    return khat


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    h = np.load(HLAST, mmap_mode="r")
    print(f"hlast shape: {h.shape}")

    # Norm statistics (K29/P04-D-015: hlast is NOT RMS-normed; document)
    # float32 sums overflow for large states -> compute in float64.
    norms64 = np.linalg.norm(np.asarray(h, dtype=np.float64), axis=1)
    finite = np.isfinite(norms64)
    norm_stats = {
        "mean_norm": float(norms64[finite].mean()) if finite.any() else None,
        "median_norm": float(np.median(norms64[finite])) if finite.any() else None,
        "n_nonfinite_norms": int((~finite).sum()),
        "rms_norm_expected_sqrt_d": float(np.sqrt(h.shape[1])),
        "note": "hlast is NOT LayerNorm/RMSNorm-normalised (sqrt(2048)=45.25 would hold for RMS-normed "
        "states; measured median is far above). Epsilon calibration and diameter comparisons must "
        "account for this (P04-D-015).",
    }
    print(norm_stats)

    khat = twonn_khat(np.asarray(h[:4000], dtype=np.float32))
    n = len(h)
    eps_min_stat = n ** (-1.0 / khat)
    # diameter proxy: median pairwise distance on a subsample
    sub = np.asarray(h[:1000], dtype=np.float32)
    dmat = np.linalg.norm(sub[:, None, :] - sub[None, :, :], axis=-1)
    diam_proxy = float(np.median(dmat))
    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_scale_analysis.py",
        "input": str(HLAST),
        "n": n,
        "norm_stats": norm_stats,
        "khat_twoNN": khat,
        "eps_min_stat": eps_min_stat,
        "eps_min_stat_rel_diameter": eps_min_stat / diam_proxy if diam_proxy else None,
        "diameter_proxy_median_pairwise": diam_proxy,
        "pre_freeze_decision": (
            "BAND_EMPTY_LIKELY"
            if eps_min_stat > 4.21e-6
            else "BAND_NONEMPTY"
        ),
        "note": (
            "eps_overlap from the overnight session was 4.21e-6 (human-derived). The pre-registered "
            "label-free replacement (quantile of kNN distances in c-coordinates) is computed in the "
            "construction step. If [eps_min_stat, eps_overlap] is empty, the E12 target switch "
            "(H0-cluster/Reeb graph + holonomy) is activated - pre-registered, not ad hoc."
        ),
    }
    (OUT / "khat.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("khat_twoNN", "eps_min_stat", "eps_min_stat_rel_diameter", "pre_freeze_decision")}, indent=2))
    print(f"written: {OUT / 'khat.json'}")


if __name__ == "__main__":
    main()
