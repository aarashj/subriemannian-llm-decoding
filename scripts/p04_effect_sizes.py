"""Compute effect sizes + 95% CIs for the corrected P04 claims (C12-C16) from the result files.

Rule 6: effect size + 95% CI + effective n. Output: results/P04_phase2_quotient/effect_sizes.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from token_topology.paths import resolve_phase2

OUT = ROOT / "results" / "P04_phase2_quotient"

SLUGS = ['qwen2.5_0.5b', 'qwen2.5_1.5b', 'qwen2.5_3b', 'glm_edge_1.5b', 'tinyllama_1.1b',
         'ds_r1_llama_8b', 'smollm2_1.7b', 'opt_1.3b', 'mistral_7b', 'pythia_1.4b', 'gpt2_medium']


def bootstrap_mean_ci(x: np.ndarray, n_boot: int = 20000, seed: int = 20261103) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(x, size=len(x), replace=True).mean() for _ in range(n_boot)])
    return float(x.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def wilson(p: float, n: int) -> tuple[float, float]:
    z = 1.959964
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def paired_ci(diffs: np.ndarray) -> tuple[float, float, float]:
    m = diffs.mean()
    se = diffs.std(ddof=1) / np.sqrt(len(diffs))
    t = 1.984  # t(0.975, df~100)
    return float(m), float(m - t * se), float(m + t * se)


def main() -> None:
    res = {}

    # C12: family means of per-point r_eff (M=64), n=11 families
    fam_means = []
    for s in SLUGS:
        d = json.load(open(resolve_phase2(f"fisher_{s}.json"), encoding="utf-8"))
        fam_means.append(d["r_eff"]["mean"])
    fam_means = np.array(fam_means)
    m, lo, hi = bootstrap_mean_ci(fam_means)
    res["C12"] = {
        "effect_size": f"mean per-point r_eff across 11 families: {m:.2f} (range {fam_means.min():.2f}-{fam_means.max():.2f}; d 896-4096 => active fraction 0.4-3%)",
        "ci95": f"bootstrap 95% CI of family means: [{lo:.2f}, {hi:.2f}] (n=11 families)",
        "effective_n": 11,
    }

    # C13: flip rates + Wilson CIs at alpha=0.01 (shard0; n=200)
    d = json.load(open(resolve_phase2("active_steering_v2_shard0.json"), encoding="utf-8"))
    r = d["results"]["0.01"]
    n = 200
    rows = []
    for name in ["md", "local_md", "active_pos", "active_neg", "rand"]:
        p = r[f"{name}_nextflip"]
        lo, hi = wilson(p, n)
        rows.append(f"{name} {p:.3f} [{lo:.3f}, {hi:.3f}]")
    ratio = r["local_md_nextflip"] / max(r["md_nextflip"], 1e-9)
    res["C13"] = {
        "effect_size": f"nextflip ratio local_md/md = {ratio:.0f}x and active_pos/md = {r['active_pos_nextflip']/max(r['md_nextflip'],1e-9):.0f}x at alpha=0.01 (14-60x across doses, shard0)",
        "ci95": "Wilson 95% CIs (n=200, alpha=0.01): " + "; ".join(rows),
        "effective_n": 400,
    }

    # C14: per-point tau_rel at eps=1e-4 (n=200)
    d = json.load(open(resolve_phase2("frobenius_v2.json"), encoding="utf-8"))
    taus = np.array(d["tau_rel_per_point_eps_1e-4"])
    med, lo, hi = float(np.median(taus)), float(np.quantile(taus, 0.025)), float(np.quantile(taus, 0.975))
    res["C14"] = {
        "effect_size": f"median tau_rel = {med:.3f} vs exactly-involutive top-3 null (tau_abs = 0.0) and linear-field null 0.707",
        "ci95": f"percentile 95% interval of per-point tau_rel: [{lo:.3f}, {hi:.3f}] (n=200)",
        "effective_n": 200,
    }

    # C15: paired H_final differences per prompt (n=100/shard)
    c15 = {}
    for sh in [0, 1]:
        d = json.load(open(resolve_phase2(f"tracking_v2_shard{sh}.json"), encoding="utf-8"))
        b = json.load(open(resolve_phase2(f"tracking_v2_baseline_shard{sh}.json"), encoding="utf-8"))
        asc = np.array(d["results"]["ascend"]["H_final_per_prompt"])
        desc = np.array(d["results"]["descend"]["H_final_per_prompt"])
        base = np.array(b["baseline"]["H_final_per_prompt"])
        # align by prompt order (same prompts per shard, same order)
        dd = desc - asc
        db = desc - base
        m1, lo1, hi1 = paired_ci(dd)
        m2, lo2, hi2 = paired_ci(db)
        c15[f"shard{sh}"] = {
            "mean_diff_descend_minus_ascend": m1,
            "ci95_descend_minus_ascend": [lo1, hi1],
            "mean_diff_descend_minus_baseline": m2,
            "ci95_descend_minus_baseline": [lo2, hi2],
            "n": len(dd),
        }
    res["C15"] = c15

    # C16: last-token same-basin ratio across families
    d = json.load(open(resolve_phase2("crossmodel_basins.json"), encoding="utf-8"))
    ratios = []
    for row in d.get("results", {}).values():
        if isinstance(row, dict) and row.get("last_ratio") is not None:
            ratios.append(row["last_ratio"])
    ratios = np.array(ratios)
    m, lo, hi = bootstrap_mean_ci(ratios)
    res["C16"] = {
        "effect_size": f"mean last-token same-basin ratio (human/random) = {m:.2f} across {len(ratios)} families (range {ratios.min():.2f}-{ratios.max():.2f}; chance = 1.0)",
        "ci95": f"bootstrap 95% CI: [{lo:.2f}, {hi:.2f}] (n={len(ratios)} families)",
        "effective_n": len(ratios),
    }

    (OUT / "effect_sizes.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
