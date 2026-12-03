"""P04 cross-model basin analysis: same-basin ratios across the 12-model pool.

Aggregates results/P04_phase2_quotient/basins_<slug>.json (MiniCPM + 11)
into a comparison table: human-vs-random same-basin ratio per family, giant
attractor share, and the verdict vs the universal-dominance baseline.

Output: results/P04_phase2_quotient/crossmodel_basins.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from token_topology.paths import resolve_phase2

OUT = ROOT / "results" / "P04_phase2_quotient"

SLUGS = [
    "minicpm5_2b", "qwen2.5_0.5b", "qwen2.5_1.5b", "qwen2.5_3b", "glm_edge_1.5b",
    "tinyllama_1.1b", "ds_r1_llama_8b", "smollm2_1.7b", "opt_1.3b", "gpt2_medium",
    "mistral_7b", "pythia_1.4b",
]


def _extract_split(d: dict, flat_key: str, nested_basin_key: str, nested_rate_key: str) -> dict:
    """Support both crossmodel_basins flat schema and Phase-2 nested basins.json schema."""
    if flat_key in d and isinstance(d[flat_key], dict):
        return d[flat_key]
    basins = d.get("basins", {}).get(nested_basin_key, {})
    rates = d.get("same_basin_rates", {}).get(nested_rate_key, {})
    merged: dict = {}
    if isinstance(basins, dict):
        merged.update(basins)
    if isinstance(rates, dict):
        merged.update(rates)
    return merged


def main() -> None:
    rows = {}
    for slug in SLUGS:
        fname = "basins.json" if slug == "minicpm5_2b" else f"basins_{slug}.json"
        p = resolve_phase2(fname)
        if not p.exists():
            rows[slug] = {"status": "MISSING"}
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        n_total = d.get("settings", {}).get("n") or d.get("n") or 5344
        t50 = _extract_split(d, "T50", "exact_T50", "exact_T50")
        last = _extract_split(d, "last", "last_token_attractor", "last_token")
        rows[slug] = {
            "T50_ratio": t50.get("ratio"),
            "T50_giant_share": (t50.get("largest_basin", 0) / n_total) if t50 else None,
            "T50_n_basins": t50.get("n_basins"),
            "last_ratio": last.get("ratio"),
            "last_giant_share": (last.get("largest_basin", 0) / n_total) if last else None,
        }
    ratios = [(s, r["T50_ratio"]) for s, r in rows.items() if r.get("T50_ratio") is not None]
    n_above_2 = sum(1 for _, x in ratios if x >= 2.0)
    result = {
        "script": "scripts/p04_crossmodel_basin_analysis.py",
        "results": rows,
        "n_models": len(rows),
        "n_ratio_ge_2": n_above_2,
        "ratio_range": [min(x for _, x in ratios), max(x for _, x in ratios)] if ratios else None,
        "verdict_note": "T50-ratio=undefiniert wo random_same_basin=0 (Becken fast nur Singletons: menschliche Paare teilen Becken nur selten, Zufall nie). Vergleichsgroesse: last-token-ratio + giant-share.",
    }
    (OUT / "crossmodel_basins.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"n={len(rows)}")
    for s, r in sorted(rows.items()):
        if r.get("status"):
            print(f"{s:16s} {r['status']}")
            continue
        t50 = f"T50={r['T50_ratio']:.1f}" if r["T50_ratio"] is not None else "T50=undef(rr=0)"
        last_s = f"{r['last_ratio']:.2f}" if r.get("last_ratio") is not None else "undef"
        giant_s = f"{r['T50_giant_share']:.2f}" if r.get("T50_giant_share") is not None else "undef"
        print(f"{s:16s} {t50}  last={last_s}  giant={giant_s}")


if __name__ == "__main__":
    main()
