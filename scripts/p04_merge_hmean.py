"""Merge the hmean cross-model parts into the final JSON (foreground-run helper)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "P04_phase2_quotient"


def main() -> None:
    parts = sorted(OUT.glob("hmean_part*.json"))
    if not parts:
        raise SystemExit("no hmean_part*.json files")
    res: dict = {}
    for p in parts:
        res.update(json.loads(p.read_text(encoding="utf-8"))["results"])
    merged = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_crossmodel_hmean.py (merged parts)",
        "status": "PRELIMINARY (hmean not hlast, K23); human pairs = validation score only; 7 independent families",
        "seed": 20261103,
        "results": res,
        "n_models_independent": sum(1 for v in res.values() if "dominance_P_human_lt_random" in v),
    }
    (OUT / "hmean_crossmodel.json").write_text(
        json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"merged {len(parts)} parts; n_models_independent = {merged['n_models_independent']}")
    for slug, v in sorted(res.items()):
        if "dominance_P_human_lt_random" in v:
            print(
                f"{slug} (d={v['dim']}): dom={v['dominance_P_human_lt_random']:.3f} "
                f"med_h={v['median_d_human']:.3f} med_r={v['median_d_random']:.3f} "
                f"norm={v['median_norm']:.1f}"
            )


if __name__ == "__main__":
    main()
