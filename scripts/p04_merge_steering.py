"""Merge the two steering shards into the final verdict JSON."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "P04_phase2_quotient"


def main() -> None:
    shards = sorted(OUT.glob("steering_shard[01].json"))
    if len(shards) < 2:
        print(f"nur {len(shards)} Shards da:", [s.name for s in shards])
        return
    ds = [json.loads(s.read_text(encoding="utf-8")) for s in shards]
    keys = ds[0]["basin_flip_rates"].keys()
    rates = {k: float(sum(d["basin_flip_rates"][k] for d in ds) / len(ds)) for k in keys}
    lda = (rates["lda_pos"] + rates["lda_neg"]) / 2
    md = (rates["md_pos"] + rates["md_neg"]) / 2
    rnd = (rates["rand_pos"] + rates["rand_neg"]) / 2
    verdict = (
        "MD_CAUSALLY_EFFECTIVE" if md > 2.0 * rnd and md > lda
        else ("LDA_EFFECTIVE" if lda > 2.0 * rnd else "NO_AXIS_EFFECTIVE")
    )
    result = {
        "script": "p04_merge_steering.py",
        "n_shards": len(ds),
        "basin_flip_rates": rates,
        "lda_mean": lda, "md_mean": md, "rand_mean": rnd,
        "ratio_lda_over_rand": lda / (rnd + 1e-12),
        "ratio_md_over_rand": md / (rnd + 1e-12),
        "verdict": verdict,
        "shards": [str(s) for s in shards],
    }
    (OUT / "steering_test.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
