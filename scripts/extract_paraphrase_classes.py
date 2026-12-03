"""Extract paraphrase classes from MRPC, PAWS, CounterFact (the papers' datasets)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from datasets import load_dataset

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from p04_prepare_datasets import iter_mrpc_positive_pairs, iter_paws_positive_pairs

OUT = Path("results/paraphrase_classes")
OUT.mkdir(parents=True, exist_ok=True)


def components(pairs):
    # union-find over sentences
    parent = {}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in pairs:
        for x in (a, b):
            parent.setdefault(x, x)
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    comp = {}
    for x in parent:
        comp.setdefault(find(x), []).append(x)
    return list(comp.values())


def stats(name, pairs, n_total):
    comps = components(pairs)
    sizes = sorted([len(c) for c in comps], reverse=True)
    res = {
        "dataset": name,
        "n_pairs": len(pairs),
        "n_rows_total": n_total,
        "n_classes": len(comps),
        "size_max": sizes[0] if sizes else 0,
        "size_median": sizes[len(sizes) // 2] if sizes else 0,
        "n_classes_size1": sum(1 for s in sizes if s == 1),
        "n_classes_ge5": sum(1 for s in sizes if s >= 5),
        "example_classes": [c[:8] for c in comps[:5]],
    }
    return res


def main():
    results = []

    # MRPC
    pairs, tot = iter_mrpc_positive_pairs(("train", "validation", "test"))
    results.append(stats("mrpc", pairs, tot))

    # PAWS
    try:
        pairs, tot = iter_paws_positive_pairs()
        results.append(stats("paws", pairs, tot))
    except Exception as e:
        results.append({"dataset": "paws", "error": str(e)[:120]})

    # CounterFact families
    ds = load_dataset("azhx/counterfact", split="train")
    families = []
    for r in ds:
        rr = r["requested_rewrite"]
        fam = [rr["prompt"].format(rr["subject"])]
        for p in r.get("paraphrase_prompts") or []:
            if isinstance(p, str) and p.strip():
                fam.append(p)
        families.append(fam)
    sizes = sorted([len(f) for f in families], reverse=True)
    results.append({
        "dataset": "counterfact",
        "n_facts": len(families),
        "family_size_max": sizes[0],
        "family_size_min": sizes[-1],
        "family_size_median": sizes[len(sizes) // 2],
        "example_families": families[:3],
    })

    (OUT / "paraphrase_classes.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
