"""
P04: S¹-Loecher als Funktion von eps.

Klassen = humane Paraphrasen-Klassen (MRPC/PAWS Paare -> Komponenten, CounterFact Familien).
Pro Klasse: spread = max paarweise behavioral-TV. eps-Schwelle: Klasse kollabiert
(-> k-1 S¹-Loecher) gdw spread < eps. Sweep eps -> S¹-Loecher-Kurve.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE = Path("results/paraphrase_classes")
OUT = Path("results/P04_phase1_content_quotient")
VOCAB = 130560
K = 3000


def get_classes(name: str) -> list[list[int]]:
    t = json.loads((BASE / f"{name}_texts.json").read_text(encoding="utf-8"))
    if "pairs" in t:
        adj = defaultdict(list)
        for i, j in t["pairs"]:
            adj[int(i)].append(int(j)); adj[int(j)].append(int(i))
        comps, seen = [], set()
        for start in list(adj):
            if start in seen:
                continue
            comp, stack = [], [start]; seen.add(start)
            while stack:
                x = stack.pop(); comp.append(x)
                for y in adj[x]:
                    if y not in seen:
                        seen.add(y); stack.append(y)
            if len(comp) >= 2:
                comps.append(comp)
        return comps
    elif "fam_map" in t:
        fam = defaultdict(list)
        for i, (f, _) in enumerate(t["fam_map"]):
            fam[int(f)].append(i)
        return [m for m in fam.values() if len(m) >= 2]
    return []


def main() -> None:
    names = ["mrpc", "paws", "counterfact"]
    texts_lens = [len(json.loads((BASE / f"{n}_texts.json").read_text())["texts"]) for n in names]
    offsets = np.cumsum([0] + texts_lens)

    classes = []  # globale Indizes
    for k, name in enumerate(names):
        for c in get_classes(name):
            classes.append([offsets[k] + x for x in c])

    # f = behavioral (global top-K renormiert)
    acc = np.zeros(VOCAB, dtype=np.float64)
    rows = []
    for k, name in enumerate(names):
        y = np.memmap(BASE / f"{name}_y.f16", dtype=np.float16, mode="r", shape=(texts_lens[k], VOCAB))
        for i in range(texts_lens[k]):
            row = np.exp(y[i].astype(np.float32) - y[i].max()); row /= row.sum()
            rows.append(row); acc += row / sum(texts_lens)
    gt = np.argsort(-acc)[:K]
    P = np.array([r[gt] for r in rows], dtype=np.float32); P /= P.sum(axis=1, keepdims=True)

    # spread pro Klasse (max paarweise TV)
    spreads = []
    for c in classes:
        dmax = 0.0
        for a in range(len(c)):
            for b in range(a + 1, len(c)):
                d = 0.5 * float(np.abs(P[c[a]] - P[c[b]]).sum())
                dmax = max(dmax, d)
        spreads.append((len(c), dmax))

    # Sweep eps -> S¹-Loecher
    smax = max(s[1] for s in spreads)
    eps_grid = np.linspace(0, smax * 1.2, 41)
    curve = []
    for eps in eps_grid:
        holes = sum(k - 1 for k, sp in spreads if sp < eps)
        n_collapsed = sum(1 for k, sp in spreads if sp < eps)
        curve.append({"eps": float(eps), "S1_holes": holes, "classes_collapsed": n_collapsed})

    out = {
        "n_classes": len(spreads),
        "class_size_max": max(s[0] for s in spreads),
        "spread_min": float(min(s[1] for s in spreads)),
        "spread_max": float(smax),
        "total_possible_holes": sum(k - 1 for k, _ in spreads),
        "curve": curve,
    }
    (OUT / "holes_vs_eps.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
