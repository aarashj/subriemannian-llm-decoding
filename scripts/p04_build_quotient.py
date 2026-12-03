"""
P04: Quotientenraum Q(eps) konkret bauen und SPEICHERN.

Relation = LLM-eigene Aequivalenz: f(p)=softmax(W_U h(p)), Distanz = TV.
eps = Median der Within-Class-TV (humane Paare). Q(eps) = eps-Aequivalenzklassen.
Speichert classes, representatives, humane-Paar-Zuordnung.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist, squareform

BASE = Path("results/paraphrase_classes")
OUT = Path("results/P04_phase1_content_quotient")
VOCAB = 130560
K = 3000


def main() -> None:
    names = ["mrpc", "paws", "counterfact"]
    texts_lens = [len(json.loads((BASE / f"{n}_texts.json").read_text())["texts"]) for n in names]
    n_total = sum(texts_lens)
    offsets = np.cumsum([0] + texts_lens)

    # humane Paare (global)
    pairs_global = []
    for k, name in enumerate(names):
        t = json.loads((BASE / f"{name}_texts.json").read_text(encoding="utf-8"))
        if "pairs" in t:
            pairs_global += [(offsets[k] + i, offsets[k] + j) for i, j in t["pairs"]]
        elif "fam_map" in t:
            fam = {}
            for i, (f, _) in enumerate(t["fam_map"]):
                fam.setdefault(f, []).append(offsets[k] + i)
            for m in fam.values():
                for a in range(len(m)):
                    for b in range(a + 1, len(m)):
                        pairs_global.append((m[a], m[b]))

    # f = Next-Token-Verteilung (globaler Top-K, renormiert), aus y.f16
    ys = [np.memmap(BASE / f"{n}_y.f16", dtype=np.float16, mode="r", shape=(texts_lens[k], VOCAB)) for k, n in enumerate(names)]
    acc = np.zeros(VOCAB, dtype=np.float64)
    rows = []
    for k in range(len(names)):
        for i in range(texts_lens[k]):
            row = np.exp(ys[k][i].astype(np.float32) - ys[k][i].max())
            row /= row.sum()
            rows.append(row)
            acc += row / n_total
    global_top = np.argsort(-acc)[:K]
    P = np.array([r[global_top] for r in rows], dtype=np.float32)
    P /= P.sum(axis=1, keepdims=True)

    # TV-Distanz (nur Paare + Stichprobe Nicht-Paare; volles n^2 zu gross)
    pair_d = [0.5 * float(np.abs(P[i] - P[j]).sum()) for i, j in pairs_global]
    eps = float(np.median(pair_d))
    print(f"n={n_total}, n_pairs={len(pairs_global)}, eps={eps:.6f}", flush=True)

    # eps-Graph auf den Paaren (union-find nur ueber die Kanten mit d<=eps)
    parent = list(range(n_total))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    # alle Kanten mit d<=eps (squareform + np.where, dann union-find)
    Dfull = squareform(pdist(P, metric="cityblock")) * 0.5
    ii, jj = np.where(Dfull <= eps)
    for a, b in zip(ii, jj):
        if a < b:
            union(int(a), int(b))

    classes = {}
    for i in range(n_total):
        classes.setdefault(find(i), []).append(i)
    class_list = list(classes.values())
    reps = np.array([P[c].mean(axis=0) for c in class_list], dtype=np.float32)

    out = {
        "relation": "behavioral f (TV)",
        "eps": eps,
        "n_points": n_total,
        "n_classes": len(class_list),
        "n_singletons": sum(1 for c in class_list if len(c) == 1),
        "class_sizes_sorted": sorted((len(c) for c in class_list), reverse=True)[:30],
        "pairs_in_same_class": sum(1 for i, j in pairs_global if find(i) == find(j)),
        "n_pairs": len(pairs_global),
    }
    (OUT / "quotient_eps.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    np.save(OUT / "quotient_eps_reps.npy", reps)
    (OUT / "quotient_eps_classes.json").write_text(json.dumps(class_list), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
