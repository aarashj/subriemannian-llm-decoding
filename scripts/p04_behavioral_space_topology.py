"""
P04: Topologie des Behavioral-Raums {f(p)} (LLM-eigene Aequivalenz, TV-Metrik).

Vektorisiert: globaler Top-K-Token-Raum (K=3000), jeder Punkt = renormierter
Wahrscheinlichkeitsvektor; TV = 0.5 * L1 via scipy pdist. VR H1.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from ripser import ripser
from scipy.spatial.distance import pdist, squareform

BASE = Path("results/paraphrase_classes")
OUT = Path("results/P04_phase1_content_quotient")
VOCAB = 130560
K = 3000
N = 2000


def main() -> None:
    names = ["mrpc", "paws", "counterfact"]
    texts_lens = [len(json.loads((BASE / f"{n}_texts.json").read_text())["texts"]) for n in names]
    n_total = sum(texts_lens)
    offsets = np.cumsum([0] + texts_lens)

    rng = np.random.default_rng(0)
    s = rng.choice(n_total, size=N, replace=False)

    # pro Punkt: volle Zeile laden, globalen Token-Rang mitzaehlen
    ys = [np.memmap(BASE / f"{n}_y.f16", dtype=np.float16, mode="r", shape=(texts_lens[k], VOCAB)) for k, n in enumerate(names)]
    acc = np.zeros(VOCAB, dtype=np.float64)  # mittlere Wahrscheinlichkeit pro Token (fuer globales Top-K)
    rows = []
    for i in s:
        k = int(np.searchsorted(offsets, i, side="right") - 1)
        li = int(i - offsets[k])
        row = np.exp(ys[k][li].astype(np.float32) - ys[k][li].max())
        row /= row.sum()
        rows.append(row)
        acc += row / N
    global_top = np.argsort(-acc)[:K]
    P = np.array([r[global_top] for r in rows], dtype=np.float32)
    P /= P.sum(axis=1, keepdims=True)  # renormiert auf globalem Top-K

    D = squareform(pdist(P, metric="cityblock")) * 0.5  # TV

    dgms = ripser(D, metric="precomputed", maxdim=1, do_cocycles=False)["dgms"]
    out = {"metric": "behavioral TV (global top-3000)", "n": N, "K": K}
    for dim, dgm in enumerate(dgms):
        f = dgm[np.isfinite(dgm[:, 1])]
        pers = f[:, 1] - f[:, 0]
        pers = pers[pers > 1e-10]
        out[f"H{dim}_bars"] = int(len(pers))
        out[f"H{dim}_max_pers"] = float(pers.max()) if len(pers) else 0.0
        out[f"H{dim}_total_pers"] = float(pers.sum()) if len(pers) else 0.0

    (OUT / "behavioral_space_topology.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
