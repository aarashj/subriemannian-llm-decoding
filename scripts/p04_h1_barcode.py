"""
P04: H1-Barcode des Behavioral-Raums (korrektes Bild der S¹-Loecher).

Jedes S¹-Loch = Intervall [Geburt, Tod] in der VR-Filtration. Loecher werden bei
kleinem eps geboren und bei groesserem eps zugeschuettet (S¹ sinkt mit eps).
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

    acc = np.zeros(VOCAB, dtype=np.float64)
    rows = []
    for k, name in enumerate(names):
        y = np.memmap(BASE / f"{name}_y.f16", dtype=np.float16, mode="r", shape=(texts_lens[k], VOCAB))
        for i in range(texts_lens[k]):
            row = np.exp(y[i].astype(np.float32) - y[i].max()); row /= row.sum()
            rows.append(row); acc += row / n_total
    gt = np.argsort(-acc)[:K]
    P = np.array([r[gt] for r in rows], dtype=np.float32); P /= P.sum(axis=1, keepdims=True)
    P = P[s]

    D = squareform(pdist(P, metric="cityblock")) * 0.5
    dgms = ripser(D, metric="precomputed", maxdim=1, do_cocycles=False)["dgms"]

    # H1: endliche Balken -> [Geburt, Tod]
    h1 = dgms[1][np.isfinite(dgms[1][:, 1])]
    h1 = h1[h1[:, 1] - h1[:, 0] > 1e-12]
    bars = [{"birth": float(b), "death": float(d), "persistence": float(d - b)} for b, d in h1]
    bars.sort(key=lambda x: x["birth"])

    out = {
        "n": N,
        "metric": "behavioral TV",
        "n_H1_bars": len(bars),
        "birth_min": float(h1[:, 0].min()) if len(h1) else 0.0,
        "birth_max": float(h1[:, 0].max()) if len(h1) else 0.0,
        "death_min": float(h1[:, 1].min()) if len(h1) else 0.0,
        "death_max": float(h1[:, 1].max()) if len(h1) else 0.0,
        "persistence_max": float((h1[:, 1] - h1[:, 0]).max()) if len(h1) else 0.0,
        "bars": bars,
    }
    (OUT / "h1_barcode.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ["n", "n_H1_bars", "birth_min", "birth_max", "death_min", "death_max", "persistence_max"]}, indent=2))


if __name__ == "__main__":
    main()
