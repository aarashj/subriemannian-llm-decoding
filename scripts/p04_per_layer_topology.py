"""
P04: Per-Schicht-Topologieprofil — welche LLM-Groesse (Schicht) zeigt topologische Struktur.

Nutzt die GECACHTEN per-Schicht mean-pooled Hidden-States (mrpc/paws/counterfact).
Pro Schicht (43): VR-Persistenz H1 (cosinus) auf 2000er-Sample, gegen isotrope
Gauss-Null (gleiche Groesse/Dimension). CPU-bound, multiprocessing (~80 % Last).

Kein GPU-Forward noetig (Daten gecacht).
"""
from __future__ import annotations

import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from ripser import ripser

BASE = Path("results/paraphrase_classes")
OUT = Path("results/P04_phase1_content_quotient")


def vr_h1_cosine(X: np.ndarray) -> tuple[int, float]:
    X = X.astype(np.float32)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    D = 1.0 - X @ X.T
    D = D.astype(np.float64)
    np.fill_diagonal(D, 0.0)
    dgm = ripser(D, metric="precomputed", maxdim=1, do_cocycles=False)["dgms"][1]
    f = dgm[np.isfinite(dgm[:, 1])]
    pers = f[:, 1] - f[:, 0]
    pers = pers[pers > 1e-8]
    return int(len(pers)), (float(pers.max()) if len(pers) else 0.0)


def main() -> None:
    Hs = [np.load(BASE / f"{name}_hmean.npy", mmap_mode="r") for name in ["mrpc", "paws", "counterfact"]]
    n_total = sum(h.shape[0] for h in Hs)
    n_layers = Hs[0].shape[1]
    d = Hs[0].shape[2]

    rng = np.random.default_rng(0)
    n_s = 2000
    s = rng.choice(n_total, size=n_s, replace=False)

    # subsample across sources
    X = np.zeros((n_s, n_layers, d), dtype=np.float32)
    offsets = np.cumsum([0] + [h.shape[0] for h in Hs])
    for k, h in enumerate(Hs):
        mask = (s >= offsets[k]) & (s < offsets[k + 1])
        X[mask] = h[s[mask] - offsets[k]]

    # isotrope Null
    G = rng.normal(size=(n_s, d)).astype(np.float32)
    null_bars, null_max = vr_h1_cosine(G)

    layers = [X[:, l, :] for l in range(n_layers)]
    with Pool(processes=10) as pool:
        res = pool.map(vr_h1_cosine, layers)

    out = {
        "n_total": int(n_total), "n_sample": n_s, "n_layers": int(n_layers), "d": int(d),
        "metric": "cosine (mean-pooled hidden state per layer)",
        "null_H1_bars": null_bars, "null_H1_max_pers": null_max,
        "per_layer": {str(l): {"H1_bars": b, "H1_max_pers": m} for l, (b, m) in enumerate(res)},
    }
    (OUT / "per_layer_topology.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
