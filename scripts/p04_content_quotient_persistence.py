"""
P04 Phase 1: content-quotient topology via H^0 projection + VR persistence.

c(p) = Pi_{H^0} h(p), where H^0 = ker delta^0 = the paraphrase-consistent
(content) subspace. For the simple incidence sheaf, Pi_{H^0} is the average
over each connected component of the paraphrase graph, so c(p) = the class
mean of the last-token hidden state. Collapsing each paraphrase class to its
mean realizes the quotient P/~ on the content coordinate.

Then: Vietoris-Rips persistence (H0/H1/H2) of the 138 class means in the
FULL 2048-dim (no lossy projection; 138 points make VR tractable exactly),
plus a within-class vs between-class separation diagnostic.

Output: results/P04_phase1_content_quotient/content_quotient_persistence.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from ripser import ripser

OUT = Path("results/P04_phase1_content_quotient")
OUT.mkdir(parents=True, exist_ok=True)

# --- 1. load ---
h = np.load("results/paraphrase_classes/mrpc_hlast.npy").astype(np.float32)  # 5344 x 2048
args = np.load("results/paraphrase_classes/mrpc_args.npy", allow_pickle=True).astype(np.int64)

# --- 2. content projection: class means (Pi_{H^0}) ---
classes = np.unique(args)
means = np.stack([h[args == c].mean(axis=0) for c in classes])  # n_classes x 2048

# --- 3. within-class spread (obstruction / paraphrase-varying part) ---
within = []
for c in classes:
    hc = h[args == c]
    m = hc.mean(axis=0, keepdims=True)
    within.append(float(np.mean(np.linalg.norm(hc - m, axis=1))))
within_std = np.array(within)

# between-class separation (nearest-class distance of means)
from scipy.spatial.distance import pdist, squareform
D = squareform(pdist(means))
np.fill_diagonal(D, np.inf)
between = D.min(axis=1)

# --- 4. VR persistence of the content quotient (class means, full 2048-dim) ---
res = ripser(means, maxdim=2, do_cocycles=False)
dgms = res["dgms"]


def summarize(dgm, name, thresh=1e-8):
    finite = dgm[np.isfinite(dgm[:, 1])]
    pers = finite[:, 1] - finite[:, 0]
    pers = pers[pers > thresh]
    return {
        "name": name,
        "n_bars": int(len(pers)),
        "max_persistence": float(pers.max()) if len(pers) else 0.0,
        "total_persistence": float(pers.sum()) if len(pers) else 0.0,
        "persistence_values_sorted": np.sort(pers)[::-1].tolist(),
    }


summary = {
    "paper": "P04",
    "phase": "1",
    "relation": "B (content fiber H^0), F (VR persistence)",
    "model": "openbmb/MiniCPM5-2B",
    "n_samples": int(len(h)),
    "n_classes": int(len(classes)),
    "d": int(h.shape[1]),
    "H0": summarize(dgms[0], "H0"),
    "H1": summarize(dgms[1], "H1"),
    "H2": summarize(dgms[2], "H2"),
    "within_class_mean_norm": float(np.mean(within_std)),
    "between_class_min_distance_mean": float(np.mean(between)),
    "collapse_ratio": float(np.mean(within_std) / max(np.mean(between), 1e-12)),
}

(OUT / "content_quotient_persistence.json").write_text(
    json.dumps(summary, indent=2), encoding="utf-8"
)
print(json.dumps(summary, indent=2))
