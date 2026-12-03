"""
P04: Between/Within-Trennung pro Hidden-State-Schicht (MiniCPM).

Frage: welche Schicht trennt die Paraphrasen-Klassen am besten (between/within maximal)?
Nutzt die gecachten per-Schicht mean-pooled Hidden-States (mrpc/paws/counterfact hmean).
CUDA: torch.cdist auf GPU.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from token_topology.paths import resolve_paraphrase

OUT = ROOT / "results" / "P04_phase1_content_quotient"
DEV = "cuda:0" if torch.cuda.is_available() else "cpu"


def get_classes(name: str) -> list[list[int]]:
    t = json.loads(resolve_paraphrase(f"{name}_texts.json").read_text(encoding="utf-8"))
    if "pairs" in t:
        adj = defaultdict(list)
        for i, j in t["pairs"]:
            adj[int(i)].append(int(j)); adj[int(j)].append(int(i))
        comps, seen = [], set()
        for s in list(adj):
            if s in seen:
                continue
            comp, st = [], [s]; seen.add(s)
            while st:
                x = st.pop(); comp.append(x)
                for y in adj[x]:
                    if y not in seen:
                        seen.add(y); st.append(y)
            if len(comp) >= 2:
                comps.append(comp)
        return comps
    fam = defaultdict(list)
    for i, (f, _) in enumerate(t["fam_map"]):
        fam[int(f)].append(i)
    return [m for m in fam.values() if len(m) >= 2]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    names = ["mrpc", "paws", "counterfact"]
    lens = [len(json.loads(resolve_paraphrase(f"{n}_texts.json").read_text(encoding="utf-8"))["texts"]) for n in names]
    off = np.cumsum([0] + lens)
    classes = []
    for k, n in enumerate(names):
        for c in get_classes(n):
            classes.append([off[k] + x for x in c])

    # per-Schicht hmean: (n_total, layers, d)
    parts = [np.load(resolve_paraphrase(f"{n}_hmean.npy"), mmap_mode="r").astype(np.float32) for n in names]
    n_layers = parts[0].shape[1]
    H = np.concatenate(parts, axis=0)  # (n_total, 43, d)

    per_layer = {}
    for l in range(n_layers):
        Hl = torch.from_numpy(H[:, l, :]).to(DEV)  # (n, d)
        # within: median der Within-Class-Distanzen
        wd = []
        for c in classes:
            if len(c) >= 2:
                D = torch.cdist(Hl[c], Hl[c])
                iu = torch.triu_indices(len(c), len(c), offset=1)
                wd.append(D[iu[0], iu[1]])
        wd = torch.cat(wd)
        within_med = float(np.median(wd.detach().cpu().numpy()))
        # between: centroid distances (also report nonzero min & median in case exact-duplicate centroids collapse layer-0 min)
        cent = torch.stack([Hl[c].mean(0) for c in classes])
        Dc = torch.cdist(cent, cent)
        Dc.fill_diagonal_(float("inf"))
        between_min = float(Dc.min())
        iu_c = torch.triu_indices(len(classes), len(classes), offset=1, device=Dc.device)
        upper_c = Dc[iu_c[0], iu_c[1]]
        nonzero_c = upper_c[upper_c > 1e-8]
        between_min_nz = float(nonzero_c.min()) if len(nonzero_c) else 0.0
        between_med = float(upper_c.median())
        per_layer[str(l)] = {
            "within_median": within_med,
            "between_min": between_min,
            "between_min_nonzero": between_min_nz,
            "between_median": between_med,
            "n_zero_between_pairs": int((upper_c <= 1e-8).sum()),
            "ratio": between_min / max(within_med, 1e-12),
            "ratio_nonzero": between_min_nz / max(within_med, 1e-12),
            "ratio_median": between_med / max(within_med, 1e-12),
        }
        del Hl, wd, cent, Dc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    best = max(per_layer, key=lambda l: per_layer[l]["ratio"])
    out = {"n_layers": n_layers, "per_layer": per_layer,
           "best_layer": best, "best_ratio": per_layer[best]["ratio"]}
    (OUT / "layer_separation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"best_layer": best, "best_ratio": per_layer[best]["ratio"],
                      "ratio_per_layer": {l: round(v["ratio"], 3) for l, v in per_layer.items()}}, indent=2))


if __name__ == "__main__":
    main()
