"""
P04: Topologie pro Klasse (MiniCPM) + Between/Within-Trennung ueber mehrere LLMs.

1) MiniCPM: pro Klasse Groesse k, S¹-Loecher (k-1), Durchmesser (max paarweise Distanz),
   Spread (median). Top-20 Klassen nach Durchmesser (Kandidaten fuer den 'Loop').
2) Andere LLMs (aus gecachten hmean, letzte Schicht): within-median, between-min (Zentroid),
   Verhaeltnis between/within — welches LLM trennt die Klassen am besten.

CUDA: alle Distanzen via torch auf GPU.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

BASE = Path("results/paraphrase_classes")
OUT = Path("results/P04_phase1_content_quotient")
DEV = "cuda:0" if torch.cuda.is_available() else "cpu"


def get_classes(name: str) -> list[list[int]]:
    t = json.loads((BASE / f"{name}_texts.json").read_text(encoding="utf-8"))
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


def load_rep(model_files):
    """Lade Repraesentation (mrpc+paws+counterfact) als torch-Tensor auf GPU."""
    parts = []
    for f in model_files:
        p = BASE / f
        if not p.exists():
            continue
        a = np.load(p).astype(np.float32)
        if a.ndim == 3:  # hmean (n, layers, d) -> letzte Schicht
            a = a[:, -1, :]
        parts.append(torch.from_numpy(a))
    return torch.cat(parts, axis=0).to(DEV)


def within_dists(H, classes):
    """Alle Within-Class-Distanzen (upper-triangle je Klasse), auf GPU."""
    out = []
    for c in classes:
        if len(c) >= 2:
            D = torch.cdist(H[c], H[c])
            iu = torch.triu_indices(len(c), len(c), offset=1)
            out.append(D[iu[0], iu[1]])
    return torch.cat(out) if out else torch.zeros(0, device=DEV)


def main() -> None:
    names = ["mrpc", "paws", "counterfact"]
    lens = [len(json.loads((BASE / f"{n}_texts.json").read_text())["texts"]) for n in names]
    off = np.cumsum([0] + lens)
    classes = []
    for k, n in enumerate(names):
        for c in get_classes(n):
            classes.append([off[k] + x for x in c])

    # --- 1) MiniCPM Topologie pro Klasse ---
    H = load_rep([f"{n}_hlast.npy" for n in names])
    wd = within_dists(H, classes)
    sizes = np.array([len(c) for c in classes])
    # pro Klasse: Durchmesser (max pairwise) + Spread (median)
    diam = []
    for c in classes:
        if len(c) >= 2:
            D = torch.cdist(H[c], H[c])
            iu = torch.triu_indices(len(c), len(c), offset=1)
            d = D[iu[0], iu[1]].cpu().numpy()
            diam.append((float(d.max()), float(np.median(d)), len(c)))
    diam.sort(reverse=True)
    topo = {
        "n_classes": int(len(classes)),
        "n_within_pairs": int(len(wd)),
        "total_S1_holes": int(sum(k - 1 for k in sizes)),
        "class_size_dist": {str(k): int((sizes == k).sum()) for k in sorted(set(sizes.tolist()))},
        "within_min": float(wd.min()), "within_median": float(np.median(wd.detach().cpu().numpy())), "within_max": float(wd.max()),
        "top20_by_diameter": [{"diameter": d, "median": m, "size": s} for d, m, s in diam[:20]],
    }

    # --- 2) Between/Within fuer mehrere LLMs ---
    models = {
        "MiniCPM5-2B": [f"{n}_hlast.npy" for n in names],
        "Qwen2.5-7B": [f"{n}_qwen2.5_7b_hmean.npy" for n in names],
        "Mistral-7B": [f"{n}_mistral_7b_hmean.npy" for n in names],
        "Pythia-2.8B": [f"{n}_pythia_2.8b_hmean.npy" for n in names],
        "SmolLM-1.7B": [f"{n}_smollm_1.7b_hmean.npy" for n in names],
        "TinyLlama-1.1B": [f"{n}_tinyllama_1.1b_hmean.npy" for n in names],
        "GPT2-medium": [f"{n}_gpt2_medium_hmean.npy" for n in names],
        "MiniCPM-Grassmann": [f"{n}_mc_grassmann_iso_hmean.npy" for n in names],
        "MiniCPM-LM-only": [f"{n}_mc_lm_only_42_hmean.npy" for n in names],
    }
    sep = {}
    for name, files in models.items():
        try:
            Hm = load_rep(files)
            if Hm.shape[0] == 0:
                continue
            wd_m = within_dists(Hm, classes)
            cent = torch.stack([Hm[c].mean(0) for c in classes])
            Dc = torch.cdist(cent, cent)
            Dc.fill_diagonal_(float("inf"))
            between_min = float(Dc.min())
            sep[name] = {
                "within_median": float(np.median(wd_m.detach().cpu().numpy())),
                "between_min": between_min,
                "ratio_between_within": between_min / max(float(np.median(wd_m.detach().cpu().numpy())), 1e-12),
            }
        except Exception as e:
            sep[name] = {"error": str(e)[:120]}

    result = {"topology_minicpm": topo, "separation_by_model": sep}
    (OUT / "llm_separation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
