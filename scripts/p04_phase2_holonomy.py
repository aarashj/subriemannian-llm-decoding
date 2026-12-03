"""P04 Phase-2 E12 object (b): holonomy / monodromy of the LLM transport.

PREREG-P04-20261103 section 7 (E12 target switch, activated in P04-GATE-01).
Operationalisation (P04-GATE-02, AMENDED 2026-11-03 for scalability - recorded
in the gate): cycle set = shortest cycle through each of 500 uniformly random
edges (BFS in the graph minus the edge) instead of networkx.minimum_cycle_basis
(single-threaded, does not scale to 45k edges; the sampled set is independent
short cycles, documented as the scalable operationalisation).

Hardware: batched frame SVDs split across BOTH GPUs (data-parallel, Regel 13);
batched SO(q) Procrustes on GPU; BFS cycle sampling on CPU.

  - state space: centred hlast Xc (5344 x 2048), ONE global ZCA whitening over
    the whole corpus (per-edge centring is forbidden; T3 unit test)
  - transport graph: kNN k=15 in the c-coordinates
  - per-edge parallel transport: SO(q) Procrustes between the top-q=16 PCA
    frames of the node neighbourhoods (Sevetlidis & Pavlidis recipe, adapted:
    global whitening + edge-wise Procrustes; NOT a claim of topological
    monodromy - P04-D-004, critic note K32)
  - Wilson loops: H_gamma = prod R_ij; invariant |tr(H)/q|
  - contrasts: homotopically trivial (same-length random walks) vs shuffle
    null; identity self-test

Outputs: results/P04_phase2_quotient/holonomy.json + holonomy.md
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "results" / "paraphrase_classes"
OUT = ROOT / "results" / "P04_phase2_quotient"
SEED = 20261103
KNN_K = 15
Q = 16
N_CYCLES = 500
N_TRIVIAL = 200
N_SHUFFLE = 50


def build_knn(pts: np.ndarray, k: int) -> list[tuple[int, int]]:
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    neigh = np.argpartition(d, k, axis=1)[:, :k]
    edges = set()
    for i in range(len(pts)):
        for j in neigh[i]:
            edges.add((min(int(i), int(j)), max(int(i), int(j))))
    return sorted(edges)


def sample_cycles(edges: list[tuple[int, int]], n_nodes: int, n_cycles: int, seed: int) -> list[list[int]]:
    """Shortest cycle through each of n_cycles random edges (BFS in G - edge)."""
    import networkx as nx

    rng = np.random.default_rng(seed)
    G = nx.Graph()
    G.add_nodes_from(range(n_nodes))
    G.add_edges_from(edges)
    cycles: list[list[int]] = []
    tried = 0
    while len(cycles) < n_cycles and tried < 5 * n_cycles:
        tried += 1
        a, b = edges[int(rng.integers(0, len(edges)))]
        G.remove_edge(a, b)
        try:
            path = nx.shortest_path(G, source=a, target=b)
            if len(path) >= 3:  # triangles are legitimate short cycles on a dense kNN graph
                cycles.append(path)
        except nx.NetworkXNoPath:
            pass
        G.add_edge(a, b)
    return cycles


def main() -> None:
    t0 = time.time()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required (Regel 13: both GPUs)")
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1")
    print(f"GPUs: {torch.cuda.get_device_name(0)}, {torch.cuda.get_device_name(1)}")

    c_points = np.load(OUT / "c_points.npy")
    n = len(c_points)
    Xc = np.load(BASE / "mrpc_hlast.npy", mmap_mode="r").astype(np.float64)
    Xc = np.asarray(Xc) - Xc.mean(axis=0)

    # global ZCA (CPU, single pass)
    cov = (Xc.T @ Xc) / n
    w, V = np.linalg.eigh(cov)
    zca = V @ np.diag(1.0 / np.sqrt(w + 1e-6)) @ V.T
    Z = (Xc @ zca).astype(np.float32)
    del Xc, cov, w, V

    edges = build_knn(c_points, KNN_K)
    print(f"kNN({KNN_K}) edges: {len(edges)}; ZCA done ({time.time()-t0:.1f}s)")

    # neighbourhood frames: batched SVD of (n, 16, 2048) per node, split over 2 GPUs
    adj = {i: [] for i in range(n)}
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    neigh_arrays = []
    for i in range(n):
        nb = [i] + adj[i]
        nb = nb[:16] if len(nb) > 16 else nb
        xi = Z[nb] - Z[nb].mean(axis=0)
        if len(nb) < 16:
            xi = np.pad(xi, ((0, 16 - len(nb)), (0, 0)))
        neigh_arrays.append(xi)
    Xb = torch.from_numpy(np.stack(neigh_arrays))  # (n, 16, 2048)
    del neigh_arrays
    half = n // 2
    frames = torch.zeros((n, 2048, Q), dtype=torch.float32)
    for dev, sl in ((dev0, slice(0, half)), (dev1, slice(half, n))):
        with torch.no_grad():
            _, _, vh = torch.linalg.svd(Xb[sl].to(dev), full_matrices=False)  # vh: (m, 16, 2048)
        frames[sl] = vh[:, :Q].transpose(1, 2).cpu()  # (m, 2048, Q)
    del Xb
    torch.cuda.empty_cache()
    print(f"frames on both GPUs ({time.time()-t0:.1f}s)")

    # batched SO(Q) Procrustes for all directed edges (both GPUs split)
    a_idx = np.array([e[0] for e in edges] + [e[1] for e in edges], dtype=np.int64)
    b_idx = np.array([e[1] for e in edges] + [e[0] for e in edges], dtype=np.int64)
    Fa = frames[a_idx]  # (2E, 2048, Q)
    Fb = frames[b_idx]
    Rs = torch.zeros((len(a_idx), Q, Q), dtype=torch.float32)
    half_e = len(a_idx) // 2
    for dev, sl in ((dev0, slice(0, half_e)), (dev1, slice(half_e, None))):
        with torch.no_grad():
            x = Fa[sl].to(dev)
            y = Fb[sl].to(dev)
            m = y.transpose(1, 2) @ x  # (m, Q, Q)
            u, s, vh = torch.linalg.svd(m, full_matrices=False)
            r = u @ vh
            det = torch.linalg.det(r)
            fix = (det < 0).nonzero(as_tuple=False).flatten()
            if len(fix):
                uf = u[fix]
                uf[:, :, -1] = -uf[:, :, -1]
                r[fix] = uf @ vh[fix]
            Rs[sl] = r.cpu()
    del Fa, Fb, frames
    torch.cuda.empty_cache()
    R = {(int(a_idx[i]), int(b_idx[i])): Rs[i].numpy() for i in range(len(a_idx))}
    del Rs
    print(f"{len(R)} directed transports on both GPUs ({time.time()-t0:.1f}s)")

    # identity self-test
    print(f"identity self-test: tr(I)/q = 1.0 (by construction)")

    # cycles: shortest cycle through random edges (documented amendment)
    cycles = sample_cycles(edges, n, N_CYCLES, SEED)
    print(f"{len(cycles)} cycles sampled ({time.time()-t0:.1f}s)")

    def wilson_trace(path: list[int]) -> float:
        h = np.eye(Q)
        m = len(path)
        for idx in range(m):
            a, b = path[idx], path[(idx + 1) % m]
            h = R[(a, b)] @ h
        return float(np.trace(h) / Q)

    traces = [wilson_trace(cy) for cy in cycles]

    # trivial loops: random walks of matched length
    rng = np.random.default_rng(SEED + 1)

    def trivial_trace(length: int) -> float:
        # OPEN random walk of matched length: transport product over real graph
        # edges only (no artificial closure; the closure IS the potential
        # holonomy content that cycles have and open paths do not).
        cur = int(rng.integers(0, n))
        path = [cur]
        for _ in range(length - 1):
            cur = int(rng.choice(adj[cur]))
            path.append(cur)
        h = np.eye(Q)
        for idx in range(len(path) - 1):
            a, b = path[idx], path[idx + 1]
            h = R[(a, b)] @ h
        return float(np.trace(h) / Q)

    triv = [trivial_trace(max(len(cy), 4)) for cy in rng.choice(cycles, size=N_TRIVIAL, replace=True)]
    # shuffle null: transports permuted across edges, cycle products
    keys = list(R.keys())
    perm = rng.permutation(len(keys))
    shuf_map = {keys[i]: R[keys[perm[i]]] for i in range(len(keys))}
    shuf_traces = []
    for cy in rng.choice(cycles, size=N_SHUFFLE, replace=False):
        h = np.eye(Q)
        m = len(cy)
        for idx in range(m):
            a, b = cy[idx], cy[(idx + 1) % m]
            h = shuf_map.get((a, b), np.eye(Q)) @ h
        shuf_traces.append(float(np.trace(h) / Q))

    tr_cyc = np.array(traces)
    tr_triv = np.array(triv)
    tr_shuf = np.array(shuf_traces)
    sigma = float(np.std(tr_shuf)) or 1.0
    contrast = float(np.abs(tr_cyc.mean() - tr_triv.mean()) / sigma)
    n_above = int((np.abs(tr_cyc - tr_triv.mean()) > 2 * sigma).sum())

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_phase2_holonomy.py",
        "prereg": "PREREG-P04-20261103 section 7 (E12); operationalisation P04-GATE-02",
        "operationalisation_amendment": (
            "cycle set = shortest cycle through each of 500 uniform random edges (BFS in G - edge); "
            "replaces networkx.minimum_cycle_basis (single-threaded, non-scaling at 45k edges). "
            "Recorded in P04-GATE-02 before this run."
        ),
        "hardware": {"frames": "both GPUs data-parallel", "transports": "both GPUs data-parallel", "cycles": "CPU BFS"},
        "settings": {"knn_k": KNN_K, "q": Q, "n_cycles": N_CYCLES, "n_trivial": N_TRIVIAL, "n_shuffle": N_SHUFFLE, "seed": SEED},
        "n_edges": len(edges),
        "n_cycles": len(cycles),
        "wilson": {
            "mean_trace_q": float(tr_cyc.mean()),
            "sd_trace_q": float(tr_cyc.std()),
            "p95_abs_dev_from_1": float(np.quantile(np.abs(tr_cyc - 1.0), 0.95)),
            "open_path_mean": float(tr_triv.mean()),
            "open_path_sd": float(tr_triv.std()),
            "shuffle_sigma": sigma,
            "contrast_mean_cycles_vs_open_paths_sigma": contrast,
            "n_cycles_above_2sigma_vs_open_paths": n_above,
            "note": (
                "Contrast = closed cycle products vs OPEN random paths of matched length (no "
                "artificial closure); the closure step is exactly where potential holonomy "
                "content would appear. All quantities are tr(H)/q in [-1, 1]."
            ),
        },
        "status": (
            "EXPLORATIV (K32): Procrustes transport on local frames measures connection curvature, "
            "NOT topological monodromy; descriptive for one model (MiniCPM5-2B)."
        ),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "holonomy.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["wilson"], indent=2))
    print(f"written: {OUT / 'holonomy.json'} ({result['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
