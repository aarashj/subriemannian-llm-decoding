"""P04 K-sweep saturation test (exploratory; GATE-01 creative_next_moves #1).

Question: is the d_F saturation (tau=0.0125 covers 94.9% of random pairs at
K=3000) an artefact of the global top-K renormalisation, or a property of the
behavioural distributions?

Design (exploratory, confirmatory=false):
  K in {300, 1000, 3000, 10000}; per K:
    - P_i = softmax(y_i) over the global top-K tokens, renormalised
    - exact Fisher-Hellinger d_F on: (a) 100k random distinct sentence pairs
      (same sampling as p04_phase2_construct.py for the K=3000 cross-check),
      (b) the 2753 HUMAN pairs (validation score only, never construction)
    - metrics: tau = q95 of random-pair d_F; saturation share (dots < 1e-6,
      i.e. disjoint top-K supports); human-vs-random dominance
      P(d_F(human) < d_F(random)) (descriptive, no inferential claim);
      median within-human d_F
  Sanity (U2): K=3000 tau must reproduce 0.0125 from construct.json (f64
  pair-level dot products = the same quantity as the full-matrix value).

Hardware: y.f16 streamed in blocks to BOTH GPUs (data-parallel softmax
accumulation); pair dots in float64 on GPU (batched), mirrored to CPU.

Outputs: results/P04_phase2_quotient/k_sweep.json + k_sweep.md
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
VOCAB = 130560
N = 5344
KS = (300, 1000, 3000, 10000)
N_RAND_PAIRS = 100_000
SEED = 20261103


def load_human_pairs() -> list[tuple[int, int]]:
    texts = json.loads((BASE / "mrpc_texts.json").read_text(encoding="utf-8"))
    pairs = [(int(i), int(j)) for i, j in texts["pairs"] if int(i) < N and int(j) < N]
    return pairs


def main() -> None:
    t0 = time.time()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required (Regel 13)")
    devs = [torch.device("cuda:0"), torch.device("cuda:1")]
    y = np.memmap(BASE / "mrpc_y.f16", dtype=np.float16, mode="r", shape=(N, VOCAB))

    # fixed random pairs (identical sampling to p04_phase2_construct.py)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, N, size=(N_RAND_PAIRS, 2))
    idx = idx[idx[:, 0] != idx[:, 1]]
    idx = np.sort(idx, axis=1)
    human = np.array(load_human_pairs(), dtype=np.int64)

    estimates = [
        {"id": "mem_block", "quantity": "y block 1024x130560 f16 on GPU",
         "derivation": "1024*V*2 B", "expected": 1024 * VOCAB * 2, "band_low": 1024 * VOCAB, "band_high": 1024 * VOCAB * 4},
        {"id": "time_per_k10k", "quantity": "softmax accumulation K=10000 (s)",
         "derivation": "n*V exp/sum on 2 GPUs, ~0.7 TFLOP", "expected": 15.0, "band_low": 3.0, "band_high": 90.0},
    ]
    (OUT / "estimate_log_k_sweep.json").write_text(
        json.dumps({"run": "p04_phase2_k_sweep", "estimates": estimates}, indent=2), encoding="utf-8"
    )

    results = {}
    for K in KS:
        tK = time.time()
        # ---- global top-K via data-parallel softmax accumulation on both GPUs
        acc = [torch.zeros(VOCAB, dtype=torch.float64, device=d) for d in devs]
        block = 1024
        for i in range(0, N, block):
            dev = devs[(i // block) % 2]
            yb = torch.from_numpy(np.asarray(y[i : i + block])).to(dev).float()
            yb = torch.exp(yb - yb.max(dim=1, keepdim=True).values)
            yb = yb / yb.sum(dim=1, keepdim=True)
            acc[(i // block) % 2] += yb.sum(dim=0).double()
        acc_total = acc[0] + acc[1].to(devs[0])
        global_top = torch.argsort(-acc_total)[:K].cpu().numpy()
        del acc

        # ---- P over top-K (per-row renormalised softmax), float32 on GPUs
        P = np.zeros((N, K), dtype=np.float32)
        for i in range(0, N, block):
            dev = devs[(i // block) % 2]
            yb = torch.from_numpy(np.asarray(y[i : i + block])).to(dev).float()
            yb = torch.exp(yb - yb.max(dim=1, keepdim=True).values)
            yb = yb / yb.sum(dim=1, keepdim=True)
            P[i : i + block] = yb[:, global_top].cpu().numpy()
        P /= P.sum(axis=1, keepdims=True)
        S = np.sqrt(P.astype(np.float64))  # (N, K) f64

        # ---- pair-level exact dots in f64 (matches the full-matrix quantity)
        def pair_dots(pairs: np.ndarray, chunk: int = 50000) -> np.ndarray:
            out = []
            for c in range(0, len(pairs), chunk):
                p = pairs[c : c + chunk]
                out.append(np.einsum("ik,ik->i", S[p[:, 0]], S[p[:, 1]]))
            return np.concatenate(out)

        dots_rand = pair_dots(idx)
        dots_human = pair_dots(human)
        dF_rand = 2.0 * np.arccos(np.clip(dots_rand, 0.0, 1.0))
        dF_human = 2.0 * np.arccos(np.clip(dots_human, 0.0, 1.0))

        tau = float(np.quantile(dF_rand, 0.95))
        saturation = float((dots_rand < 1e-6).mean())
        dominance = float((dF_human[:, None] < dF_rand[None, :]).mean())  # descriptive
        results[str(K)] = {
            "tau_q95_random": tau,
            "coverage_below_tau": float((dF_rand <= tau).mean()),
            "saturation_share_dots_lt_1e-6": saturation,
            "median_dF_random": float(np.median(dF_rand)),
            "median_dF_human": float(np.median(dF_human)),
            "dominance_P_human_lt_random": dominance,
            "elapsed_sec": round(time.time() - tK, 1),
        }
        print(f"K={K}: tau={tau:.6g}, sat={saturation:.3%}, median_rand={np.median(dF_rand):.4g}, "
              f"median_human={np.median(dF_human):.4g}, dom={dominance:.3f} ({time.time()-tK:.1f}s)")

    # sanity cross-check (U2): K=3000 tau must reproduce construct.json
    construct = json.loads((OUT / "construct.json").read_text(encoding="utf-8"))
    cross_ok = abs(results["3000"]["tau_q95_random"] - construct["tau"]) < 1e-4
    print(f"cross-check K=3000 tau vs construct ({construct['tau']:.6g}): {'PASS' if cross_ok else 'FAIL'}")

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_phase2_k_sweep.py",
        "status": "exploratory (GATE-01 creative_next_moves #1); human pairs used as validation score ONLY",
        "seed": SEED,
        "ks": list(KS),
        "results": results,
        "sanity": {"k3000_tau_cross_check_vs_construct": bool(cross_ok)},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "k_sweep.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"written: {OUT / 'k_sweep.json'} ({result['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
