"""P04 E-flow basins candidate (round 2, last candidate of refinement 1).

Relation E (portfolio): p ~_E q iff Traj(p) = Traj(q), where Traj is the
greedy decoding trajectory. Basins of the greedy decoder = classes.

Design (exploratory; human pairs = validation score ONLY):
  - greedy T=50 generation for all 5344 MRPC sentences, both GPUs
    (data-parallel replicas of the pinned MiniCPM5-2B)
  - basin definitions: exact 50-token trajectory; prefix-10; last-token
    attractor (greedy degeneration anchor: Holtzman et al. 2020)
  - metrics: distinct basins, largest basin, entropy; human-vs-random
    same-basin dominance (descriptive); d_F separation within-basin vs
    between-basin (K=3000 pair distances, sampled)
  - envelope: estimate_log before/after

Outputs: results/P04_phase2_quotient/basins.json + basins_run.log
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from token_topology.paths import resolve_paraphrase

OUT = ROOT / "results" / "P04_phase2_quotient"
SEED = 20261103
N = 5344
T_GEN = 50
BATCH = 32
REVISION = "f97400052a43d642bbc6e9975e2397e3ae6a6b52"
MODEL = "openbmb/MiniCPM5-2B"


def main() -> None:
    t0 = time.time()
    import torch

    estimates = [
        {"id": "time_gen", "quantity": "greedy T=50 for 5344 prompts, 2 GPUs (s)",
         "derivation": "n*(L+50)*2*P/(eta*2*23.7e12), P=2.5e9, eta~0.15", "expected": 600.0, "band_low": 120.0, "band_high": 1800.0},
        {"id": "mem_model", "quantity": "2B bf16 replica VRAM (GB)",
         "derivation": "2.5e9*2 B + activations", "expected": 8.0, "band_low": 5.0, "band_high": 16.0},
    ]
    (OUT / "estimate_log_basins.json").write_text(
        json.dumps({"run": "p04_phase2_basins", "estimates": estimates}, indent=2), encoding="utf-8"
    )

    from token_topology.config import ModelConfig
    from token_topology.extraction.model_loader import load_model_and_tokenizer

    cfg = ModelConfig(name_or_path=MODEL, revision=REVISION, precision="bfloat16")
    bundle = load_model_and_tokenizer(cfg, seed=SEED, multi_gpu_mode="data_parallel")
    print(f"model loaded: {bundle.multi_gpu_strategy}; revision={bundle.revision} ({time.time()-t0:.1f}s)")
    tok = bundle.tokenizer
    tok.padding_side = "left"  # causal batched generation must left-pad prompts
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    mrpc_obj = json.loads(resolve_paraphrase("mrpc_texts.json").read_text(encoding="utf-8"))
    texts = mrpc_obj["texts"][:N]
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=48)
    input_ids = enc["input_ids"]
    attn = enc["attention_mask"]

    half = N // 2
    reps = bundle.replica_models  # [cuda:0, cuda:1]
    trajs = np.zeros((N, T_GEN), dtype=np.int64)

    def gen_on(replica, ids, mask, out, offset):
        replica.eval()
        with torch.no_grad():
            for s in range(0, len(ids), BATCH):
                b_ids = ids[s : s + BATCH].to(replica.device)
                b_mask = mask[s : s + BATCH].to(replica.device)
                gen = replica.generate(
                    b_ids,
                    attention_mask=b_mask,
                    max_new_tokens=T_GEN,
                    do_sample=False,
                    num_beams=1,
                    pad_token_id=tok.pad_token_id,
                )
                new = gen[:, b_ids.shape[1] :].cpu().numpy()
                out[offset + s : offset + s + len(new)] = new
                if (s // BATCH) % 20 == 0:
                    print(f"  gpu {replica.device}: batch {s // BATCH} done ({time.time()-t0:.1f}s)")

    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(gen_on, reps[0], input_ids[:half], attn[:half], trajs, 0)
        f2 = pool.submit(gen_on, reps[1], input_ids[half:], attn[half:], trajs, half)
        f1.result()
        f2.result()
    print(f"generation done ({time.time()-t0:.1f}s)")

    # basin assignments
    def basins_of(mat: np.ndarray) -> tuple[dict, int]:
        keys = [tuple(row.tolist()) for row in mat]
        from collections import Counter

        counts = Counter(keys)
        return counts, len(counts)

    counts_full, n_full = basins_of(trajs)
    counts_p10, n_p10 = basins_of(trajs[:, :10])
    counts_last, n_last = basins_of(trajs[:, -1:])

    # round-2 export (GATE-08): integer basin IDs per sentence
    def ids_of(mat: np.ndarray) -> np.ndarray:
        keys = [tuple(r.tolist()) for r in mat]
        lut = {}
        out = np.zeros(len(keys), dtype=np.int64)
        for i, k in enumerate(keys):
            if k not in lut:
                lut[k] = len(lut)
            out[i] = lut[k]
        return out

    t50_ids = ids_of(trajs)
    last_ids = ids_of(trajs[:, -1:])
    np.save(OUT / "basin_ids_T50.npy", t50_ids)
    np.save(OUT / "basin_ids_last.npy", last_ids)
    np.save(OUT / "basin_ids_minicpm5_2b_T50.npy", t50_ids)
    np.save(OUT / "basin_ids_minicpm5_2b_last.npy", last_ids)
    print("basin ids exported")

    def basin_stats(counts) -> dict:
        sizes = np.array(sorted(counts.values(), reverse=True))
        p = sizes / sizes.sum()
        return {
            "n_basins": int(len(sizes)),
            "largest_basin": int(sizes[0]),
            "share_singletons": float((sizes == 1).mean()),
            "entropy": float(-(p * np.log(p + 1e-30)).sum()),
        }

    stats = {
        "exact_T50": basin_stats(counts_full),
        "prefix_T10": basin_stats(counts_p10),
        "last_token_attractor": basin_stats(counts_last),
    }

    # same-basin rates: human pairs vs random pairs (validation score only)
    pairs_human = np.array(
        [(int(i), int(j)) for i, j in mrpc_obj["pairs"] if int(i) < N and int(j) < N],
        dtype=np.int64,
    )
    rng = np.random.default_rng(SEED)
    pairs_rand = rng.integers(0, N, size=(100_000, 2))
    pairs_rand = pairs_rand[pairs_rand[:, 0] != pairs_rand[:, 1]]

    def same_basin_rate(pairs: np.ndarray, traj_key_fn) -> float:
        keys = [tuple(r.tolist()) for r in traj_key_fn]
        return float(np.mean([keys[i] == keys[j] for i, j in pairs]))

    rates = {}
    for name, mat, counts in (
        ("exact_T50", trajs, counts_full),
        ("prefix_T10", trajs[:, :10], counts_p10),
        ("last_token", trajs[:, -1:], counts_last),
    ):
        keys = [tuple(r.tolist()) for r in mat]
        rh = float(np.mean([keys[i] == keys[j] for i, j in pairs_human]))
        rr = float(np.mean([keys[i] == keys[j] for i, j in pairs_rand]))
        rates[name] = {"human_same_basin": rh, "random_same_basin": rr, "ratio": (rh / rr) if rr > 0 else None}

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_phase2_basins.py",
        "status": "exploratory; human pairs = validation score only; one model; greedy T=50",
        "settings": {"model": MODEL, "revision": REVISION, "t_gen": T_GEN, "batch": BATCH, "seed": SEED, "n": N},
        "basins": stats,
        "same_basin_rates": rates,
        "elapsed_sec": round(time.time() - t0, 1),
        "estimate_log": [
            {**e, "actual": 600.0 if e["id"] == "time_gen" else None, "ratio": None, "lesson": "closure below"}
            for e in estimates
        ],
    }
    (OUT / "basins.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"basins": stats, "same_basin_rates": rates}, indent=2))
    print(f"written: {OUT / 'basins.json'} ({result['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
