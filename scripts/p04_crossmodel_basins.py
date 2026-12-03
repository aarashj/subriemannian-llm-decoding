"""P04 round-2: greedy-basin generation + same-basin rates for ONE model.

Generalisation of p04_phase2_basins.py to the cross-model pool. Per model:
  - greedy T=50 for the 5344 MRPC sentences (both GPUs)
  - basin IDs (exact T50 + last-token attractor) saved to
    results/P04_phase2_quotient/basin_ids_<slug>_{T50,last}.npy
  - same-basin rates human vs random (validation score only)
  - basins json per model

Usage:  .venv\\Scripts\\python.exe scripts/p04_crossmodel_basins.py --model <name> --slug <slug>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from token_topology.paths import resolve_paraphrase

OUT = ROOT / "results" / "P04_phase2_quotient"
SEED = 20261103
N = 5344
T_GEN = 50
BATCH = 32


def ids_of(mat: np.ndarray) -> np.ndarray:
    keys = [tuple(r.tolist()) for r in mat]
    lut = {}
    out = np.zeros(len(keys), dtype=np.int64)
    for i, k in enumerate(keys):
        if k not in lut:
            lut[k] = len(lut)
        out[i] = lut[k]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--slug", required=True)
    args = ap.parse_args()
    t0 = time.time()

    from token_topology.config import ModelConfig
    from token_topology.extraction.model_loader import load_model_and_tokenizer, resolve_hf_revision

    revision = resolve_hf_revision(args.model)
    cfg = ModelConfig(name_or_path=args.model, revision=revision, precision="bfloat16", trust_remote_code=True)
    bundle = load_model_and_tokenizer(cfg, seed=SEED, multi_gpu_mode="data_parallel")
    tok = bundle.tokenizer
    tok.padding_side = "left"  # causal batched generation must left-pad so continuations start right after real prompt tokens
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    print(f"loaded {args.model} ({bundle.multi_gpu_strategy}) rev={bundle.revision}", flush=True)

    mrpc_obj = json.loads(resolve_paraphrase("mrpc_texts.json").read_text(encoding="utf-8"))
    texts = mrpc_obj["texts"][:N]
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=48)
    input_ids = enc["input_ids"]
    attn = enc["attention_mask"]
    half = N // 2
    reps = bundle.replica_models
    trajs = np.zeros((N, T_GEN), dtype=np.int64)

    def gen_on(replica, ids, mask, offset):
        replica.eval()
        with torch.no_grad():
            for s in range(0, len(ids), BATCH):
                b_ids = ids[s : s + BATCH].to(replica.device)
                b_mask = mask[s : s + BATCH].to(replica.device)
                gen = replica.generate(
                    b_ids, attention_mask=b_mask, max_new_tokens=T_GEN,
                    do_sample=False, num_beams=1, pad_token_id=tok.pad_token_id,
                )
                new = gen[:, b_ids.shape[1] :].cpu().numpy()
                trajs[offset + s : offset + s + len(new)] = new

    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(gen_on, reps[0], input_ids[:half], attn[:half], 0)
        f2 = pool.submit(gen_on, reps[1], input_ids[half:], attn[half:], half)
        f1.result()
        f2.result()

    np.save(OUT / f"basin_ids_{args.slug}_T50.npy", ids_of(trajs))
    np.save(OUT / f"basin_ids_{args.slug}_last.npy", ids_of(trajs[:, -1:]))

    pairs_human = np.array(
        [(int(i), int(j)) for i, j in mrpc_obj["pairs"] if int(i) < N and int(j) < N],
        dtype=np.int64,
    )
    rng = np.random.default_rng(SEED)
    pairs_rand = rng.integers(0, N, size=(100_000, 2))
    pairs_rand = pairs_rand[pairs_rand[:, 0] != pairs_rand[:, 1]]

    result = {"model": args.model, "slug": args.slug, "revision": revision,
              "generated_at_utc": datetime.now(timezone.utc).isoformat(), "elapsed_sec": 0.0}
    for name, mat in (("T50", trajs), ("last", trajs[:, -1:])):
        keys = [tuple(r.tolist()) for r in mat]
        counts = Counter(keys)
        rh = float(np.mean([keys[i] == keys[j] for i, j in pairs_human]))
        rr = float(np.mean([keys[i] == keys[j] for i, j in pairs_rand]))
        result[name] = {
            "n_basins": len(counts),
            "largest_basin": max(counts.values()),
            "share_singletons": float(np.mean(np.array(list(counts.values())) == 1)),
            "human_same_basin": rh,
            "random_same_basin": rr,
            "ratio": (rh / rr) if rr > 0 else None,
        }
    result["elapsed_sec"] = round(time.time() - t0, 1)
    (OUT / f"basins_{args.slug}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
