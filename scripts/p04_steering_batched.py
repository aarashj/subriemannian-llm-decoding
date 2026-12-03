"""P04 steering test - BATCHED version (replaces the slow batch-1 variant).

All prompts of a shard are generated in ONE batched call per condition
(300 prompts, batch 32) -> seconds instead of ~1h.

Conditions: baseline, +lam*lda, -lam*lda, +lam*md, -lam*md, +lam*rand, -lam*rand.
Metric: basin flip rate (trajectory change vs baseline) per condition.

Usage (both GPUs, Regel 13):
  .venv\\Scripts\\python.exe scripts/p04_steering_batched.py --shard 0 &
  .venv\\Scripts\\python.exe scripts/p04_steering_batched.py --shard 1 &
"""

from __future__ import annotations

import argparse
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
N = 5344
T_GEN = 50
BATCH = 32
REVISION = "f97400052a43d642bbc6e9975e2397e3ae6a6b52"
MODEL = "openbmb/MiniCPM5-2B"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--basin", default="T50")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=2)
    args = ap.parse_args()
    t0 = time.time()

    axes = np.load(OUT / f"discriminant_axes_minicpm5_2b_{args.basin}.npy").astype(np.float32)
    v_lda = axes[:, 0]
    v_lda = v_lda / (np.linalg.norm(v_lda) + 1e-12)
    ids = np.load(OUT / f"basin_ids_minicpm5_2b_{args.basin}.npy")
    X = np.asarray(np.load(BASE / "mrpc_openbmb_MiniCPM5-2B_hlast.npy", mmap_mode="r")[:N], dtype=np.float32)
    rms = np.sqrt((X * X).mean(axis=1, keepdims=True)) + 1e-12
    Xs = X / rms * np.sqrt(X.shape[-1])
    centroids = np.stack([Xs[ids == c].mean(axis=0) for c in np.unique(ids)])
    Cc = centroids - centroids.mean(axis=0)
    _, _, vh = np.linalg.svd(Cc, full_matrices=False)
    v_md = vh[0].astype(np.float32)
    del X, Xs

    from token_topology.config import ModelConfig
    from token_topology.extraction.model_loader import load_model_and_tokenizer

    cfg = ModelConfig(name_or_path=MODEL, revision=REVISION, precision="bfloat16", trust_remote_code=True)
    bundle = load_model_and_tokenizer(cfg, seed=SEED, multi_gpu_mode="single_gpu", gpu_id=args.shard)
    model = bundle.model
    tok = bundle.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    texts = json.loads((BASE / "mrpc_texts.json").read_text(encoding="utf-8"))["texts"]
    rng = np.random.default_rng(SEED)
    idx = rng.choice(min(N, len(texts)), size=args.n, replace=False)
    idx = idx[args.shard :: args.n_shards]
    prompts = [texts[i] for i in idx]

    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=48)
    input_ids = enc["input_ids"].to(model.device)
    attn = enc["attention_mask"].to(model.device)
    lam = args.alpha * 127.0

    rng2 = np.random.default_rng(SEED + 7)
    v_rand = rng2.normal(size=axes.shape[0]).astype(np.float32)
    v_rand /= np.linalg.norm(v_rand)

    def gen_batch(v: np.ndarray | None, sign: float) -> np.ndarray:
        """Batched greedy generation; v=None = baseline."""
        handle = None
        if v is not None:
            vt = torch.from_numpy(v).to(model.device)
            handle = bundle.decoder_layers[-1].register_forward_hook(
                lambda mod, inp, out: out + (sign * lam * vt.view(1, 1, -1)).to(out.dtype)
            )
        try:
            with torch.no_grad():
                gen = model.generate(
                    input_ids, attention_mask=attn, max_new_tokens=T_GEN,
                    do_sample=False, num_beams=1, pad_token_id=tok.pad_token_id,
                )
        finally:
            if handle is not None:
                handle.remove()
        new = gen[:, input_ids.shape[1] :].cpu().numpy()
        return new

    base = gen_batch(None, 0.0)
    base_keys = [tuple(r.tolist()) for r in base]
    conditions = [
        ("lda_pos", v_lda, 1.0), ("lda_neg", v_lda, -1.0),
        ("md_pos", v_md, 1.0), ("md_neg", v_md, -1.0),
        ("rand_pos", v_rand, 1.0), ("rand_neg", v_rand, -1.0),
    ]
    rates = {}
    for name, v, sign in conditions:
        traj = gen_batch(v, sign)
        keys = [tuple(r.tolist()) for r in traj]
        rates[name] = float(np.mean([keys[i] != base_keys[i] for i in range(len(keys))]))
        print(f"{name}: {rates[name]:.4f} ({time.time() - t0:.0f}s)", flush=True)

    lda_mean = (rates["lda_pos"] + rates["lda_neg"]) / 2
    md_mean = (rates["md_pos"] + rates["md_neg"]) / 2
    rand_mean = (rates["rand_pos"] + rates["rand_neg"]) / 2
    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_steering_batched.py",
        "model": MODEL, "revision": REVISION, "basin": args.basin,
        "n_prompts": len(prompts), "alpha": args.alpha, "lam_absolute": lam,
        "basin_flip_rates": rates,
        "lda_mean": lda_mean, "md_mean": md_mean, "rand_mean": rand_mean,
        "ratio_lda_over_rand": lda_mean / (rand_mean + 1e-12),
        "ratio_md_over_rand": md_mean / (rand_mean + 1e-12),
        "verdict": (
            "MD_CAUSALLY_EFFECTIVE" if md_mean > 2.0 * rand_mean and md_mean > lda_mean
            else ("LDA_EFFECTIVE" if lda_mean > 2.0 * rand_mean else "NO_AXIS_EFFECTIVE")
        ),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / f"steering_shard{args.shard}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"verdict: {result['verdict']} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
