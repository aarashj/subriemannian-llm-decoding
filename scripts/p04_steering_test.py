"""P04 novel method - CAUSAL test: steering along the label-free semantic
axes changes decoding behaviour more than random directions.

Design (no human labels anywhere; the axes come from the LLM's own greedy
basins via the discriminant, p04_semantic_discriminant.py):
  - load MiniCPM5-2B (pinned revision), hook the FINAL decoder layer output
  - conditions per prompt: baseline / +lam*v_disc / -lam*v_disc /
    +lam*v_rand (random unit direction, matched norm) / -lam*v_rand
  - measure: greedy next-token flip rate (position 1) and basin flip rate
    (50-token trajectory change) per condition
  - verdict: |flip_disc - baseline| vs |flip_rand - baseline| with paired
    comparison over prompts; disc must beat rand by a clear margin

Output: results/P04_phase2_quotient/steering_test.json

Usage:  .venv\\Scripts\\python.exe scripts/p04_steering_test.py --n 600 --alpha 0.1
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
    ap.add_argument("--shard", type=int, default=0, help="0|1: which half of the prompts this process handles (both GPUs, Regel 13)")
    ap.add_argument("--n-shards", type=int, default=2)
    args = ap.parse_args()
    t0 = time.time()

    axes = np.load(OUT / f"discriminant_axes_minicpm5_2b_{args.basin}.npy").astype(np.float32)  # (d, k)
    v_disc = axes[:, 0]  # top-1 label-free semantic axis (unit norm)
    v_disc = v_disc / (np.linalg.norm(v_disc) + 1e-12)

    # basin-centroid axis (label-free MeanDiff analogue): top eigenvector of
    # the basin-centroid covariance on the SHELL. Detection-control-gap
    # literature (arXiv:2608.03892, 2609.05800) suggests this is the
    # causally effective variant; the LDA axis may be geometrically clean
    # but causally inert. We test BOTH.
    ids = np.load(OUT / f"basin_ids_minicpm5_2b_{args.basin}.npy")
    X = np.asarray(np.load(BASE / "mrpc_openbmb_MiniCPM5-2B_hlast.npy", mmap_mode="r")[:N], dtype=np.float32)
    rms = np.sqrt((X * X).mean(axis=1, keepdims=True)) + 1e-12
    Xs = X / rms * np.sqrt(X.shape[-1])
    centroids = []
    for c in np.unique(ids):
        centroids.append(Xs[ids == c].mean(axis=0))
    C = np.stack(centroids)
    Cc = C - C.mean(axis=0)
    _, _, vh = np.linalg.svd(Cc, full_matrices=False)
    v_md = vh[0].astype(np.float32)  # top centroid axis (unit norm)
    del X, Xs

    from token_topology.config import ModelConfig
    from token_topology.extraction.model_loader import load_model_and_tokenizer

    cfg = ModelConfig(name_or_path=MODEL, revision=REVISION, precision="bfloat16", trust_remote_code=True)
    bundle = load_model_and_tokenizer(cfg, seed=SEED, multi_gpu_mode="single_gpu", gpu_id=args.shard)
    model = bundle.model
    tok = bundle.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    print(f"model loaded ({time.time() - t0:.0f}s)", flush=True)

    texts = json.loads((BASE / "mrpc_texts.json").read_text(encoding="utf-8"))["texts"]
    rng = np.random.default_rng(SEED)
    idx = rng.choice(min(N, len(texts)), size=args.n, replace=False)
    shard_idx = idx[args.shard :: args.n_shards]  # interleaved shard (both GPUs)
    prompts = [texts[i] for i in shard_idx]

    # reference direction: random unit vector, matched norm (paired control)
    v_rand = rng.normal(size=axes.shape[0]).astype(np.float32)
    v_rand /= np.linalg.norm(v_rand)

    def baseline_traj(prompt: str) -> tuple[int, tuple]:
        enc = tok([prompt], return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(
                enc["input_ids"], attention_mask=enc["attention_mask"],
                max_new_tokens=T_GEN, do_sample=False, num_beams=1,
                pad_token_id=tok.pad_token_id,
            )
        new = gen[0, enc["input_ids"].shape[1] :].cpu().numpy()
        return int(new[0]) if len(new) else -1, tuple(new.tolist())

    def intervened_traj(prompt: str, v: np.ndarray, lam: float) -> tuple[int, tuple]:
        enc = tok([prompt], return_tensors="pt").to(model.device)
        vt = torch.from_numpy(v).to(model.device)
        hook_handle = bundle.decoder_layers[-1].register_forward_hook(
            lambda mod, inp, out: out + (lam * vt.view(1, 1, -1)).to(out.dtype)
        )
        try:
            with torch.no_grad():
                gen = model.generate(
                    enc["input_ids"], attention_mask=enc["attention_mask"],
                    max_new_tokens=T_GEN, do_sample=False, num_beams=1,
                    pad_token_id=tok.pad_token_id,
                )
        finally:
            hook_handle.remove()
        new = gen[0, enc["input_ids"].shape[1] :].cpu().numpy()
        return int(new[0]) if len(new) else -1, tuple(new.tolist())

    # scale lambda by the typical final-layer norm (measured, P04-D-015: ~127)
    lam = args.alpha * 127.0

    flips = {"lda_pos": [], "lda_neg": [], "md_pos": [], "md_neg": [], "rand_pos": [], "rand_neg": []}
    for k, p in enumerate(prompts):
        t_base, traj_base = baseline_traj(p)
        for name, v, sign in (("lda_pos", v_disc, 1.0), ("lda_neg", v_disc, -1.0),
                              ("md_pos", v_md, 1.0), ("md_neg", v_md, -1.0),
                              ("rand_pos", v_rand, 1.0), ("rand_neg", v_rand, -1.0)):
            t_int, traj_int = intervened_traj(p, v, sign * lam)
            flips[name].append(1.0 if traj_int != traj_base else 0.0)
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{args.n} ({time.time() - t0:.0f}s)", flush=True)

    mean = {n: float(np.mean(f)) for n, f in flips.items()}
    lda_mean = float(np.mean(flips["lda_pos"] + flips["lda_neg"]))
    md_mean = float(np.mean(flips["md_pos"] + flips["md_neg"]))
    rand_mean = float(np.mean(flips["rand_pos"] + flips["rand_neg"]))
    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_steering_test.py",
        "model": MODEL,
        "revision": REVISION,
        "basin": args.basin,
        "n_prompts": args.n,
        "alpha": args.alpha,
        "lam_absolute": lam,
        "basin_flip_rates": mean,
        "lda_mean": lda_mean,
        "md_mean": md_mean,
        "rand_mean": rand_mean,
        "ratio_lda_over_rand": lda_mean / (rand_mean + 1e-12),
        "ratio_md_over_rand": md_mean / (rand_mean + 1e-12),
        "verdict": (
            "MD_CAUSALLY_EFFECTIVE" if md_mean > 2.0 * rand_mean and md_mean > lda_mean
            else ("LDA_EFFECTIVE" if lda_mean > 2.0 * rand_mean else "NO_AXIS_EFFECTIVE")
        ),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / f"steering_test_shard{args.shard}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(mean, indent=2), flush=True)
    print(f"ratio disc/rand = {result['ratio_disc_over_rand']:.2f}", flush=True)
    print(f"written ({result['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
