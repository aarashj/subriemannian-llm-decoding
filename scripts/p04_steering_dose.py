"""P04 steering dose-response (refined): small lambdas, left-padding,
next-token flip metric + trajectory metric.

Fixes the saturation problem of the first test (lambda = 12.7 flips
~everything, including random directions): measure the causal effect at
alpha in {0.005, 0.01, 0.02, 0.05} and compare MD / LDA / random at each
dose. Verdict: MD causally effective iff MD flips MORE than random across
the dose range (paired, consistently), not at saturation.

Usage (both GPUs): --shard 0 | 1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from token_topology.paths import resolve_paraphrase, resolve_phase2
from token_topology.steering_utils import get_final_norm, pullback_norm_f32

OUT = ROOT / "results" / "P04_phase2_quotient"
SEED = 20261103
N = 5344
T_GEN = 50
BATCH = 32
REVISION = "f97400052a43d642bbc6e9975e2397e3ae6a6b52"
MODEL = "openbmb/MiniCPM5-2B"
ALPHAS = (0.005, 0.01, 0.02, 0.05)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--basin", default="T50")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=2)
    args = ap.parse_args()
    t0 = time.time()

    axes = np.load(resolve_phase2(f"discriminant_axes_minicpm5_2b_{args.basin}.npy")).astype(np.float32)
    v_lda = axes[:, 0]
    v_lda /= np.linalg.norm(v_lda) + 1e-12
    ids = np.load(resolve_phase2(f"basin_ids_minicpm5_2b_{args.basin}.npy"))
    X = np.asarray(np.load(resolve_paraphrase("mrpc_openbmb_MiniCPM5-2B_hlast.npy"), mmap_mode="r")[:N], dtype=np.float32)
    rms = np.sqrt((X * X).mean(axis=1, keepdims=True)) + 1e-12
    Xs = X / rms * np.sqrt(X.shape[-1])
    centroids = np.stack([Xs[ids == c].mean(axis=0) for c in np.unique(ids)])
    Cc = centroids - centroids.mean(axis=0)
    _, _, vh = np.linalg.svd(Cc, full_matrices=False)
    v_md = vh[0].astype(np.float32)
    # refined axis 1: ESCAPE axis - giant basin vs mean of the rest
    counts = np.bincount(ids)
    giant = int(np.argmax(counts))
    c_giant = Xs[ids == giant].mean(axis=0)
    c_rest = Xs[ids != giant].mean(axis=0)
    v_esc = c_giant - c_rest
    v_esc = v_esc / (np.linalg.norm(v_esc) + 1e-12)
    v_esc = v_esc.astype(np.float32)
    # refined axis 2: MD on the coarser LAST-TOKEN basins
    ids_last = np.load(resolve_phase2("basin_ids_minicpm5_2b_last.npy"))
    cents_last = np.stack([Xs[ids_last == c].mean(axis=0) for c in np.unique(ids_last)])
    Cl = cents_last - cents_last.mean(axis=0)
    _, _, vhl = np.linalg.svd(Cl, full_matrices=False)
    v_mdl = vhl[0].astype(np.float32)
    del X, Xs

    from token_topology.config import ModelConfig
    from token_topology.extraction.model_loader import load_model_and_tokenizer

    cfg = ModelConfig(name_or_path=MODEL, revision=REVISION, precision="bfloat16", trust_remote_code=True)
    bundle = load_model_and_tokenizer(cfg, seed=SEED, multi_gpu_mode="single_gpu", gpu_id=args.shard)
    model = bundle.model
    final_norm = get_final_norm(model)
    tok = bundle.tokenizer
    tok.padding_side = "left"  # decoder-only: left-padding is required
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    texts = json.loads(resolve_paraphrase("mrpc_texts.json").read_text(encoding="utf-8"))["texts"]
    rng = np.random.default_rng(SEED)
    idx = rng.choice(min(N, len(texts)), size=args.n, replace=False)
    idx = idx[args.shard :: args.n_shards]
    prompts = [texts[i] for i in idx]

    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=48)
    input_ids = enc["input_ids"].to(model.device)
    attn = enc["attention_mask"].to(model.device)
    n = len(prompts)

    rng2 = np.random.default_rng(SEED + 7)
    v_rand = rng2.normal(size=axes.shape[0]).astype(np.float32)
    v_rand /= np.linalg.norm(v_rand)

    def gen_batch(v: np.ndarray | None, alpha: float) -> np.ndarray:
        handle = None
        if v is not None:
            vt = torch.from_numpy(v).to(model.device)
            fired = {"done": False}

            def hook(mod, inp, out):
                if fired["done"]:
                    return out  # single-step t=0 injection matching prereg T1
                fired["done"] = True
                out32 = out.float()
                h_last = out32[:, -1, :]
                v_tile = vt.unsqueeze(0).expand(h_last.shape[0], -1)
                v_pre = pullback_norm_f32(h_last, v_tile, final_norm)
                v_pre = v_pre / (v_pre.norm(dim=1, keepdim=True) + 1e-12)
                lam_vec = float(alpha) * h_last.norm(dim=1, keepdim=True).unsqueeze(-1)
                return (out32 + lam_vec * v_pre.unsqueeze(1)).to(out.dtype)

            handle = bundle.decoder_layers[-1].register_forward_hook(hook)
        try:
            with torch.no_grad():
                gen = model.generate(
                    input_ids, attention_mask=attn, max_new_tokens=T_GEN,
                    do_sample=False, num_beams=1, pad_token_id=tok.pad_token_id,
                )
        finally:
            if handle is not None:
                handle.remove()
        return gen[:, input_ids.shape[1] :].cpu().numpy()

    base = gen_batch(None, 0.0)
    base_next = base[:, 0]
    base_keys = [tuple(r.tolist()) for r in base]

    results = {}
    for alpha in ALPHAS:
        row = {"alpha": alpha}
        for name, v in (("lda", v_lda), ("md", v_md), ("esc", v_esc), ("mdl", v_mdl), ("rand", v_rand)):
            traj = gen_batch(v, alpha)
            next_tok = traj[:, 0]
            keys = [tuple(r.tolist()) for r in traj]
            row[f"{name}_nextflip"] = float(np.mean(next_tok != base_next))
            row[f"{name}_trajflip"] = float(np.mean([keys[i] != base_keys[i] for i in range(n)]))
        results[str(alpha)] = row
        print(f"alpha={alpha}: " + "  ".join(f"{k}={v:.3f}" for k, v in row.items() if k != 'alpha'), flush=True)

    # verdict per axis: consistently above random across doses
    verdicts = {}
    effective_axes = []
    for ax in ("md", "esc", "mdl", "lda"):
        ax_t = [results[str(a)][f"{ax}_trajflip"] for a in ALPHAS]
        rnd_t = [results[str(a)]["rand_trajflip"] for a in ALPHAS]
        better = sum(1 for x, r in zip(ax_t, rnd_t) if x > r)
        if better >= 3 and max(ax_t) > max(rnd_t):
            effective_axes.append(ax)
        verdicts[ax] = f"{better}/4 doses above random; max_ratio={max(ax_t) / (max(rnd_t) + 1e-12):.2f}"
    verdict = f"AXES_EFFECTIVE:{','.join(effective_axes)}" if effective_axes else "NO_AXIS_EFFECTIVE"

    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_steering_dose.py",
        "model": MODEL, "revision": REVISION, "basin": args.basin,
        "n_prompts": n, "alphas": list(ALPHAS),
        "results": results,
        "verdict": verdict,
        "axis_verdicts": verdicts,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / f"steering_dose_shard{args.shard}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"verdict: {verdict} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
