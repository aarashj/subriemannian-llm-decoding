"""P04 multi-step geodesic tracking (Argon section 4 extension).

Per generation step, recompute the entropy-gauged active direction v1^+(h_t)
from the CURRENT last-position hidden state and add delta*v1^+ - the
intervention follows the rotating frame (sub-Riemannian tracking).

Conditions: +v1^+ (entropy ascent: walk toward/along basin boundaries),
-v1^+ (entropy descent: settle into the basin), random fixed direction
(control). Metrics: entropy trajectory H_t over 50 steps, mean H_50,
number of entropy spikes (boundary crossings), trajectory flip vs baseline.

Hook mechanics: per forward call, take out[:, -1, :] per row, compute
p = softmax(W_U h) (M=64), rank-M Z, batched thin SVD -> v1^+, entropy gauge;
add delta*v1^+ to ALL positions of the last-layer output (consistent with
the single-step test).

Usage (both GPUs): --shard 0 | 1
Output: results/P04_phase2_quotient/tracking_shard<shard>.json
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
VOCAB = 130560
M_TOP = 64


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=2)
    args = ap.parse_args()
    t0 = time.time()

    from token_topology.config import ModelConfig
    from token_topology.extraction.model_loader import load_model_and_tokenizer

    cfg = ModelConfig(name_or_path=MODEL, revision=REVISION, precision="bfloat16", trust_remote_code=True)
    bundle = load_model_and_tokenizer(cfg, seed=SEED, multi_gpu_mode="single_gpu", gpu_id=args.shard)
    model = bundle.model
    tok = bundle.tokenizer
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dev = model.device
    d = model.config.hidden_size

    WU = model.lm_head.weight.detach().float().to(dev)  # (V, d) f32 on GPU (1.07 GB)
    lam = args.alpha * 127.0

    texts = json.loads((BASE / "mrpc_texts.json").read_text(encoding="utf-8"))["texts"]
    rng = np.random.default_rng(SEED)
    idx = rng.choice(min(N, len(texts)), size=args.n, replace=False)
    idx = idx[args.shard :: args.n_shards]
    prompts = [texts[i] for i in idx]
    n_p = len(idx)

    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=48)
    input_ids = enc["input_ids"].to(dev)
    attn = enc["attention_mask"].to(dev)

    def gen_tracked(sign: float | None, collect: bool) -> tuple[np.ndarray, list[float] | None]:
        """sign: +1 (entropy ascent), -1 (descent), None (baseline), 0.0-as-None for random handled separately."""
        entropies = [] if collect else None

        def hook(mod, inp, out):
            h_last = out[:, -1, :].float()  # (B, d)
            logits = h_last @ WU.t()  # (B, V) f32 matmul
            p = torch.softmax(logits, dim=-1)
            topv, topi = torch.topk(p, M_TOP, dim=-1)
            topv = topv / topv.sum(dim=1, keepdims=True)
            wm = WU[topi]  # (B, M, d)
            bar = (topv.unsqueeze(-1) * wm).sum(dim=1)  # (B, d)
            Z = torch.sqrt(topv.unsqueeze(-1)) * (wm - bar.unsqueeze(1))  # (B, M, d)
            hn = h_last / (h_last.norm(dim=1, keepdim=True) + 1e-12)
            Z = Z - torch.einsum("bmd,bd->bm", Z, hn).unsqueeze(-1) * hn.unsqueeze(1)
            _, _, Vh = torch.linalg.svd(Z, full_matrices=False)  # (B, M, d) -> Vh (B, M, d)
            v1 = Vh[:, 0, :]  # (B, d)
            # entropy gauge
            logp = torch.log(topv + 1e-30)
            H = -(topv * logp).sum(dim=1, keepdim=True)  # (B,1)
            gH = -torch.einsum("bmd,bm->bd", wm, topv * (logp + H))  # (B, d)
            gH = gH - torch.einsum("bd,bd->b", gH, hn).unsqueeze(-1) * hn
            s = torch.sign(torch.einsum("bd,bd->b", v1, gH)).unsqueeze(-1)
            v1p = s * v1  # entropy-gauged
            if collect:
                entropies.append(H.squeeze(1).cpu().numpy())
            return out + (sign * lam * v1p.unsqueeze(1)).to(out.dtype)

        if sign is None:
            handle = bundle.decoder_layers[-1].register_forward_hook(
                lambda mod, inp, out: out
            )
        else:
            handle = bundle.decoder_layers[-1].register_forward_hook(hook)
        try:
            with torch.no_grad():
                gen = model.generate(
                    input_ids, attention_mask=attn, max_new_tokens=T_GEN,
                    do_sample=False, num_beams=1, pad_token_id=tok.pad_token_id,
                    return_dict_in_generate=False,
                )
        finally:
            handle.remove()
        new = gen[:, input_ids.shape[1] :].cpu().numpy()
        return new, entropies

    base, _ = gen_tracked(None, collect=False)
    base_keys = [tuple(r.tolist()) for r in base]

    results = {}
    for name, sign in (("ascend", +1.0), ("descend", -1.0)):
        traj, H = gen_tracked(sign, collect=True)
        H = np.stack(H, axis=0)  # (T, B)
        keys = [tuple(r.tolist()) for r in traj]
        results[name] = {
            "mean_H_final": float(H[-1].mean()),
            "mean_H_all": float(H.mean()),
            "H_trajectory_mean": [float(x) for x in H.mean(axis=1)[::5]],
            "spike_count": float(((H[1:] - H[:-1]) > 0.05).mean(axis=0).sum(axis=0)),
            "trajflip": float(np.mean([keys[i] != base_keys[i] for i in range(n_p)])),
        }
        print(f"{name}: H_final={results[name]['mean_H_final']:.3f} flips={results[name]['trajflip']:.3f} "
              f"spikes={results[name]['spike_count']:.1f} ({time.time() - t0:.0f}s)", flush=True)

    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_multistep_tracking.py",
        "model": MODEL, "revision": REVISION, "n_prompts": n_p, "alpha": args.alpha,
        "results": results, "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / f"tracking_shard{args.shard}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"written ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
