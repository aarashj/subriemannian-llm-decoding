"""P04 multi-step tracking v2 (C15 rerun): entropy-gauge directional knob, corrected step calibration.

v1 (p04_multistep_tracking.py, tracking_shard0/1.json) issues found by audit:
  1. lam = alpha * 127.0 (hardcoded norm) - the true pre-norm state norm is
     ~211-234, so the labelled alpha was ~0.57x the true tangential step.
     v2: lam = alpha * ||h_last|| per prompt.
  2. Hook arithmetic in bf16: alpha*v1 additions quantised to bf16 dead zone
     (eps_bf16 ~ 0.0078). v2: float32 hook arithmetic, cast back after.
Verified CORRECT in v1 (kept): hook logits h_last @ WU^T - the pinned
environment computes logits = lm_head(h_pre) with NO final norm (see
p04_unembed_calibration.py); unit-norm tangent projection (hn = h_last/||h_last||).

Output: results/P04_phase2_quotient/tracking_v2_shard<shard>.json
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

from token_topology.paths import resolve_paraphrase
from token_topology.steering_utils import get_final_norm, local_fisher_from_pre_state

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
    ap.add_argument("--baseline-only", action="store_true")
    args = ap.parse_args()
    t0 = time.time()

    from token_topology.config import ModelConfig
    from token_topology.extraction.model_loader import load_model_and_tokenizer

    cfg = ModelConfig(name_or_path=MODEL, revision=REVISION, precision="bfloat16", trust_remote_code=True)
    bundle = load_model_and_tokenizer(cfg, seed=SEED, multi_gpu_mode="single_gpu", gpu_id=args.shard)
    model = bundle.model
    model.eval()
    final_norm = get_final_norm(model)
    tok = bundle.tokenizer
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dev = model.device
    d = model.config.hidden_size

    WU = model.lm_head.weight.detach().float().to(dev)  # raw W_U = true unembedding

    texts = json.loads(resolve_paraphrase("mrpc_texts.json").read_text(encoding="utf-8"))["texts"]
    rng = np.random.default_rng(SEED)
    idx = rng.choice(min(N, len(texts)), size=args.n, replace=False)
    idx = idx[args.shard :: args.n_shards]
    prompts = [texts[i] for i in idx]
    n_p = len(idx)

    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=48)
    input_ids = enc["input_ids"].to(dev)
    attn = enc["attention_mask"].to(dev)

    def gen_tracked(sign: float | None, collect: bool) -> tuple[np.ndarray, list[float] | None]:
        entropies = [] if collect else None

        def hook(mod, inp, out):
            out32 = out.float()  # (B, L, d) float32 - avoid bf16 dead zone
            h_last = out32[:, -1, :]  # (B, d) pre-final-norm decoder output
            st = local_fisher_from_pre_state(h_last, WU, final_norm, m_top=M_TOP, r_act=1)
            if collect:
                entropies.append(st["H"].cpu().numpy())
            if sign is None:
                return out  # baseline: measure only
            v1p = st["v1p"]
            # v2: per-prompt step calibrated to the TRUE state norm
            lam_vec = args.alpha * h_last.norm(dim=1, keepdim=True).unsqueeze(-1)  # (B,1,1)
            return (out32 + (sign * lam_vec * v1p.unsqueeze(1))).to(out.dtype)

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

    if getattr(args, "baseline_only", False):
        base, Hbase = gen_tracked(None, collect=True)
        Hbase = np.stack(Hbase, axis=0)
        bout = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "script": "scripts/p04_multistep_tracking_v2.py (baseline-only pass)",
            "model": MODEL, "revision": REVISION, "n_prompts": n_p, "alpha": args.alpha,
            "baseline": {"mean_H_final": float(Hbase[-1].mean()), "mean_H_all": float(Hbase.mean()),
                         "H_final_per_prompt": [float(x) for x in Hbase[-1]],
                         "H_trajectory_mean": [float(x) for x in Hbase.mean(axis=1)[::5]],
                         "spike_count": float(((Hbase[1:] - Hbase[:-1]) > 0.05).mean(axis=0).sum(axis=0))},
        }
        (OUT / f"tracking_v2_baseline_shard{args.shard}.json").write_text(
            json.dumps(bout, indent=2, ensure_ascii=False), encoding="utf-8")
        print("baseline written", flush=True)
        return

    results = {}
    for name, sign in (("ascend", +1.0), ("descend", -1.0)):
        traj, H = gen_tracked(sign, collect=True)
        H = np.stack(H, axis=0)  # (T, B)
        keys = [tuple(r.tolist()) for r in traj]
        results[name] = {
            "mean_H_final": float(H[-1].mean()),
            "mean_H_all": float(H.mean()),
            "H_final_per_prompt": [float(x) for x in H[-1]],
            "H_trajectory_mean": [float(x) for x in H.mean(axis=1)[::5]],
            "spike_count": float(((H[1:] - H[:-1]) > 0.05).mean(axis=0).sum(axis=0)),
            "trajflip": float(np.mean([keys[i] != base_keys[i] for i in range(n_p)])),
        }
        print(f"{name}: H_final={results[name]['mean_H_final']:.3f} flips={results[name]['trajflip']:.3f} "
              f"spikes={results[name]['spike_count']:.1f} ({time.time() - t0:.0f}s)", flush=True)

    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_multistep_tracking_v2.py",
        "predecessor": "tracking_shard<shard>.json (v1: lam=alpha*127 hardcoded, bf16 hook)",
        "fixes": ["lam = alpha * ||h_last|| per prompt (true tangential step)",
                  "float32 hook arithmetic (no bf16 dead zone)",
                  "hook logits = lm_head(final_norm(h_pre)) with exact J_N(h_pre)^T pullback"],
        "model": MODEL, "revision": REVISION, "n_prompts": n_p, "alpha": args.alpha,
        "results": results, "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / f"tracking_v2_shard{args.shard}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"written ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
