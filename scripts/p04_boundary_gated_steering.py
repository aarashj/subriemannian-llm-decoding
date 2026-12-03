"""P04 Application B (C26): Vortex- / Boundary-Gated Sparse Multi-Step Steering.

Tests the causal prediction from C18 (Connection Laplacian vortex defects at multi-token
boundaries) and C22 (A7 trajectory tracking):
  - Applying the local active entropy-oriented impulse ONLY at decision boundaries
    (Delta_{12,t} < tau_delta, ~25% of steps) achieves nearly the full macro-trajectory
    steering effect of dense (100% steps) steering while leaving basin-interior steps
    unperturbed.
  - Conversely, 'interior_anti_gated' steering (firing ONLY when Delta_{12,t} >= tau_delta,
    ~75% of steps = 3x more interventions!) has significantly weaker trajectory control.

Output: results/P04_phase2_quotient/boundary_gated_<slug>_shard<shard>.json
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
from token_topology.steering_utils import get_final_norm, local_fisher_from_pre_state

OUT = ROOT / "results" / "P04_phase2_quotient"
SEED = 20261103
N = 5344
T_GEN = 50
M_TOP = 64
ALPHA = 0.02
TAU_DELTA = 1.0  # logit margin threshold separating boundary vortex zone (<1.0) from basin core (>=1.0)
H_THRESH = float(np.log(3.0))

MODELS = {
    "minicpm5_2b": ("openbmb/MiniCPM5-2B", "f97400052a43d642bbc6e9975e2397e3ae6a6b52", "W_U_minicpm.npy"),
    "qwen2.5_1.5b": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323", "W_U_qwen2.5_1.5b.npy"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True, choices=list(MODELS.keys()))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    args = ap.parse_args()
    t0 = time.time()

    model_name, revision, wu_fn = MODELS[args.slug]
    OUT.mkdir(parents=True, exist_ok=True)
    W_np = np.load(resolve_phase2(wu_fn)).astype(np.float32)

    texts = json.loads(resolve_paraphrase("mrpc_texts.json").read_text(encoding="utf-8"))["texts"]
    rng = np.random.default_rng(SEED)
    idx = rng.choice(min(N, len(texts)), size=args.n, replace=False)
    idx = idx[args.shard :: args.n_shards]
    prompts = [texts[i] for i in idx]
    n_p = len(prompts)

    from token_topology.config import ModelConfig
    from token_topology.extraction.model_loader import load_model_and_tokenizer

    cfg = ModelConfig(name_or_path=model_name, revision=revision, precision="bfloat16", trust_remote_code=True)
    bundle = load_model_and_tokenizer(cfg, seed=SEED, multi_gpu_mode="single_gpu", gpu_id=args.shard)
    model = bundle.model
    final_norm = get_final_norm(model)
    tok = bundle.tokenizer
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=48)
    input_ids = enc["input_ids"].to(model.device)
    attn = enc["attention_mask"].to(model.device)
    W_t = torch.from_numpy(W_np).to(model.device, dtype=torch.float32)

    def rollout(gate_mode: str, sign: float) -> dict:
        H_trace = []
        d12_trace = []
        fired_trace = []

        def hook(mod, inp, out):
            out32 = out.float()
            h_last = out32[:, -1, :]
            st = local_fisher_from_pre_state(h_last, W_t, final_norm, m_top=M_TOP, r_act=1)
            H = st["H"]
            d12 = st["delta12"].cpu().numpy()
            v1p = st["v1p"]

            if gate_mode == "baseline":
                mask_t = torch.zeros(n_p, device=out.device)
            elif gate_mode == "dense":
                mask_t = torch.ones(n_p, device=out.device)
            elif gate_mode == "boundary_gated":
                mask_t = torch.from_numpy((d12 < TAU_DELTA).astype(np.float32)).to(out.device)
            elif gate_mode == "interior_anti_gated":
                mask_t = torch.from_numpy((d12 >= TAU_DELTA).astype(np.float32)).to(out.device)
            else:
                raise ValueError(gate_mode)

            H_trace.append(H.cpu().numpy())
            d12_trace.append(d12)
            fired_trace.append(mask_t.cpu().numpy())

            if gate_mode != "baseline":
                lam_vec = (sign * ALPHA) * h_last.norm(dim=1, keepdim=True).unsqueeze(-1)
                out32 = out32 + mask_t.view(-1, 1, 1) * lam_vec * v1p.unsqueeze(1)
            return out32.to(out.dtype)

        handle = bundle.decoder_layers[-1].register_forward_hook(hook)
        try:
            with torch.no_grad():
                gen = model.generate(
                    input_ids, attention_mask=attn, max_new_tokens=T_GEN,
                    do_sample=False, num_beams=1, pad_token_id=tok.pad_token_id,
                )
        finally:
            handle.remove()

        H_arr = np.stack(H_trace, axis=1)      # [B, T_GEN]
        d12_arr = np.stack(d12_trace, axis=1)  # [B, T_GEN]
        f_arr = np.stack(fired_trace, axis=1)  # [B, T_GEN]
        toks = gen[:, input_ids.shape[1] :].cpu().numpy()

        return {
            "H_mean": float(H_arr.mean()),
            "d12_mean": float(d12_arr.mean()),
            "d12_arr": d12_arr,
            "tau_high": float((H_arr > H_THRESH).mean()),
            "near_tie": float((d12_arr < 0.5).mean()),
            "fire_rate": float(f_arr.mean()),
            "H_per_prompt": H_arr.mean(axis=1),
            "d12_per_prompt": d12_arr.mean(axis=1),
            "toks": toks,
        }

    base = rollout("baseline", 0.0)
    global TAU_DELTA
    TAU_DELTA = float(np.quantile(base["d12_arr"], 0.25))
    print(f"TAU_DELTA (baseline 25% margin quantile) = {TAU_DELTA:.3f}", flush=True)
    modes_out = {}
    for mode in ("dense", "boundary_gated", "interior_anti_gated"):
        asc = rollout(mode, +1.0)
        desc = rollout(mode, -1.0)
        dH = float(asc["H_mean"] - desc["H_mean"])
        d_margin = float(desc["d12_mean"] - asc["d12_mean"])
        d_tau = float(desc["tau_high"] - asc["tau_high"])
        mean_fire = 0.5 * (asc["fire_rate"] + desc["fire_rate"])
        modes_out[mode] = {
            "mean_fire_rate": mean_fire,
            "asc": {k: v for k, v in asc.items() if k not in ("H_per_prompt", "d12_per_prompt", "toks", "d12_arr")},
            "desc": {k: v for k, v in desc.items() if k not in ("H_per_prompt", "d12_per_prompt", "toks", "d12_arr")},
            "spread_H_asc_minus_desc": dH,
            "spread_margin_desc_minus_asc": d_margin,
            "spread_tau_high_desc_minus_asc": d_tau,
            "efficiency_H_per_unit_fire": float(dH / max(mean_fire, 1e-6)),
            "efficiency_margin_per_unit_fire": float(d_margin / max(mean_fire, 1e-6)),
            "traj_div_from_base_asc": float(np.mean([not np.array_equal(asc["toks"][b], base["toks"][b]) for b in range(n_p)])),
            "traj_div_from_base_desc": float(np.mean([not np.array_equal(desc["toks"][b], base["toks"][b]) for b in range(n_p)])),
        }
        print(
            f"[{args.slug} {mode}] fire={mean_fire:.3f} dH={dH:+.3f} dMargin={d_margin:+.3f} "
            f"eff_dH={modes_out[mode]['efficiency_H_per_unit_fire']:+.3f}",
            flush=True,
        )

    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_boundary_gated_steering.py",
        "claim_id": "P04-E-C26",
        "slug": args.slug,
        "model": model_name,
        "n_prompts": n_p,
        "alpha": ALPHA,
        "tau_delta": TAU_DELTA,
        "baseline": {k: v for k, v in base.items() if k not in ("H_per_prompt", "d12_per_prompt", "toks", "d12_arr")},
        "modes": modes_out,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path = OUT / f"boundary_gated_{args.slug}_shard{args.shard}.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
