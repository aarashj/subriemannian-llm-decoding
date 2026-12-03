"""P04 Saeule 2.2: boundary-gated sparse steering (Argon application 2).

Same tracking protocol as v3, but the steering pulse +-alpha*v1+ is applied ONLY at steps
where the logit margin Delta12,t < 0.5 (near-tie / high-entropy boundary contact), and
skipped otherwise (gated). Compare trajectory control vs the always-on steering at the
same per-pulse dose, and report the fraction of steps actually injected.

Output: results/P04_phase2_quotient/tracking_v4_gated_shard<shard>.json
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
REVISION = "f97400052a43d642bbc6e9975e2397e3ae6a6b52"
MODEL = "openbmb/MiniCPM5-2B"
M_TOP = 64
DELTA_GATE = 0.5
H_CRIT = float(np.log(3.0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--alpha", type=float, default=0.02)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=2)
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

    WU = model.lm_head.weight.detach().float().to(dev)

    texts = json.loads(resolve_paraphrase("mrpc_texts.json").read_text(encoding="utf-8"))["texts"]
    rng = np.random.default_rng(SEED)
    idx = rng.choice(min(N, len(texts)), size=args.n, replace=False)
    idx = idx[args.shard :: args.n_shards]
    prompts = [texts[i] for i in idx]
    n_p = len(idx)

    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=48)
    input_ids = enc["input_ids"].to(dev)
    attn = enc["attention_mask"].to(dev)

    def gen_tracked(sign: float | None, gated: bool, collect: bool) -> tuple[np.ndarray, dict | None]:
        rec = {"H": [], "delta12": [], "injected": []} if collect else None

        def hook(mod, inp, out):
            out32 = out.float()
            h_last = out32[:, -1, :]
            st = local_fisher_from_pre_state(h_last, WU, final_norm, m_top=M_TOP, r_act=1)
            d12 = st["delta12"]
            if collect:
                rec["H"].append(st["H"].cpu().numpy())
                rec["delta12"].append(d12.cpu().numpy())
            if sign is None:
                return out
            v1p = st["v1p"]
            lam_vec = args.alpha * h_last.norm(dim=1, keepdim=True).unsqueeze(-1)
            gate = torch.ones_like(d12)
            if gated:
                gate = (d12 < DELTA_GATE).float()  # inject only at boundary contact
            if collect:
                rec["injected"].append(gate.cpu().numpy())
            return (out32 + (sign * lam_vec * v1p.unsqueeze(1) * gate[:, None, None])).to(out.dtype)

        handle = bundle.decoder_layers[-1].register_forward_hook(hook)
        try:
            with torch.no_grad():
                gen = model.generate(
                    input_ids, attention_mask=attn, max_new_tokens=T_GEN,
                    do_sample=False, num_beams=1, pad_token_id=tok.pad_token_id,
                )
        finally:
            handle.remove()
        new = gen[:, input_ids.shape[1] :].cpu().numpy()
        return new, rec

    def summarize(rec: dict) -> dict:
        H = np.stack(rec["H"], axis=0)
        d12 = np.stack(rec["delta12"], axis=0)
        inj = np.stack(rec["injected"], axis=0) if rec["injected"] else None
        return {
            "mean_H_final": float(H[-1].mean()),
            "mean_H_all": float(H.mean()),
            "tau_high": float((H > H_CRIT).mean()),
            "mean_delta12": float(d12.mean()),
            "injection_fraction": float(inj.mean()) if inj is not None else None,
        }

    base, _ = gen_tracked(None, False, collect=False)
    base_keys = [tuple(r.tolist()) for r in base]

    results = {}
    for name, sign, gated in (("ascend_always", +1.0, False), ("descend_always", -1.0, False),
                              ("ascend_gated", +1.0, True), ("descend_gated", -1.0, True)):
        traj, rec = gen_tracked(sign, gated, collect=True)
        keys = [tuple(r.tolist()) for r in traj]
        s = summarize(rec)
        s["trajflip"] = float(np.mean([keys[i] != base_keys[i] for i in range(n_p)]))
        results[name] = s
        print(f"{name}: H_final={s['mean_H_final']:.3f} tau_high={s['tau_high']:.3f} "
              f"delta12={s['mean_delta12']:.3f} inj_frac={s['injection_fraction']:.3f} "
              f"flips={s['trajflip']:.3f} ({time.time()-t0:.0f}s)", flush=True)

    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_tracking_v4_gated.py",
        "spec": "Argon Saeule 2.2: boundary-gated sparse steering - pulse only at Delta12 < 0.5",
        "model": MODEL, "revision": REVISION, "n_prompts": n_p, "alpha": args.alpha,
        "delta_gate": DELTA_GATE, "results": results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / f"tracking_v4_gated_shard{args.shard}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"written ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
