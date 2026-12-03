"""P04 A7: tracking v3 with the discriminating observables (Argon A7 table).

Same protocol as tracking v2 (entropy-gauge knob, lam = alpha*||h_last||, float32 hook,
hook logits = h_last @ WU^T verified) PLUS per-step: H_t, logit margin Delta12,t =
z_(1)-z_(2), near-tie indicator (Delta12 < 0.5), high-entropy indicator (H > ln 3),
top-2 token ids (top-2 switch count).

Observables (Argon A7): tau_high = dwell fraction H_t > ln 3 (expected descend - ascend < 0,
-12..-20 pp), mean Delta12 (expected descend - ascend > 0, +0.4..+0.9), near-tie rate
(expected factor 0.6-0.75x), mean_H_all (expected -0.15..-0.35 nat).

Output: results/P04_phase2_quotient/tracking_v3_shard<shard>.json (+baseline)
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
M_TOP = 64
H_CRIT = float(np.log(3.0))  # ~1.10
DELTA_CRIT = 0.5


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

    def gen_tracked(sign: float | None, collect: bool) -> tuple[np.ndarray, dict | None]:
        rec = {"H": [], "delta12": [], "top2": []} if collect else None

        def hook(mod, inp, out):
            out32 = out.float()
            h_last = out32[:, -1, :]
            st = local_fisher_from_pre_state(h_last, WU, final_norm, m_top=M_TOP, r_act=1)
            if collect:
                rec["H"].append(st["H"].cpu().numpy())
                rec["delta12"].append(st["delta12"].cpu().numpy())
                rec["top2"].append(st["topi"][:, :2].cpu().numpy())
            if sign is None:
                return out
            v1p = st["v1p"]
            lam_vec = args.alpha * h_last.norm(dim=1, keepdim=True).unsqueeze(-1)
            return (out32 + (sign * lam_vec * v1p.unsqueeze(1))).to(out.dtype)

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
        H = np.stack(rec["H"], axis=0)  # (T, B)
        d12 = np.stack(rec["delta12"], axis=0)
        top2 = np.stack(rec["top2"], axis=0)  # (T, B, 2)
        switches = (top2[1:] != top2[:-1]).any(axis=-1).sum(axis=0)  # per prompt
        return {
            "mean_H_final": float(H[-1].mean()),
            "mean_H_all": float(H.mean()),
            "tau_high": float((H > H_CRIT).mean()),  # dwell fraction in the ambiguity zone
            "mean_delta12": float(d12.mean()),
            "near_tie_rate": float((d12 < DELTA_CRIT).mean()),
            "mean_top2_switches": float(switches.mean()),
            "H_final_per_prompt": [float(x) for x in H[-1]],
            "tau_high_per_prompt": [float(x) for x in (H > H_CRIT).mean(axis=0)],
            "mean_delta12_per_prompt": [float(x) for x in d12.mean(axis=0)],
        }

    if args.baseline_only:
        _, rec = gen_tracked(None, collect=True)
        bout = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "script": "scripts/p04_multistep_tracking_v3.py (baseline-only)",
                "model": MODEL, "revision": REVISION, "n_prompts": n_p, "alpha": args.alpha,
                "baseline": summarize(rec)}
        (OUT / f"tracking_v3_baseline_shard{args.shard}.json").write_text(json.dumps(bout, indent=2, ensure_ascii=False), encoding="utf-8")
        print("baseline written", flush=True)
        return

    base, _ = gen_tracked(None, collect=False)
    base_keys = [tuple(r.tolist()) for r in base]

    results = {}
    for name, sign in (("ascend", +1.0), ("descend", -1.0)):
        traj, rec = gen_tracked(sign, collect=True)
        keys = [tuple(r.tolist()) for r in traj]
        s = summarize(rec)
        s["trajflip"] = float(np.mean([keys[i] != base_keys[i] for i in range(n_p)]))
        results[name] = s
        print(f"{name}: H_final={s['mean_H_final']:.3f} tau_high={s['tau_high']:.3f} "
              f"delta12={s['mean_delta12']:.3f} neartie={s['near_tie_rate']:.3f} "
              f"switches={s['mean_top2_switches']:.1f} ({time.time()-t0:.0f}s)", flush=True)

    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_multistep_tracking_v3.py",
        "spec": "Argon A7 observables: tau_high (H > ln 3), mean logit margin, near-tie rate (Delta12 < 0.5), top-2 switch count",
        "model": MODEL, "revision": REVISION, "n_prompts": n_p, "alpha": args.alpha,
        "H_crit": H_CRIT, "delta_crit": DELTA_CRIT,
        "results": results, "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / f"tracking_v3_shard{args.shard}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"written ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
