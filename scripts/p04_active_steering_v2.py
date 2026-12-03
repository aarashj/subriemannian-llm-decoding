"""P04 decisive steering v2 (C13 recompute): single-step steering with corrected local directions.

Fixes vs v1 (p04_active_steering.py, active_steering_shard0/1.json - void per P04-D-017/018):
  1. local_active(): P = I - h h^T built with ||h|| = d -> radial amplification; v2: unit-norm h.
  2. p from mrpc_y.f16 (probabilities) softmaxed AGAIN -> near-uniform; v2: fresh raw-logits
     cache mrpc_minicpm5_2b_y.npy, softmax once.
  3. bf16 hook dead zone; v2: float32 hook arithmetic.
  4. lam = alpha * 127 hardcoded; v2: per-prompt lam = alpha * ||h_last|| (true tangential step).
  5. Persistent injection over all 50 steps -> v2: SINGLE-step injection at t=0 only
     (prereg T1: single-step steering; the first forward is the prompt pass).

Conditions (same as v1): rand, md (global basin-centroid contrast), local_md (contrast
projected onto the local rank-2 active space), active_pos/active_neg (entropy-gauged v1).
Verified correct in v1 (kept): raw W_U rows (no final norm, p04_unembed_calibration.py).

Output: results/P04_phase2_quotient/active_steering_v2_shard<shard>.json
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
M_TOP = 64
ALPHAS = (0.005, 0.01, 0.02, 0.05)


def local_active(h: np.ndarray, p_top: np.ndarray, w_top: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """v1, v2, entropy gradient of the local G (Argon rank-M form, exact)."""
    d = h.shape[0]
    pm = p_top.astype(np.float64)  # (M,)
    Wm = w_top.astype(np.float64)  # (M, d)
    bar = pm @ Wm  # (d,)
    Z = (np.sqrt(pm)[:, None]) * (Wm - bar[None, :])  # (M, d)
    hh = h.astype(np.float64)
    hh = hh / np.linalg.norm(hh)  # v2 fix: unit-norm tangent projection
    P = np.eye(d) - np.outer(hh, hh)
    Z = Z @ P
    _, s, Vt = np.linalg.svd(Z, full_matrices=False)
    v1 = Vt[0].astype(np.float32)
    v2 = Vt[1].astype(np.float32) if Vt.shape[0] > 1 else v1
    logp = np.log(pm + 1e-30)
    H = -float(pm @ logp)
    gH = -P @ (Wm.T @ (pm * (logp + H)))
    gH = gH / (np.linalg.norm(gH) + 1e-12)
    sign = 1.0 if float(v1 @ gH) >= 0 else -1.0
    return (sign * v1).astype(np.float32), v2.astype(np.float32), gH.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=2)
    args = ap.parse_args()
    t0 = time.time()

    # fresh raw-logits cache (pre softmax); softmax exactly once
    ylog = np.load(resolve_paraphrase("mrpc_minicpm5_2b_y.npy"), mmap_mode="r")
    X = np.asarray(np.load(resolve_paraphrase("mrpc_openbmb_MiniCPM5-2B_hlast.npy"), mmap_mode="r")[:N], dtype=np.float32)
    d = X.shape[-1]
    rms = np.sqrt((X * X).mean(axis=1, keepdims=True)) + 1e-12
    Xs = X / rms * np.sqrt(d)
    W = np.load(resolve_phase2("W_U_minicpm.npy")).astype(np.float32)

    ids = np.load(resolve_phase2("basin_ids_minicpm5_2b_T50.npy"))
    cents = np.stack([Xs[ids == c].mean(axis=0) for c in np.unique(ids)])
    Cc = cents - cents.mean(axis=0)
    _, _, vh = np.linalg.svd(Cc, full_matrices=False)
    v_md = vh[0].astype(np.float32)

    texts = json.loads(resolve_paraphrase("mrpc_texts.json").read_text(encoding="utf-8"))["texts"]
    rng = np.random.default_rng(SEED)
    idx = rng.choice(min(N, len(texts)), size=args.n, replace=False)
    idx = idx[args.shard :: args.n_shards]
    prompts = [texts[i] for i in idx]
    n_p = len(idx)

    # per-prompt directions
    V_active_pos = np.zeros((n_p, d), dtype=np.float32)
    V_local_md = np.zeros((n_p, d), dtype=np.float32)
    for k, i in enumerate(idx):
        z = ylog[i].astype(np.float32)
        z = np.exp(z - z.max())
        z /= z.sum()
        order = np.argsort(-z)[:M_TOP]
        pm = z[order].astype(np.float64)
        pm /= pm.sum()
        v1p, v2, _ = local_active(Xs[i], pm, W[order])
        V_active_pos[k] = v1p
        u = float(v1p @ v_md) * v1p + float(v2 @ v_md) * v2
        V_local_md[k] = u / (np.linalg.norm(u) + 1e-12)
        if (k + 1) % 100 == 0:
            print(f"  dirs {k + 1}/{n_p} ({time.time() - t0:.0f}s)", flush=True)

    rng2 = np.random.default_rng(SEED + 7)
    v_rand = rng2.normal(size=d).astype(np.float32)
    v_rand /= np.linalg.norm(v_rand)

    from token_topology.config import ModelConfig
    from token_topology.extraction.model_loader import load_model_and_tokenizer

    cfg = ModelConfig(name_or_path=MODEL, revision=REVISION, precision="bfloat16", trust_remote_code=True)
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

    def gen_batch(V: np.ndarray | None, alpha: float) -> np.ndarray:
        handle = None
        if V is not None:
            Vt = torch.from_numpy(V).to(model.device)
            fired = {"done": False}

            def hook(mod, inp, out):
                if fired["done"]:
                    return out  # single-step: only the FIRST forward (prompt pass) is injected
                fired["done"] = True
                out32 = out.float()
                # v2: per-prompt step calibrated to the true state norm, pulled back via J_N(h_last)^T
                h_last = out32[:, -1, :]
                v_pre = pullback_norm_f32(h_last, Vt, final_norm)
                v_pre = v_pre / (v_pre.norm(dim=1, keepdim=True) + 1e-12)
                lam_vec = alpha * h_last.norm(dim=1, keepdim=True).unsqueeze(-1)  # (B,1,1)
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

    md_tile = np.tile(v_md, (n_p, 1))
    rand_tile = np.tile(v_rand, (n_p, 1))
    results = {}
    for alpha in ALPHAS:
        row = {"alpha": alpha}
        for name, V in (("rand", rand_tile), ("md", md_tile), ("local_md", V_local_md),
                        ("active_pos", V_active_pos), ("active_neg", -V_active_pos)):
            traj = gen_batch(V, alpha)
            next_tok = traj[:, 0]
            keys = [tuple(r.tolist()) for r in traj]
            row[f"{name}_nextflip"] = float(np.mean(next_tok != base_next))
            row[f"{name}_trajflip"] = float(np.mean([keys[i] != base_keys[i] for i in range(n_p)]))
        results[str(alpha)] = row
        print(f"alpha={alpha}: " + "  ".join(f"{k}={v:.3f}" for k, v in row.items() if k != "alpha"), flush=True)

    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_active_steering_v2.py",
        "predecessor": "active_steering_shard<shard>.json (v1: P-bug + double-softmax + bf16 hook + lam=alpha*127 + persistent injection - void)",
        "fixes": ["unit-norm tangent projection", "true p (fresh raw logits, softmax once)",
                  "float32 hook", "per-prompt lam = alpha*||h_last||", "single-step injection at t=0 (prereg T1)"],
        "model": MODEL, "revision": REVISION, "n_prompts": n_p,
        "alphas": list(ALPHAS), "results": results,
        "prediction": "local_md/active must beat md by 4x-17x (Argon section A, prereg T1)",
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / f"active_steering_v2_shard{args.shard}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"written ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
