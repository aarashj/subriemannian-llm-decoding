"""P04 decisive steering test v2 (Argon corrections, antwort-von-argon.md §2/§4).

Conditions per prompt (same epsilon, same metric):
  1. rand            random unit direction (expected overlap ~0.028)
  2. md              global basin-centroid contrast (measured overlap 0.24)
  3. local_md        contrast projected onto the LOCAL rank-2 active space
                     V_{1:2}(h) V_{1:2}(h)^T Delta_mu  (overlap -> 1.00)
  4. active_pos      entropy-gauged top eigenvector +v1^+ (steepest ascent to
                     the nearest basin boundary; label-free)
  5. active_neg      -v1^+ (deeper into the basin; stabilises)

Fast exact G via Argon's rank-M form: Z = diag(sqrt(p_M)) (W_M - 1(p_M^T W_M)) P
with M = 64 (sum p > 0.999); thin SVD -> v1, v2.

Entropy gauge: g_H = -P W^T (p odot (log p + H(p) 1)); sign(v1) = sign(<v1, g_H>).

Prediction (Argon §4): local_md and active_pos must beat md by 4x (linear) to
17x (quadratic) in flip rate per perturbation norm at small eps.

Usage (both GPUs): --shard 0 | 1
Output: results/P04_phase2_quotient/active_steering_shard<shard>.json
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
ALPHAS = (0.005, 0.01, 0.02, 0.05)


def local_active(h: np.ndarray, p_top: np.ndarray, w_top: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """v1, v2, entropy gradient of the local G (Argon rank-M form, exact)."""
    d = h.shape[0]
    pm = p_top.astype(np.float64)  # (M,)
    Wm = w_top.astype(np.float64)  # (M, d)
    bar = pm @ Wm  # (d,)
    Z = (np.sqrt(pm)[:, None]) * (Wm - bar[None, :])  # (M, d)
    P = np.eye(d) - np.outer(h, h)  # tangential projection (shell)
    Z = Z @ P
    _, s, Vt = np.linalg.svd(Z, full_matrices=False)
    v1 = Vt[0].astype(np.float32)
    v2 = Vt[1].astype(np.float32) if Vt.shape[0] > 1 else v1
    # entropy gradient (Argon §2B)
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

    y = np.memmap(BASE / "mrpc_y.f16", dtype=np.float16, mode="r", shape=(N, VOCAB))
    X = np.asarray(np.load(BASE / "mrpc_openbmb_MiniCPM5-2B_hlast.npy", mmap_mode="r")[:N], dtype=np.float32)
    d = X.shape[-1]
    rms = np.sqrt((X * X).mean(axis=1, keepdims=True)) + 1e-12
    Xs = X / rms * np.sqrt(d)
    W = np.load(OUT / "W_U_minicpm.npy").astype(np.float32)

    ids = np.load(OUT / "basin_ids_minicpm5_2b_T50.npy")
    cents = np.stack([Xs[ids == c].mean(axis=0) for c in np.unique(ids)])
    Cc = cents - cents.mean(axis=0)
    _, _, vh = np.linalg.svd(Cc, full_matrices=False)
    v_md = vh[0].astype(np.float32)

    texts = json.loads((BASE / "mrpc_texts.json").read_text(encoding="utf-8"))["texts"]
    rng = np.random.default_rng(SEED)
    idx = rng.choice(min(N, len(texts)), size=args.n, replace=False)
    idx = idx[args.shard :: args.n_shards]
    prompts = [texts[i] for i in idx]
    n_p = len(idx)

    # per-prompt directions
    V_active_pos = np.zeros((n_p, d), dtype=np.float32)
    V_local_md = np.zeros((n_p, d), dtype=np.float32)
    for k, i in enumerate(idx):
        z = y[i].astype(np.float32)
        z = np.exp(z - z.max())
        z /= z.sum()
        order = np.argsort(-z)[:M_TOP]
        pm = z[order].astype(np.float64)
        pm /= pm.sum()
        v1p, v2, _ = local_active(Xs[i], pm, W[order])
        V_active_pos[k] = v1p
        # local-MD: project the global contrast onto span(v1, v2)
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
    tok = bundle.tokenizer
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=48)
    input_ids = enc["input_ids"].to(model.device)
    attn = enc["attention_mask"].to(model.device)

    def gen_batch(V: np.ndarray | None, lam: float) -> np.ndarray:
        handle = None
        if V is not None:
            Vt = torch.from_numpy(V).to(model.device)
            handle = bundle.decoder_layers[-1].register_forward_hook(
                lambda mod, inp, out: out + (lam * Vt.unsqueeze(1)).to(out.dtype)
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
        return gen[:, input_ids.shape[1] :].cpu().numpy()

    base = gen_batch(None, 0.0)
    base_next = base[:, 0]
    base_keys = [tuple(r.tolist()) for r in base]

    md_tile = np.tile(v_md, (n_p, 1))
    rand_tile = np.tile(v_rand, (n_p, 1))
    results = {}
    for alpha in ALPHAS:
        lam = alpha * 127.0
        row = {"alpha": alpha, "lam": lam}
        for name, V in (("rand", rand_tile), ("md", md_tile), ("local_md", V_local_md),
                        ("active_pos", V_active_pos), ("active_neg", -V_active_pos)):
            traj = gen_batch(V, lam)
            next_tok = traj[:, 0]
            keys = [tuple(r.tolist()) for r in traj]
            row[f"{name}_nextflip"] = float(np.mean(next_tok != base_next))
            row[f"{name}_trajflip"] = float(np.mean([keys[i] != base_keys[i] for i in range(n_p)]))
        results[str(alpha)] = row
        print(f"alpha={alpha}: " + "  ".join(f"{k}={v:.3f}" for k, v in row.items() if k != "alpha"), flush=True)

    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_active_steering.py",
        "model": MODEL, "revision": REVISION, "n_prompts": n_p,
        "alphas": list(ALPHAS), "results": results,
        "prediction": "local_md/active must beat md by 4x-17x (Argon §4)",
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / f"active_steering_shard{args.shard}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"written ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
