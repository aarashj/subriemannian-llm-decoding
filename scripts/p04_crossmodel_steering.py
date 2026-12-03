"""P04 cross-model live steering (Saeule 1b) + branching analysis (Saeule 2.1).

Same single-step protocol as p04_bracket_steering.py (unit projector, true p from cached
raw logits, float32 hook, lam = alpha*||h_last||, t=0 injection), but per model family
(--slug). Conditions: rand, md, local_md, active_pos, active_neg, v3_pos, v3_neg.
Stores the FIRST generated token per condition per prompt -> branching metric: how many
distinct target tokens the label-free triad (v1+, v2, +-v3) + local_md produce per prompt.

Output: results/P04_phase2_quotient/steering_<slug>_shard<shard>.json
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
M_TOP = 64
ALPHAS = (0.005, 0.01, 0.02, 0.05)
EPS = 1e-4

MODELS = {
    "minicpm5_2b": ("openbmb/MiniCPM5-2B", "f97400052a43d642bbc6e9975e2397e3ae6a6b52",
                    "mrpc_openbmb_MiniCPM5-2B_hlast.npy", "mrpc_minicpm5_2b_y.npy", "W_U_minicpm.npy"),
    "qwen2.5_1.5b": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323",
                     "mrpc_Qwen_Qwen2.5-1.5B_hlast.npy", "mrpc_qwen2.5_1.5b_y.npy", "W_U_qwen2.5_1.5b.npy"),
    "mistral_7b": ("mistralai/Mistral-7B-v0.1", None,
                   "mrpc_mistralai_Mistral-7B-v0.1_hlast.npy", "mrpc_mistral_7b_y.npy", "W_U_mistral_7b.npy"),
}


def softmax_once(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z = np.exp(z - z.max())
    return z / z.sum()


def frame_of(h: np.ndarray, h_scale: float, W: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Wm = W[idx]
    z = Wm @ (h * h_scale)
    z = np.exp(z - z.max())
    p = z / z.sum()
    bar = p @ Wm
    Z = np.sqrt(p)[:, None] * (Wm - bar[None, :])
    Z = Z - np.outer(Z @ h, h)
    _, s, Vt = np.linalg.svd(Z, full_matrices=False)
    return Vt[:2].T, s


def proj_vert(u: np.ndarray, h0: np.ndarray, V0: np.ndarray) -> np.ndarray:
    u_tan = u - (h0 @ u) * h0
    return u_tan - V0 @ (V0.T @ u_tan)


def torsion_vector(h0: np.ndarray, h_scale: float, W: np.ndarray, idx: np.ndarray, eps: float) -> np.ndarray:
    V0, _ = frame_of(h0, h_scale, W, idx)
    x, y = V0[:, 0], V0[:, 1]
    c, s = float(np.cos(eps)), float(np.sin(eps))
    V_px, _ = frame_of(c * h0 + s * x, h_scale, W, idx)
    V_mx, _ = frame_of(c * h0 - s * x, h_scale, W, idx)
    V_py, _ = frame_of(c * h0 + s * y, h_scale, W, idx)
    V_my, _ = frame_of(c * h0 - s * y, h_scale, W, idx)
    dx_Pi_y = (V_px @ (V_px.T @ y) - V_mx @ (V_mx.T @ y)) / (2.0 * eps)
    dy_Pi_x = (V_py @ (V_py.T @ x) - V_my @ (V_my.T @ x)) / (2.0 * eps)
    return proj_vert(dx_Pi_y, h0, V0) - proj_vert(dy_Pi_x, h0, V0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    args = ap.parse_args()
    t0 = time.time()
    model_name, revision, hlast_fn, y_fn, wu_fn = MODELS[args.slug]

    ylog = np.load(resolve_paraphrase(y_fn), mmap_mode="r")
    X = np.asarray(np.load(resolve_paraphrase(hlast_fn), mmap_mode="r")[:N], dtype=np.float32)
    d = X.shape[-1]
    rms = np.sqrt((X * X).mean(axis=1, keepdims=True)) + 1e-12
    Xs = X / rms * np.sqrt(d)
    W = np.load(resolve_phase2(wu_fn)).astype(np.float32)

    ids = np.load(resolve_phase2(f"basin_ids_{args.slug}_T50.npy"))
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

    V_active_pos = np.zeros((n_p, d), dtype=np.float32)
    V_local_md = np.zeros((n_p, d), dtype=np.float32)
    V_v3_pos = np.zeros((n_p, d), dtype=np.float32)
    for k, i in enumerate(idx):
        p_full = softmax_once(ylog[i])
        order = np.argsort(-p_full)[:M_TOP]
        pm = p_full[order]
        pm = pm / pm.sum()
        Wm = W[order].astype(np.float64)
        bar = pm @ Wm
        Z = (np.sqrt(pm)[:, None]) * (Wm - bar[None, :])
        h = Xs[i].astype(np.float64)
        hh = h / np.linalg.norm(h)
        Z = Z - np.outer(Z @ hh, hh)
        _, _, Vt = np.linalg.svd(Z, full_matrices=False)
        v1 = Vt[0].astype(np.float32)
        v2 = Vt[1].astype(np.float32)
        logp = np.log(pm + 1e-30)
        H = -float(pm @ logp)
        P = np.eye(d) - np.outer(hh, hh)
        gH = -P @ (Wm.T @ (pm * (logp + H)))
        gH = gH / (np.linalg.norm(gH) + 1e-12)
        sign = 1.0 if float(v1 @ gH) >= 0 else -1.0
        v1p = sign * v1
        V_active_pos[k] = v1p
        u = float(v1p @ v_md) * v1p + float(v2 @ v_md) * v2
        V_local_md[k] = u / (np.linalg.norm(u) + 1e-12)
        h_raw = X[i].astype(np.float64)
        h_scale = float(np.linalg.norm(h_raw))
        h0 = h_raw / h_scale
        tv = torsion_vector(h0, h_scale, W, order, EPS)
        tv = tv / (np.linalg.norm(tv) + 1e-30)
        s3 = 1.0 if float(tv @ gH) >= 0 else -1.0
        V_v3_pos[k] = (s3 * tv).astype(np.float32)
        if (k + 1) % 100 == 0:
            print(f"  dirs {k + 1}/{n_p} ({time.time() - t0:.0f}s)", flush=True)

    rng2 = np.random.default_rng(SEED + 7)
    v_rand = rng2.normal(size=d).astype(np.float32)
    v_rand /= np.linalg.norm(v_rand)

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

    def gen_batch(V: np.ndarray | None, alpha: float) -> np.ndarray:
        handle = None
        if V is not None:
            Vt = torch.from_numpy(V).to(model.device)
            fired = {"done": False}

            def hook(mod, inp, out):
                if fired["done"]:
                    return out
                fired["done"] = True
                out32 = out.float()
                h_last = out32[:, -1, :]
                v_pre = pullback_norm_f32(h_last, Vt, final_norm)
                v_pre = v_pre / (v_pre.norm(dim=1, keepdim=True) + 1e-12)
                lam_vec = alpha * h_last.norm(dim=1, keepdim=True).unsqueeze(-1)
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
    first_tokens = {"base": [int(x) for x in base_next]}
    for alpha in ALPHAS:
        row = {"alpha": alpha}
        for name, V in (("rand", rand_tile), ("md", md_tile), ("local_md", V_local_md),
                        ("active_pos", V_active_pos), ("active_neg", -V_active_pos),
                        ("v3_pos", V_v3_pos), ("v3_neg", -V_v3_pos)):
            traj = gen_batch(V, alpha)
            next_tok = traj[:, 0]
            keys = [tuple(r.tolist()) for r in traj]
            row[f"{name}_nextflip"] = float(np.mean(next_tok != base_next))
            row[f"{name}_trajflip"] = float(np.mean([keys[i] != base_keys[i] for i in range(n_p)]))
            if alpha == 0.01:
                first_tokens[name] = [int(x) for x in next_tok]
        results[str(alpha)] = row
        print(f"alpha={alpha}: " + "  ".join(f"{k}={v:.3f}" for k, v in row.items() if k != "alpha"), flush=True)

    # branching metric (Saeule 2.1): distinct first tokens among the label-free channels at alpha=0.01
    chans = ["active_pos", "v3_pos", "v3_neg", "local_md"]
    distinct = []
    for p in range(n_p):
        distinct.append(len({first_tokens[c][p] for c in chans}))
    distinct = np.array(distinct)

    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_crossmodel_steering.py",
        "slug": args.slug, "model": model_name, "revision": revision,
        "n_prompts": n_p, "alphas": list(ALPHAS), "results": results,
        "branching_at_alpha_0.01": {
            "distinct_first_tokens_across_4_channels": {
                "mean": float(distinct.mean()),
                "frac_ge_3": float((distinct >= 3).mean()),
                "frac_ge_4": float((distinct >= 4).mean()),
            },
            "channels": chans,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / f"steering_{args.slug}_shard{args.shard}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"written ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
