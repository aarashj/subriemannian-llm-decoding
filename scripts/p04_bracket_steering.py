"""P04 A8: single-step steering along the BRACKET direction v3 (the third behavioural primitive).

v3(h0) = T_Frob / ||T_Frob|| (4-point projector torsion, eps=1e-4), entropy-gauged:
v3+ = sign(<v3, grad H>) * v3 (Argon A8.4 gauge 1 - label-free).

Conditions (same single-step protocol as C13 v2, t=0 injection, lam = alpha*||h_last||,
float32 hook): rand, md, local_md, active_pos, active_neg, v3_pos, v3_neg.
Prediction (Argon A8.2): R(+-v3)/R(+v1+) ~ sqrt(lambda3/lambda1) ~ 0.50-0.65,
i.e. 15-35x over md; -v3+ stabilises (entropy descent in the vertical channel).

Output: results/P04_phase2_quotient/bracket_steering_shard<shard>.json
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
REVISION = "f97400052a43d642bbc6e9975e2397e3ae6a6b52"
MODEL = "openbmb/MiniCPM5-2B"
M_TOP = 64
ALPHAS = (0.005, 0.01, 0.02, 0.05)
EPS = 1e-4


def softmax_once(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z = np.exp(z - z.max())
    return z / z.sum()


def frame_of(h: np.ndarray, h_scale: float, W: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Wm = W[idx]
    z = Wm @ (h * h_scale)
    z = np.exp(z - z.max())
    p = z / z.sum()
    bar = p @ Wm
    Z = np.sqrt(p)[:, None] * (Wm - bar[None, :])
    Z = Z - np.outer(Z @ h, h)
    _, s, Vt = np.linalg.svd(Z, full_matrices=False)
    return Vt[:2].T, s, p


def proj_vert(u: np.ndarray, h0: np.ndarray, V0: np.ndarray) -> np.ndarray:
    u_tan = u - (h0 @ u) * h0
    return u_tan - V0 @ (V0.T @ u_tan)


def torsion_vector(h0: np.ndarray, h_scale: float, W: np.ndarray, idx: np.ndarray, eps: float) -> np.ndarray:
    V0, _, _ = frame_of(h0, h_scale, W, idx)
    x, y = V0[:, 0], V0[:, 1]
    c, s = float(np.cos(eps)), float(np.sin(eps))
    V_px, _, _ = frame_of(c * h0 + s * x, h_scale, W, idx)
    V_mx, _, _ = frame_of(c * h0 - s * x, h_scale, W, idx)
    V_py, _, _ = frame_of(c * h0 + s * y, h_scale, W, idx)
    V_my, _, _ = frame_of(c * h0 - s * y, h_scale, W, idx)
    dx_Pi_y = (V_px @ (V_px.T @ y) - V_mx @ (V_mx.T @ y)) / (2.0 * eps)
    dy_Pi_x = (V_py @ (V_py.T @ x) - V_my @ (V_my.T @ x)) / (2.0 * eps)
    return proj_vert(dx_Pi_y, h0, V0) - proj_vert(dy_Pi_x, h0, V0)


def local_active(h: np.ndarray, p_top: np.ndarray, w_top: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = h.shape[0]
    pm = p_top.astype(np.float64)
    Wm = w_top.astype(np.float64)
    bar = pm @ Wm
    Z = (np.sqrt(pm)[:, None]) * (Wm - bar[None, :])
    hh = h.astype(np.float64)
    hh = hh / np.linalg.norm(hh)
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

    V_active_pos = np.zeros((n_p, d), dtype=np.float32)
    V_local_md = np.zeros((n_p, d), dtype=np.float32)
    V_v3_pos = np.zeros((n_p, d), dtype=np.float32)
    for k, i in enumerate(idx):
        p_full = softmax_once(ylog[i])
        order = np.argsort(-p_full)[:M_TOP]
        pm = p_full[order]
        pm = pm / pm.sum()
        v1p, v2, gH = local_active(Xs[i], pm, W[order])
        V_active_pos[k] = v1p
        u = float(v1p @ v_md) * v1p + float(v2 @ v_md) * v2
        V_local_md[k] = u / (np.linalg.norm(u) + 1e-12)
        # bracket direction (Argon A8): torsion at unit h0 with true temperature scale
        h_raw = X[i].astype(np.float64)
        h_scale = float(np.linalg.norm(h_raw))
        h0 = h_raw / h_scale
        tv = torsion_vector(h0, h_scale, W, order, EPS)
        tv = tv / (np.linalg.norm(tv) + 1e-30)
        # entropy gauge for v3 (Argon A8.4 gauge 1): sign(<v3, grad H>)
        s3 = 1.0 if float(tv @ gH) >= 0 else -1.0
        V_v3_pos[k] = (s3 * tv).astype(np.float32)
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
        results[str(alpha)] = row
        print(f"alpha={alpha}: " + "  ".join(f"{k}={v:.3f}" for k, v in row.items() if k != "alpha"), flush=True)

    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_bracket_steering.py",
        "spec": "Argon A8: single-step steering along the entropy-gauged bracket direction v3+/- = sign(<v3, grad H>) * T_Frob/||T_Frob|| (eps=1e-4)",
        "prediction": "R(+-v3)/R(+v1+) ~ sqrt(lambda3/lambda1) ~ 0.50-0.65, i.e. 15-35x over md; -v3+ stabilises",
        "model": MODEL, "revision": REVISION, "n_prompts": n_p,
        "alphas": list(ALPHAS), "results": results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / f"bracket_steering_shard{args.shard}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"written ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
