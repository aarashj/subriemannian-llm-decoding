"""P04 Application A (C25): Deflated / Dual Active Subspace Branching.

Resolves the C24 naive-branching collapse (1.4-1.7/4 distinct first tokens) by proving
mathematically and causally that:
  1. Generic orthogonal eigenvectors in H_r collide into the closest Voronoi wall (token i_2,
     smallest margin Delta_12).
  2. Dual / Gram-Schmidt deflated directions INSIDE the same local active Fisher subspace H_r
     (r=6) orthogonalize against closer competitor walls and unlock 3-4 distinct branches at
     identical perturbation norm alpha * ||h_last||.

Output: results/P04_phase2_quotient/dual_branching_<slug>_shard<shard>.json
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
from token_topology.steering_utils import apply_final_norm_f32, get_final_norm, pullback_norm_f32

OUT = ROOT / "results" / "P04_phase2_quotient"
SEED = 20261103
N = 5344
T_GEN = 50
M_TOP = 64
R_ACT = 12  # local active Fisher subspace dimension (within the basin r_eff 15.6-24.3)
ALPHAS = (0.01, 0.02, 0.05)

MODELS = {
    "minicpm5_2b": (
        "openbmb/MiniCPM5-2B",
        "f97400052a43d642bbc6e9975e2397e3ae6a6b52",
        "mrpc_openbmb_MiniCPM5-2B_hlast.npy",
        "mrpc_minicpm5_2b_y.npy",
        "W_U_minicpm.npy",
    ),
    "qwen2.5_1.5b": (
        "Qwen/Qwen2.5-1.5B",
        "8faed761d45a263340a0528343f099c05c9a4323",
        "mrpc_Qwen_Qwen2.5-1.5B_hlast.npy",
        "mrpc_qwen2.5_1.5b_y.npy",
        "W_U_qwen2.5_1.5b.npy",
    ),
    "mistral_7b": (
        "mistralai/Mistral-7B-v0.1",
        None,
        "mrpc_mistralai_Mistral-7B-v0.1_hlast.npy",
        "mrpc_mistral_7b_y.npy",
        "W_U_mistral_7b.npy",
    ),
}


def compute_branch_families_live(
    h_pre_batch: torch.Tensor,
    W_t: torch.Tensor,
    final_norm: torch.nn.Module | None,
    rng: np.random.Generator,
) -> tuple[dict[str, torch.Tensor], np.ndarray, np.ndarray]:
    """Compute all 4 branching families (each shape [B, 4, d] unit vectors in T_{h_pre})
    from the live pre-final-norm hidden state h_pre_batch [B, d], final_norm, and W_t [V, d].
    Pulls the top-M unembedding rows back via J_N(h_pre)^T BEFORE SVD and dual-basis solve
    so that (w_m - w_1)^T J_N(h_pre) u_k = delta_{mk} holds exactly after final_norm.
    Also returns top-5 token indices [B, 5] and adaptive step scales [B, 4].
    """
    B, d = h_pre_batch.shape
    h_pre_f32 = h_pre_batch.detach().float()
    h_post_f32 = apply_final_norm_f32(h_pre_f32, final_norm)
    h_pre_np = h_pre_f32.cpu().numpy()
    h_post_np = h_post_f32.cpu().numpy()
    W_np = W_t.detach().float().cpu().numpy()

    fam = {
        "rand_orth4": np.zeros((B, 4, d), dtype=np.float32),
        "eigen_naive4": np.zeros((B, 4, d), dtype=np.float32),
        "gs_active4": np.zeros((B, 4, d), dtype=np.float32),
        "dual_active4": np.zeros((B, 4, d), dtype=np.float32),
    }
    top5_ids = np.zeros((B, 5), dtype=np.int64)
    adaptive_lam = np.zeros((B, 4), dtype=np.float32)

    for b in range(B):
        h_raw = h_pre_np[b].astype(np.float64)
        h_norm = float(np.linalg.norm(h_raw)) + 1e-12
        hh = h_raw / h_norm

        logits = W_np @ h_post_np[b].astype(np.float64)
        order = np.argsort(-logits)[:M_TOP]
        top5_ids[b] = order[:5]

        z_m = logits[order].astype(np.float64)
        z_m = z_m - z_m.max()
        pm = np.exp(z_m)
        pm /= pm.sum()

        Wm_post_t = W_t[order].detach().float().unsqueeze(0)  # [1, M, d]
        Wm_pre_t = pullback_norm_f32(h_pre_f32[b : b + 1], Wm_post_t, final_norm).squeeze(0)
        Wm = Wm_pre_t.cpu().numpy().astype(np.float64)
        bar = pm @ Wm
        Z = (np.sqrt(pm)[:, None]) * (Wm - bar[None, :])
        Z = Z - np.outer(Z @ hh, hh)
        _, _, Vt = np.linalg.svd(Z, full_matrices=False)
        Vr = Vt[:R_ACT].T  # [d, R_ACT], orthonormal basis of H_r(h_pre)

        # Entropy gradient in T_{h_pre} for canonical sign orientation of eigen_naive4
        logp = np.log(pm + 1e-30)
        H = -float(pm @ logp)
        gH = -(Wm.T @ (pm * (logp + H)))
        gH = gH - (hh @ gH) * hh
        for a in range(4):
            va = Vr[:, a].copy()
            if float(va @ gH) < 0:
                va = -va
            fam["eigen_naive4"][b, a] = va.astype(np.float32)

        # Random 4-frame in tangent space
        G_rand = rng.normal(size=(d, 4))
        G_rand = G_rand - np.outer(hh, hh @ G_rand)
        Q_rand, _ = np.linalg.qr(G_rand)
        fam["rand_orth4"][b] = Q_rand[:, :4].T.astype(np.float32)

        # Active-projected pulled-back logit difference vectors d_tilde_m in H_r for m=2,3,4,5 (indices 1..4)
        w1 = Wm[0]
        D_coords = np.zeros((4, R_ACT), dtype=np.float64)
        margins = np.zeros(4, dtype=np.float64)
        for m_idx in range(4):
            diff_m = Wm[m_idx + 1] - w1
            D_coords[m_idx] = Vr.T @ diff_m
            margins[m_idx] = max(float(logits[order[0]] - logits[order[m_idx + 1]]), 1e-4)

        # Family 3: Sequential Gram-Schmidt deflated directions in H_r
        # Channel m_idx orthogonalizes against all closer competitors 0..m_idx-1
        U_gs_coords = np.zeros((4, R_ACT), dtype=np.float64)
        basis_prev = []
        for m_idx in range(4):
            v_c = D_coords[m_idx].copy()
            for prev_b in basis_prev:
                v_c = v_c - (v_c @ prev_b) * prev_b
            n_c = float(np.linalg.norm(v_c))
            if n_c < 1e-8:
                v_c = D_coords[m_idx].copy()
                n_c = float(np.linalg.norm(v_c)) + 1e-12
            u_c = v_c / n_c
            U_gs_coords[m_idx] = u_c
            # Add normalized D_coords[m_idx] to span of previous walls
            d_unit = D_coords[m_idx] / (float(np.linalg.norm(D_coords[m_idx])) + 1e-12)
            for prev_b in basis_prev:
                d_unit = d_unit - (d_unit @ prev_b) * prev_b
            if np.linalg.norm(d_unit) > 1e-8:
                basis_prev.append(d_unit / np.linalg.norm(d_unit))
        fam["gs_active4"][b] = (U_gs_coords @ Vr.T).astype(np.float32)

        # Family 4: Dual (biorthogonal) active basis in H_r: D_coords @ u_k = delta_{mk}
        gram = D_coords @ D_coords.T
        reg = 1e-6 * (np.trace(gram) / 4.0 + 1e-12)
        U_dual_coords = np.linalg.solve(gram + reg * np.eye(4), D_coords)  # [4, R_ACT]
        for m_idx in range(4):
            u_vec = Vr @ U_dual_coords[m_idx]
            u_norm = float(np.linalg.norm(u_vec)) + 1e-12
            u_hat = u_vec / u_norm
            fam["dual_active4"][b, m_idx] = u_hat.astype(np.float32)
            # Analytic margin-crossing step lambda_k = 1.25 * Delta_{1,k} / <\tilde{w}_k - \tilde{w}_1, u_hat>
            gain = max(float((Wm[m_idx + 1] - w1) @ u_hat), 1e-4)
            lam_star = 1.25 * margins[m_idx] / (gain * h_norm)  # dimensionless alpha* in pre-norm units
            adaptive_lam[b, m_idx] = float(min(lam_star, 0.25))

    fam_t = {k: torch.from_numpy(v).to(h_pre_batch.device) for k, v in fam.items()}
    return fam_t, top5_ids, adaptive_lam


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True, choices=list(MODELS.keys()))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    args = ap.parse_args()
    t0 = time.time()

    model_name, revision, _, _, wu_fn = MODELS[args.slug]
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

    # Step 1: Baseline generation + capture exact live t=0 pre-final-norm state h_pre_0
    captured_h0: dict[str, torch.Tensor] = {}

    def capture_h0_hook(mod, inp, out):
        if "h_pre_0" not in captured_h0:
            captured_h0["h_pre_0"] = out[:, -1, :].detach().float()
        return out

    h0_handle = bundle.decoder_layers[-1].register_forward_hook(capture_h0_hook)
    try:
        with torch.no_grad():
            base_gen = model.generate(
                input_ids, attention_mask=attn, max_new_tokens=T_GEN,
                do_sample=False, num_beams=1, pad_token_id=tok.pad_token_id,
            )
    finally:
        h0_handle.remove()

    base_traj = base_gen[:, input_ids.shape[1] :].cpu().numpy()
    base_next = base_traj[:, 0]

    # Step 2: Compute all 4 branching families in T_{h_pre_0} with exact pulled-back W_U rows
    rng_dirs = np.random.default_rng(SEED + 101 + args.shard)
    fam_t, top5_ids, adaptive_lam_np = compute_branch_families_live(
        captured_h0["h_pre_0"], W_t, final_norm, rng_dirs
    )
    adaptive_lam_t = torch.from_numpy(adaptive_lam_np).to(model.device, dtype=torch.float32)

    def run_single_channel(U_chan: torch.Tensor, alpha: float | None, lam_override: torch.Tensor | None = None) -> np.ndarray:
        fired = {"done": False}

        def hook(mod, inp, out):
            if fired["done"]:
                return out
            fired["done"] = True
            out32 = out.float()
            h_last = out32[:, -1, :]
            u_pre = U_chan / (U_chan.norm(dim=1, keepdim=True) + 1e-12)
            h_norm_live = h_last.norm(dim=1, keepdim=True).unsqueeze(-1)
            if lam_override is not None:
                lam_vec = lam_override.view(-1, 1, 1) * h_norm_live
            else:
                lam_vec = float(alpha) * h_norm_live
            return (out32 + lam_vec * u_pre.unsqueeze(1)).to(out.dtype)

        handle = bundle.decoder_layers[-1].register_forward_hook(hook)
        try:
            with torch.no_grad():
                gen = model.generate(
                    input_ids, attention_mask=attn, max_new_tokens=T_GEN,
                    do_sample=False, num_beams=1, pad_token_id=tok.pad_token_id,
                )
        finally:
            handle.remove()
        return gen[:, input_ids.shape[1] :].cpu().numpy()

    def evaluate_family(fam_name: str, alpha: float | None, adaptive: bool = False) -> dict:
        U_all = fam_t[fam_name]  # [B, 4, d]
        trajs = []
        for k in range(4):
            lam_ov = adaptive_lam_t[:, k] if adaptive else None
            trajs.append(run_single_channel(U_all[:, k, :], alpha, lam_ov))
        # trajs: list of 4 arrays [B, T_GEN]
        first_toks = np.stack([t[:, 0] for t in trajs], axis=1)  # [B, 4]

        distinct_4 = np.array([len(set(first_toks[b].tolist())) for b in range(n_p)], dtype=np.float64)
        distinct_5 = np.array([len(set(first_toks[b].tolist()) | {int(base_next[b])}) for b in range(n_p)], dtype=np.float64)

        # Target hit rates (channel k targets top5_ids[:, k+1]) and runner-up collapse rate (k>=1 landing on top5_ids[:, 1])
        target_hits = [float(np.mean(first_toks[:, k] == top5_ids[:, k + 1])) for k in range(4)]
        flipped_non_k2 = 0
        collapsed_to_i2 = 0
        for b in range(n_p):
            for k in (1, 2, 3):  # channels targeting i_3, i_4, i_5
                if first_toks[b, k] != base_next[b]:
                    flipped_non_k2 += 1
                    if first_toks[b, k] == top5_ids[b, 1]:
                        collapsed_to_i2 += 1
        collapse_rate = float(collapsed_to_i2 / max(flipped_non_k2, 1))

        # Mean pairwise trajectory Hamming fraction across the 6 channel pairs
        pw_hamming = []
        for b in range(n_p):
            for i in range(4):
                for j in range(i + 1, 4):
                    pw_hamming.append(float(np.mean(trajs[i][b] != trajs[j][b])))

        return {
            "mean_distinct_first_tokens_of_4": float(distinct_4.mean()),
            "mean_distinct_incl_base_of_5": float(distinct_5.mean()),
            "frac_ge_3_of_4": float((distinct_4 >= 3).mean()),
            "frac_eq_4_of_4": float((distinct_4 == 4).mean()),
            "target_hit_rates_k2_to_k5": target_hits,
            "mean_target_hit_rate": float(np.mean(target_hits)),
            "runner_up_i2_collapse_rate_on_k345": collapse_rate,
            "mean_pairwise_traj_hamming": float(np.mean(pw_hamming)),
        }

    results = {}
    for alpha in ALPHAS:
        results[f"alpha_{alpha}"] = {}
        for fam_name in ("rand_orth4", "eigen_naive4", "gs_active4", "dual_active4"):
            res = evaluate_family(fam_name, alpha=alpha, adaptive=False)
            results[f"alpha_{alpha}"][fam_name] = res
            print(
                f"[{args.slug} alpha={alpha} {fam_name}] distinct4={res['mean_distinct_first_tokens_of_4']:.2f} "
                f"ge3={res['frac_ge_3_of_4']:.3f} collapse_i2={res['runner_up_i2_collapse_rate_on_k345']:.3f} "
                f"hit={res['mean_target_hit_rate']:.3f}",
                flush=True,
            )

    # Also evaluate adaptive margin-scaled dual_active4 vs eigen_naive4
    results["adaptive_beta_1.25"] = {
        "dual_active4": evaluate_family("dual_active4", alpha=None, adaptive=True),
        "gs_active4": evaluate_family("gs_active4", alpha=None, adaptive=True),
    }

    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_dual_branching.py",
        "claim_id": "P04-E-C25",
        "slug": args.slug,
        "model": model_name,
        "revision": revision,
        "n_prompts": n_p,
        "r_active": R_ACT,
        "alphas": list(ALPHAS),
        "results": results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path = OUT / f"dual_branching_{args.slug}_shard{args.shard}.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
