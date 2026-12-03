"""P04 C28 (Hebel 1): Subspace Branch Decoding vs Temperature/Nucleus sampling - diversity vs quality.

For the same prompts, generate K=4 trajectories per method:
  1. dual_active4 (C25): one deterministic t=0 impulse per dual channel (k2..k5) in the
     local rank-12 active subspace, then T=0 greedy rollout (zero noise in steps 1..49).
  2. temperature sampling T in {0.6, 0.8, 1.0, 1.2}
  3. nucleus sampling top_p=0.9 at T in {0.8, 1.0}
Metrics per method (over prompts):
  - mean pairwise trajectory Hamming fraction among the K=4 rollouts (diversity)
  - mean sequence NLL of the generated tokens under the BASE model (quality/fluency):
    NLL = -mean_t log p(y_t | y_<t) computed by a forward pass of the model on the full
    generated sequence.
Prediction (Argon Hebel 1): dual branching attains comparable/higher diversity at LOWER
NLL (better fluency) than stochastic sampling - a label-free deterministic branching
primitive ("Subspace Branch Decoding").

Output: results/P04_phase2_quotient/branch_vs_sampling_<slug>_shard0.json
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
R_ACT = 12
K_BRANCH = 4
ALPHA = 0.02
TEMPS = (0.6, 0.8, 1.0, 1.2)

MODELS = {
    "minicpm5_2b": ("openbmb/MiniCPM5-2B", "f97400052a43d642bbc6e9975e2397e3ae6a6b52",
                    "mrpc_openbmb_MiniCPM5-2B_hlast.npy", "mrpc_minicpm5_2b_y.npy", "W_U_minicpm.npy"),
    "qwen2.5_1.5b": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323",
                     "mrpc_Qwen_Qwen2.5-1.5B_hlast.npy", "mrpc_qwen2.5_1.5b_y.npy", "W_U_qwen2.5_1.5b.npy"),
}


def softmax_once(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z = np.exp(z - z.max())
    return z / z.sum()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True, choices=list(MODELS.keys()))
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    t0 = time.time()
    model_name, revision, hlast_fn, y_fn, wu_fn = MODELS[args.slug]

    W_np = np.load(resolve_phase2(wu_fn)).astype(np.float32)

    texts = json.loads(resolve_paraphrase("mrpc_texts.json").read_text(encoding="utf-8"))["texts"]
    rng = np.random.default_rng(SEED)
    idx = rng.choice(min(N, len(texts)), size=args.n, replace=False)
    prompts = [texts[i] for i in idx]
    n_p = len(prompts)

    from token_topology.config import ModelConfig
    from token_topology.extraction.model_loader import load_model_and_tokenizer

    cfg = ModelConfig(name_or_path=model_name, revision=revision, precision="bfloat16", trust_remote_code=True)
    bundle = load_model_and_tokenizer(cfg, seed=SEED, multi_gpu_mode="single_gpu", gpu_id=0)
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

    # Capture exact live t=0 pre-final-norm state h_pre_0 and construct dual directions in T_{h_pre_0}
    captured_h0: dict[str, torch.Tensor] = {}

    def capture_h0_hook(mod, inp, out):
        if "h_pre_0" not in captured_h0:
            captured_h0["h_pre_0"] = out[:, -1, :].detach().float()
        return out

    h0_handle = bundle.decoder_layers[-1].register_forward_hook(capture_h0_hook)
    try:
        with torch.no_grad():
            model(input_ids, attention_mask=attn, use_cache=False)
    finally:
        h0_handle.remove()

    h_pre_f32 = captured_h0["h_pre_0"]
    h_post_f32 = apply_final_norm_f32(h_pre_f32, final_norm)
    h_pre_np = h_pre_f32.cpu().numpy()
    h_post_np = h_post_f32.cpu().numpy()

    U_dual = np.zeros((n_p, K_BRANCH, h_pre_np.shape[-1]), dtype=np.float32)
    for b in range(n_p):
        h_raw = h_pre_np[b].astype(np.float64)
        hh = h_raw / (np.linalg.norm(h_raw) + 1e-12)
        logits = W_np.astype(np.float64) @ h_post_np[b].astype(np.float64)
        p_full = softmax_once(logits)
        order = np.argsort(-p_full)[:M_TOP]
        pm = p_full[order]
        pm = pm / pm.sum()
        Wm_post_t = W_t[order].detach().float().unsqueeze(0)
        Wm_pre_t = pullback_norm_f32(h_pre_f32[b : b + 1], Wm_post_t, final_norm).squeeze(0)
        Wm = Wm_pre_t.cpu().numpy().astype(np.float64)
        bar = pm @ Wm
        Z = np.sqrt(pm)[:, None] * (Wm - bar[None, :])
        Z = Z - np.outer(Z @ hh, hh)
        _, _, Vt = np.linalg.svd(Z, full_matrices=False)
        Vr = Vt[:R_ACT].T
        D_coords = np.zeros((K_BRANCH, R_ACT))
        for m in range(K_BRANCH):
            D_coords[m] = Vr.T @ (Wm[m + 1] - Wm[0])
        gram = D_coords @ D_coords.T
        reg = 1e-6 * (np.trace(gram) / K_BRANCH + 1e-12)
        U = np.linalg.solve(gram + reg * np.eye(K_BRANCH), D_coords)
        for m in range(K_BRANCH):
            u = Vr @ U[m]
            u = u / (np.linalg.norm(u) + 1e-12)
            U_dual[b, m] = u.astype(np.float32)
    print(f"directions ready ({time.time()-t0:.0f}s)", flush=True)

    def gen_dual(k: int) -> np.ndarray:
        Ut = torch.from_numpy(U_dual[:, k]).to(model.device)
        fired = {"done": False}

        def hook(mod, inp, out):
            if fired["done"]:
                return out
            fired["done"] = True
            out32 = out.float()
            h_last = out32[:, -1, :]
            u_pre = Ut / (Ut.norm(dim=1, keepdim=True) + 1e-12)
            lam_vec = ALPHA * h_last.norm(dim=1, keepdim=True).unsqueeze(-1)
            return (out32 + lam_vec * u_pre.unsqueeze(1)).to(out.dtype)

        handle = bundle.decoder_layers[-1].register_forward_hook(hook)
        try:
            with torch.no_grad():
                gen = model.generate(input_ids, attention_mask=attn, max_new_tokens=T_GEN,
                                     do_sample=False, num_beams=1, pad_token_id=tok.pad_token_id)
        finally:
            handle.remove()
        return gen[:, input_ids.shape[1]:].cpu().numpy()

    def gen_sampling(temperature: float, top_p: float | None, k: int) -> np.ndarray:
        gen_kwargs = {"do_sample": True, "temperature": temperature, "num_beams": 1,
                      "pad_token_id": tok.pad_token_id}
        if top_p is not None:
            gen_kwargs["top_p"] = top_p
        torch.manual_seed(SEED + int(temperature * 100) + (0 if top_p else 1000) + k)
        torch.cuda.manual_seed_all(SEED + int(temperature * 100) + (0 if top_p else 1000) + k)
        with torch.no_grad():
            gen = model.generate(input_ids, attention_mask=attn, max_new_tokens=T_GEN, **gen_kwargs)
        return gen[:, input_ids.shape[1]:].cpu().numpy()

    def nll_of(trajs: list[np.ndarray]) -> float:
        # Score each of the K_BRANCH independent continuations separately on unpadded prompt tokens
        nlls = []
        with torch.no_grad():
            for b in range(n_p):
                prompt_ids = input_ids[b][attn[b] == 1]
                p_len = int(prompt_ids.shape[0])
                cont_batch = torch.from_numpy(np.stack([trajs[m][b] for m in range(K_BRANCH)], axis=0)).to(model.device)
                prompt_rep = prompt_ids.unsqueeze(0).expand(K_BRANCH, -1)
                ids_full = torch.cat([prompt_rep, cont_batch], dim=1)
                out = model(ids_full)
                # Logit at position p_len - 1 + j predicts cont_batch[:, j]
                logits_cont = out.logits[:, p_len - 1 : p_len - 1 + cont_batch.shape[1]].float()
                lprobs = torch.nn.functional.log_softmax(logits_cont, dim=-1)
                tok_nll = -lprobs.gather(2, cont_batch.unsqueeze(-1)).squeeze(-1)  # (K_BRANCH, T_GEN)
                nlls.extend(tok_nll.mean(dim=1).cpu().tolist())
        return float(np.mean(nlls))

    results = {}
    # dual branching
    dual_trajs = [gen_dual(k) for k in range(K_BRANCH)]
    results["dual_active4"] = {
        "diversity": float(np.mean([np.mean(dual_trajs[i] != dual_trajs[j]) for i in range(K_BRANCH) for j in range(i + 1, K_BRANCH)])),
        "nll": nll_of(dual_trajs),
    }
    print(f"dual_active4: div={results['dual_active4']['diversity']:.3f} nll={results['dual_active4']['nll']:.3f} ({time.time()-t0:.0f}s)", flush=True)
    # temperature sampling (4 seeds)
    for T in TEMPS:
        trajs = [gen_sampling(T, None, k) for k in range(K_BRANCH)]
        results[f"temp_{T}"] = {
            "diversity": float(np.mean([np.mean(trajs[i] != trajs[j]) for i in range(K_BRANCH) for j in range(i + 1, K_BRANCH)])),
            "nll": nll_of(trajs),
        }
        print(f"temp_{T}: div={results[f'temp_{T}']['diversity']:.3f} nll={results[f'temp_{T}']['nll']:.3f} ({time.time()-t0:.0f}s)", flush=True)
    # nucleus
    for T in (0.8, 1.0):
        trajs = [gen_sampling(T, 0.9, k) for k in range(K_BRANCH)]
        results[f"nucleus_p0.9_T{T}"] = {
            "diversity": float(np.mean([np.mean(trajs[i] != trajs[j]) for i in range(K_BRANCH) for j in range(i + 1, K_BRANCH)])),
            "nll": nll_of(trajs),
        }
        print(f"nucleus_p0.9_T{T}: div={results[f'nucleus_p0.9_T{T}']['diversity']:.3f} nll={results[f'nucleus_p0.9_T{T}']['nll']:.3f} ({time.time()-t0:.0f}s)", flush=True)

    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_branch_vs_sampling_pareto.py",
        "spec": "Argon Hebel 1 (C28): dual active branching (t=0 impulse, T=0 rollout) vs temperature/nucleus sampling - diversity (pairwise Hamming) vs quality (base-model NLL)",
        "slug": args.slug, "model": model_name, "n_prompts": n_p, "alpha": ALPHA,
        "results": results, "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / f"branch_vs_sampling_{args.slug}_shard0.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("written", flush=True)


if __name__ == "__main__":
    main()
