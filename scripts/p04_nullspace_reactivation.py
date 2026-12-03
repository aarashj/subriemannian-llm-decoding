"""P04 blind-spot #2 (C31): nullspace re-activation rate - is the 1-step dead direction dead at t+1?

Argon blind spot 2: our ker G(h_t) is the MYOPIC 1-step nullspace at W_U; a direction that
does not change p(x_{t+1} | h_t) can be written into the KV cache and become active at t+2
via the transition map. Direct measurement: for each (prompt, step) pair, take a random
unit direction v_null in ker G(h_t) (projected onto the tangent space), perturb h_t by
+eps*||h_t||*v_null, and measure whether the NEXT step's distribution p_{t+1} changes
(and whether the CURRENT step's does not - the sanity check). Re-activation rate =
fraction of steps where a 1-step-dead direction changes the t+1 distribution beyond a
KL threshold, vs. the current-step KL floor.

Three arms (2026-11-06 bug-fix revision, supersedes nullspace_reactivation_buggy_kv_artifact_20261105.json):
  null_pre : v_null injected at the INPUT of the last decoder layer (forward PRE-hook).
             The perturbation flows into the last layer's KV cache (position t) AND onward
             to W_U. Reactivation at t+1 is KV-cache-mediated. [FIX for bug 1: the old
             POST-hook on the last layer sat BEHIND all KV projections, so the cache was
             bit-identical and KL was identically 0 - a graph-disconnection artifact.]
  act_pre  : v_act = top singular vector of G(h_t), injected at the same input point
             with the same eps. Positive control: shows the KV path is active at all.
  null_post: v_null injected at the OUTPUT of the last decoder layer (POST-hook).
             Negative control: no KV-cache path exists for a post-last-layer perturbation,
             so react_kl must be ~0. Separates KV-mediated from residual-mediated effects.

Fixes vs. the 2026-11-05 version:
  [bug 1] pre-hook injection at decoder_layers[-1] input (KV-cache path) + the two controls.
  [bug 2] SVD slicing: Vt[:, :R_ACT, :] selects the top-8 singular vectors of EVERY prompt
          (the old Vt[:R_ACT] sliced the batch dim and used prompt 0's frame for all).
  [bug 3] attention_mask passed to every model() call (inputs are LEFT-padded; without a
          mask the model attends to <pad> tokens).

Protocol: baseline rollout on MiniCPM (T=50); at each step t: compute G(h_t) via the
top-64 form, take the nullspace projector Pi_null = I - P_h - V_r V_r^T (r=8), sample
one random unit vector from it, run the forward once more with the perturbed state,
and record KL(p_{t+1}^pert, p_{t+1}^base) with the SAME emitted token held fixed
(the perturbation must leave the argmax unchanged - sanity).

Output: results/P04_phase2_quotient/nullspace_reactivation.json (+ per-arm .npy arrays)
"""
from __future__ import annotations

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
M_TOP = 64
R_ACT = 8
EPS = 0.05  # perturbation amplitude relative to ||h||
KL_THRESH = 0.01

MODEL = "openbmb/MiniCPM5-2B"
REVISION = "f97400052a43d642bbc6e9975e2397e3ae6a6b52"


def softmax_once(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z = np.exp(z - z.max())
    return z / z.sum()


def kl_of(p, q):
    return float((p * np.log((p + 1e-300) / (q + 1e-300))).sum())


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    texts = json.loads(resolve_paraphrase("mrpc_texts.json").read_text(encoding="utf-8"))["texts"]
    rng = np.random.default_rng(SEED)
    idx = rng.choice(min(N, len(texts)), size=50, replace=False)
    prompts = [texts[i] for i in idx]

    from token_topology.config import ModelConfig
    from token_topology.extraction.model_loader import load_model_and_tokenizer

    cfg = ModelConfig(name_or_path=MODEL, revision=REVISION, precision="bfloat16", trust_remote_code=True)
    bundle = load_model_and_tokenizer(cfg, seed=SEED, multi_gpu_mode="single_gpu", gpu_id=0)
    model = bundle.model
    final_norm = get_final_norm(model)
    tok = bundle.tokenizer
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dev = model.device
    WU = model.lm_head.weight.detach().float().to(dev)

    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=48)
    input_ids = enc["input_ids"].to(dev)
    attn = enc["attention_mask"].to(dev)

    def rollout_with_probe() -> tuple[list[dict], np.ndarray]:
        """Greedy rollout; at every step record the state and per-prompt nullspace (v_null)
        and active (v_act) directions using final_norm + exact J_N(h)^T pullback."""
        records = []
        step_counter = [0]

        def hook(mod, inp, out):
            t_step = step_counter[0]
            step_counter[0] += 1
            out32 = out.float()
            h_last = out32[:, -1, :]
            st = local_fisher_from_pre_state(h_last, WU, final_norm, m_top=M_TOP, r_act=R_ACT)
            Vr = st["Vh"]  # (B, R_ACT, d): top-8 singular vectors of pulled-back G_pre PER PROMPT
            hn = h_last / (h_last.norm(dim=1, keepdim=True) + 1e-12)
            gen = torch.Generator(device=dev).manual_seed(SEED + t_step)
            g = torch.randn(hn.shape, device=dev, generator=gen)
            g = g - (g * hn).sum(dim=-1, keepdim=True) * hn  # radial wegprojizieren
            coeff = torch.einsum("brd,bd->br", Vr, g)  # (B, 8)
            v_null = g - torch.einsum("br,brd->bd", coeff, Vr)  # (B, d) in ker G (per prompt)
            v_null = v_null / (v_null.norm(dim=-1, keepdim=True) + 1e-12)
            v_act = Vr[:, 0, :]  # (B, d) positive control
            v_act = v_act / (v_act.norm(dim=-1, keepdim=True) + 1e-12)
            records.append({"v_null": v_null.detach().cpu(), "v_act": v_act.detach().cpu(),
                            "h_last": h_last.detach().cpu()})
            return out

        handle = bundle.decoder_layers[-1].register_forward_hook(hook)
        with torch.no_grad():
            gen = model.generate(input_ids, attention_mask=attn, max_new_tokens=T_GEN,
                                 do_sample=False, num_beams=1, pad_token_id=tok.pad_token_id)
        handle.remove()
        toks = gen[:, input_ids.shape[1]:].cpu().numpy()
        return records, toks

    base_records, base_toks = rollout_with_probe()

    arms = ("null_pre", "act_pre", "null_post")
    kl_t = {a: [] for a in arms}
    react_kl = {a: [] for a in arms}
    same_token = {a: [] for a in arms}

    def make_pre_hook(eps_vec):
        def pre(mod, args):
            hs = args[0].float()
            hs[:, -1:, :] = hs[:, -1:, :] + eps_vec.unsqueeze(1)
            return (hs.to(args[0].dtype),) + args[1:]
        return pre

    def make_post_hook(eps_vec):
        def post(mod, inp, out):
            o = out.float()
            o[:, -1:, :] = o[:, -1:, :] + eps_vec.unsqueeze(1)
            return o.to(out.dtype)
        return post

    n_steps = len(base_records)
    for t in range(min(n_steps - 1, T_GEN - 1)):
        prefix = torch.cat([input_ids, torch.from_numpy(base_toks[:, :t]).to(dev)], dim=1)
        attn_prefix = torch.cat([attn, torch.ones((len(prompts), t), device=dev, dtype=attn.dtype)], dim=1)
        with torch.no_grad():
            out_base = model(prefix, attention_mask=attn_prefix, use_cache=True)  # bug 3 fix
        h_t_state = base_records[t]["h_last"].to(dev)  # (B, d)
        v_null = base_records[t]["v_null"].to(dev)
        v_act = base_records[t]["v_act"].to(dev)
        eps_null = EPS * h_t_state.norm(dim=1, keepdim=True) * v_null
        eps_act = EPS * h_t_state.norm(dim=1, keepdim=True) * v_act
        tok_base = out_base.logits[:, -1, :].argmax(dim=-1)
        next_tok = tok_base.unsqueeze(1)
        attn_next = torch.cat([attn_prefix, torch.ones((len(prompts), 1), device=dev, dtype=attn.dtype)], dim=1)
        with torch.no_grad():
            out2_base = model(next_tok, attention_mask=attn_next,
                              past_key_values=out_base.past_key_values, use_cache=True)
        p_t_base = torch.softmax(out_base.logits[:, -1, :].float(), dim=-1).cpu().numpy()
        p2_base = torch.softmax(out2_base.logits[:, -1, :].float(), dim=-1).cpu().numpy()

        for arm in arms:
            eps_vec = eps_act if arm == "act_pre" else eps_null
            if arm == "null_post":
                hh = bundle.decoder_layers[-1].register_forward_hook(make_post_hook(eps_vec))
            else:
                hh = bundle.decoder_layers[-1].register_forward_pre_hook(make_pre_hook(eps_vec))
            with torch.no_grad():
                out_pert = model(prefix, attention_mask=attn_prefix, use_cache=True)
            hh.remove()
            p_t_pert = torch.softmax(out_pert.logits[:, -1, :].float(), dim=-1).cpu().numpy()
            tok_pert = out_pert.logits[:, -1, :].argmax(dim=-1).cpu().numpy()
            with torch.no_grad():
                out2_pert = model(next_tok, attention_mask=attn_next,
                                  past_key_values=out_pert.past_key_values, use_cache=True)
            p2_pert = torch.softmax(out2_pert.logits[:, -1, :].float(), dim=-1).cpu().numpy()
            for b in range(len(prompts)):
                kl_t[arm].append(kl_of(p_t_pert[b], p_t_base[b]))
                react_kl[arm].append(kl_of(p2_pert[b], p2_base[b]))
                same_token[arm].append(float(tok_base[b].item() == tok_pert[b]))
        if (t + 1) % 10 == 0:
            med = {a: f"{np.median(react_kl[a]):.4f}" for a in arms}
            print(f"step {t+1}/{min(n_steps - 1, T_GEN - 1)}: react_kl median {med} "
                  f"({time.time()-t0:.0f}s)", flush=True)

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_nullspace_reactivation.py",
        "spec": ("blind spot 2 / C31: does a 1-step-dead nullspace direction change the t+1 "
                 "distribution via the KV cache? (same emitted token held fixed; 3 arms: "
                 "null_pre = v_null into last-layer INPUT [KV path], act_pre = v_act positive "
                 "control, null_post = v_null into last-layer OUTPUT [negative control, no KV path])"),
        "injection": "eps*||h_t||*v added at the last position of decoder_layers[-1] "
                     "(pre-hook on input for *_pre arms, post-hook on output for null_post)",
        "fixes_vs_2026_11_05": [
            "pre-hook injection on decoder_layers[-1] input so the perturbation reaches the "
            "final layer's KV cache (old post-hook sat behind all KV projections -> KL identically 0)",
            "SVD slicing Vt[:, :R_ACT, :] selects the top-8 singular vectors per prompt "
            "(old Vt[:R_ACT] sliced the batch dim / prompt-0 frame reuse)",
            "attention_mask passed to every model() call (left-padded inputs)",
        ],
        "supersedes": "nullspace_reactivation_buggy_kv_artifact_20261105.json (graph-disconnection artifact, KL=0)",
        "n_prompts": len(prompts), "n_steps": min(n_steps - 1, T_GEN - 1),
        "eps": EPS, "r_act": R_ACT, "kl_thresh": KL_THRESH,
        "arms": {},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    for arm in arms:
        rk = np.array(react_kl[arm])
        kt = np.array(kl_t[arm])
        st = np.array(same_token[arm])
        result["arms"][arm] = {
            "kl_t": {"median": float(np.median(kt)), "mean": float(np.mean(kt)), "p90": float(np.quantile(kt, 0.9))},
            "react_kl": {"median": float(np.median(rk)), "mean": float(np.mean(rk)),
                         "p90": float(np.quantile(rk, 0.9)),
                         "frac_gt_0.01": float((rk > KL_THRESH).mean())},
            "same_token_rate": float(st.mean()),
            "n_pairs": int(len(rk)),
        }
        np.save(OUT / f"nullspace_reactivation_{arm}_react_kl.npy", rk)
        np.save(OUT / f"nullspace_reactivation_{arm}_kl_t.npy", kt)
    (OUT / "nullspace_reactivation.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
