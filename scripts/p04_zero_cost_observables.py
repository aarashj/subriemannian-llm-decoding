"""P04 zero-cost closed-form observables (Argon apriori theory, L8-L13): prediction vs measurement.

For each of the 12 families, from the cached (h, p, W_U) alone (200 sampled points, CPU):
  O1: closed-form bracket torsion v3_analytic = sum_{a>=3} (l1-l2) C_12a / ((l1-la)(l2-la)) v_a
      -> cos(v3_analytic, v3_SVD) and tau_rel_analytic vs the finite-difference tau_rel (C23).
  O2: Davis-Kahan vortex detector kappa_23 = rho_32/(1-rho_32) (pointwise).
  O3: local Hodge ratio R2_loc = <v1+, grad H>^2 / ||grad H||^2 vs global R2_Hodge (C20b).
  O4: critical dual-branching dose alpha_crit,k = Delta_1k/||h|| * ||(D_act^+)_:,k||
      -> predicted hit rate P(alpha_crit <= 0.02) vs measured dual hits at alpha=0.02 (C25).
  O5: ensemble rank inflation (P04-L15b): r_eff(mean G over points) / mean pointwise r_eff.
      G(h_n) = Z_n^T Z_n, so the ensemble operator has the singular values of the stacked
      matrix vstack(Z_n); cross-prompt inflation is measured descriptively at n=200
      (the participation ratio is not monotone in n; no torsion attribution is made).
  O6: dimensionless two-zone overshoot fraction (P04-L8c / C26): Lambda(h, alpha=0.02) =
      delta(alpha)/(2*Delta_12) along v_1; fraction of points with Lambda > 1 (overshoot
      zone) in the top vs bottom rho_21 quartile (near-tie boundary vs interior).
  O7: vortex-entropy association (P04-L15c / C33 proxy): mean top-64 entropy H and
      effective token count M_eff inside the top-15% kappa_23 points vs the bottom 85%.

Output: results/P04_phase2_quotient/zero_cost_observables.json
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from token_topology.paths import resolve_paraphrase, resolve_phase2

OUT = ROOT / "results" / "P04_phase2_quotient"
SEED = 20261103
N = 5344
M_TOP = 64
N_POINTS = 200
ALPHA_HIT = 0.02

MODELS = {
    "qwen2.5_0.5b": ("mrpc_Qwen_Qwen2.5-0.5B_hlast.npy", "mrpc_qwen2.5_0.5b_y.npy", "W_U_qwen2.5_0.5b.npy"),
    "qwen2.5_1.5b": ("mrpc_Qwen_Qwen2.5-1.5B_hlast.npy", "mrpc_qwen2.5_1.5b_y.npy", "W_U_qwen2.5_1.5b.npy"),
    "qwen2.5_3b": ("mrpc_Qwen_Qwen2.5-3B_hlast.npy", "mrpc_qwen2.5_3b_y.npy", "W_U_qwen2.5_3b.npy"),
    "glm_edge_1.5b": ("mrpc_THUDM_glm-edge-1.5b-chat_hlast.npy", "mrpc_glm_edge_1.5b_y.npy", "W_U_glm_edge_1.5b.npy"),
    "tinyllama_1.1b": ("mrpc_TinyLlama_TinyLlama_v1.1_hlast.npy", "mrpc_tinyllama_1.1b_y.npy", "W_U_tinyllama_1.1b.npy"),
    "ds_r1_llama_8b": ("mrpc_deepseek-ai_DeepSeek-R1-Distill-Llama-8B_hlast.npy", "mrpc_ds_r1_llama_8b_y.npy", "W_U_ds_r1_llama_8b.npy"),
    "smollm2_1.7b": ("mrpc_HuggingFaceTB_SmolLM2-1.7B_hlast.npy", "mrpc_smollm2_1.7b_y.npy", "W_U_smollm2_1.7b.npy"),
    "opt_1.3b": ("mrpc_facebook_opt-1.3b_hlast.npy", "mrpc_opt_1.3b_y.npy", "W_U_opt_1.3b.npy"),
    "mistral_7b": ("mrpc_mistralai_Mistral-7B-v0.1_hlast.npy", "mrpc_mistral_7b_y.npy", "W_U_mistral_7b.npy"),
    "pythia_1.4b": ("mrpc_EleutherAI_pythia-1.4b_hlast.npy", "mrpc_pythia_1.4b_y.npy", "W_U_pythia_1.4b.npy"),
    "gpt2_medium": ("mrpc_openai-community_gpt2-medium_hlast.npy", "mrpc_gpt2_medium_y.npy", "W_U_gpt2_medium.npy"),
    "minicpm5_2b": ("mrpc_openbmb_MiniCPM5-2B_hlast.npy", "mrpc_minicpm5_2b_y.npy", "W_U_minicpm.npy"),
    "olmoe_1b_7b": ("mrpc_allenai_OLMoE-1B-7B-0924_hlast.npy", "mrpc_olmoe_1b_7b_y.npy", "W_U_olmoe_1b_7b.npy"),
}

FALLBACK_TAU = {"qwen2.5_0.5b": 0.52, "qwen2.5_1.5b": 0.522, "qwen2.5_3b": 0.51, "glm_edge_1.5b": 0.539,
                "tinyllama_1.1b": 0.569, "ds_r1_llama_8b": 0.534, "smollm2_1.7b": 0.678, "opt_1.3b": 0.619,
                "mistral_7b": 0.661, "pythia_1.4b": 0.689, "gpt2_medium": 0.60, "minicpm5_2b": 0.554,
                "olmoe_1b_7b": None}
FALLBACK_HODGE = {"qwen2.5_0.5b": 0.8463, "qwen2.5_1.5b": 0.8338, "qwen2.5_3b": 0.8255, "glm_edge_1.5b": 0.6874,
                  "tinyllama_1.1b": 0.8935, "ds_r1_llama_8b": 0.8407, "smollm2_1.7b": 0.9384, "opt_1.3b": 0.9170,
                  "mistral_7b": 0.9389, "pythia_1.4b": 0.9385, "gpt2_medium": 0.9239, "minicpm5_2b": 0.8513,
                  "olmoe_1b_7b": None}
FALLBACK_HITS = {"minicpm5_2b": 0.777, "qwen2.5_1.5b": 0.814}


def _load_measured_refs() -> tuple[dict, dict, dict]:
    tau_map = dict(FALLBACK_TAU)
    hodge_map = dict(FALLBACK_HODGE)
    hits_map = dict(FALLBACK_HITS)
    t_path = resolve_phase2("crossmodel_torsion.json")
    if t_path.exists():
        td = json.loads(t_path.read_text(encoding="utf-8"))
        for sl, row in td.get("models", {}).items():
            if isinstance(row, dict) and "tau_rel_median" in row:
                tau_map[sl] = float(row["tau_rel_median"])
    for sl in list(MODELS):
        hp = resolve_phase2(f"hodge_{sl}.json")
        if not hp.exists() and sl == "minicpm5_2b":
            hp = resolve_phase2("hodge.json")
        if hp.exists():
            hd = json.loads(hp.read_text(encoding="utf-8"))
            if "r2_hodge" in hd:
                hodge_map[sl] = float(hd["r2_hodge"])
        shards = [resolve_phase2(f"dual_branching_{sl}_shard{k}.json") for k in (0, 1)]
        present = [json.loads(p.read_text(encoding="utf-8")) for p in shards if p.exists()]
        if present:
            vals = [float(d["results"]["alpha_0.02"]["dual_active4"]["mean_target_hit_rate"])
                    for d in present if "results" in d and "alpha_0.02" in d["results"]]
            if vals:
                hits_map[sl] = float(np.mean(vals))
    return tau_map, hodge_map, hits_map


def softmax_once(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z = np.exp(z - z.max())
    return z / z.sum()


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    measured_tau, measured_hodge, measured_hits = _load_measured_refs()
    rng = np.random.default_rng(SEED)
    rows = {}
    for slug, (hlast_fn, y_fn, wu_fn) in MODELS.items():
        X = np.asarray(np.load(resolve_paraphrase(hlast_fn), mmap_mode="r")[:N], dtype=np.float32)
        ylog = np.load(resolve_paraphrase(y_fn), mmap_mode="r")
        W = np.load(resolve_phase2(wu_fn)).astype(np.float32)
        d = X.shape[-1]
        idx = rng.choice(N, size=N_POINTS, replace=False)
        cos_an, kap23, r2_loc, crits = [], [], [], {k: [] for k in range(4)}
        reffs, Zs_list, lam_list, dm12_list, delta_list = [], [], [], [], []
        rho21_list, H_list, M_eff_list = [], [], []
        for i in idx:
            h = X[i].astype(np.float64)
            h_norm = float(np.linalg.norm(h))
            hh = h / h_norm
            p_full = softmax_once(ylog[i])
            order = np.argsort(-p_full)[:M_TOP]
            pm = p_full[order]
            pm = pm / pm.sum()
            Wm = W[order].astype(np.float64)
            bar = pm @ Wm
            Z = np.sqrt(pm)[:, None] * (Wm - bar[None, :])
            Z = Z - np.outer(Z @ hh, hh)
            _, s, Vt = np.linalg.svd(Z, full_matrices=False)
            lam = s ** 2
            # O5: pointwise effective rank + ensemble stack
            reffs.append(float(lam.sum() ** 2 / (lam ** 2).sum()) if lam.sum() > 0 else 0.0)
            Zs_list.append(Z)
            # O1: closed-form bracket torsion (a = 3..8)
            xi = h_norm * (Wm @ Vt.T)  # xi[i,a] = beta <w_i, v_a> (bar removed inside C via centering of pm)
            xi_c = xi - (pm @ xi)[None, :]
            C12a = np.array([float((pm * xi_c[:, 0] * xi_c[:, 1] * xi_c[:, a]).sum()) for a in range(2, 8)])
            weights = np.array([(lam[0] - lam[1]) / ((lam[0] - lam[a]) * (lam[1] - lam[a])) for a in range(2, 8)])
            v3_an = sum(w * C12a[k] * Vt[2 + k] for k, w in enumerate(weights))
            v3_an = v3_an / (np.linalg.norm(v3_an) + 1e-30)
            v3_svd = Vt[2]
            cos_an.append(float(np.abs(v3_an @ v3_svd)))
            # O2: Davis-Kahan vortex detector
            rho32 = float(lam[2] / lam[1]) if lam[1] > 0 else 0.0
            kap23.append(rho32 / max(1.0 - rho32, 1e-12))
            # O3: local Hodge ratio
            logp = np.log(pm + 1e-30)
            H = -float(pm @ logp)
            H_list.append(H)
            M_eff_list.append(1.0 / float(pm @ pm))
            gH = -(Wm.T @ (pm * (logp + H)))
            gH = gH - (gH @ hh) * hh
            v1p = Vt[0]
            if float(v1p @ gH) < 0:
                v1p = -v1p
            gHn = gH / (np.linalg.norm(gH) + 1e-30)
            r2_loc.append(float((v1p @ gHn) ** 2))
            # O4: critical branching doses for the dual basis in H_12
            Vr = Vt[:12].T
            D_coords = np.zeros((4, 12))
            margins = np.zeros(4)
            # TRUE cached model logits (post-pipeline, guaranteed monotone in order);
            # W @ h alone skips the final RMSNorm gains and can flip the top-2 margin sign.
            logits_true = ylog[i].astype(np.float64)
            for m in range(4):
                D_coords[m] = Vr.T @ (Wm[m + 1] - Wm[0])
                margins[m] = max(float(logits_true[order[0]] - logits_true[order[m + 1]]), 1e-6)
            # O6: dimensionless impulse-to-margin ratio Lambda along v_1 at ALPHA = 0.02 (the C26 dose)
            dm12 = max(float(logits_true[order[0]] - logits_true[order[1]]), 1e-6)
            delta = 0.02 * h_norm * abs(float((Wm[0] - Wm[1]) @ Vt[0]))
            dm12_list.append(dm12)
            delta_list.append(delta)
            rho21_list.append(float(pm[1] / pm[0]))
            gram = D_coords @ D_coords.T
            reg = 1e-6 * (np.trace(gram) / 4.0 + 1e-12)
            U = np.linalg.solve(gram + reg * np.eye(4), D_coords)
            for m in range(4):
                u = Vr @ U[m]
                un = np.linalg.norm(u) + 1e-12
                crits[m].append(float(margins[m] / h_norm * un))
        # O5: ensemble rank inflation (P04-L15b), unnormalized (definitional G-sum) and
        # trace-normalized (each point's G gets trace weight 1; Argon variant).
        Zs = np.vstack(Zs_list)  # (N_POINTS * 64, d) -> singular values of sum_n G(h_n)
        _, s_ens, _ = np.linalg.svd(Zs, full_matrices=False)
        lam_ens = s_ens ** 2
        r_eff_ens = float(lam_ens.sum() ** 2 / (lam_ens ** 2).sum())
        Zs_n = np.vstack([Z / (np.linalg.norm(Z, "fro") + 1e-12) for Z in Zs_list])
        _, s_ensn, _ = np.linalg.svd(Zs_n, full_matrices=False)
        lam_ensn = s_ensn ** 2
        r_eff_ensn = float(lam_ensn.sum() ** 2 / (lam_ensn ** 2).sum())
        mean_reff = float(np.mean(reffs))
        # O6: overshoot zone Lambda > 1 at alpha = 0.02 (the C26 dose).
        # rho21 = p2/p1 = exp(-Delta12): TOP quartile = near-tie BOUNDARY, BOTTOM quartile = INTERIOR.
        lam_arr = np.array(delta_list) / (2.0 * np.array(dm12_list))
        rho_arr = np.array(rho21_list)
        q25, q75 = np.quantile(rho_arr, [0.25, 0.75])
        interior_mask = rho_arr <= q25  # bottom rho_21 = large margin = interior
        boundary_mask = rho_arr >= q75  # top rho_21 = small margin = near-tie boundary
        # O7: vortex-entropy association (top-15% kappa_23 vs bottom 85%)
        kap_arr = np.array(kap23)
        p85 = np.quantile(kap_arr, 0.85)
        vort_mask = kap_arr >= p85
        rows[slug] = {
            "cos_v3_analytic_vs_svd_median": float(np.median(cos_an)),
            "kappa23_median": float(np.median(kap23)),
            "r2_loc_mean": float(np.mean(r2_loc)),
            "hit_pred_k2_to_k5_at_alpha_0.02": [float(np.mean(np.array(crits[m]) <= ALPHA_HIT)) for m in range(4)],
            "ensemble_rank_inflation": {
                "r_eff_ensemble": round(r_eff_ens, 2),
                "r_eff_ensemble_trace_normalized": round(r_eff_ensn, 2),
                "mean_r_eff_pointwise": round(mean_reff, 2),
                "ratio": round(r_eff_ens / max(mean_reff, 1e-12), 2),
                "ratio_trace_normalized": round(r_eff_ensn / max(mean_reff, 1e-12), 2),
                "n_points": int(len(reffs)),
            },
            "overshoot_frac_boundary_vs_interior": {
                "alpha": 0.02,
                "frac_lambda_gt_1_top_rho21_quartile": float((lam_arr[boundary_mask] > 1.0).mean()),
                "frac_lambda_gt_1_bottom_rho21_quartile": float((lam_arr[interior_mask] > 1.0).mean()),
                "median_lambda_top": float(np.median(lam_arr[boundary_mask])),
                "median_lambda_bottom": float(np.median(lam_arr[interior_mask])),
                "n_top": int(boundary_mask.sum()), "n_bottom": int(interior_mask.sum()),
            },
            "vortex_15pct_entropy_jump": {
                "mean_H_top15_vortex": float(np.mean(np.array(H_list)[vort_mask])),
                "mean_H_bottom85": float(np.mean(np.array(H_list)[~vort_mask])),
                "entropy_barrier": float(np.mean(np.array(H_list)[vort_mask]) - np.mean(np.array(H_list)[~vort_mask])),
                "mean_M_eff_top15_vortex": float(np.mean(np.array(M_eff_list)[vort_mask])),
                "mean_M_eff_bottom85": float(np.mean(np.array(M_eff_list)[~vort_mask])),
                "kappa23_p85": round(p85, 3),
                "n_vortex": int(vort_mask.sum()),
            },
            "measured_tau_rel": measured_tau.get(slug),
            "measured_r2_hodge": measured_hodge.get(slug),
        }
        hits_str = [round(x, 2) for x in rows[slug]['hit_pred_k2_to_k5_at_alpha_0.02']]
        o5 = rows[slug]["ensemble_rank_inflation"]
        o6 = rows[slug]["overshoot_frac_boundary_vs_interior"]
        o7 = rows[slug]["vortex_15pct_entropy_jump"]
        print(f"{slug:16s} cos_an={rows[slug]['cos_v3_analytic_vs_svd_median']:.3f} k23={rows[slug]['kappa23_median']:.2f} "
              f"r2loc={rows[slug]['r2_loc_mean']:.3f} hits={hits_str} | ens_rank={o5['r_eff_ensemble']:.0f}/{o5['mean_r_eff_pointwise']:.1f} "
              f"over_frac={o6['frac_lambda_gt_1_bottom_rho21_quartile']:.2f}/{o6['frac_lambda_gt_1_top_rho21_quartile']:.2f} "
              f"H_jump={o7['entropy_barrier']:.2f} ({time.time()-t0:.0f}s)", flush=True)

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_zero_cost_observables.py",
        "spec": "Argon apriori theory v2.0 (L8-L15): closed-form predictions from (h, p, W_U) alone vs measured values "
                "(O1 bracket torsion, O2 vortex index, O3 local Hodge ratio, O4 dual-branching doses, "
                "O5 ensemble rank inflation, O6 two-zone overshoot fraction, O7 vortex-entropy association)",
        "rows": rows,
        "measured_dual_hits_at_alpha_0.02": measured_hits,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "zero_cost_observables.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("written", flush=True)


if __name__ == "__main__":
    main()
