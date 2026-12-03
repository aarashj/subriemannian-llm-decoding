# Audit Remediation — Traceability & Impact Assessment

> **Purpose:** Record **what** changed during the code, Lean, and claim audit, **why** (root cause), **how** (fix), and the resulting **impact** on claims and the manuscript.  
> **Legend:** `↑` claim strengthened · `↓` claim weakened / reported more conservatively · `→` neutral / convention clarification · `⏳` code fixed, optional GPU rerun prepared (`scripts/p04_run_gpu_remediation.py`).

---

## Part A — Category I: CPU Corrections (Verified & Integrated)

| # | Claim | Before → After | Root Cause | Fix | Impact |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **B-01** | `C16` | MiniCPM `last_ratio/T50_ratio = null` → `1.9065 / 2.1557`; `n` **11 → 12** families; mean `2.00 → 1.99`; CI `[1.84, 2.16] → [1.85, 2.14]`; range `1.53–2.57` | Script looked only for `basins_minicpm5_2b.json` without falling back to `basins.json` | Added `basins.json` fallback | **↑** Paraphrase bundling established across all **12/12** dense families |
| **B-02** | `C20` | $R^2_{\mathrm{Hodge}}$ `0.8513 → 0.8574`; shuffle null `0.1123 ± 0.0021 → 0.0555 ± 0.0012`; $z = +356\sigma \to +650\sigma$; vorticity median `0.734 → 0.702`, mean `0.627 → 0.607` | Directed `i < j` filter dropped ~42% of edges (`56,463` vs `97,109`) and doubled the empirical null | True symmetric union (`97,109` edges) | **↑** Empirical null now matches analytic $(N-1)/m = 0.0550$ |
| **B-03** | `C18` | Qwen full-graph "inconclusive" (`0.005423 ≈ 0.005446`) → 2-node Fiedler pocket (`λ2_scalar = 0.00542`) explained; pruned (`5,342/5,344` nodes): $\mu_1^{\mathrm{real}} = 0.0109$ vs $\mu_1^{\mathrm{Haar}} = 0.3162$ (**29x**), 95% bulk `0.0083 / 0.4336` (**52x**) | 2-node tree bridge makes any $O(2)$ transport gauge-trivializable, collapsing null to the scalar cut floor | Shift-invert spectral audit + Fiedler sweep + Lean `P04-L19g` | **↑** Turns an inconclusive floor into a mathematically explained **29x/52x** frustration gap |
| **B-04** | `D-018b/D-039` | `h_cache` labeled "pre-final-LN" → **post-final-norm** (`g ⊙ h_pre / RMS(h_pre)`); `has_final_norm_tensor` `6/12 → 12/12`; `kl_raw = 2.4e-5..2.3e-3` | `out.hidden_states[-1]` in HuggingFace is post-norm (norm varies due to anisotropic gain `g`) | Checked all norm attribute paths; corrected convention in manuscript | **→** Factual clarification (no claim values changed); explains why `W_U @ h_cache` is exact |
| **B-05** | `C8` | `axis=0` cone centering (`delta_centered=0.0`, "12/12") → `axis=1` shift gauge **5/12**, scale **4/12** | `X - mean(axis=0)` leaves Euclidean distances identically invariant (no-op) | Per-vector `axis=1` gauge (Lean `P04-L19e`) | **↓** More conservative and honest: prior 12/12 shift-gauge claim was an invariance artifact |
| **B-06** | `C9` | `giant_excluded = NaN` → `dominance = 0.5695` (raw) / `0.5549` (shell), exact `3,161` pairs | Random pair sampling hit 0 non-giant collisions | Exact enumeration of all non-giant pairs | **→** Confirms weak geometric separation near `0.50` chance |
| **B-07** | `C10/C12` | LDA overlap `0.033 / 0.084 → 0.013 / 0.082` (MD `0.031 / 0.089` unchanged) | Unregularized `eigh(Sb, Sw)` collapsed into the `Sw` nullspace (`top_eigs = 80204`) | 80/20 split + PCA-128 + shrinkage (`0.10`) + QR | **↑** "Align poorly" becomes sharper (overlap decreases) |
| **B-08/09** | `C6_null`, `layer_separation`, `crossmodel_basin_ref` | `p95 = 0.0 → 0.9043`; `ratio_median` added; fast Gram `eigvalsh` | `thresh=q25` clip; singleton-heavy `T50` basins | `thresh=None`, multi-point basins (`last_attractor` / `voronoi_t0`) | **→** Artifact/ledger hygiene; pilot metrics not cited numerically in main text |

---

## Part B — Category II/III: Code-Fixed GPU Items (Optional Rerun Prepared)

| # | Claim | Before → After (Expected on Rerun) | Root Cause | Fix in Code | Impact / Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **B-10** | `C12/C20b/C23/C27/C30` (Tables 2–6) | GLM-edge `124.8 / 9.77x`, `+1.90`, `15.4x`, Hodge `0.687` → clean values | `padding_side` unset; GLM defaults to left-pad → `359/500` prompts read pad states | Enforce `tok.padding_side="right"` (`T1-A`/`T1-F`) | **↑ ⏳** Removes the padding outlier from Tables 2–6 on GPU rerun |
| **B-11** | `C16-T50` | `5/12` families `T50_ratio = null` → restored | Right-padded prompts continued after `<pad>` | Enforce `tok.padding_side="left"` (`T1-B`/`T2-A`) | **→ ⏳** Restores `T50` basins for remaining 5 families |
| **B-12** | `C25/C28` | "live/cache state mismatch" ($\beta=1.25$ drop) → exact pullback | Dual basis solved without Jacobian pullback `(J^T D)^+ != J^T D^+` | `W_m ← J_norm(h_pre,0)^T W_m` prior to SVD/dual solve (`T1-C`/`T1-D`) | **↑ ⏳** Resolves live/cache mismatch for adaptive dose on GPU rerun |
| **B-13** | `C13/C15/C21/C22/C24/C26/C31` | Pre-norm hook logits → exact post-norm | Hooks on `decoder_layers[-1]` omitted `final_norm` | `local_fisher_from_pre_state` + `pullback_norm_f32` (`T1-D`/`T2-B`) | **→ ⏳** Qualitative findings unchanged ($g \approx 1$, $\cos \approx 0.87\text{–}0.95$) |
| **B-14** | `C33` | GSM8K logits → exact post-norm | Live hook omitted `final_norm` | `apply_final_norm_f32` (`T1-E`) | **→ ⏳** Exact post-norm entropy contrast on GPU rerun |
| **B-15** | (Phase-1 pilot) | `cone_coverage` null `130,560 → 122,753` unique + ties | Sampled independent directions instead of unique rows | Duplicate-aware null (`T2-C`) | **→** Not cited in manuscript main text |

---

## Part C — Additional Audit Pass (`R-1`–`R-4`)

| # | Claim | Before → After | Root Cause | Fix | Impact |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **R-1** | `C20b` | $R^2$ `0.687–0.939` (12 fam., directed) → **`0.841–0.944` (11 fam., symmetric)**; $z$ `266–400σ → 649–827σ`; nulls `0.097–0.206 → 0.052–0.058` | Cross-model Hodge still used old directed graph | Re-ran 10 dense cross-model families + MiniCPM on `symmetric_union` | **↑** Stronger and internally consistent Hodge universality |
| **R-2** | `C29` (Provenance) | Lean manifest `43 → 58` main theorems (`0` `sorry`, `0` custom axioms) | Manifest omitted `L17`–`L19` | Re-ran `lean -j1 -DwarningAsError=true` and regenerated manifest | **→** Manifest matches "58 main theorems" |
| **R-3** | `C16`/`C18` (Provenance) | `C16` CI `[1.84, 2.15] → [1.85, 2.14]`; `C18` null `n=20 → n=15` | Prose/ledger diverged slightly from generated JSON | Aligned to `p04_effect_sizes.py` and `connection_dense_*.json` | **→** Single source of truth per number |
| **R-4** | `C20` (Docs) | Hodge script null comment `0.0667 / 0.058 → 0.055` | Incorrect analytic null comment | Updated docstring/note | **→** Cosmetic only |

---

## Net Impact on Core Claims

| Headline Finding | Claim | Before Audit | After Audit | Trend |
| :--- | :--- | :--- | :--- | :--- |
| Fisher metric rank-deficient (not rank 1–2) | `C12` | `r_eff` `5.1–26.8`; LDA overlap `0.033 / 0.084` | `r_eff` unchanged; LDA overlap **`0.013 / 0.082`** | **↑** ("align poorly" sharper) |
| Non-involutive, universal | `C14/C23` | $\tau_{\mathrm{rel}}$ `0.51–0.69` | Unchanged (machine-precision null) | **→** Robust |
| Coherent local holonomy | `C18` | $\mu_1 = 0.0129$; Qwen inconclusive | Qwen **29x / 52x**; 5 families audited: **8x–347x** frustration | **↑↑** (cross-model confirmed) |
| Bracket = third causal primitive | `C19/C21` | `cos` `0.893`; `8–55x` | Unchanged (hook pullback code-fixed ⏳) | **→** |
| Conservative Hodge flow | `C20/C20b` | $R^2$ `0.687–0.939`, $z$ `266–400σ` | $R^2$ **`0.841–0.944`**, $z$ **`649–827σ`**, nulls $\approx$ analytic | **↑↑** (stronger & consistent) |
| Paraphrase bundling universal | `C16` | 11 families | **12/12 families**, `1.99x` | **↑** |
| `Act-CAA` amplification | `C27` | `5.5–15.4x` | Unchanged (`GLM-edge` padding fix prepared ⏳) | **→** |
| Zero-cost observables | `C30` | `O5` GLM `124.8` | `GLM-edge` padding fix prepared ⏳ | **→ ⏳** |
| Lean 4 formal verification | `C29` | 43 theorems | **58 main theorems** (`0` `sorry`) | **↑** (fully documented) |

---

## Open Methodological Caveats

1. **Optional GPU Rerun (`T1-A`–`T1-F`):** Code fixes for `B-10`–`B-15` are integrated and verified via `--dry-run`; executing `python scripts/p04_run_gpu_remediation.py --tier 1 --resume` refreshes the `GLM-edge-1.5B` cache and live-hook post-norm evaluations on GPU if desired.
2. **Remaining Minor Caveats:** $O(2)$ transport frames inherit reflection ambiguity from pointwise SVD signs ($SO(2)$-signed orientation remains an open robustness check), and `C18` pocket counts are small (`n=2–3` pruned boundary nodes).
