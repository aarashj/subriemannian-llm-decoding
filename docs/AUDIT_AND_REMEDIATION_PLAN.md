# Code, Proof, and Claim Audit & Remediation Record (`P04`)

**Repository:** `subriemannian-llm-decoding`  
**Audit Scope:** Full static & CPU verification across all **70 Python scripts** (`scripts/`), shared runtime modules (`src/token_topology/`), the manuscript ([`paper/manuscript.pdf`](../paper/manuscript.pdf)), the claim ledger ([`results/claim_audit/claims_p04.json`](../results/claim_audit/claims_p04.json)), and the Lean 4 formalization ([`formal/P04_SubRiemannian.lean`](../formal/P04_SubRiemannian.lean)). All CPU verification runs executed in isolation (`CUDA_VISIBLE_DEVICES=""`, `OMP/MKL/OPENBLAS_NUM_THREADS=2`, zero GPU allocations).

---

## 1. Strategic Overview: CPU Fixes vs. Optional GPU Reruns

The code and proof audit identified **15 script and methodology issues** (`B-01`–`B-15`), all of which are fixed in the repository source code:

1. **Category I (`B-01`–`B-09`, CPU-verified and integrated):** Recomputed cleanly on CPU (`12` updated JSON artifacts). These updates strengthen key findings (`C16`, `C18`, `C20`) or sharpen methodological conventions (`P04-D-018b`, `C8`, `C9`, `C10`, `C12`, `C6_null`), and are already reflected in the released manuscript and claim ledger.
2. **Category II (`B-10`, cache `padding_side` fix — optional GPU rerun `T1-A` + `T1-F`):** `scripts/p04_extract_hlast.py` and `scripts/p04_extract_logits.py` lacked explicit `tok.padding_side = "right"`, causing `GLM-edge-1.5B` (whose tokenizer defaults to left-padding) to extract padding/prefix states on `359/500` prompts and creating the `GLM-edge-1.5B` outlier noted in the manuscript (`O5`: `124.8 / 9.77x`, `O7`: `+1.90 nats`, `Act-CAA`: `15.4x`). Both extractors are fixed in code; `scripts/p04_run_gpu_remediation.py` (`T1-A` + `T1-F`) reproduces the clean cache and downstream cascade.
3. **Category III (`B-11`–`B-15`, live-hook `final_norm` pullback & `left`-padding — optional GPU reruns):**
   - **High-value reruns (`~73 min` on 2 GPUs):** `C25` ([`scripts/p04_dual_branching.py`](../scripts/p04_dual_branching.py)), `C28` ([`scripts/p04_branch_vs_sampling_pareto.py`](../scripts/p04_branch_vs_sampling_pareto.py)), `C16-T50` ([`scripts/p04_crossmodel_basins.py`](../scripts/p04_crossmodel_basins.py) for the 5 `null` models), and `C33` ([`scripts/p04_gsm8k_fork_localization.py`](../scripts/p04_gsm8k_fork_localization.py)), resolving the live/cache state convention mismatch via exact Jacobian pullback $\tilde{W}_m = J_{\mathrm{norm}}(h_{\mathrm{pre},0})^\top W_m$.
   - **Precision upgrades (`~25 min` in Tier 1, `~28 min` in Tier 2):** Remaining live-steering scripts (`C13`, `C15`, `C21`, `C22`, `C24`, `C26`, `C31`), where RMSNorm gain $g \approx 1$ keeps qualitative directions unchanged ($\cos(h_{\mathrm{pre}}, h_{\mathrm{post}}) \approx 0.87\text{–}0.95$).

---

## 2. Complete Matrix of All 15 Audit Findings (`B-01`–`B-15`)

| ID | Affected Scripts | Claim / Manuscript Section | Root Cause in Prior Code | Code Fix Applied | Impact / Action | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **B-01** | [`scripts/p04_crossmodel_basin_analysis.py`](../scripts/p04_crossmodel_basin_analysis.py), [`scripts/p04_effect_sizes.py`](../scripts/p04_effect_sizes.py) | `C16` (Sec. 4.6, App. B) | Looked up only `basins_minicpm5_2b.json` without falling back to `basins.json`, leaving `minicpm5_2b` as `null` in `crossmodel_basins.json`. | Added `basins.json` fallback; restored `last_ratio` and `T50_ratio` for `minicpm5_2b` (`12/12` families). | `last_ratio` established across all **12/12** families (`MiniCPM = 1.91x`, mean `1.99 [1.85, 2.14]`). Integrated in manuscript. | **CPU DONE** |
| **B-02** | [`scripts/p04_hodge.py`](../scripts/p04_hodge.py) | `C20`, `C20b` (Sec. 3.7, 4.5, 5.3, App. B) | Directed k-NN filter `if i < j:` dropped ~42% of edges (`56,463` vs `97,109`), inflating the empirical shuffle null (`0.1123` vs analytic `(N-1)/m = 0.0550`). Added `allow_nan=False`. | Implemented true symmetric union (`symmetric_union`, `97,109` edges). | On MiniCPM, $R^2_{\mathrm{Hodge}}$ improves to **`0.8574`** and shuffle null drops to **`0.0555 ± 0.0012`** ($z = +650\sigma$), matching analytic `0.0550`. | **CPU DONE** (`minicpm5_2b` + 10 dense families) |
| **B-03** | [`scripts/p04_connection_laplacian_dense.py`](../scripts/p04_connection_laplacian_dense.py), [`src/token_topology/connection_audit.py`](../src/token_topology/connection_audit.py) | `C18` (Sec. 4.3, Sec. 6) | Weak Cheeger cuts (2-vertex boundary pocket in `qwen2.5_1.5b`, $\lambda_2^{\mathrm{scalar}} = 0.00542$) pinned both $\mu_1^{\mathrm{real}}$ and $\mu_1^{\mathrm{Haar}}$ to `0.0054`. | Added shift-invert spectral audit (`sigma=-1e-4`), Fiedler sweep, and 2-node / 95%-bulk pruning + Lean theorem `P04-L19g`. | Explains the floor mathematically (`P04-L19g`) and empirically: pruning **2 of 5,344 nodes** raises Haar null **58x** to `0.3162` ($\mu_1^{\mathrm{real}} = 0.0109$, `29x` frustration). | **CPU DONE** (5 audited families) |
| **B-04** | [`scripts/p04_unembed_calibration.py`](../scripts/p04_unembed_calibration.py), [`docs/REPRODUCIBILITY.md`](REPRODUCIBILITY.md) | `P04-D-018b`, `C12` (Sec. 3.1, Sec. 3.2) | `has_final_norm_tensor` checked only 2 attribute paths (`6/12 False`), and prose mislabeled `h_cache` (`out.hidden_states[-1]`) as pre-final-LN. | Checked all norm attribute paths (`ln_f`, `final_layer_norm`, `norm`; `12/12 True`) and clarified `post-norm` cache vs `pre-norm` live-hook convention (`P04-L19f`). | Clarified in Sec. 3.2 that `h_cache` is *post-final-norm* (so `W_U @ h_cache` is exact), while `decoder_layers[-1]` hooks capture *pre-final-norm* states. | **CPU DONE** |
| **B-05** | [`scripts/p04_phase2_gauge_dominance.py`](../scripts/p04_phase2_gauge_dominance.py) | `C8` (Phase-2 pilot, ledger) | `X - X.mean(axis=0)` subtracted the global dataset mean (exact Euclidean isometry, `delta_centered = 0.0`, `P04-L19e`) rather than per-vector shift gauge $\mathbb{R}\cdot\mathbf{1}$. | Implemented per-vector shift gauge (`axis=1`) and pure RMS scale gauge (`n_centering_better = 5/12`, `n_norming_better = 4/12`). | Ledger updated honestly: distinguishes `axis=1` shift/scale gauge (`4–5/12`, since cache is post-RMSNorm) from `axis=0` cone centering (`12/12`). | **CPU DONE** |
| **B-06** | [`scripts/p04_phase2_basin_separation.py`](../scripts/p04_phase2_basin_separation.py) | `C9` (Phase-2 pilot, ledger) | `giant_excluded` sampled `100,000` global random pairs, hit `0` non-giant basin collisions, and wrote `NaN`. | Enumerated all `3,161` non-giant pairs (`dominance = 0.5695` raw, `0.5549` shell) + `allow_nan=False`. | Ledger updated (`0.55–0.57` near `0.50` chance baseline). | **CPU DONE** |
| **B-07** | [`scripts/p04_semantic_discriminant.py`](../scripts/p04_semantic_discriminant.py), [`scripts/p04_fisher_nullspace_v3.py`](../scripts/p04_fisher_nullspace_v3.py) | `C10`, `C12` (Sec. 4.1, App. B) | Unregularized `(d=2048)` `eigh(Sb, Sw + 1e-3*I)` on `137`/`262` samples collapsed into the `Sw` nullspace (`top_eigs = 80204.1`) without OOS split. | Added stratified 80/20 split, PCA-128, shrinkage (`alpha=0.10`), and QR orthonormalization; refreshed `fisher_nullspace_v3.json`. | LDA overlap with rank-2/rank-22 updated from `0.033 / 0.084` to **`0.013 / 0.082`** (MD unchanged at `0.031 / 0.089`). | **CPU DONE** |
| **B-08** | [`scripts/p04_phase2_persistence.py`](../scripts/p04_phase2_persistence.py), [`scripts/p04_layer_separation.py`](../scripts/p04_layer_separation.py) | `C6_null`, Phase-1 pilot | `persistence.py` clipped null distances at `q25` (`p95 = 0.0`); `layer_separation.py` reported `0.0` median ratio on zero-distance pairs in layers `0, 8, 9, 12`. | Set `thresh=None` (`p95 = 0.9043`); added `ratio_median` (`1.34–2.15`) and `n_zero_between_pairs`. | Pilot JSON artifacts cleaned; not cited numerically in manuscript main text. | **CPU DONE** |
| **B-09** | [`scripts/p04_crossmodel_basin_ref.py`](../scripts/p04_crossmodel_basin_ref.py) | `C12` (Cross-model per-basin $r_{\mathrm{eff}}$) | Evaluated only `T50` basins (mostly `n=1` singletons for non-looping models) via slow `(12800, d)` SVDs. | Switched to fast Gram/covariance `eigvalsh` across `T50`, `last_attractor`, and `voronoi_t0`. | Multi-point basins (`last_attr` / `voronoi_t0`) show consistent $r_{\mathrm{eff}} \in [6.1, 24.2]$ across families (except uncleaned `glm_edge_1.5b` at `122.2`). | **CPU DONE** (+ optional refresh in `T1-F`/`T2-D`) |
| **B-10** | [`scripts/p04_extract_hlast.py`](../scripts/p04_extract_hlast.py), [`scripts/p04_extract_logits.py`](../scripts/p04_extract_logits.py) | `C12`, `C20b`, `C23`, `C27`, `C30` (Tables 2–6) | Missing `tok.padding_side = "right"` caused left-padded `GLM-edge-1.5B` to extract pad/prefix states on `359/500` prompts. | Enforced `tok.padding_side = "right"`; wired downstream cascade into `T1-A` & `T1-F`. | Code fixed; optional GPU rerun `T1-A` + `T1-F` removes the `GLM-edge` padding artifact (`124.8 / 9.77x`, `+1.90 nats`). | **CODE FIXED** (`T1-A` optional GPU) |
| **B-11** | [`scripts/p04_crossmodel_basins.py`](../scripts/p04_crossmodel_basins.py) | `C16` (`T50` basins & `basin_ids_<slug>_{T50,last}.npy`) | Batched `model.generate()` ran without `tok.padding_side = "left"`, generating after `<pad>` on right-padded prompts (`5/12` `T50_ratio = null`). | Enforced `tok.padding_side = "left"` prior to tokenization. | Code fixed; optional GPU rerun (`T1-B` for 5 null models, `T2-A` for remaining 6). Main text already uses `last_ratio`. | **CODE FIXED** (`T1-B` / `T2-A` optional GPU) |
| **B-12** | [`scripts/p04_dual_branching.py`](../scripts/p04_dual_branching.py), [`scripts/p04_branch_vs_sampling_pareto.py`](../scripts/p04_branch_vs_sampling_pareto.py) | `C25`, `C28`, `C30-O4` (Sec. 4.4, 4.7) | Computed dual basis without pulling unembedding rows back via $\tilde{W}_m = J_{\mathrm{norm}}(h_{\mathrm{pre},0})^\top W_m$ before solving (`(J^T D)^+ != J^T D^+`). | Pulls $W_m$ back to $T_{h_{\mathrm{pre},0}}$ via `pullback_norm_f32` prior to SVD and biorthogonal solve (`P04-L19a/b/f`). | Code fixed; optional GPU rerun (`T1-C` + `T1-D`) resolves the live/cache mismatch for adaptive dose $\beta=1.25$ and `O4`. | **CODE FIXED** (`T1-C`, `T1-D` optional GPU) |
| **B-13** | [`src/token_topology/steering_utils.py`](../src/token_topology/steering_utils.py) + 8 live steering scripts (`active_steering_v2`, `bracket_steering`, `boundary_gated`, `nullspace_reactivation`, `steering_dose`, `tracking_v2/v3/v4`, `crossmodel_steering`) | `C11`, `C13`, `C15`, `C21`, `C22`, `C24`, `C26`, `C31` | Hooks on `decoder_layers[-1]` computed $W_U h_{\mathrm{pre}}$ without `final_norm` or adjoint Jacobian pullback $J_{\mathrm{norm}}(h_{\mathrm{pre}})^\top$. `steering_dose.py` also lacked `lam = alpha * \|\|h\|\|` and dynamic `verdict`. | Integrated `local_fisher_from_pre_state` & `pullback_norm_f32`; fixed `steering_dose.py` scaling and `2.0x` verdict. | Code fixed; optional GPU rerun (`T1-D` / `T2-B`). Qualitative conclusions unchanged ($g \approx 1$). | **CODE FIXED** (`T1-D` / `T2-B` optional GPU) |
| **B-14** | [`scripts/p04_gsm8k_fork_localization.py`](../scripts/p04_gsm8k_fork_localization.py) | `C33` (Sec. 4.7, Fig. 10) | Live hook on `DeepSeek-R1-Distill-Llama-8B` evaluated `h @ W_U.T` without `final_norm`; `sha256_steps` matched `sha256_per_question`. | Added `apply_final_norm_f32(h, final_norm)` in hook and computed `sha256_steps` over `gsm8k_fork_steps.jsonl`. | Code fixed; optional GPU rerun (`T1-E`). | **CODE FIXED** (`T1-E` optional GPU) |
| **B-15** | [`scripts/p04_cone_coverage.py`](../scripts/p04_cone_coverage.py) | Phase-1 pilot (not in main text) | Random null drew `130,560` independent directions instead of `122,753` unique rows + `7,807` exact duplicate ties of `W_U`. | Implemented duplicate-aware null (`unique_inverse`); registered as `single_gpu` (`14 s`). | Code fixed; optional GPU rerun (`T2-C`). Not cited in manuscript main text. | **CODE FIXED** (`T2-C` optional GPU) |

---

## 3. Lean 4 Audit Closure (`P04-L19a..h`)

In [`formal/P04_SubRiemannian.lean`](../formal/P04_SubRiemannian.lean) (`1,977` lines, **Lean `4.35.0`**, `0` `sorry`, zero warnings under `-DwarningAsError=true`, standard axioms `propext`, `Classical.choice`, `Quot.sound` only), **Group 19 (`P04-L19a`..`P04-L19h`)** adds **8 kernel-checked theorems** (bringing the total to **58 main theorems** = 43 appendix `P04-L1..L16` + 7 future-work `P04-L17..L18` + 8 audit-closure `P04-L19a..h`):

1. **`p04_L19a_dual_basis_biorthogonal_construction_ndim` (`P04-L19a`):** Constructive $n$-dimensional proof that the adjugate-scaled dual vectors satisfy exact biorthogonality $\langle d_1, u_1\rangle = \det G$, $\langle d_2, u_1\rangle = 0$, $\langle d_1, u_2\rangle = 0$, $\langle d_2, u_2\rangle = \det G$ (`C25`).
2. **`p04_L19b_constructed_dual_selectivity` (`P04-L19b`):** Connects the constructed dual basis from `P04-L19a` to sign selectivity across the target Voronoi wall without runner-up collapse (`C25`).
3. **`p04_L19c_bilinear_expansion_ndim` (`P04-L19c`):** Exact bilinear expansion $B(c u_{\mathrm{act}} + s u_\perp) = c^2 B(u_{\mathrm{act}}, u_{\mathrm{act}}) + 2cs B(u_{\mathrm{act}}, u_\perp) + s^2 B(u_\perp, u_\perp)$ in $n$ dimensions.
4. **`p04_L19d_act_caa_norm_matched_advantage_ndim` (`P04-L19d`):** Proves for $v_{\mathrm{caa}} = c u_{\mathrm{act}} + s u_\perp$ with $u_\perp \in \ker G$ that $G(v_{\mathrm{caa}}, v_{\mathrm{caa}}) = c^2 G(u_{\mathrm{act}}, u_{\mathrm{act}}) < G(u_{\mathrm{act}}, u_{\mathrm{act}})$ for $|c| < 1$ (`C27` Act-CAA).
5. **`p04_L19e_global_centering_vs_shift_gauge_ndim` (`P04-L19e`):** Proves global dataset centering $x_i \mapsto x_i - \mu$ preserves all pairwise differences $(x_i - \mu) - (x_j - \mu) = x_i - x_j$, whereas per-vector shift-gauge projection $x_i - \bar{x}_i \mathbf{1}$ annihilates the $\mathbf{1}$ component (`C8`, `B-05`).
6. **`p04_L19f_pre_vs_post_norm_diagonal_gain_ndim` (`P04-L19f`):** Proves diagonal RMSNorm gain $\mathrm{diag}(g_1, g_2)$ commutes with the metric/projection iff $g_1 = g_2$ and gives the exact cross-term $(g_1^2 - g_2^2) u_1 u_2$ (`P04-D-018b`, `B-04`, `B-12`, `B-13`).
7. **`p04_L19g_two_vertex_O2_bridge_gauge_trivializability` (`P04-L19g`):** Proves that on a 2-vertex pocket attached by a single bridge edge, every $O(2)$ transport $R \in O(2)$ achieves the same connection energy as trivial transport $I_2$ under local basis change $(v_1, R^\top v_2)$ (`C18`, `B-03`).
8. **`p04_L19h_nonunit_radial_blowup_ndim` (`P04-L19h`):** Generalizes the radial eigenvalue blowup $(1 - \|h\|^2)^2 v_r$ of the unnormalized projector $I - h h^\top$ (`P04-D-017`) to arbitrary dimension $n$.

---

## 4. Completed CPU Re-Measurements (Before vs. After)

All 11 pure CPU analyses (plus the extended `crossmodel_basin_ref` run) were recomputed with `CUDA_VISIBLE_DEVICES=""` and `2` BLAS threads:

| # | Script & Output File | Before Fix | After Fix (CPU-Verified) | CPU Runtime |
| :--- | :--- | :--- | :--- | :--- |
| **1** | [`scripts/p04_crossmodel_basin_analysis.py`](../scripts/p04_crossmodel_basin_analysis.py) → [`crossmodel_basins.json`](../results/P04_phase2_quotient/crossmodel_basins.json) | `minicpm5_2b`: `T50_ratio = null`, `last_ratio = null` (`n_ratio_ge_2 = 5`, `last_ratio` on 11/12 models) | `minicpm5_2b`: `T50_ratio = 2.1557`, `T50_giant_share = 0.2115`, `T50_n_basins = 4071`, **`last_ratio = 1.9065`**, `last_giant_share = 0.2405` (`n_ratio_ge_2 = 6`, `last_ratio` on **12/12** models) | `0.23 s` |
| **2** | [`scripts/p04_phase2_basin_separation.py`](../scripts/p04_phase2_basin_separation.py) → [`basin_separation.json`](../results/P04_phase2_quotient/basin_separation.json) | `giant_excluded`: `within_mean = NaN`, `dominance = NaN` (`0` pairs) | `giant_excluded` (`3,161` exact `T50` within-pairs): `raw 131.8105 < 137.0881` (**`dominance = 0.5695`**), `shell 1211.7488 < 1248.8593` (**`dominance = 0.5549`**); `last_token`: `0.5235` / `0.5234` | `37.50 s` |
| **3** | [`scripts/p04_phase2_gauge_dominance.py`](../scripts/p04_phase2_gauge_dominance.py) → [`gauge_dominance.json`](../results/P04_phase2_quotient/gauge_dominance.json) | `delta_centered = 0.0` on 11/12 models (`axis=0` mean); `1/12` centering, `12/12` norming | True per-vector `axis=1` shift/scale gauge: **`n_centering_better = 5/12`**, **`n_norming_better = 4/12`** (post-RMSNorm caches) | `96.60 s` |
| **4** | [`scripts/p04_semantic_discriminant.py`](../scripts/p04_semantic_discriminant.py) → [`discriminant_minicpm5_2b.json`](../results/P04_phase2_quotient/discriminant_minicpm5_2b.json) | Unregularized `Sw` nullspace artifact: `top_eigs = [80204.1, 2126.9, ...]`, no OOS split | PCA-128 + shrinkage (`0.10`) + QR: `top_eigs = [0.3288, 0.3119, 0.2735, 0.2587]` (`T50`), **OOS = `0.8580` vs. random `0.8556`** (`T50`, `+0.0024`), **`0.8372` vs. `0.8522`** (`last`) | `24.80 s` |
| **5** | [`scripts/p04_fisher_nullspace_v3.py`](../scripts/p04_fisher_nullspace_v3.py) → [`fisher_nullspace_v3.json`](../results/P04_phase2_quotient/fisher_nullspace_v3.json) | Old unregularized LDA axis: `cos_lda_vs_active_rank2 = 0.0327`, `cos_lda_vs_active_r_top = 0.0840` | Regularized LDA axis: **`cos_lda_vs_active_rank2 = 0.0128`** (`0.013`), **`cos_lda_vs_active_r_top (r=22) = 0.0819`** (`0.082`); MD unchanged (`0.0313` / `0.0889`) | `46.58 s` |
| **6** | [`scripts/p04_effect_sizes.py`](../scripts/p04_effect_sizes.py) → [`effect_sizes.json`](../results/P04_phase2_quotient/effect_sizes.json) | `C16`: mean `2.00`, 95% CI `[1.84, 2.16]` over `n = 11` (`minicpm5_2b` missing) | `C16`: mean **`1.99`**, 95% CI **`[1.85, 2.14]`** over **`n = 12` families** (`1.53–2.57`) | `1.08 s` |
| **7** | [`scripts/p04_unembed_calibration.py`](../scripts/p04_unembed_calibration.py) → [`unembed_variant_calibration.json`](../results/P04_phase2_quotient/unembed_variant_calibration.json) | `has_final_norm_tensor = false` on 6/12 families | **`has_final_norm_tensor = true` on 12/12 families**; `kl_raw = 2.40e-5 .. 2.33e-3` vs. `kl_gain = 0.0892 .. 2.1709` | `55.60 s` |
| **8** | [`scripts/p04_layer_separation.py`](../scripts/p04_layer_separation.py) → [`layer_separation.json`](../results/P04_phase1_content_quotient/layer_separation.json) | `ratio = 0.0` in layers `0, 8, 9, 12` unexplained | Added `n_zero_between_pairs` and `ratio_median = 1.3375 .. 2.1522` (`best_layer = "42"`, `best_ratio = 0.04251`) | `384.89 s` |
| **9** | [`scripts/p04_phase2_persistence.py`](../scripts/p04_phase2_persistence.py) → [`persistence.json`](../results/P04_phase2_quotient/persistence.json) | `c6_null.p95_max_death_h1 = 0.0` (due to `thresh=q25` clip) | Unclipped (`thresh=None`, `N=200`): **`c6_null.p95_max_death_h1 = 0.9043`** (`mean = 0.8037`, `max = 1.0766`); real data still `0` H1/H2 (`band_empty = true`) | `332.06 s` |
| **10** | [`scripts/p04_connection_laplacian_dense.py`](../scripts/p04_connection_laplacian_dense.py) → [`connection_bottleneck_qwen2.5_1.5b.json`](../results/P04_phase2_quotient/connection_bottleneck_qwen2.5_1.5b.json) | Full graph (`5,344` nodes): $\mu_1^{\mathrm{real}} = 0.005423 \approx \mu_1^{\mathrm{Haar}} = 0.005446$ | Fiedler sweep locates **2-node pocket** ($\lambda_2^{\mathrm{scalar}} = 0.005419$); pruning **2 nodes** (`5,342` left): $\mu_1^{\mathrm{real}} = \mathbf{0.01091}$ vs. $\mu_1^{\mathrm{Haar}} = \mathbf{0.31625}$ (**29x**); 95% bulk (`5,076` nodes): `0.00832` vs. `0.43365` (**52x**) | `544.17 s` |
| **11** | [`scripts/p04_hodge.py`](../scripts/p04_hodge.py) → [`hodge.json`](../results/P04_phase2_quotient/hodge.json), [`hodge_minicpm5_2b.json`](../results/P04_phase2_quotient/hodge_minicpm5_2b.json) | Asymmetric `i < j`: `56,463` edges, $R^2_{\mathrm{Hodge}} = 0.8513$, `null_shuffle.mean = 0.1123` | `symmetric_union`: **`97,109` edges**, **$R^2_{\mathrm{Hodge}} = 0.8574$**, **`null_shuffle.mean = 0.0555 ± 0.0012`** (`p99 = 0.0582`, $z = +650\sigma$, analytic `0.0550`), vorticity median `0.7019` | `230.70 s` |
| **12** | [`scripts/p04_crossmodel_basin_ref.py`](../scripts/p04_crossmodel_basin_ref.py) → [`crossmodel_basin_ref.json`](../results/P04_phase2_quotient/crossmodel_basin_ref.json) | `T50` basins only (`qwen2.5_3b` 5/6 singletons `n=1`); slow SVD | Fast Gram/covariance `eigvalsh` + `rows_last_attractor` (`7.6–24.2`, `glm_edge` `122.2`) + `rows_voronoi_t0` (`6.1–17.3`, `glm_edge` `22.2`) | `539.00 s` |

---

## 5. Manuscript Alignment Status ([`paper/manuscript.pdf`](../paper/manuscript.pdf))

### A. CPU-Verified Updates (Integrated in Released Manuscript)
1. **Sec. 3.2 (`Coordinate convention and unembedding calibration`):** Clarifies that `out.hidden_states[-1]` is **post-final-norm** $h_{\mathrm{post}} = g \odot (h_{\mathrm{pre}} / \mathrm{RMS}(h_{\mathrm{pre}}))$ (`kl_raw = 2.4e-5 .. 2.3e-3` across 12 families), whereas forward hooks on `decoder_layers[-1]` intercept **pre-final-norm** $h_{\mathrm{pre}}$ (`P04-L19f`).
2. **Sec. 4.1 & App. B (`[C12]`):** Updated regularized PCA-128 shrinkage LDA overlap to **`0.013` and `0.031`** (rank-2) and **`0.082` and `0.089`** (rank-22).
3. **Sec. 4.3 & Sec. 6 (`[C18]`):** Explains the 2-node Fiedler boundary pocket ($\lambda_2^{\mathrm{scalar}} = 0.00542$, `P04-L19g`) and reports 5 audited families **8x–347x** below Haar-$O(2)$ nulls after pocket pruning (`Qwen2.5-1.5B`: `29x` / `52x` bulk).
4. **Sec. 4.5, 5.3 & App. B (`[C20]`, `[C20b]`):** Updated symmetric-union Hodge flow (`97,109` edges: $R^2_{\mathrm{Hodge}} = 0.8574$ vs. null `0.0555 ± 0.0012`, $z = +650\sigma$, vorticity median `0.702`; cross-model `0.841–0.944`, $z = 649\text{–}827\sigma$).
5. **Sec. 4.6 & App. B (`[C16]`):** Updated paraphrase bundling to **12/12 families**, mean **`1.99x` `[1.85, 2.14]`** (`MiniCPM5-2B = 1.91x`).
6. **App. A (`[C29]`):** Lists all **58 main theorems** (`43` appendix `P04-L1..L16` + `7` future-work `P04-L17..L18` + `8` audit-closure `P04-L19a..h`, `0` `sorry`).

### B. Optional Future GPU Rerun Scope (`--tier 1` / `--tier all`)
If rerunning the live GPU pipeline with the `B-10`–`B-15` code fixes:
1. **Tables 2–6 (`GLM-edge-1.5B` after `T1-A` + `T1-F`):** Refreshes `GLM-edge-1.5B` cache without the left-padding artifact (`124.8 / 9.77x`, `+1.90 nats`).
2. **Sec. 4.4 & 4.7 (`C25` Dual Branching, `C28` Pareto, `C30-O4` after `T1-C` + `T1-D`):** Recomputes dual-basis hit rates and adaptive dose ($\beta=1.25$) using exact `pullback_norm_f32`.
3. **Sec. 4.7 (`C33` GSM8K after `T1-E`):** Recomputes post-norm entropy contrasts on `DeepSeek-R1-Distill-Llama-8B`.

---

## 6. Automated Multi-GPU Runner ([`scripts/p04_run_gpu_remediation.py`](../scripts/p04_run_gpu_remediation.py))

The orchestration script [`scripts/p04_run_gpu_remediation.py`](../scripts/p04_run_gpu_remediation.py) is verified via `--dry-run` (and covered in [`tests/test_smoke.py`](../tests/test_smoke.py)). It supports `data_parallel` (2 GPUs), `paired_shards` (Shard 0/1 on GPU 0/1), and an LPT 2-GPU worker pool with checkpointing to `results/P04_phase2_quotient/gpu_remediation_run_log.json`:

```bash
# Optional, if pre-generated .npy caches live in an external directory:
# export P04_CACHE_ROOT=/path/to/results

# Option 1: Tier 1 only (result-relevant fixes, ~3h00m on 2x RTX A4500)
python scripts/p04_run_gpu_remediation.py --tier 1 --resume

# Option 2: Full Tier 1 + Tier 2 including all 10 remaining Hodge models (~5h02m)
python scripts/p04_run_gpu_remediation.py --tier all --with-hodge-all --resume
```

---

## 7. Hardware-Grounded Runtime Benchmarks

Reference workstation profile: `Intel Xeon w3-2423` (`6C/12T`), `127.47 GB` RAM, `2x NVIDIA RTX A4500` (`20,470 MiB` VRAM each, Ampere `sm_86`).

1. **Batched Greedy Rollouts (`T=50`, `N=5,344`, `data_parallel` on 2x RTX A4500):** `gpt2_medium` `144 s`, `opt_1.3b` `155 s`, `qwen2.5_0.5b` `214 s`, `pythia_1.4b` `221 s`, `smollm2_1.7b` `255 s`, `tinyllama_1.1b` `309 s`, `qwen2.5_1.5b` `421 s`, `mistral_7b` `464 s`, `glm_edge_1.5b` `466 s`, `qwen2.5_3b` `494 s`, `ds_r1_llama_8b` `557 s`.
2. **Dual Branching (`T=50`, `N=200`, 16 rollouts/model, `single_gpu`):** `qwen2.5_1.5b` `384 s`, `minicpm5_2b` `460 s`, `mistral_7b` `2,238 s` (`37.3 min` on GPU 0 while GPU 1 finishes `minicpm5_2b` + `qwen2.5_1.5b` in `14.1 min`).
3. **Shift-Invert Connection-Laplacian Audit (`t2_conn_bottleneck_audit`):** `scipy.sparse.linalg.eigsh(sigma=-1e-4)` (`~3.15 GB` RAM); measured `544.17 s` (`9.1 min`) on `qwen2.5_1.5b`, `~45.8 min` (`2,750 s`) across all 5 models.
4. **Symmetric-Union Hodge Decomposition (`97,109` edges):** `229.2 s` on `minicpm5_2b` with vorticity; `~170–190 s` per model with `--skip-vorticity` (`~31.7 min` for 10 models).

| Stage | Contents | Mode | Steps | Sequential | **Parallel (2x RTX A4500 + CPU)** | Realistic Window |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| **Stage `T1-A`** | `GLM-edge-1.5B` cache refresh (`hlast` + `logits`, `padding_side="right"`) | `data_parallel` (2 GPUs) | 2 | `45 s` | **`45 s`** | `0.7–1.2 min` |
| **Stage `T1-B`** | 5 cross-model greedy basins (`T50_ratio=null`, `padding_side="left"`) | `data_parallel` (2 GPUs) | 5 | `27m 11s` | **`27m 11s`** | `25–31 min` |
| **Stage `T1-C`** | Dual active branching (`mistral_7b`, `minicpm5_2b`x2, `qwen2.5_1.5b`x2) | LPT 2-GPU pool | 5 | `65m 26s` | **`37m 18s`** | `36–42 min` |
| **Stage `T1-D`** | Pareto (`minicpm`, `qwen`) + 7 paired steering shards + `nullspace_reactivation` | LPT pool + `paired_shards` | 10 | `53m 33s` | **`25m 27s`** | `24–30 min` |
| **Stage `T1-E`** | GSM8K fork localization (`DeepSeek-R1-8B`, 2 shards + merge + derive) | `paired_shards` + CPU | 4 | `15m 19s` | **`15m 19s`** | `15–25 min` |
| **Stage `T1-F`** | `fisher_v3` (GPU) + CPU cascade (`hlast`, `fisher_glm`, `torsion`, `basins`, `hodge_glm`, `zero_cost`, `act_caa`, `effect_sizes`) | `single_gpu` + CPU | 9 | `59m 03s` | **`59m 03s`** | `52–65 min` |
| **Tier 1 Total** | **All result-relevant fixes (`--tier 1`)** | **2x RTX A4500 + CPU** | **35** | **`3h 41m 13s`** | **`3h 00m 03s`** | **`~2h 45m – 3h 35m`** |
| **Stage `T2-A`** | Remaining 6 cross-model greedy basins (`padding_side="left"` parity) | `data_parallel` (2 GPUs) | 6 | `30m 25s` | **`30m 25s`** | `28–34 min` |
| **Stage `T2-B`** | Cross-model steering (`mistral_7b`, `minicpm5_2b`, `qwen2.5_1.5b`) | LPT 2-GPU pool | 3 | `12m 07s` | **`6m 47s`** | `6–8 min` |
| **Stage `T2-C`** | `cone_coverage` (GPU, `14 s`) + 5-model connection bottleneck audit (`CPU`) | `single_gpu` + CPU | 2 | `46m 04s` | **`46m 04s`** | `38–48 min` |
| **Opt. Hodge-10** | `--with-hodge-all`: symmetric Hodge decomposition for remaining 10 models | CPU | 10 | `31m 40s` | **`31m 40s`** | `28–35 min` |
| **Stage `T2-D`** | Final cross-model summary & effect-size cascade | CPU | 4 | `7m 18s` | **`7m 18s`** | `6–9 min` |
| **Tier 1+2 Total** | **Full run (`--tier all --with-hodge-all`)** | **2x RTX A4500 + CPU** | **60** | **`5h 48m 47s`** | **`5h 02m 17s`** | **`~4h 45m – 5h 45m`** |
