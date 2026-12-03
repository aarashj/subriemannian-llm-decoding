# Reproducibility Guide (Paper P04)

This guide explains how to verify the formal Lean 4 proofs, validate the shipped JSON results, regenerate the unshipped hidden-state/logit/unembedding caches (~44.3 GB MRPC/PAWS + ~12.4 GB `W_U` & distance matrices), and re-run every experiment in Paper P04.

---

## 1. Environment Setup

### 1.1 Python Environment

Requires Python `3.10`–`3.13` and PyTorch (`>= 2.2`, CUDA recommended for extraction and steering experiments).

```bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e .
```

For exact bit-level package alignment with the verified reference environment (`torch==2.14.1`, `transformers==5.20.2`, `accelerate==1.15.0`, `datasets==5.1.0`, `scipy==1.18.1`, `numpy==2.5.4`, `ripser==0.6.15`, `networkx==3.7`), install with:

```bash
pip install -r requirements-lock.txt
pip install --no-deps -e .
```

The lightweight runtime package [`src/token_topology/`](../src/token_topology/) provides hardware detection, deterministic seeding, HuggingFace snapshot resolution, hidden-state extraction, and JVP/Fisher helpers used by `scripts/p04_*.py`.

### 1.2 Lean 4 Formal Kernel (`v4.35.0`)

Install Lean `4.35.0` via [`elan`](https://github.com/leanprover/elan) (matching [`formal/lean-toolchain`](../formal/lean-toolchain)) and verify either directly or via Lake (`formal/lakefile.toml`):

```bash
lean -j 1 -DwarningAsError=true formal/P04_SubRiemannian.lean
# or via Lake:
(cd formal && lake build)
```

No external Mathlib dependencies are required; the file uses Lean Core only (`0` `sorry`, zero warnings, exit code `0`).

---

## 2. Verifying Shipped Result Checksums

Small JSON result artifacts (`149` files in `results/P04_phase2_quotient/`, `8` files in `results/P04_phase1_content_quotient/`, plus `results/claim_audit/`) are included directly with SHA-256 manifests:

```bash
# Linux / macOS (inside repo root)
(cd results/P04_phase2_quotient && sha256sum -c SHA256SUMS)
(cd results/P04_phase1_content_quotient && sha256sum -c SHA256SUMS)
```

On Windows PowerShell:

```powershell
python -c "
import hashlib, pathlib
for sub in ['results/P04_phase2_quotient', 'results/P04_phase1_content_quotient']:
    d = pathlib.Path(sub)
    for line in (d / 'SHA256SUMS').read_text().splitlines():
        expected, fname = line.split(None, 1)
        fname = fname.lstrip('*')
        actual = hashlib.sha256((d / fname).read_bytes()).hexdigest()
        assert actual == expected, f'MISMATCH {sub}/{fname}'
print('All SHA256 checksums verified.')
"
```

---

## 3. Pinned 13-Model Evaluation Pool

All experiments use unquantized `bfloat16` (or `float16`/`float32` as noted in individual scripts) weights pinned via local HuggingFace snapshots (`transformers==5.20.2` in the reference environment). Set `HF_HOME` to control cache location (`~/.cache/huggingface` by default).

| Slug | HuggingFace Repo ID | Architecture | `d` | `V` | Recorded Snapshot Revision(s) |
| :--- | :--- | :--- | ---: | ---: | :--- |
| `minicpm5_2b` | `openbmb/MiniCPM5-2B` | dense | 2048 | 122753 | `f97400052a43d642bbc6e9975e2397e3ae6a6b52` |
| `qwen2.5_0.5b` | `Qwen/Qwen2.5-0.5B` | dense (RoPE) | 896 | 151936 | `060db6499f32faf8b98477b0a26969ef7d8b9987` |
| `qwen2.5_1.5b` | `Qwen/Qwen2.5-1.5B` | dense (RoPE) | 1536 | 151936 | `8faed761d45a263340a0528343f099c05c9a4323` |
| `qwen2.5_3b` | `Qwen/Qwen2.5-3B` | dense (RoPE) | 2048 | 151936 | `3aab1f1954e9cc14eb9509a215f9e5ca08227a9b` |
| `glm_edge_1.5b` | `THUDM/glm-edge-1.5b-chat` | dense | 2048 | 65024 | `7b201d3c160c25beda4cf0d107617ad975cd1ca8` |
| `tinyllama_1.1b` | `TinyLlama/TinyLlama_v1.1` | dense (RoPE) | 2048 | 32000 | `ff3c701f2424c7625fdefb9dd470f45ef18b02d6` |
| `ds_r1_llama_8b` | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` | dense (RoPE) | 4096 | 128256 | `6a6f4aa4197940add57724a7707d069478df56b1` (norm gain manifest: `74fbf131a939963dd1e244389bb61ad0d0440a4d`) |
| `smollm2_1.7b` | `HuggingFaceTB/SmolLM2-1.7B` | dense (RoPE) | 2048 | 49152 | `effd688a12921b4cc83e3312b6feb579f70f9c71` |
| `opt_1.3b` | `facebook/opt-1.3b` | dense (abs. pos.) | 2048 | 50272 | `3f5c25d0bc631cb57ac65913f76e22c2dfb61d62` |
| `mistral_7b` | `mistralai/Mistral-7B-v0.1` | dense (RoPE) | 4096 | 32000 | `27d67f1b5f57dc0953326b2601d68371d40ea8da` |
| `pythia_1.4b` | `EleutherAI/pythia-1.4b` | dense (RoPE) | 2048 | 50304 | `fedc38a16eea3bd36a96b906d78d11d2ce18ed79` |
| `gpt2_medium` | `openai-community/gpt2-medium` | dense (abs. pos.) | 1024 | 50257 | `6dcaa7a952f72f9298047fd5137cd6e4f05f41da` |
| `olmoe_1b_7b` | `allenai/OLMoE-1B-7B-0924` | MoE (64 experts, top-8) | 2048 | 50304 | `6d84c48581ece794365f2b8e9cfb043c68ade9c5` |

---

## 4. Regenerating Unshipped Datasets & Large Binary Caches

No raw benchmark text corpora (`MRPC`, `PAWS`, `GSM8K`) are bundled in git: `results/paraphrase_classes/` and `data/gsm8k_sample_100.json` are excluded via `.gitignore` alongside `.npy` arrays (`44.3 GB` in `results/paraphrase_classes/` + `12.4 GB` of `W_U_*.npy` and bilateral distance matrices in `results/P04_phase2_quotient/`).

### Step A — Datasets & Cached Model States (`~44.3 GB` + `W_U`)

```bash
# 1. Materialize local paraphrase indices (MRPC N=5344, PAWS N=5787) and GSM8K test sample (100 questions)
python scripts/p04_prepare_datasets.py
# Optional paraphrase equivalence-class statistics (MRPC, PAWS, CounterFact)
python scripts/extract_paraphrase_classes.py

# 2. (Optional) Pre-download pinned weights to $HF_HOME
python scripts/p04_download_models.py
python scripts/p04_download_throttled.py

# 3. Extract post-final-norm last hidden states h_cache -> results/paraphrase_classes/mrpc_<slug>_hlast.npy
python scripts/p04_extract_hlast.py --all

# 4. Extract true raw pre-softmax logits y -> results/paraphrase_classes/mrpc_<slug>_y.npy
python scripts/p04_extract_logits.py --model <hf_id> --slug <slug>

# 5. Extract unembedding matrices -> results/P04_phase2_quotient/W_U_<slug>.npy
python scripts/p04_save_wu.py --model <hf_id> --slug <slug>

# 6. Verify pre-norm raw W_U vs gain calibration (D-018b)
python scripts/p04_unembed_calibration.py
```

Note on conventions (`P04-D-018b`, `P04-D-039`, Lean `P04-L19f`): HuggingFace `out.hidden_states[-1]` caches (`h_last.npy`) store **post-final-norm** last-block hidden states (`std ||h|| > 0` due to the anisotropic RMSNorm gain vector $g \in \mathbb{R}^d$) for which `logits = W_U @ h_cache` reproduces true model logits at `KL = 2.4e-5 .. 2.3e-3` across all 12 families (`has_final_norm_tensor = true` on `12/12` in `unembed_variant_calibration.json`). Conversely, live PyTorch forward hooks attached to `decoder_layers[-1]` intercept **pre-final-norm** hidden states $h_{\mathrm{pre}}$; all live steering and probing scripts apply `get_final_norm`, `apply_final_norm_f32`, and the exact adjoint Jacobian pullback `pullback_norm_f32` ($J_{\mathrm{norm}}(h_{\mathrm{pre}})^\top$) via [`src/token_topology/steering_utils.py`](../src/token_topology/steering_utils.py). See [`docs/AUDIT_AND_REMEDIATION_PLAN.md`](AUDIT_AND_REMEDIATION_PLAN.md) and [`scripts/p04_run_gpu_remediation.py`](../scripts/p04_run_gpu_remediation.py) for the full remediation pipeline.

---

## 5. Experiment Pipeline by Stage (70 Scripts)

### Stage 0 — Data Prep, Model Pool & Coverage Controls
- [`scripts/p04_prepare_datasets.py`](../scripts/p04_prepare_datasets.py), [`scripts/extract_paraphrase_classes.py`](../scripts/extract_paraphrase_classes.py) — Local MRPC (`5,344` texts), PAWS (`5,787` texts), GSM8K (`100` indexed questions), and CounterFact extraction from public HF datasets
- [`scripts/p04_download_models.py`](../scripts/p04_download_models.py), [`scripts/p04_download_throttled.py`](../scripts/p04_download_throttled.py) — Resumable HF snapshot downloaders
- [`scripts/p04_extract_hlast.py`](../scripts/p04_extract_hlast.py), [`scripts/p04_extract_logits.py`](../scripts/p04_extract_logits.py), [`scripts/p04_save_wu.py`](../scripts/p04_save_wu.py), [`scripts/p04_unembed_calibration.py`](../scripts/p04_unembed_calibration.py) — State/logit/unembedding extraction and calibration
- [`scripts/p04_cone_coverage.py`](../scripts/p04_cone_coverage.py), [`scripts/p04_scale_analysis.py`](../scripts/p04_scale_analysis.py) — Vocabulary cone coverage (`D-007`) and two-NN intrinsic dimension

### Stage 1 — Phase 1 Quotient, Representation Dominance & Behavioural Space
- [`scripts/p04_behavioral_space_topology.py`](../scripts/p04_behavioral_space_topology.py), [`scripts/p04_h1_barcode.py`](../scripts/p04_h1_barcode.py), [`scripts/p04_holes_vs_eps.py`](../scripts/p04_holes_vs_eps.py)
- [`scripts/p04_build_quotient.py`](../scripts/p04_build_quotient.py), [`scripts/p04_content_quotient_persistence.py`](../scripts/p04_content_quotient_persistence.py)
- [`scripts/p04_layer_separation.py`](../scripts/p04_layer_separation.py), [`scripts/p04_llm_separation.py`](../scripts/p04_llm_separation.py), [`scripts/p04_per_layer_topology.py`](../scripts/p04_per_layer_topology.py)
- [`scripts/p04_crossmodel_hlast.py`](../scripts/p04_crossmodel_hlast.py), [`scripts/p04_crossmodel_hmean.py`](../scripts/p04_crossmodel_hmean.py), [`scripts/p04_merge_hmean.py`](../scripts/p04_merge_hmean.py) (`C7`, `C8`)

### Stage 2 — Phase 2 Quotient Construction, Greedy Basins & Fallback Objects
- [`scripts/p04_phase2_construct.py`](../scripts/p04_phase2_construct.py), [`scripts/p04_phase2_persistence.py`](../scripts/p04_phase2_persistence.py), [`scripts/p04_phase2_k_sweep.py`](../scripts/p04_phase2_k_sweep.py)
- [`scripts/p04_phase2_gauge.py`](../scripts/p04_phase2_gauge.py), [`scripts/p04_phase2_gauge_dominance.py`](../scripts/p04_phase2_gauge_dominance.py) (`C8`)
- [`scripts/p04_phase2_basins.py`](../scripts/p04_phase2_basins.py), [`scripts/p04_phase2_basin_separation.py`](../scripts/p04_phase2_basin_separation.py), [`scripts/p04_phase2_rdesc.py`](../scripts/p04_phase2_rdesc.py) (`C9`)
- [`scripts/p04_phase2_merging.py`](../scripts/p04_phase2_merging.py), [`scripts/p04_phase2_holonomy.py`](../scripts/p04_phase2_holonomy.py)
- [`scripts/p04_crossmodel_basins.py`](../scripts/p04_crossmodel_basins.py), [`scripts/p04_crossmodel_basin_analysis.py`](../scripts/p04_crossmodel_basin_analysis.py), [`scripts/p04_crossmodel_basin_ref.py`](../scripts/p04_crossmodel_basin_ref.py) (`C16`)
- [`scripts/p04_semantic_discriminant.py`](../scripts/p04_semantic_discriminant.py) (`C10`)

### Stage 3 — Pullback-Fisher Spectrum, Non-Involutivity, Holonomy & Hodge Potential
- [`scripts/p04_fisher_nullspace.py`](../scripts/p04_fisher_nullspace.py), [`scripts/p04_fisher_nullspace_v2.py`](../scripts/p04_fisher_nullspace_v2.py), [`scripts/p04_fisher_nullspace_v3.py`](../scripts/p04_fisher_nullspace_v3.py), [`scripts/p04_crossmodel_fisher.py`](../scripts/p04_crossmodel_fisher.py) (`C12`; `v3` & `crossmodel` fix `P04-D-017`)
- [`scripts/p04_fisher_distance.py`](../scripts/p04_fisher_distance.py), [`scripts/p04_fisher_distance_paired.py`](../scripts/p04_fisher_distance_paired.py) (`C17`)
- [`scripts/p04_frobenius_test.py`](../scripts/p04_frobenius_test.py), [`scripts/p04_frobenius_v2.py`](../scripts/p04_frobenius_v2.py), [`scripts/p04_crossmodel_torsion.py`](../scripts/p04_crossmodel_torsion.py) (`C14`, `C23`, `C32`)
- [`scripts/p04_connection_laplacian.py`](../scripts/p04_connection_laplacian.py), [`scripts/p04_connection_laplacian_dense.py`](../scripts/p04_connection_laplacian_dense.py), [`scripts/p04_crossmodel_connection.py`](../scripts/p04_crossmodel_connection.py) (`C18`)
- [`scripts/p04_bracket_correlation.py`](../scripts/p04_bracket_correlation.py) (`C19`), [`scripts/p04_hodge.py`](../scripts/p04_hodge.py) (`C20`, `C20b`)

### Stage 4 — Causal Steering, Tracking & Dynamic Extensions
- [`scripts/p04_steering_test.py`](../scripts/p04_steering_test.py), [`scripts/p04_steering_batched.py`](../scripts/p04_steering_batched.py), [`scripts/p04_merge_steering.py`](../scripts/p04_merge_steering.py), [`scripts/p04_steering_dose.py`](../scripts/p04_steering_dose.py) (`C11`)
- [`scripts/p04_active_steering.py`](../scripts/p04_active_steering.py), [`scripts/p04_active_steering_v2.py`](../scripts/p04_active_steering_v2.py) (`C13`)
- [`scripts/p04_bracket_steering.py`](../scripts/p04_bracket_steering.py) (`C21`)
- [`scripts/p04_crossmodel_steering.py`](../scripts/p04_crossmodel_steering.py) (`C24`), [`scripts/p04_dual_branching.py`](../scripts/p04_dual_branching.py) (`C25`), [`scripts/p04_boundary_gated_steering.py`](../scripts/p04_boundary_gated_steering.py) (`C26`)
- [`scripts/p04_multistep_tracking.py`](../scripts/p04_multistep_tracking.py), [`scripts/p04_multistep_tracking_v2.py`](../scripts/p04_multistep_tracking_v2.py) (`C15`), [`scripts/p04_multistep_tracking_v3.py`](../scripts/p04_multistep_tracking_v3.py) (`C22`), [`scripts/p04_tracking_v4_gated.py`](../scripts/p04_tracking_v4_gated.py)
- [`scripts/p04_act_caa_benchmark.py`](../scripts/p04_act_caa_benchmark.py) (`C27`), [`scripts/p04_branch_vs_sampling_pareto.py`](../scripts/p04_branch_vs_sampling_pareto.py) (`C28`)
- [`scripts/p04_zero_cost_observables.py`](../scripts/p04_zero_cost_observables.py) (`C30`), [`scripts/p04_nullspace_reactivation.py`](../scripts/p04_nullspace_reactivation.py) (`C31`)
- [`scripts/p04_gsm8k_fork_localization.py`](../scripts/p04_gsm8k_fork_localization.py) (`C33`, uses [`data/gsm8k_sample_100_indices.json`](../data/gsm8k_sample_100_indices.json) to materialize `data/gsm8k_sample_100.json` on demand)
- [`scripts/p04_effect_sizes.py`](../scripts/p04_effect_sizes.py) — Effect size & CI aggregation across Phase-2 JSONs
