# Experiment & Reproduction Scripts

This directory contains all `70` dataset preparation, extraction, geometry, steering, statistical aggregation, and orchestration scripts (`p04_*.py`).

## Primary Paper Commands

| Claim | Measurement | Command |
| :--- | :--- | :--- |
| `C12` | Pullback-Fisher spectrum & nullspace (`11` families) | `python scripts/p04_crossmodel_fisher.py` |
| `C14`, `C23`, `C32` | Basis-free projector torsion $\tau_{\mathrm{rel}}$ (`12` dense + MoE + PAWS) | `python scripts/p04_crossmodel_torsion.py` |
| `C18` | Connection Laplacian $\mu_1$ & Fiedler bottleneck audit | `python scripts/p04_connection_laplacian_dense.py` |
| `C19`, `C20`, `C20b` | Bracket alignment & symmetric-union Hodge flow | `python scripts/p04_hodge.py` |
| `C13`, `C21`, `C24` | Single-step active & bracket causal steering | `python scripts/p04_active_steering_v2.py` |
| `C25`, `C28` | Dual active basis wall switching & Pareto decoding | `python scripts/p04_dual_branching.py` |
| `C27` | `Act-CAA` active-subspace amplification (`12` families + PAWS) | `python scripts/p04_act_caa_benchmark.py` |
| `C30`, `C31`, `C33` | Zero-cost observables, KV probe & GSM8K fork localization | `python scripts/p04_zero_cost_observables.py` |

## GPU Orchestration Dry-Run

```bash
python scripts/p04_run_gpu_remediation.py --tier all --dry-run
```

See [`../docs/REPRODUCIBILITY.md`](../docs/REPRODUCIBILITY.md) for environment setup, pinned HuggingFace snapshot hashes across all 13 model families, and cache regeneration steps.
