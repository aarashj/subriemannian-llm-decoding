"""
Overnight GPU & Cascade Remediation Runner for Paper P04 (`subriemannian-llm-decoding`).

Schedules all P04 remediation runs safely across a 2-GPU workstation (`2x RTX A4500`,
20 GiB VRAM each) with four explicit execution modes matching the underlying scripts:
  1. `single_gpu` (`CUDA_VISIBLE_DEVICES=0|1`, internal `gpu_id=0`): dynamic LPT 2-worker pool.
  2. `paired_shards` (`CUDA_VISIBLE_DEVICES=0,1`, `--shard 0/1` map to `gpu_id=0/1`): both
     shards run concurrently in a 2-GPU barrier because scripts index `cuda:{args.shard}`.
  3. `data_parallel` (`CUDA_VISIBLE_DEVICES=0,1`): `p04_*_basins.py` already spawns an
     internal 2-replica `ThreadPoolExecutor`, so each call requires both GPUs exclusively.
  4. `cpu_cascade` (`CUDA_VISIBLE_DEVICES=""` optional or host CPU): sequential or bounded
     post-GPU aggregation scripts (`--skip-cpu-cascade` to omit, or `--only-cpu-cascade`).

Do NOT run this script while priority GPU pipelines are active unless passing `--dry-run`.

Usage examples:
  python scripts/p04_run_gpu_remediation.py --tier all --dry-run
  python scripts/p04_run_gpu_remediation.py --tier 1
  python scripts/p04_run_gpu_remediation.py --tier all --resume
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "P04_phase2_quotient"
LOG_PATH = OUT / "gpu_remediation_run_log.json"

ExecMode = Literal["single_gpu", "paired_shards", "data_parallel", "cpu"]


@dataclass(frozen=True)
class StepSpec:
    step_id: str
    tier: int
    stage: str
    mode: ExecMode
    cmds: list[list[str]]  # 1 command, or 2 commands for `paired_shards`
    est_sec: float
    note: str = ""
    clear_globs_before: list[str] = field(default_factory=list)


TIER1_STEPS: list[StepSpec] = [
    # --- Stage T1-A: Re-extract corrupted right-pad cache (THUDM/glm-edge-1.5b-chat) ---
    StepSpec(
        step_id="t1_extract_glm_hlast",
        tier=1,
        stage="T1-A Cache Extraction Fix (padding_side=right)",
        mode="single_gpu",
        cmds=[[
            "scripts/p04_extract_hlast.py",
            "--model", "THUDM/glm-edge-1.5b-chat",
            "--slug", "THUDM_glm-edge-1.5b-chat",
            "--force",
        ]],
        est_sec=373.0,
        note="Replaces 359/500 unique-row collapsed cache (P04-D-033)",
    ),
    StepSpec(
        step_id="t1_extract_glm_logits",
        tier=1,
        stage="T1-A Cache Extraction Fix (padding_side=right)",
        mode="single_gpu",
        cmds=[[
            "scripts/p04_extract_logits.py",
            "--model", "THUDM/glm-edge-1.5b-chat",
            "--slug", "glm_edge_1.5b",
            "--force",
        ]],
        est_sec=32.0,
        note="Matches refreshed hlast logits + saves local W_U_glm_edge_1.5b.npy",
    ),
    # --- Stage T1-B: Broken T50=undef cross-model basins + MiniCPM5-2B parity (data_parallel) ---
    StepSpec(
        step_id="t1_basins_glm_edge",
        tier=1,
        stage="T1-B Greedy Basins (padding_side=left fix, 2-GPU data_parallel)",
        mode="data_parallel",
        cmds=[["scripts/p04_crossmodel_basins.py", "--model", "THUDM/glm-edge-1.5b-chat", "--slug", "glm_edge_1.5b"]],
        est_sec=466.0,
    ),
    StepSpec(
        step_id="t1_basins_qwen0.5b",
        tier=1,
        stage="T1-B Greedy Basins (padding_side=left fix, 2-GPU data_parallel)",
        mode="data_parallel",
        cmds=[["scripts/p04_crossmodel_basins.py", "--model", "Qwen/Qwen2.5-0.5B", "--slug", "qwen2.5_0.5b"]],
        est_sec=360.0,
    ),
    StepSpec(
        step_id="t1_basins_qwen3b",
        tier=1,
        stage="T1-B Greedy Basins (padding_side=left fix, 2-GPU data_parallel)",
        mode="data_parallel",
        cmds=[["scripts/p04_crossmodel_basins.py", "--model", "Qwen/Qwen2.5-3B", "--slug", "qwen2.5_3b"]],
        est_sec=456.0,
    ),
    StepSpec(
        step_id="t1_basins_ds_r1_llama_8b",
        tier=1,
        stage="T1-B Greedy Basins (padding_side=left fix, 2-GPU data_parallel)",
        mode="data_parallel",
        cmds=[["scripts/p04_crossmodel_basins.py", "--model", "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "--slug", "ds_r1_llama_8b"]],
        est_sec=444.0,
    ),
    StepSpec(
        step_id="t1_basins_gpt2_medium",
        tier=1,
        stage="T1-B Greedy Basins (padding_side=left fix, 2-GPU data_parallel)",
        mode="data_parallel",
        cmds=[["scripts/p04_crossmodel_basins.py", "--model", "openai-community/gpt2-medium", "--slug", "gpt2_medium"]],
        est_sec=205.0,
    ),
    StepSpec(
        step_id="t1_basins_minicpm5_2b",
        tier=1,
        stage="T1-B Greedy Basins (padding_side=left fix, 2-GPU data_parallel)",
        mode="data_parallel",
        cmds=[["scripts/p04_phase2_basins.py"]],
        est_sec=523.0,
    ),
    # --- Stage T1-C: Single-GPU Causal Steering / Live final_norm + NLL Fix (LPT 2-GPU pool) ---
    StepSpec(
        step_id="t1_dual_mistral",
        tier=1,
        stage="T1-C Single-GPU Causal Steering & Continuation NLL (LPT 2-GPU pool)",
        mode="single_gpu",
        cmds=[["scripts/p04_dual_branching.py", "--slug", "mistral_7b", "--n", "200", "--shard", "0", "--n-shards", "1"]],
        est_sec=2244.0,
    ),
    StepSpec(
        step_id="t1_pareto_minicpm",
        tier=1,
        stage="T1-C Single-GPU Causal Steering & Continuation NLL (LPT 2-GPU pool)",
        mode="single_gpu",
        cmds=[["scripts/p04_branch_vs_sampling_pareto.py", "--slug", "minicpm5_2b", "--n", "100"]],
        est_sec=975.0,
        note="Fixed continuation-only nll_of (prompt unpadded + pullback_norm_f32)",
    ),
    StepSpec(
        step_id="t1_dual_minicpm",
        tier=1,
        stage="T1-C Single-GPU Causal Steering & Continuation NLL (LPT 2-GPU pool)",
        mode="single_gpu",
        cmds=[["scripts/p04_dual_branching.py", "--slug", "minicpm5_2b", "--n", "200", "--shard", "0", "--n-shards", "1"]],
        est_sec=614.0,
    ),
    StepSpec(
        step_id="t1_dual_qwen1.5b",
        tier=1,
        stage="T1-C Single-GPU Causal Steering & Continuation NLL (LPT 2-GPU pool)",
        mode="single_gpu",
        cmds=[["scripts/p04_dual_branching.py", "--slug", "qwen2.5_1.5b", "--n", "200", "--shard", "0", "--n-shards", "1"]],
        est_sec=535.0,
    ),
    StepSpec(
        step_id="t1_boundary_minicpm",
        tier=1,
        stage="T1-C Single-GPU Causal Steering & Continuation NLL (LPT 2-GPU pool)",
        mode="single_gpu",
        cmds=[["scripts/p04_boundary_gated_steering.py", "--slug", "minicpm5_2b", "--n", "100", "--shard", "0", "--n-shards", "1"]],
        est_sec=192.0,
    ),
    StepSpec(
        step_id="t1_boundary_qwen1.5b",
        tier=1,
        stage="T1-C Single-GPU Causal Steering & Continuation NLL (LPT 2-GPU pool)",
        mode="single_gpu",
        cmds=[["scripts/p04_boundary_gated_steering.py", "--slug", "qwen2.5_1.5b", "--n", "100", "--shard", "0", "--n-shards", "1"]],
        est_sec=171.0,
    ),
    StepSpec(
        step_id="t1_pareto_qwen1.5b",
        tier=1,
        stage="T1-C Single-GPU Causal Steering & Continuation NLL (LPT 2-GPU pool)",
        mode="single_gpu",
        cmds=[["scripts/p04_branch_vs_sampling_pareto.py", "--slug", "qwen2.5_1.5b", "--n", "100"]],
        est_sec=122.0,
    ),
    StepSpec(
        step_id="t1_nullspace_react",
        tier=1,
        stage="T1-C Single-GPU Causal Steering & Continuation NLL (LPT 2-GPU pool)",
        mode="single_gpu",
        cmds=[["scripts/p04_nullspace_reactivation.py"]],
        est_sec=117.0,
    ),
    # --- Stage T1-D: Paired 2-GPU Shard Experiments (shard 0 on cuda:0 || shard 1 on cuda:1) ---
    StepSpec(
        step_id="t1_bracket",
        tier=1,
        stage="T1-D Paired 2-GPU Shard Steering (live final_norm + pullback)",
        mode="paired_shards",
        cmds=[
            ["scripts/p04_bracket_steering.py", "--n", "400", "--shard", "0", "--n-shards", "2"],
            ["scripts/p04_bracket_steering.py", "--n", "400", "--shard", "1", "--n-shards", "2"],
        ],
        est_sec=263.0,
    ),
    StepSpec(
        step_id="t1_active_v2",
        tier=1,
        stage="T1-D Paired 2-GPU Shard Steering (live final_norm + pullback)",
        mode="paired_shards",
        cmds=[
            ["scripts/p04_active_steering_v2.py", "--n", "400", "--shard", "0", "--n-shards", "2"],
            ["scripts/p04_active_steering_v2.py", "--n", "400", "--shard", "1", "--n-shards", "2"],
        ],
        est_sec=176.0,
    ),
    StepSpec(
        step_id="t1_steering_dose",
        tier=1,
        stage="T1-D Paired 2-GPU Shard Steering (live final_norm + pullback)",
        mode="paired_shards",
        cmds=[
            ["scripts/p04_steering_dose.py", "--n", "600", "--basin", "T50", "--shard", "0", "--n-shards", "2"],
            ["scripts/p04_steering_dose.py", "--n", "600", "--basin", "T50", "--shard", "1", "--n-shards", "2"],
        ],
        est_sec=148.0,
        note="Fixed t=0 single-step f32 hook + ||h_last|| scaling + real verdict",
    ),
    StepSpec(
        step_id="t1_tracking_v4",
        tier=1,
        stage="T1-D Paired 2-GPU Shard Steering (live final_norm + pullback)",
        mode="paired_shards",
        cmds=[
            ["scripts/p04_tracking_v4_gated.py", "--n", "200", "--alpha", "0.02", "--shard", "0", "--n-shards", "2"],
            ["scripts/p04_tracking_v4_gated.py", "--n", "200", "--alpha", "0.02", "--shard", "1", "--n-shards", "2"],
        ],
        est_sec=148.0,
    ),
    StepSpec(
        step_id="t1_tracking_v3",
        tier=1,
        stage="T1-D Paired 2-GPU Shard Steering (live final_norm + pullback)",
        mode="paired_shards",
        cmds=[
            ["scripts/p04_multistep_tracking_v3.py", "--n", "200", "--alpha", "0.01", "--shard", "0", "--n-shards", "2"],
            ["scripts/p04_multistep_tracking_v3.py", "--n", "200", "--alpha", "0.01", "--shard", "1", "--n-shards", "2"],
        ],
        est_sec=60.0,
    ),
    StepSpec(
        step_id="t1_tracking_v2",
        tier=1,
        stage="T1-D Paired 2-GPU Shard Steering (live final_norm + pullback)",
        mode="paired_shards",
        cmds=[
            ["scripts/p04_multistep_tracking_v2.py", "--n", "200", "--alpha", "0.01", "--shard", "0", "--n-shards", "2"],
            ["scripts/p04_multistep_tracking_v2.py", "--n", "200", "--alpha", "0.01", "--shard", "1", "--n-shards", "2"],
        ],
        est_sec=59.0,
    ),
    # --- Stage T1-E: GSM8K 8B Fork Localization (final_norm hook + separate sha256_steps) ---
    StepSpec(
        step_id="t1_gsm8k_shards",
        tier=1,
        stage="T1-E GSM8K Fork Localization (DeepSeek-R1-Distill-Llama-8B, final_norm hook)",
        mode="paired_shards",
        cmds=[
            ["scripts/p04_gsm8k_fork_localization.py", "--gpu", "0", "--lo", "0", "--hi", "50"],
            ["scripts/p04_gsm8k_fork_localization.py", "--gpu", "1", "--lo", "50", "--hi", "100"],
        ],
        est_sec=900.0,
        note="Estimated from n_steps_total=40,529 across 100 questions; shards run in parallel on GPUs 0/1",
        clear_globs_before=["gsm8k_fork_checkpoint_*.jsonl"],
    ),
    StepSpec(
        step_id="t1_gsm8k_merge",
        tier=1,
        stage="T1-E GSM8K Fork Localization (merge & derived H/z)",
        mode="cpu",
        cmds=[["scripts/p04_gsm8k_fork_localization.py", "--merge"]],
        est_sec=14.0,
    ),
    StepSpec(
        step_id="t1_gsm8k_derive",
        tier=1,
        stage="T1-E GSM8K Fork Localization (merge & derived H/z)",
        mode="cpu",
        cmds=[["scripts/p04_gsm8k_fork_localization.py", "--derive-h-z"]],
        est_sec=5.0,
    ),
    # --- Stage T1-F: Fisher Nullspace v3 (GPU) + Tier 1 Downstream CPU Cascade ---
    StepSpec(
        step_id="t1_fisher_v3",
        tier=1,
        stage="T1-F Fisher Nullspace v3 + Downstream CPU Cascade",
        mode="single_gpu",
        cmds=[["scripts/p04_fisher_nullspace_v3.py"]],
        est_sec=20.0,
    ),
    StepSpec(
        step_id="t1_crossmodel_hlast",
        tier=1,
        stage="T1-F Fisher Nullspace v3 + Downstream CPU Cascade",
        mode="cpu",
        cmds=[["scripts/p04_crossmodel_hlast.py"]],
        est_sec=13.0,
    ),
    StepSpec(
        step_id="t1_crossmodel_fisher_glm",
        tier=1,
        stage="T1-F Fisher Nullspace v3 + Downstream CPU Cascade",
        mode="cpu",
        cmds=[["scripts/p04_crossmodel_fisher.py", "--slug", "glm_edge_1.5b"]],
        est_sec=129.0,
    ),
    StepSpec(
        step_id="t1_crossmodel_torsion",
        tier=1,
        stage="T1-F Fisher Nullspace v3 + Downstream CPU Cascade",
        mode="cpu",
        cmds=[["scripts/p04_crossmodel_torsion.py"]],
        est_sec=920.0,
    ),
    StepSpec(
        step_id="t1_crossmodel_basin_analysis",
        tier=1,
        stage="T1-F Fisher Nullspace v3 + Downstream CPU Cascade",
        mode="cpu",
        cmds=[["scripts/p04_crossmodel_basin_analysis.py"]],
        est_sec=1.0,
    ),
    StepSpec(
        step_id="t1_crossmodel_basin_ref",
        tier=1,
        stage="T1-F Fisher Nullspace v3 + Downstream CPU Cascade",
        mode="cpu",
        cmds=[["scripts/p04_crossmodel_basin_ref.py"]],
        est_sec=88.0,
    ),
    StepSpec(
        step_id="t1_hodge_glm_edge",
        tier=1,
        stage="T1-F Fisher Nullspace v3 + Downstream CPU Cascade",
        mode="cpu",
        cmds=[["scripts/p04_hodge.py", "--slug", "glm_edge_1.5b", "--skip-vorticity"]],
        est_sec=171.0,
        note="Refreshes symmetric-union Hodge R2 after glm_edge cache & Fisher repair (read by zero_cost_observables)",
    ),
    StepSpec(
        step_id="t1_zero_cost",
        tier=1,
        stage="T1-F Fisher Nullspace v3 + Downstream CPU Cascade",
        mode="cpu",
        cmds=[["scripts/p04_zero_cost_observables.py"]],
        est_sec=348.0,
    ),
    StepSpec(
        step_id="t1_act_caa",
        tier=1,
        stage="T1-F Fisher Nullspace v3 + Downstream CPU Cascade",
        mode="cpu",
        cmds=[["scripts/p04_act_caa_benchmark.py"]],
        est_sec=1980.0,
    ),
    StepSpec(
        step_id="t1_effect_sizes",
        tier=1,
        stage="T1-F Fisher Nullspace v3 + Downstream CPU Cascade",
        mode="cpu",
        cmds=[["scripts/p04_effect_sizes.py"]],
        est_sec=1.0,
    ),
]


TIER2_STEPS: list[StepSpec] = [
    # --- Stage T2-A: Remaining 6 Cross-Model Greedy Basins (padding_side=left parity) ---
    StepSpec(
        step_id="t2_basins_qwen1.5b",
        tier=2,
        stage="T2-A Remaining 6 Cross-Model Greedy Basins (padding_side=left parity)",
        mode="data_parallel",
        cmds=[["scripts/p04_crossmodel_basins.py", "--model", "Qwen/Qwen2.5-1.5B", "--slug", "qwen2.5_1.5b"]],
        est_sec=421.0,
    ),
    StepSpec(
        step_id="t2_basins_tinyllama",
        tier=2,
        stage="T2-A Remaining 6 Cross-Model Greedy Basins (padding_side=left parity)",
        mode="data_parallel",
        cmds=[["scripts/p04_crossmodel_basins.py", "--model", "TinyLlama/TinyLlama_v1.1", "--slug", "tinyllama_1.1b"]],
        est_sec=309.0,
    ),
    StepSpec(
        step_id="t2_basins_smollm2",
        tier=2,
        stage="T2-A Remaining 6 Cross-Model Greedy Basins (padding_side=left parity)",
        mode="data_parallel",
        cmds=[["scripts/p04_crossmodel_basins.py", "--model", "HuggingFaceTB/SmolLM2-1.7B", "--slug", "smollm2_1.7b"]],
        est_sec=255.0,
    ),
    StepSpec(
        step_id="t2_basins_opt",
        tier=2,
        stage="T2-A Remaining 6 Cross-Model Greedy Basins (padding_side=left parity)",
        mode="data_parallel",
        cmds=[["scripts/p04_crossmodel_basins.py", "--model", "facebook/opt-1.3b", "--slug", "opt_1.3b"]],
        est_sec=155.0,
    ),
    StepSpec(
        step_id="t2_basins_mistral",
        tier=2,
        stage="T2-A Remaining 6 Cross-Model Greedy Basins (padding_side=left parity)",
        mode="data_parallel",
        cmds=[["scripts/p04_crossmodel_basins.py", "--model", "mistralai/Mistral-7B-v0.1", "--slug", "mistral_7b"]],
        est_sec=464.0,
    ),
    StepSpec(
        step_id="t2_basins_pythia",
        tier=2,
        stage="T2-A Remaining 6 Cross-Model Greedy Basins (padding_side=left parity)",
        mode="data_parallel",
        cmds=[["scripts/p04_crossmodel_basins.py", "--model", "EleutherAI/pythia-1.4b", "--slug", "pythia_1.4b"]],
        est_sec=221.0,
    ),
    # --- Stage T2-B: Cross-Model Steering Parity (live final_norm + pullback, LPT pool) ---
    StepSpec(
        step_id="t2_steer_mistral",
        tier=2,
        stage="T2-B Cross-Model Steering Parity (LPT 2-GPU pool)",
        mode="single_gpu",
        cmds=[["scripts/p04_crossmodel_steering.py", "--slug", "mistral_7b", "--n", "200", "--shard", "0", "--n-shards", "1"]],
        est_sec=407.0,
    ),
    StepSpec(
        step_id="t2_steer_minicpm",
        tier=2,
        stage="T2-B Cross-Model Steering Parity (LPT 2-GPU pool)",
        mode="single_gpu",
        cmds=[["scripts/p04_crossmodel_steering.py", "--slug", "minicpm5_2b", "--n", "200", "--shard", "0", "--n-shards", "1"]],
        est_sec=175.0,
    ),
    StepSpec(
        step_id="t2_steer_qwen1.5b",
        tier=2,
        stage="T2-B Cross-Model Steering Parity (LPT 2-GPU pool)",
        mode="single_gpu",
        cmds=[["scripts/p04_crossmodel_steering.py", "--slug", "qwen2.5_1.5b", "--n", "200", "--shard", "0", "--n-shards", "1"]],
        est_sec=145.0,
    ),
    # --- Stage T2-C: Cone Coverage Duplicate-Aware Null + Spectral Connection & Hodge Parity ---
    StepSpec(
        step_id="t2_cone_coverage",
        tier=2,
        stage="T2-C Cone Coverage Null (GPU) & Spectral Connection Audit",
        mode="single_gpu",
        cmds=[["scripts/p04_cone_coverage.py"]],
        est_sec=14.0,
        note="GPU matmul over 130,560 x 96,000 embedding directions (~14s on RTX A4500 vs ~25m on CPU)",
    ),
    StepSpec(
        step_id="t2_conn_bottleneck_audit",
        tier=2,
        stage="T2-C Cone Coverage Null (GPU) & Spectral Connection Audit",
        mode="cpu",
        cmds=[["scripts/p04_connection_laplacian_dense.py", "--bottleneck-audit", "--all", "--n-null", "3"]],
        est_sec=2750.0,
        note="Shift-invert sparse audit across 5 models (~544s/model measured on qwen2.5_1.5b; full + deg95 + fiedler)",
    ),
    # --- Stage T2-D: Final Cross-Model Summary Refresh ---
    StepSpec(
        step_id="t2_crossmodel_basin_analysis_final",
        tier=2,
        stage="T2-D Final Summary & Effect Size Cascade",
        mode="cpu",
        cmds=[["scripts/p04_crossmodel_basin_analysis.py"]],
        est_sec=1.0,
    ),
    StepSpec(
        step_id="t2_crossmodel_basin_ref_final",
        tier=2,
        stage="T2-D Final Summary & Effect Size Cascade",
        mode="cpu",
        cmds=[["scripts/p04_crossmodel_basin_ref.py"]],
        est_sec=88.0,
    ),
    StepSpec(
        step_id="t2_zero_cost_final",
        tier=2,
        stage="T2-D Final Summary & Effect Size Cascade",
        mode="cpu",
        cmds=[["scripts/p04_zero_cost_observables.py"]],
        est_sec=348.0,
    ),
    StepSpec(
        step_id="t2_effect_sizes_final",
        tier=2,
        stage="T2-D Final Summary & Effect Size Cascade",
        mode="cpu",
        cmds=[["scripts/p04_effect_sizes.py"]],
        est_sec=1.0,
    ),
]

HODGE_REMAINING_SLUGS = [
    "qwen2.5_0.5b", "qwen2.5_1.5b", "qwen2.5_3b",
    "tinyllama_1.1b", "ds_r1_llama_8b", "smollm2_1.7b", "opt_1.3b",
    "mistral_7b", "pythia_1.4b", "gpt2_medium",
]


def _build_steps(args: argparse.Namespace) -> list[StepSpec]:
    steps: list[StepSpec] = []
    if args.tier in ("1", "all"):
        steps.extend(TIER1_STEPS)
    if args.tier in ("2", "all"):
        steps.extend(TIER2_STEPS)
        if args.with_hodge_all:
            insert_at = next(
                (i for i, s in enumerate(steps) if s.stage.startswith("T2-D")),
                len(steps),
            )
            hodge_steps = [
                StepSpec(
                    step_id=f"t2_hodge_{slug}",
                    tier=2,
                    stage="T2-C Cone Coverage Null (GPU) & Spectral Connection Audit",
                    mode="cpu",
                    cmds=[["scripts/p04_hodge.py", "--slug", slug, "--skip-vorticity"]],
                    est_sec=190.0,
                )
                for slug in HODGE_REMAINING_SLUGS
            ]
            steps[insert_at:insert_at] = hodge_steps
    if args.skip_cpu_cascade:
        steps = [s for s in steps if s.mode != "cpu"]
    return steps


def _load_run_log() -> dict:
    if LOG_PATH.exists():
        try:
            return json.loads(LOG_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return {"steps": {}, "runs": []}


def _save_run_log(log: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = LOG_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(LOG_PATH)


def _format_duration(sec: float) -> str:
    m, s = divmod(int(round(sec)), 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s"


def _estimate_wall_clock(steps: list[StepSpec], max_gpu_workers: int) -> float:
    total = 0.0
    i = 0
    while i < len(steps):
        st = steps[i]
        if st.mode == "single_gpu" and max_gpu_workers >= 2:
            batch = []
            while i < len(steps) and steps[i].mode == "single_gpu" and steps[i].stage == st.stage:
                batch.append(steps[i])
                i += 1
            loads = [0.0] * max_gpu_workers
            for job in sorted(batch, key=lambda x: x.est_sec, reverse=True):
                idx = min(range(max_gpu_workers), key=lambda k: loads[k])
                loads[idx] += job.est_sec
            total += max(loads)
        else:
            total += st.est_sec
            i += 1
    return total


def _run_subprocess(cmd: list[str], env: dict[str, str], label: str) -> tuple[int, float]:
    t0 = time.time()
    full_cmd = [sys.executable, *cmd]
    print(f"[{datetime.now().strftime('%H:%M:%S')}] START {label}: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(full_cmd, cwd=str(ROOT), env=env)
    elapsed = time.time() - t0
    print(f"[{datetime.now().strftime('%H:%M:%S')}] END   {label}: rc={proc.returncode} ({elapsed:.1f}s)", flush=True)
    return proc.returncode, elapsed


def _exec_single_gpu_batch(
    batch: list[StepSpec],
    base_env: dict[str, str],
    max_workers: int,
    run_log: dict,
) -> None:
    jobs = sorted(batch, key=lambda s: s.est_sec, reverse=True)
    gpu_ids = list(range(max_workers))
    # Pair consecutive LPT jobs across explicit physical GPUs so each replica sees gpu_id=0.
    import queue

    gpu_q: queue.Queue[int] = queue.Queue()
    for g in gpu_ids:
        gpu_q.put(g)

    def _worker(spec: StepSpec) -> tuple[StepSpec, int, float]:
        gid = gpu_q.get()
        try:
            env = base_env.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gid)
            rc, elapsed = _run_subprocess(spec.cmds[0], env, f"{spec.step_id}[gpu={gid}]")
            return spec, rc, elapsed
        finally:
            gpu_q.put(gid)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_worker, spec) for spec in jobs]
        for fut in concurrent.futures.as_completed(futs):
            spec, rc, elapsed = fut.result()
            run_log["steps"][spec.step_id] = {
                "status": "ok" if rc == 0 else "failed",
                "returncode": rc,
                "elapsed_sec": round(elapsed, 2),
                "finished_utc": datetime.now(timezone.utc).isoformat(),
            }
            _save_run_log(run_log)
            if rc != 0:
                raise RuntimeError(f"Step {spec.step_id} failed with rc={rc}")


def _clear_step_globs(spec: StepSpec) -> None:
    for pat in spec.clear_globs_before:
        for p in OUT.glob(pat):
            print(f"[clean] removing stale checkpoint {p.name}", flush=True)
            p.unlink()


def main() -> None:
    ap = argparse.ArgumentParser(description="Overnight P04 GPU & Cascade Remediation Runner")
    ap.add_argument("--tier", choices=("1", "2", "all"), default="1")
    ap.add_argument("--dry-run", action="store_true", help="Print plan, verify scripts exist, and exit")
    ap.add_argument("--resume", action="store_true", help="Skip steps marked status=ok in run log")
    ap.add_argument("--force", action="store_true", help="Run all selected steps even if logged ok")
    ap.add_argument("--skip-cpu-cascade", action="store_true", help="Skip CPU-only cascade steps")
    ap.add_argument("--with-hodge-all", action="store_true", help="Include remaining 10 models p04_hodge --skip-vorticity in Tier 2")
    ap.add_argument("--max-gpu-workers", type=int, default=2, choices=(1, 2))
    ap.add_argument("--cache-root", default=os.environ.get("P04_CACHE_ROOT", ""), help="External read-only cache root")
    args = ap.parse_args()

    cache_root = args.cache_root

    all_steps = _build_steps(args)
    run_log = _load_run_log()
    completed = set() if args.force else {k for k, v in run_log.get("steps", {}).items() if v.get("status") == "ok"}

    missing_scripts = sorted({
        cmd[0]
        for s in all_steps
        for cmd in s.cmds
        if not (ROOT / cmd[0]).is_file()
    })
    if missing_scripts:
        raise FileNotFoundError(f"Missing target scripts: {missing_scripts}")

    active_steps = [s for s in all_steps if not (args.resume and s.step_id in completed)]
    est_seq = sum(s.est_sec for s in active_steps)
    est_par = _estimate_wall_clock(active_steps, args.max_gpu_workers)

    print(
        f"P04 Remediation Plan (tier={args.tier}, max_gpu_workers={args.max_gpu_workers}, "
        f"cache_root={cache_root or '<local>'}, steps={len(active_steps)}/{len(all_steps)})",
        flush=True,
    )
    print(f"Estimated wall clock: parallel={_format_duration(est_par)} | sequential={_format_duration(est_seq)}", flush=True)

    cur_stage = None
    for s in all_steps:
        if s.stage != cur_stage:
            cur_stage = s.stage
            print(f"\n=== {cur_stage} ===", flush=True)
        mark = "SKIP(done)" if (args.resume and s.step_id in completed) else "RUN"
        cmds_str = " && ".join(" ".join(c) for c in s.cmds)
        print(f"  [{mark:10s}] {s.step_id:34s} ({s.mode:13s}, ~{s.est_sec:6.0f}s) -> {cmds_str}", flush=True)

    if args.dry_run:
        print("\nDRY_RUN_OK: all referenced scripts verified on disk.", flush=True)
        return

    base_env = os.environ.copy()
    if cache_root:
        base_env["P04_CACHE_ROOT"] = cache_root
    base_env.setdefault("PYTHONUNBUFFERED", "1")

    t_session = time.time()
    i = 0
    while i < len(active_steps):
        st = active_steps[i]
        if st.mode == "single_gpu":
            batch: list[StepSpec] = []
            while i < len(active_steps) and active_steps[i].mode == "single_gpu" and active_steps[i].stage == st.stage:
                batch.append(active_steps[i])
                i += 1
            _exec_single_gpu_batch(batch, base_env, args.max_gpu_workers, run_log)
            continue

        _clear_step_globs(st)
        if st.mode == "paired_shards":
            # Both GPUs must stay visible for scripts indexing cuda:{args.shard}.
            envs = []
            if "--gpu" in st.cmds[0]:
                envs = [{**base_env, "CUDA_VISIBLE_DEVICES": "0"}, {**base_env, "CUDA_VISIBLE_DEVICES": "1"}]
            else:
                envs = [{**base_env, "CUDA_VISIBLE_DEVICES": "0,1"}, {**base_env, "CUDA_VISIBLE_DEVICES": "0,1"}]
            t0 = time.time()
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_gpu_workers) as pool:
                futs = [
                    pool.submit(_run_subprocess, st.cmds[idx], envs[idx], f"{st.step_id}[s{idx}]")
                    for idx in range(len(st.cmds))
                ]
                rcs = [f.result()[0] for f in futs]
            elapsed = time.time() - t0
            rc = 0 if all(r == 0 for r in rcs) else max(r for r in rcs if r != 0)
        elif st.mode == "data_parallel":
            env = {**base_env, "CUDA_VISIBLE_DEVICES": "0,1"}
            rc, elapsed = _run_subprocess(st.cmds[0], env, st.step_id)
        else:
            rc, elapsed = _run_subprocess(st.cmds[0], base_env, st.step_id)

        run_log["steps"][st.step_id] = {
            "status": "ok" if rc == 0 else "failed",
            "returncode": rc,
            "elapsed_sec": round(elapsed, 2),
            "finished_utc": datetime.now(timezone.utc).isoformat(),
        }
        _save_run_log(run_log)
        if rc != 0:
            raise RuntimeError(f"Step {st.step_id} failed with rc={rc}")
        i += 1

    total_elapsed = time.time() - t_session
    run_log.setdefault("runs", []).append({
        "tier": args.tier,
        "elapsed_sec": round(total_elapsed, 2),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    })
    _save_run_log(run_log)
    print(f"\nALL SELECTED REMEDIATION STEPS SUCCEEDED in {_format_duration(total_elapsed)}.", flush=True)


if __name__ == "__main__":
    main()
