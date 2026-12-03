"""P04 cross-model: extract and save W_U (unembedding) per model.

One load per model; saves (V, d) float32. Resume-safe.

Usage:  .venv\\Scripts\\python.exe scripts/p04_save_wu.py --model <name> --slug <slug>
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "P04_phase2_quotient"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--slug", required=True)
    args = ap.parse_args()
    t0 = time.time()

    out = OUT / f"W_U_{args.slug}.npy"
    if out.exists():
        print("SKIPPED_EXISTS", flush=True)
        return

    from token_topology.extraction.model_loader import resolve_hf_revision

    revision = resolve_hf_revision(args.model)
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(
        args.model, revision=revision, dtype=torch.bfloat16, trust_remote_code=True,
        local_files_only=True, device_map="cpu", low_cpu_mem_usage=True,
    )
    W = m.lm_head.weight.detach().float().numpy()
    np.save(out, W)
    print(f"DONE {args.model} W_U={W.shape} rev={revision} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
