"""P04 gauge counterprobe (G3-E) + soft-degeneracy measurement (K30).

Settles the pre-registered question whether the softmax-shift direction
ell = W_U^{-1}(R . 1) is an exact or only approximate degeneracy, and
measures the LLM's observability spectrum W_U^T G(f_bar) W_U.

Theory (P04-D-011/014, prereg): generically 1 notin im(W_U) -> ell = {0};
the shift direction appears only as SOFT degeneracy with the smallest
singular value of W_U^T G(f_bar) W_U ~ sin^2(angle(1, im W_U)) * ||1||^2.

Measured here (model load only, NO forwards):
  - ||P_im 1 - 1|| / ||1||  (projection of the uniform direction onto im(W_U);
    0 = exact degeneracy, 1 = no degeneracy)
  - spectrum of Q = W_U^T diag(f_bar) W_U - (W_U^T f_bar)(W_U^T f_bar)^T
    (2048 x 2048, computed without materialising G via elementwise scaling)
  - smallest singular value and its gap -> soft-degeneracy scale tau_gauge

f_bar = corpus-mean softmax (from mrpc_y.f16, data-parallel on both GPUs).

Outputs: results/P04_phase2_quotient/gauge.json
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "results" / "paraphrase_classes"
OUT = ROOT / "results" / "P04_phase2_quotient"
VOCAB = 130560
N = 5344
SEED = 20261103
MODEL = "openbmb/MiniCPM5-2B"


def main() -> None:
    t0 = time.time()
    y = np.memmap(BASE / "mrpc_y.f16", dtype=np.float16, mode="r", shape=(N, VOCAB))

    # corpus-mean softmax f_bar (data-parallel, both GPUs)
    devs = [torch.device("cuda:0"), torch.device("cuda:1")]
    acc = [torch.zeros(VOCAB, dtype=torch.float64, device=d) for d in devs]
    block = 1024
    for i in range(0, N, block):
        dev = devs[(i // block) % 2]
        yb = torch.from_numpy(np.asarray(y[i : i + block]).copy()).to(dev).float()
        yb = torch.exp(yb - yb.max(dim=1, keepdim=True).values)
        yb = yb / yb.sum(dim=1, keepdim=True)
        acc[(i // block) % 2] += yb.sum(dim=0).double()
    fbar = ((acc[0] + acc[1].to(devs[0])) / N).cpu().numpy().astype(np.float64)
    del acc

    # load the pinned model's lm_head (W_U); no forwards
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        revision="f97400052a43d642bbc6e9975e2397e3ae6a6b52",
        dtype=torch.bfloat16,
        trust_remote_code=True,
        local_files_only=True,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    WU = model.lm_head.weight.detach().float().numpy()  # (V, 2048)
    del model
    print(f"W_U loaded: {WU.shape} ({time.time()-t0:.1f}s)")

    # exact degeneracy: ||P_im(W_U) 1 - 1|| / ||1||
    gram_inv = np.linalg.inv(WU.T @ WU + 1e-12 * np.eye(WU.shape[1]))
    proj = WU @ (gram_inv @ (WU.T @ np.ones(VOCAB)))
    resid = np.linalg.norm(proj - np.ones(VOCAB)) / np.linalg.norm(np.ones(VOCAB))
    print(f"||P_im 1 - 1||/||1|| = {resid:.4g} (0 = exact degeneracy, 1 = no degeneracy)")

    # Q = W_U^T diag(f_bar) W_U - (W_U^T f_bar)(W_U^T f_bar)^T  (2048 x 2048)
    scaled = fbar[:, None] * WU  # (V, 2048) elementwise, no G materialised
    Q = WU.T @ scaled
    wuf = WU.T @ fbar
    Q = Q - np.outer(wuf, wuf)
    Q = (Q + Q.T) / 2
    lam, _ = np.linalg.eigh(Q)
    lam = lam[::-1]  # descending
    smin = float(lam[-1])
    gap = float(lam[-2] - lam[-1]) if len(lam) > 1 else 0.0
    print(f"Q spectrum: max={lam[0]:.4g}, min={smin:.4g}, gap(min)={gap:.4g}")

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_phase2_gauge.py",
        "status": "exploratory (G3-E counterprobe + K30 soft degeneracy; no forwards, model load only)",
        "model": MODEL,
        "revision": "f97400052a43d642bbc6e9975e2397e3ae6a6b52",
        "exact_degeneracy": {
            "residual_norm_Pim_1_minus_1": resid,
            "interpretation": (
                "exact shift degeneracy (ell != {0}) iff residual ~ 0; generic expectation "
                "(1 notin im(W_U)) is residual ~ 1"
            ),
        },
        "soft_degeneracy": {
            "q_min_singular_value": smin,
            "gap_to_next": gap,
            "q_max": float(lam[0]),
            "condition_q": float(lam[0] / max(abs(smin), 1e-300)),
            "interpretation": "smallest singular value of the Fisher form = soft-gauge scale; "
            "directions below it are behaviourally nearly invisible",
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "gauge.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"written: {OUT / 'gauge.json'} ({result['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
