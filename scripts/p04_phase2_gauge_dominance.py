"""P04 round-2 candidate test 1: does gauge reduction sharpen the semantic
signal? (GATE-07 authorised round 2; yardstick = universal dominance.)

Hypothesis (pre-registered in this script): the gauge directions (shift
R*1, scale R_+) are behaviourally blind (P04-D-014; 94% ell-finding) and
dilute the semantic gradient in raw hidden states. Removing them
(centering = shift-gauge, RMS-normalisation = scale-gauge) should INCREASE
the human-vs-random dominance at all models.

Verdict rule (consistent with GATE-07 style): gauge-reduction sharpens the
signal iff dominance improves in >= 8/12 families.

Zero forwards: uses the cached hlast files only.
Output: results/P04_phase2_quotient/gauge_dominance.json
"""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from token_topology.paths import resolve_paraphrase

OUT = ROOT / "results" / "P04_phase2_quotient"
SEED = 20261103
N = 5344
N_RAND = 100_000

MODELS = [
    ("mrpc_openbmb_MiniCPM5-2B_hlast.npy", "minicpm5_2b"),
    ("mrpc_Qwen_Qwen2.5-0.5B_hlast.npy", "qwen2.5_0.5b"),
    ("mrpc_Qwen_Qwen2.5-1.5B_hlast.npy", "qwen2.5_1.5b"),
    ("mrpc_Qwen_Qwen2.5-3B_hlast.npy", "qwen2.5_3b"),
    ("mrpc_THUDM_glm-edge-1.5b-chat_hlast.npy", "glm_edge_1.5b"),
    ("mrpc_TinyLlama_TinyLlama_v1.1_hlast.npy", "tinyllama_1.1b"),
    ("mrpc_deepseek-ai_DeepSeek-R1-Distill-Llama-8B_hlast.npy", "ds_r1_llama_8b"),
    ("mrpc_HuggingFaceTB_SmolLM2-1.7B_hlast.npy", "smollm2_1.7b"),
    ("mrpc_facebook_opt-1.3b_hlast.npy", "opt_1.3b"),
    ("mrpc_openai-community_gpt2-medium_hlast.npy", "gpt2_medium"),
    ("mrpc_mistralai_Mistral-7B-v0.1_hlast.npy", "mistral_7b"),
    ("mrpc_EleutherAI_pythia-1.4b_hlast.npy", "pythia_1.4b"),
]


def dominance(X: np.ndarray, ph: np.ndarray, pr: np.ndarray) -> float:
    def pd_(pairs):
        return np.linalg.norm(
            np.asarray(X[pairs[:, 0]], dtype=np.float32) - np.asarray(X[pairs[:, 1]], dtype=np.float32),
            axis=1,
        )

    dh = pd_(ph)
    dt = 0
    for c in range(0, len(pr), 10_000):
        dr = pd_(pr[c : c + 10_000])
        for r0 in range(0, len(dh), 2000):
            dt += int((dh[r0 : r0 + 2000, None] < dr[None, :]).sum())
    return float(dt / (len(pr) * len(ph)))


def worker(args):
    fname, slug, ph, pr = args
    p = resolve_paraphrase(fname)
    if not p.exists():
        return slug, {"status": "MISSING"}
    X = np.asarray(np.load(p, mmap_mode="r")[:N], dtype=np.float32)
    d = X.shape[-1]
    # True per-token shift-gauge removal: project out R*1 (subtract per-vector coordinate mean)
    Xs_shift = X - X.mean(axis=1, keepdims=True)
    rms_shift = np.sqrt((Xs_shift * Xs_shift).mean(axis=1, keepdims=True)) + 1e-12
    Xn_shift = Xs_shift / rms_shift * np.sqrt(d)  # shift + RMS-scale gauge removed
    rms_raw = np.sqrt((X * X).mean(axis=1, keepdims=True)) + 1e-12
    Xn_scale_only = X / rms_raw * np.sqrt(d)  # pure RMS scale-gauge removal (reference)

    dom_raw = dominance(X, ph, pr)
    dom_shift = dominance(Xs_shift, ph, pr)
    dom_norm_shift = dominance(Xn_shift, ph, pr)
    dom_norm_scale_only = dominance(Xn_scale_only, ph, pr)
    del X
    return slug, {
        "dim": d,
        "dominance_raw": dom_raw,
        "dominance_centered": dom_shift,
        "dominance_rmsnormed": dom_norm_shift,
        "dominance_rmsnormed_scale_only": dom_norm_scale_only,
        "delta_centered": dom_shift - dom_raw,
        "delta_normed": dom_norm_shift - dom_raw,
        "delta_normed_scale_only": dom_norm_scale_only - dom_raw,
    }


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    pr = rng.integers(0, N, size=(N_RAND, 2))
    pr = pr[pr[:, 0] != pr[:, 1]]
    texts = json.loads(resolve_paraphrase("mrpc_texts.json").read_text(encoding="utf-8"))
    ph = np.array([(int(i), int(j)) for i, j in texts["pairs"] if int(i) < N and int(j) < N], dtype=np.int64)

    with mp.Pool(processes=min(len(MODELS), 2)) as pool:
        items = pool.map(worker, [(f, s, ph, pr) for f, s in MODELS])

    results = {s: r for s, r in items}
    present = {s: r for s, r in items if "dominance_raw" in r}
    n_cent_better = sum(1 for r in present.values() if r["delta_centered"] > 0)
    n_norm_better = sum(1 for r in present.values() if r["delta_normed"] > 0)
    for slug, r in sorted(present.items()):
        print(f"{slug}: raw={r['dominance_raw']:.3f} cent={r['dominance_centered']:.3f} "
              f"norm={r['dominance_rmsnormed']:.3f} (d_c={r['delta_centered']:+.3f}, d_n={r['delta_normed']:+.3f})", flush=True)
    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_phase2_gauge_dominance.py",
        "status": "round-2 candidate test 1 (GATE-07); zero forwards; gauge reduction = centering + RMS-normalisation",
        "seed": SEED,
        "n_present": len(present),
        "n_centering_better": n_cent_better,
        "n_norming_better": n_norm_better,
        "verdict_rule": "sharpens iff >= 8/12 improve",
        "results": results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "gauge_dominance.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"centering better in {n_cent_better}/12; norming better in {n_norm_better}/12", flush=True)


if __name__ == "__main__":
    main()
