"""P04 cross-model hlast analysis (L5): dominance + norm statistics per model.

Runs after the hlast extractions (n=12 pool). Replicates the weak-signal check
on the FINAL-layer last-token hidden states: dominance
P(d(human pair) < d(random pair)) per model family.

Pre-registered verdict rule (GATE-06): signal universal iff >= 8/12
independent families show dominance >= 0.75 (hmean preliminary already gives
7/7 with the layer-stack final layer; hlast is the authoritative K23 quantity).

Memory-disciplined: f32, chunked, 2 workers, subset support.
Outputs: results/P04_phase2_quotient/hlast_crossmodel.json
"""

from __future__ import annotations

import argparse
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
THRESHOLD = 0.75
N_CONSISTENT = 8  # >= 8 of 12 = universal per prereg

# (file pattern, slug) for the 12-model pool
# Pool-Anpassungen 2026-11-04 (dokumentiert, s. p04_download_throttled.py):
# falcon-7B/Phi-3.5 (Remote-Code-Inkompatibilitaet transformers 5.20.2) und
# Qwen2.5-14B (Loader-Sharding-Bug) raus; Mistral-7B, Qwen2.5-3B, Pythia-1.4B rein.
MODELS = [
    ("mrpc_openbmb_MiniCPM5-2B_hlast.npy", "minicpm5_2b"),
    ("mrpc_Qwen_Qwen2.5-0.5B_hlast.npy", "qwen2.5_0.5b"),
    ("mrpc_Qwen_Qwen2.5-1.5B_hlast.npy", "qwen2.5_1.5b"),
    ("mrpc_THUDM_glm-edge-1.5b-chat_hlast.npy", "glm_edge_1.5b"),
    ("mrpc_TinyLlama_TinyLlama_v1.1_hlast.npy", "tinyllama_1.1b"),
    ("mrpc_deepseek-ai_DeepSeek-R1-Distill-Llama-8B_hlast.npy", "ds_r1_llama_8b"),
    ("mrpc_HuggingFaceTB_SmolLM2-1.7B_hlast.npy", "smollm2_1.7b"),
    ("mrpc_facebook_opt-1.3b_hlast.npy", "opt_1.3b"),
    ("mrpc_openai-community_gpt2-medium_hlast.npy", "gpt2_medium"),
    ("mrpc_mistralai_Mistral-7B-v0.1_hlast.npy", "mistral_7b"),
    ("mrpc_Qwen_Qwen2.5-3B_hlast.npy", "qwen2.5_3b"),
    ("mrpc_EleutherAI_pythia-1.4b_hlast.npy", "pythia_1.4b"),
]


def worker(args):
    fname, slug, pairs_human, pairs_rand = args
    p = resolve_paraphrase(fname)
    if not p.exists():
        return slug, {"status": "MISSING"}
    X = np.load(p, mmap_mode="r")
    if X.ndim == 3:
        X = X[:, -1, :]
    X = np.asarray(X[:N], dtype=np.float32)
    norms = np.linalg.norm(X, axis=1)

    def pair_dist(pairs: np.ndarray) -> np.ndarray:
        a = np.asarray(X[pairs[:, 0]], dtype=np.float32)
        b = np.asarray(X[pairs[:, 1]], dtype=np.float32)
        out = np.linalg.norm(a - b, axis=1)
        del a, b
        return out

    d_h = pair_dist(pairs_human)
    chunk = 10_000
    dom_total = 0
    med_r_parts = []
    for c in range(0, len(pairs_rand), chunk):
        dr = pair_dist(pairs_rand[c : c + chunk])
        for r0 in range(0, len(d_h), 2000):
            block = d_h[r0 : r0 + 2000, None] < dr[None, :]
            dom_total += int(block.sum())
            del block
        med_r_parts.append(np.median(dr) * len(dr))
        del dr
    dominance = float(dom_total / (len(pairs_rand) * len(pairs_human)))
    med_r = float(np.sum(med_r_parts) / len(pairs_rand))
    del X
    return slug, {
        "dim": int(X_shape_d(fname)) if False else 0,
        "mean_norm": float(norms.mean()),
        "median_norm": float(np.median(norms)),
        "median_d_human": float(np.median(d_h)),
        "median_d_random": med_r,
        "dominance_P_human_lt_random": dominance,
        "passes_threshold_075": bool(dominance >= THRESHOLD),
    }


def X_shape_d(fname: str) -> int:
    p = resolve_paraphrase(fname)
    if not p.exists():
        return 0
    return int(np.load(p, mmap_mode="r").shape[-1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slugs", default="")
    args = ap.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(SEED)
    pairs_rand = rng.integers(0, N, size=(N_RAND, 2))
    pairs_rand = pairs_rand[pairs_rand[:, 0] != pairs_rand[:, 1]]
    OUT.mkdir(parents=True, exist_ok=True)
    texts = json.loads(resolve_paraphrase("mrpc_texts.json").read_text(encoding="utf-8"))
    pairs_human = np.array(
        [(int(i), int(j)) for i, j in texts["pairs"] if int(i) < N and int(j) < N], dtype=np.int64
    )

    todo = MODELS
    if args.slugs:
        wanted = {s.strip() for s in args.slugs.split(",") if s.strip()}
        todo = [(f, s) for f, s in MODELS if s in wanted]

    with mp.Pool(processes=min(len(todo), 2)) as pool:
        items = pool.map(worker, [(f, s, pairs_human, pairs_rand) for f, s in todo])

    results = {slug: res for slug, res in items}
    present = {s: r for s, r in items if "dominance_P_human_lt_random" in r}
    n_pass = sum(1 for r in present.values() if r["passes_threshold_075"])
    verdict = (
        "UNIVERSAL"
        if len(present) >= 12 and n_pass >= N_CONSISTENT
        else ("PRELIMINARY" if len(present) < 12 else "MODEL_SPECIFIC_OR_INCONCLUSIVE")
    )
    for slug, r in sorted(present.items()):
        print(f"{slug}: dom={r['dominance_P_human_lt_random']:.3f} "
              f"(pass={r['passes_threshold_075']})", flush=True)
    for slug, r in sorted(items):
        if "dominance_P_human_lt_random" not in r:
            print(f"{slug}: MISSING", flush=True)

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_crossmodel_hlast.py",
        "status": "hlast (final layer, last token); human pairs = validation score only",
        "seed": SEED,
        "threshold": THRESHOLD,
        "n_present": len(present),
        "n_pass": n_pass,
        "verdict_rule": f">= {N_CONSISTENT}/12 with dominance >= {THRESHOLD}",
        "verdict": verdict,
        "results": results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "hlast_crossmodel.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"verdict: {verdict} ({n_pass}/{len(present)} present)", flush=True)
    print(f"written: {OUT / 'hlast_crossmodel.json'}")


if __name__ == "__main__":
    main()
