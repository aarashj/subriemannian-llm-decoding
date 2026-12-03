"""P04 cross-model hlast extraction (L5, K23): per-model final-block hidden
state at the last prompt token, replicating save_all_sources.py semantics.

PREREG-P04-20261103 section 4/8 (n >= 12 independent model families; seeds
never count as n). Resume-enabled: skips models whose output + manifest exist.

Usage:
  .venv\\Scripts\\python.exe scripts/p04_extract_hlast.py --model Qwen/Qwen2.5-0.5B
  .venv\\Scripts\\python.exe scripts/p04_extract_hlast.py --all   (driver list)

Outputs per model: results/paraphrase_classes/mrpc_<slug>_hlast.npy (f16)
+ mrpc_<slug>_hlast_manifest.json (revision, dtype, sha256, row count).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from token_topology.paths import resolve_paraphrase

BASE = ROOT / "results" / "paraphrase_classes"
SEED = 20261103
MAX_SEQ = 48
BATCH = 64

MODELS = [
    ("Qwen/Qwen2.5-0.5B", "qwen2.5_0.5b"),
    ("Qwen/Qwen2.5-1.5B", "qwen2.5_1.5b"),
    ("TinyLlama/TinyLlama_v1.1", "tinyllama_1.1b"),
    ("HuggingFaceTB/SmolLM2-1.7B", "smollm2_1.7b"),
    ("facebook/opt-1.3b", "opt_1.3b"),
    ("openai-community/gpt2-medium", "gpt2_medium"),
    ("microsoft/Phi-3.5-mini-instruct", "phi3.5_mini"),
    ("THUDM/glm-edge-1.5b-chat", "glm_edge_1.5b"),
    ("tiiuae/falcon-7b", "falcon_7b"),
    ("deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "ds_r1_llama_8b"),
    ("Qwen/Qwen2.5-14B-Instruct-1M", "qwen2.5_14b"),
    ("openbmb/MiniCPM5-2B", "minicpm5_2b"),
]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_one(model_name: str, slug: str, *, force: bool = False) -> dict:
    BASE.mkdir(parents=True, exist_ok=True)
    out_npy = BASE / f"mrpc_{slug}_hlast.npy"
    out_manifest = BASE / f"mrpc_{slug}_hlast_manifest.json"
    if not force and out_npy.exists() and out_manifest.exists():
        return {"model": model_name, "status": "SKIPPED_EXISTS", "file": str(out_npy)}

    from token_topology.config import ModelConfig
    from token_topology.extraction.model_loader import load_model_and_tokenizer, resolve_hf_revision

    t0 = time.time()
    revision = resolve_hf_revision(model_name)
    cfg = ModelConfig(name_or_path=model_name, revision=revision, precision="bfloat16", trust_remote_code=True)
    bundle = load_model_and_tokenizer(cfg, seed=SEED, multi_gpu_mode="auto")
    tok = bundle.tokenizer
    tok = bundle.tokenizer
    tok.padding_side = "right"  # last_idx = mask.sum(1)-1 requires right-padding!
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    texts = json.loads(resolve_paraphrase("mrpc_texts.json").read_text(encoding="utf-8"))["texts"]
    n = len(texts)
    hlast = np.zeros((n, bundle.model.config.hidden_size), dtype=np.float16)

    with torch.no_grad():
        for s in range(0, n, BATCH):
            batch = texts[s : s + BATCH]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=MAX_SEQ)
            ids = enc["input_ids"].to(bundle.device)
            mask = enc["attention_mask"].to(bundle.device)
            out = bundle.model(ids, attention_mask=mask, output_hidden_states=True)
            h = out.hidden_states[-1]  # (B, L, d) final block, pre final norm
            last_idx = (mask.sum(dim=1) - 1).long()
            hlast[s : s + len(batch)] = h[torch.arange(len(batch)), last_idx].float().cpu().numpy().astype(np.float16)
            del out, h

    np.save(out_npy, hlast)
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_extract_hlast.py",
        "model": model_name,
        "slug": slug,
        "revision": revision or bundle.revision,
        "dtype": "float16",
        "padding_side": "right",
        "hidden_size": int(bundle.model.config.hidden_size),
        "rows": n,
        "semantics": "final transformer hidden_states[-1] at the last real prompt token (post final norm in HF CausalLM; padding_side=right)",
        "seed": SEED,
        "max_seq": MAX_SEQ,
        "batch": BATCH,
        "multi_gpu_strategy": bundle.multi_gpu_strategy,
        "sha256": file_sha256(out_npy),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"model": model_name, "status": "DONE", "file": str(out_npy), **manifest}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--slug", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--force", action="store_true", help="Overwrite existing output even if present locally")
    args = ap.parse_args()

    todo = MODELS if args.all else [(args.model, args.slug or (args.model.replace("/", "_") if args.model else ""))]
    if not args.all and not args.model:
        raise SystemExit("pass --model or --all")
    for model_name, slug in todo:
        print(f"=== {model_name} ({slug}) ===", flush=True)
        try:
            res = extract_one(model_name, slug, force=args.force)
            print(json.dumps({k: res.get(k) for k in ("status", "model", "hidden_size", "revision", "elapsed_sec")}, ensure_ascii=False), flush=True)
        except Exception as exc:
            print(f"FAILED {model_name}: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
