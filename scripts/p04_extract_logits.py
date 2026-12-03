"""P04 cross-model: per-model next-token LOGITS extraction (y cache).

One forward per MRPC sentence, saving the full logits as (5344, V) f16 -
the cross-model analogue of mrpc_y.f16, needed for per-model Fisher
spectra (G(h) needs p(h) = softmax(W_U h) at ARBITRARY perturbed points,
which cached hlast alone cannot provide).

Resume-safe: skips models whose y-cache + manifest exist.

Usage:  .venv\\Scripts\\python.exe scripts/p04_extract_logits.py --model <name> --slug <slug>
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
OUT = ROOT / "results" / "P04_phase2_quotient"
SEED = 20261103
N = 5344
BATCH = 32
MAX_SEQ = 48


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--force", action="store_true", help="Overwrite existing y.npy and W_U even if present locally")
    args = ap.parse_args()
    t0 = time.time()

    BASE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    out_y = BASE / f"mrpc_{args.slug}_y.npy"
    manifest = BASE / f"mrpc_{args.slug}_y_manifest.json"
    if not args.force and out_y.exists() and manifest.exists():
        print("SKIPPED_EXISTS", flush=True)
        return

    from token_topology.config import ModelConfig
    from token_topology.extraction.model_loader import load_model_and_tokenizer, resolve_hf_revision

    revision = resolve_hf_revision(args.model)
    cfg = ModelConfig(name_or_path=args.model, revision=revision, precision="bfloat16", trust_remote_code=True)
    bundle = load_model_and_tokenizer(cfg, seed=SEED, multi_gpu_mode="auto")
    model = bundle.model
    tok = bundle.tokenizer
    tok.padding_side = "right"  # last_idx = mask.sum(1)-1 requires right-padding!
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    V = model.config.vocab_size

    texts = json.loads(resolve_paraphrase("mrpc_texts.json").read_text(encoding="utf-8"))["texts"][:N]
    ybuf = np.zeros((N, V), dtype=np.float16)
    with torch.no_grad():
        for s in range(0, N, BATCH):
            batch = texts[s : s + BATCH]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=MAX_SEQ)
            ids = enc["input_ids"].to(bundle.device)
            mask = enc["attention_mask"].to(bundle.device)
            out = model(ids, attention_mask=mask, use_cache=False)
            logits = out.logits.float()  # (B, L, V)
            last_idx = (mask.sum(dim=1) - 1).long()
            ybuf[s : s + len(batch)] = logits[torch.arange(len(batch)), last_idx].half().cpu().numpy()
            del out, logits
            if (s // BATCH) % 25 == 0:
                print(f"  {s}/{N} ({time.time() - t0:.0f}s)", flush=True)

    np.save(out_y, ybuf)
    # merge W_U extraction into the SAME model load (efficiency: 11 loads saved)
    wu_out = OUT / f"W_U_{args.slug}.npy"
    if args.force or not wu_out.exists():
        W = model.lm_head.weight.detach().float().cpu().numpy()
        np.save(wu_out, W)
        print(f"W_U saved ({W.shape})", flush=True)
    h = hashlib.sha256()
    with out_y.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    m = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": "scripts/p04_extract_logits.py",
        "model": args.model, "slug": args.slug, "revision": revision,
        "vocab_size": V, "rows": N, "dtype": "float16", "padding_side": "right",
        "semantics": "full next-token logits at the last real prompt token (pre softmax; padding_side=right)",
        "sha256": h.hexdigest(), "elapsed_sec": round(time.time() - t0, 1),
    }
    manifest.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE {args.model} V={V} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
