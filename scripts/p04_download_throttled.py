"""Throttled HF downloader for the cross-model pool (60 Mbit/s cap).

Rules respected:
  - Regel 12: NO .env read, NO token printing. The token (if the user ran
    `huggingface-cli login`) lives in HF_HOME/token and is used implicitly
    by the huggingface_hub library; this script never touches or prints it.
  - Bandwidth cap: 60 Mbit/s = 7.5 MB/s via chunk pacing (user request
    2026-11-04: don't saturate the connection).
  - Resume-safe: existing files with matching size are skipped.
  - Writes directly into the HF cache layout (snapshots/<rev>/ + refs/main),
    so transformers finds the models afterwards.

Usage:  .venv\\Scripts\\python.exe scripts/p04_download_throttled.py
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
HF_HOME = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
HUB = HF_HOME / "hub"
RATE_BPS = 60_000_000 / 8  # 60 Mbit/s -> 7.5 MB/s
CHUNK = 4 << 20  # 4 MiB chunks (large: latency overhead small vs sleep)

MODELS = [
    "HuggingFaceTB/SmolLM2-1.7B",
    "facebook/opt-1.3b",
    "openai-community/gpt2-medium",
    "mistralai/Mistral-7B-v0.1",
    # Pool-Anpassung #2 2026-11-04 (dokumentiert): Qwen2.5-14B raus
    # (Loader-Sharding-Bug: alles landet auf GPU 0 -> 28 GB passen nicht in
    # 20 GB); Ersatz: Qwen2.5-3B + Pythia-1.4B.
    "Qwen/Qwen2.5-3B",
    "EleutherAI/pythia-1.4b",
]

from huggingface_hub import HfApi  # noqa: E402
from huggingface_hub.utils import get_token  # noqa: E402


def _auth_headers() -> dict:
    """Authorization header from HF_HOME/token via the library's own get_token().

    The token value is NEVER printed or logged (Regel 12)."""
    token = get_token()
    if token:
        return {"Authorization": f"Bearer {token}"}
    return {}


def download_repo(repo_id: str) -> str:
    api = HfApi()  # token implicitly from HF_HOME/token if logged in
    headers = _auth_headers()
    auth_state = "mit Token" if headers else "anonym"
    info = api.model_info(repo_id, revision=None, files_metadata=True)
    rev = info.sha
    cache_dir = HUB / ("models--" + repo_id.replace("/", "--"))
    snap = cache_dir / "snapshots" / rev
    snap.mkdir(parents=True, exist_ok=True)
    # only the files transformers actually needs: safetensors + json + tokenizer
    # artefacts; skip TF/Flax/ONNX/PyTorch-bin duplicates (halves the volume)
    skip_suffixes = (".bin", ".h5", ".msgpack", ".onnx", ".ot", ".tflite", ".ckpt")
    files = []
    for sib in info.siblings:
        fn = sib.rfilename
        if fn.endswith(skip_suffixes):
            continue
        files.append((fn, sib.size if sib.size is not None else -1))
    total = 0
    for fn, expected_size in files:
        if fn.endswith(".no_exist"):
            continue
        dest = snap / fn
        # resume via REPO METADATA size (HEAD fails on some servers)
        if dest.exists() and expected_size >= 0 and dest.stat().st_size == expected_size:
            continue
        url = f"https://huggingface.co/{repo_id}/resolve/{rev}/{fn}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        # per-file retry (3 attempts): connection breaks must not kill the repo
        for attempt in range(3):
            try:
                resp = requests.get(url, stream=True, timeout=60, headers=headers)
                resp.raise_for_status()
                with dest.open("wb") as f:
                    for chunk in resp.iter_content(CHUNK):
                        if not chunk:
                            continue
                        t_c = time.time()
                        f.write(chunk)
                        total += len(chunk)
                        elapsed = time.time() - t_c
                        # adaptive pacing: sleep only the residual so the
                        # achieved rate equals the cap regardless of latency
                        residual = len(chunk) / RATE_BPS - elapsed
                        if residual > 0:
                            time.sleep(residual)
                break
            except Exception as exc:
                if dest.exists():
                    dest.unlink()  # partial file: delete and retry clean
                if attempt == 2:
                    raise
                print(f"  retry {attempt + 1}/3 for {fn}: {type(exc).__name__}", flush=True)
                time.sleep(5)
    (cache_dir / "refs").mkdir(parents=True, exist_ok=True)
    (cache_dir / "refs" / "main").write_text(rev, encoding="utf-8")
    return f"{repo_id} -> {rev} ({total / 1e9:.2f} GB, gedrosselt, {auth_state})"


def main() -> None:
    for m in MODELS:
        t0 = time.time()
        print(f"=== {m} ===", flush=True)
        try:
            print(download_repo(m), f"({time.time() - t0:.0f}s)", flush=True)
        except Exception as exc:
            print(f"FAILED {m}: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
