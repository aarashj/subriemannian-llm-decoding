"""Download the small cross-model pool (K7, n>=12).

Regel 12: der HF-Token wird NIE gelesen-ausgegeben oder geloggt. Falls die
Projekt-.env eine Zeile `hf_token=<...>` enthält, lädt DIESES SKRIPT sie zur
Laufzeit und übergibt den Wert direkt an den HF-Client (kein Druck, kein Log).
Ohne .env läuft der Download unauthentifiziert (Rate-Limit).

Resume-safe (snapshot_download skips existing files).

Usage:  .venv\\Scripts\\python.exe scripts/p04_download_models.py
"""

from __future__ import annotations

import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODELS = [
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen2.5-1.5B",
    "TinyLlama/TinyLlama_v1.1",
    "HuggingFaceTB/SmolLM2-1.7B",
    "facebook/opt-1.3b",
    "openai-community/gpt2-medium",
    # Pool-Anpassung 2026-11-04 (dokumentiert): falcon-7B + Phi-3.5-mini fallen
    # aus (Remote-Code inkompatibel mit gepinntem transformers 5.20.2);
    # Mistral-7B rückt nach (Kern-Architektur, ungated, P04-E-MODEL-001-Liste).
    "mistralai/Mistral-7B-v0.1",
]


def _env_token() -> str | bool:
    """Token from the project .env at runtime, WITHOUT printing anything."""
    if "HF_TOKEN" in os.environ and os.environ["HF_TOKEN"].strip():
        return os.environ["HF_TOKEN"].strip()
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("hf_token="):
                value = line.split("=", 1)[1].strip().strip('"').strip("'")
                if value:
                    return value
    return False


def main() -> None:
    from huggingface_hub import snapshot_download

    token = _env_token()
    print(f"token: {'gesetzt (Wert nicht angezeigt)' if token else 'keiner (unauthentifiziert)'}", flush=True)
    for m in MODELS:
        t0 = time.time()
        print(f"=== {m} ===", flush=True)
        try:
            path = snapshot_download(repo_id=m, token=token)
            print(f"OK -> {path} ({time.time() - t0:.0f}s)", flush=True)
        except Exception as exc:
            print(f"FAILED {m}: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
