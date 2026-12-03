"""
Reproducibility utilities: deterministic seeding and scientific provenance tracking.
"""

from __future__ import annotations

import hashlib
import json
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch


def stable_hash_int(value: str, modulus: int = 2**31 - 1) -> int:
    """
    Process-stable replacement for Python's salted built-in hash().

    Python randomizes string hashes per interpreter process, so using hash()
    inside a seeded experiment silently destroys reproducibility. SHA-256 is
    stable across processes, machines, and Python versions.
    """
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % modulus


def set_global_seed(seed: int) -> None:
    """
    Set deterministic seeds across Python, NumPy, and PyTorch (CPU & CUDA).

    PYTHONHASHSEED must be set before the interpreter starts; setting it here
    would be ineffective. All project code therefore uses stable_hash_int
    instead of the salted built-in hash().
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        # Older torch builds or ops without deterministic kernels: keep going,
        # but preserve the explicit deterministic cudnn settings above.
        pass


def get_git_info() -> dict[str, Any]:
    """Retrieve current git commit hash, branch, and working tree status."""
    try:
        commit = (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
        dirty = bool(
            subprocess.check_output(["git", "status", "--porcelain"], stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
        return {"commit": commit, "dirty": dirty}
    except Exception:
        return {"commit": "unknown", "dirty": None}


def get_hardware_and_env_info() -> dict[str, Any]:
    """Collect hardware, GPU VRAM, and package version metadata."""
    gpus = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            gpus.append(
                {
                    "index": i,
                    "name": props.name,
                    "total_vram_gb": round(props.total_memory / (1024**3), 2),
                }
            )

    versions = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    for pkg in ("transformers", "ripser", "persim", "scipy"):
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "installed")
        except ImportError:
            versions[pkg] = "not_installed"

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "cuda_available": torch.cuda.is_available(),
        "gpus": gpus,
        "versions": versions,
        "git": get_git_info(),
    }


def save_provenance_manifest(
    output_dir: str | Path,
    config_dict: dict[str, Any],
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Write a complete provenance manifest JSON file to the experiment output directory."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    manifest = {
        "provenance": get_hardware_and_env_info(),
        "config": config_dict,
    }
    if extra_metadata:
        manifest["metadata"] = extra_metadata

    manifest_file = out_path / "provenance_manifest.json"
    with open(manifest_file, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest_file
