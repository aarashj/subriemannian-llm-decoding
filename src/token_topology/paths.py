"""Shared path and read-only cache resolution helpers for P04 reproduction scripts.

Allows scripts inside ``subriemannian-llm-decoding`` to write all outputs strictly
inside this repository's ``results/`` directory while optionally resolving large
unshipped ``.npy`` / ``.f16`` binary caches from a read-only external directory via
``P04_CACHE_ROOT`` (or ``P04_PARAPHRASE_CACHE_DIR`` / ``P04_PHASE2_CACHE_DIR``).
"""

from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    """Return the root directory of this repository."""
    return Path(__file__).resolve().parent.parent.parent


def results_root() -> Path:
    """Return the writable results root directory inside this repository."""
    return repo_root() / "results"


def _external_cache_root() -> Path | None:
    raw = os.environ.get("P04_CACHE_ROOT", "").strip()
    return Path(raw) if raw else None


def resolve_input_file(subdir: str, filename: str, env_override: str | None = None) -> Path:
    """Resolve an input/cache file cleanly for read-only consumption.

    Search order:
    1. Writable local ``<repo>/results/<subdir>/<filename>`` (if already generated locally).
    2. Explicit subdir override env var (e.g. ``P04_PARAPHRASE_CACHE_DIR``).
    3. Shared cache root env var ``P04_CACHE_ROOT/<subdir>/<filename>``.
    4. Fallback to the local path (so missing-file error paths remain predictable).
    """
    local = results_root() / subdir / filename
    if local.exists():
        return local
    if env_override:
        ov = os.environ.get(env_override, "").strip()
        if ov:
            cand = Path(ov) / filename
            if cand.exists():
                return cand
    ext = _external_cache_root()
    if ext is not None:
        cand = ext / subdir / filename
        if cand.exists():
            return cand
    return local


def resolve_paraphrase(filename: str) -> Path:
    """Resolve a file in ``paraphrase_classes/`` (read-only cache aware)."""
    return resolve_input_file("paraphrase_classes", filename, env_override="P04_PARAPHRASE_CACHE_DIR")


def resolve_phase2(filename: str) -> Path:
    """Resolve a file in ``P04_phase2_quotient/`` (read-only cache aware)."""
    return resolve_input_file("P04_phase2_quotient", filename, env_override="P04_PHASE2_CACHE_DIR")


def resolve_cone(filename: str) -> Path:
    """Resolve a file in ``cone_distribution/`` (read-only cache aware)."""
    return resolve_input_file("cone_distribution", filename)


def resolve_hf_hub_dir(model_name: str | None = None) -> Path:
    """Return the HuggingFace ``hub`` directory containing the requested model cache."""
    candidates: list[Path] = []
    hf_env = os.environ.get("HF_HOME", "").strip()
    if hf_env:
        candidates.append(Path(hf_env) / "hub")
    candidates.append(repo_root() / ".cache" / "huggingface" / "hub")
    ext = _external_cache_root()
    if ext is not None:
        candidates.append(ext.parent / ".cache" / "huggingface" / "hub")
    candidates.append(Path.home() / ".cache" / "huggingface" / "hub")

    if model_name:
        key = "models--" + model_name.replace("/", "--")
        for hub in candidates:
            snap_dir = hub / key / "snapshots"
            if snap_dir.exists() and any(snap_dir.iterdir()):
                return hub

    for hub in candidates:
        if hub.exists():
            return hub
    return candidates[0]
