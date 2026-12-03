"""
Sub-Riemannian LLM Decoding (`subriemannian-llm-decoding`): runtime utilities for
pullback-Fisher geometry, Frobenius involutivity, connection Laplacians, and activation steering.
"""

from __future__ import annotations

import os
from pathlib import Path

__version__ = "0.2.0"

# Ensure Matplotlib and HuggingFace caches default to the writable workspace SSD (.cache/)
# before downstream libraries (such as persim or transformers) are imported.
_WORKSPACE_CACHE = Path(__file__).resolve().parents[2] / ".cache"
try:
    (_WORKSPACE_CACHE / "matplotlib").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(_WORKSPACE_CACHE / "matplotlib"))
    os.environ.setdefault("HF_HOME", str(_WORKSPACE_CACHE / "huggingface"))
    os.environ.setdefault("TORCH_HOME", str(_WORKSPACE_CACHE / "torch"))
except Exception:
    pass
