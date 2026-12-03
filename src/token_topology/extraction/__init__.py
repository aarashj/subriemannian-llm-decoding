"""
Model loading, forward-hook activation extraction with pinned-memory CPU offloading,
dual-GPU data-parallel & NVLink sharding support, and batched JVP sensitivity.
"""

from .hidden_states import (
    LayerActivations,
    extract_batched_layerwise_hidden_states,
    extract_layerwise_hidden_states,
    extract_superbatch_gpu_summaries,
)
from .jacobian import compute_batched_directional_jvp_norms, compute_directional_jvp_norms
from .model_loader import LoadedModelBundle, load_model_and_tokenizer

__all__ = [
    "LayerActivations",
    "LoadedModelBundle",
    "compute_batched_directional_jvp_norms",
    "compute_directional_jvp_norms",
    "extract_batched_layerwise_hidden_states",
    "extract_layerwise_hidden_states",
    "extract_superbatch_gpu_summaries",
    "load_model_and_tokenizer",
]
