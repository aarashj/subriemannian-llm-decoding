"""
Memory-efficient batched Jacobian-Vector Product (JVP) / directional sensitivity estimator.
"""

from __future__ import annotations

import torch

from .hidden_states import extract_batched_layerwise_hidden_states
from .model_loader import LoadedModelBundle


def compute_batched_directional_jvp_norms(
    bundle: LoadedModelBundle,
    batch_inputs_embeds: torch.Tensor,
    batch_tangent_vectors: torch.Tensor,
    layer_stride: int = 1,
    eps: float = 1e-3,
    use_pinned_memory: bool = True,
    replica_idx: int = 0,
) -> list[dict[int, float]]:
    """
    Compute directional Jacobian amplification ||J_l(x) v||_2 / ||v||_2 per layer l
    for a batch of B probe sequences simultaneously in a single combined (2*B, seq_len, d)
    forward pass on GPU.
    """
    x = batch_inputs_embeds.detach().to(dtype=torch.float32, device="cpu")
    v = batch_tangent_vectors.detach().to(dtype=torch.float32, device="cpu")
    batch_size = x.shape[0]

    v_unit = v / (torch.linalg.vector_norm(v, dim=-1, keepdim=True) + 1e-12)
    mean_norms = torch.linalg.vector_norm(x, dim=-1).mean(dim=-1, keepdim=True).unsqueeze(-1)  # (B, 1, 1)
    deltas = torch.clamp(eps * mean_norms, min=1e-3)

    x_plus = x + deltas * v_unit
    x_minus = x - deltas * v_unit

    # Concatenate plus and minus perturbations into one (2*B, seq_len, d) batch
    combined = torch.cat([x_plus, x_minus], dim=0)
    combined_acts = extract_batched_layerwise_hidden_states(
        bundle=bundle,
        batch_inputs_embeds=combined,
        layer_stride=layer_stride,
        cpu_offload=True,
        use_pinned_memory=use_pinned_memory,
        replica_idx=replica_idx,
    )

    acts_plus = combined_acts[:batch_size]
    acts_minus = combined_acts[batch_size:]

    results: list[dict[int, float]] = []
    for b_idx in range(batch_size):
        delta_val = float(deltas[b_idx, 0, 0].item())
        jvp_norms: dict[int, float] = {}
        for layer_idx in acts_plus[b_idx].states:
            diff = (
                acts_plus[b_idx].states[layer_idx] - acts_minus[b_idx].states[layer_idx]
            ) / (2.0 * delta_val)
            pos_norms = torch.linalg.vector_norm(diff, dim=-1)
            jvp_norms[layer_idx] = float(pos_norms.mean().item())
        results.append(jvp_norms)

    return results


def compute_directional_jvp_norms(
    bundle: LoadedModelBundle,
    inputs_embeds: torch.Tensor,
    tangent_vectors: torch.Tensor,
    layer_stride: int = 1,
    eps: float = 1e-3,
) -> dict[int, float]:
    """Single-sequence wrapper for directional JVP sensitivity."""
    return compute_batched_directional_jvp_norms(
        bundle=bundle,
        batch_inputs_embeds=inputs_embeds.unsqueeze(0),
        batch_tangent_vectors=tangent_vectors.unsqueeze(0),
        layer_stride=layer_stride,
        eps=eps,
    )[0]
