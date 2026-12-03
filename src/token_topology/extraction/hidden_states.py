"""
Forward-hook based hidden state extractor supporting batched probe evaluation,
page-locked (pinned) 128 GB RAM DMA offloading, and multi-GPU replicas.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import torch
import torch.nn as nn

from .model_loader import LoadedModelBundle


@dataclass
class LayerActivations:
    """
    Extracted hidden state trajectories across selected layers for a single probe sequence.

    `states` maps layer_index -> Float32 CPU tensor of shape (seq_len, hidden_dim),
    where layer_index = 0 is the input embedding layer and 1..L are the transformer blocks.
    Optionally carries GPU-precomputed `dist_matrices` of shape (seq_len, seq_len) and
    `participation_ratios` so the CPU only needs to run `ripser` on (seq_len, seq_len).
    """

    states: dict[int, torch.Tensor] = field(default_factory=dict)
    dist_matrices: dict[int, np.ndarray] = field(default_factory=dict)
    participation_ratios: dict[int, float] = field(default_factory=dict)


def _compute_gpu_layer_geometry(
    h_base: torch.Tensor,
    metric: Literal["euclidean", "cosine"] = "euclidean",
    slice_start: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute batched pairwise distance matrices (B, n, n) and PCA Participation Ratios (B,)
    directly on the GPU in float32.

    If slice_start > 0 (e.g. to exclude position 0 attention sink or prepended BOS),
    geometry is computed on positions slice_start..seq_len while preserving the full forward pass.
    """
    if slice_start > 0 and h_base.shape[1] > slice_start + 2:
        h_f32 = h_base[:, slice_start:, :].to(dtype=torch.float32)
    else:
        h_f32 = h_base.to(dtype=torch.float32)

    if metric == "cosine":
        h_norm = torch.nn.functional.normalize(h_f32, p=2.0, dim=-1)
        dists = torch.clamp(1.0 - torch.bmm(h_norm, h_norm.transpose(1, 2)), min=0.0)
    else:
        dists = torch.cdist(
            h_f32,
            h_f32,
            p=2.0,
            compute_mode="donot_use_mm_for_euclid_dist",
        )

    h_c = h_f32 - h_f32.mean(dim=1, keepdim=True)
    gram = torch.bmm(h_c, h_c.transpose(1, 2))  # (B, n, n)
    tr_g = torch.diagonal(gram, dim1=1, dim2=2).sum(dim=-1)
    tr_g2 = (gram * gram).sum(dim=(1, 2))
    pr = torch.where(tr_g > 1e-12, (tr_g * tr_g) / (tr_g2 + 1e-15), torch.zeros_like(tr_g))
    return dists, pr


def extract_superbatch_gpu_summaries(
    bundle: LoadedModelBundle,
    batch_inputs_embeds: torch.Tensor,
    batch_tangent_vectors: torch.Tensor | None = None,
    layer_stride: int = 1,
    compute_jvp: bool = True,
    metric: Literal["euclidean", "cosine"] = "euclidean",
    eps: float = 1e-3,
    replica_idx: int = 0,
    slice_start: int = 0,
) -> tuple[list[LayerActivations], list[dict[int, float]]]:
    """
    High-throughput, zero-stall GPU super-batch extractor:
    1. Fuses the base sequences `x` and finite-difference JVP perturbations `[x + dv, x - dv]`
       into a SINGLE uninterrupted GPU forward pass of shape `(3*B, seq_len, d)` (or `(B, seq_len, d)`
       if `compute_jvp=False`).
    2. Inside each layer hook on the GPU, computes the `(B, seq_len, seq_len)` distance matrix,
       Participation Ratio `(B,)`, and directional JVP norm `(B,)` directly on the GPU without
       any `cudaHostAlloc` (`pin_memory`) stalls or mid-pass PCIe transfers.
    3. Transfers the compact `(num_layers, B, seq_len, seq_len)` distance matrices to CPU in a
       SINGLE batch transfer after the forward pass completes.
    """
    if batch_inputs_embeds.ndim == 2:
        batch_embeds = batch_inputs_embeds.unsqueeze(0)
    else:
        batch_embeds = batch_inputs_embeds

    batch_size = batch_embeds.shape[0]
    rep_i = replica_idx % max(1, len(bundle.replica_models))
    model = bundle.replica_models[rep_i] if bundle.replica_models else bundle.model
    decoder_layers = bundle.replica_layers[rep_i] if bundle.replica_layers else bundle.decoder_layers
    target_device = bundle.replica_devices[rep_i] if bundle.replica_devices else bundle.device

    num_layers = len(decoder_layers)
    target_indices = sorted(
        idx for idx in range(num_layers) if ((idx + 1) % layer_stride == 0) or (idx == num_layers - 1)
    )

    from contextlib import nullcontext

    dev_ctx = torch.cuda.device(target_device) if target_device.type == "cuda" else nullcontext()
    stream = torch.cuda.Stream(device=target_device) if target_device.type == "cuda" else None
    stream_ctx = torch.cuda.stream(stream) if stream is not None else nullcontext()

    with torch.no_grad(), dev_ctx, stream_ctx:
        x_gpu = batch_embeds.to(device=target_device, dtype=torch.float32, non_blocking=True)
        do_jvp = compute_jvp and (batch_tangent_vectors is not None)

        if do_jvp and batch_tangent_vectors is not None:
            v_gpu = batch_tangent_vectors.to(device=target_device, dtype=torch.float32, non_blocking=True)
            v_unit = v_gpu / (torch.linalg.vector_norm(v_gpu, dim=-1, keepdim=True) + 1e-12)
            mean_norms = (
                torch.linalg.vector_norm(x_gpu, dim=-1).mean(dim=-1, keepdim=True).unsqueeze(-1)
            )  # (B, 1, 1)
            deltas_gpu = torch.clamp(eps * mean_norms, min=1e-3)  # (B, 1, 1)
            x_plus = x_gpu + deltas_gpu * v_unit
            x_minus = x_gpu - deltas_gpu * v_unit
            combined_input = torch.cat([x_gpu, x_plus, x_minus], dim=0).to(dtype=bundle.dtype)
        else:
            deltas_gpu = None
            combined_input = x_gpu.to(dtype=bundle.dtype)

        gpu_dists_by_layer: dict[int, torch.Tensor] = {}
        gpu_pr_by_layer: dict[int, torch.Tensor] = {}
        gpu_jvp_by_layer: dict[int, torch.Tensor] = {}

        # Layer 0 (input embeddings) geometry on GPU
        d0, pr0 = _compute_gpu_layer_geometry(x_gpu, metric=metric, slice_start=slice_start)
        gpu_dists_by_layer[0] = d0
        gpu_pr_by_layer[0] = pr0
        if do_jvp:
            gpu_jvp_by_layer[0] = torch.ones((batch_size,), dtype=torch.float32, device=target_device)

        handles: list[torch.utils.hooks.RemovableHandle] = []

        def _make_fused_hook(layer_one_based: int):
            def _hook(_module: nn.Module, _inputs: tuple, output: torch.Tensor | tuple) -> None:
                hidden = output[0] if isinstance(output, tuple) else output
                if hidden.ndim == 2:
                    hidden = hidden.unsqueeze(0)
                h_base = hidden[:batch_size]
                d_l, pr_l = _compute_gpu_layer_geometry(h_base, metric=metric, slice_start=slice_start)
                # In nvlink_sharded mode layers live on different GPUs.  Normalize every
                # per-layer summary onto the replica stream device before the final stack,
                # otherwise torch.stack() fails with "tensors on different devices".
                gpu_dists_by_layer[layer_one_based] = d_l.to(device=target_device)
                gpu_pr_by_layer[layer_one_based] = pr_l.to(device=target_device)

                if do_jvp and deltas_gpu is not None:
                    if slice_start > 0 and hidden.shape[1] > slice_start + 2:
                        h_plus_l = hidden[batch_size : 2 * batch_size, slice_start:].to(dtype=torch.float32)
                        h_minus_l = hidden[2 * batch_size : 3 * batch_size, slice_start:].to(dtype=torch.float32)
                    else:
                        h_plus_l = hidden[batch_size : 2 * batch_size].to(dtype=torch.float32)
                        h_minus_l = hidden[2 * batch_size : 3 * batch_size].to(dtype=torch.float32)
                    delta_l = deltas_gpu.to(device=h_plus_l.device, dtype=h_plus_l.dtype)
                    diff = (h_plus_l - h_minus_l) / (2.0 * delta_l)
                    jvp_l = torch.linalg.vector_norm(diff, dim=-1).mean(dim=-1).to(device=target_device)
                    gpu_jvp_by_layer[layer_one_based] = jvp_l

            return _hook

        try:
            for idx in target_indices:
                h = decoder_layers[idx].register_forward_hook(_make_fused_hook(idx + 1))
                handles.append(h)

            inner = getattr(model, "model", None)
            backbone = (
                inner
                if (inner is not None and type(inner).forward is not nn.Module.forward)
                else model
            )
            backbone(inputs_embeds=combined_input, use_cache=False)
        finally:
            for h in handles:
                h.remove()

        # Single consolidated non-blocking GPU -> CPU transfer on this GPU's dedicated stream
        sorted_layers = sorted(gpu_dists_by_layer.keys())
        stacked_dists_gpu = torch.stack([gpu_dists_by_layer[k] for k in sorted_layers], dim=0)
        stacked_pr_gpu = torch.stack([gpu_pr_by_layer[k] for k in sorted_layers], dim=0)
        stacked_jvp_gpu = (
            torch.stack([gpu_jvp_by_layer[k] for k in sorted_layers], dim=0) if do_jvp else None
        )

        if stream is not None:
            dists_cpu_t = torch.empty(stacked_dists_gpu.shape, dtype=torch.float32, device="cpu", pin_memory=True)
            pr_cpu_t = torch.empty(stacked_pr_gpu.shape, dtype=torch.float32, device="cpu", pin_memory=True)
            dists_cpu_t.copy_(stacked_dists_gpu, non_blocking=True)
            pr_cpu_t.copy_(stacked_pr_gpu, non_blocking=True)
            if stacked_jvp_gpu is not None:
                jvp_cpu_t = torch.empty(stacked_jvp_gpu.shape, dtype=torch.float32, device="cpu", pin_memory=True)
                jvp_cpu_t.copy_(stacked_jvp_gpu, non_blocking=True)
            else:
                jvp_cpu_t = None
            stream.synchronize()
            all_dists_cpu = dists_cpu_t.numpy()
            all_pr_cpu = pr_cpu_t.numpy()
            all_jvp_cpu = jvp_cpu_t.numpy() if jvp_cpu_t is not None else None
        else:
            all_dists_cpu = stacked_dists_gpu.cpu().numpy()
            all_pr_cpu = stacked_pr_gpu.cpu().numpy()
            all_jvp_cpu = stacked_jvp_gpu.cpu().numpy() if stacked_jvp_gpu is not None else None

    acts_list: list[LayerActivations] = []
    jvp_list: list[dict[int, float]] = []

    for b_idx in range(batch_size):
        d_map: dict[int, np.ndarray] = {}
        pr_map: dict[int, float] = {}
        jvp_map: dict[int, float] = {}
        for l_pos, layer_k in enumerate(sorted_layers):
            d_map[layer_k] = all_dists_cpu[l_pos, b_idx]
            pr_map[layer_k] = float(all_pr_cpu[l_pos, b_idx])
            if all_jvp_cpu is not None:
                jvp_map[layer_k] = float(all_jvp_cpu[l_pos, b_idx])
        acts_list.append(LayerActivations(states={}, dist_matrices=d_map, participation_ratios=pr_map))
        jvp_list.append(jvp_map)

    return acts_list, jvp_list


def extract_batched_layerwise_hidden_states(
    bundle: LoadedModelBundle,
    batch_inputs_embeds: torch.Tensor,
    layer_stride: int = 1,
    cpu_offload: bool = True,
    use_pinned_memory: bool = True,
    replica_idx: int = 0,
) -> list[LayerActivations]:
    """
    Run a single batched forward pass for `batch_inputs_embeds` of shape (B, seq_len, d)
    on the specified model replica, capturing layerwise hidden states via forward hooks
    and offloading asynchronously into pinned CPU RAM.

    Stacking all B probe variants (e.g., synthetic_circle, token_circle, interpolated,
    permuted, linear_probe) into one batched GPU pass reduces kernel launch overhead by 5x.
    """
    if batch_inputs_embeds.ndim == 2:
        batch_embeds = batch_inputs_embeds.unsqueeze(0)
    elif batch_inputs_embeds.ndim == 3:
        batch_embeds = batch_inputs_embeds
    else:
        raise ValueError(f"Expected (B, seq_len, d) or (seq_len, d), got {batch_inputs_embeds.shape}")

    batch_size = batch_embeds.shape[0]
    rep_i = replica_idx % max(1, len(bundle.replica_models))
    model = bundle.replica_models[rep_i] if bundle.replica_models else bundle.model
    decoder_layers = bundle.replica_layers[rep_i] if bundle.replica_layers else bundle.decoder_layers
    target_device = bundle.replica_devices[rep_i] if bundle.replica_devices else bundle.device

    captured_batch: dict[int, torch.Tensor] = {}
    captured_batch[0] = batch_embeds.detach().to(dtype=torch.float32, device="cpu").clone()

    num_layers = len(decoder_layers)
    target_indices = {
        idx for idx in range(num_layers) if ((idx + 1) % layer_stride == 0) or (idx == num_layers - 1)
    }

    pin_ok = use_pinned_memory and target_device.type == "cuda" and torch.cuda.is_available()
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def _make_hook(layer_one_based: int):
        def _hook(_module: nn.Module, _inputs: tuple, output: torch.Tensor | tuple) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            if hidden.ndim == 2:
                hidden = hidden.unsqueeze(0)
            if cpu_offload:
                if pin_ok:
                    cpu_buf = torch.empty(
                        hidden.shape,
                        dtype=torch.float32,
                        device="cpu",
                        pin_memory=True,
                    )
                    cpu_buf.copy_(hidden.detach(), non_blocking=True)
                    captured_batch[layer_one_based] = cpu_buf
                else:
                    captured_batch[layer_one_based] = hidden.detach().to(dtype=torch.float32, device="cpu")
            else:
                captured_batch[layer_one_based] = hidden.detach().clone()

        return _hook

    try:
        for idx in sorted(target_indices):
            h = decoder_layers[idx].register_forward_hook(_make_hook(idx + 1))
            handles.append(h)

        with torch.no_grad():
            if pin_ok and batch_embeds.device.type == "cpu":
                pinned_in = batch_embeds.to(dtype=bundle.dtype).pin_memory()
                model_input = pinned_in.to(device=target_device, non_blocking=True)
            else:
                model_input = batch_embeds.to(device=target_device, dtype=bundle.dtype)
            inner = getattr(model, "model", None)
            backbone = (
                inner
                if (inner is not None and type(inner).forward is not nn.Module.forward)
                else model
            )
            backbone(inputs_embeds=model_input, use_cache=False)
            if target_device.type == "cuda":
                torch.cuda.synchronize(target_device)
    finally:
        for h in handles:
            h.remove()

    sorted_layers = sorted(captured_batch.keys())
    for k in sorted_layers:
        t = captured_batch[k]
        if t.device.type != "cpu" or t.dtype != torch.float32:
            captured_batch[k] = t.to(dtype=torch.float32, device="cpu")

    per_item_results: list[LayerActivations] = []
    for b_idx in range(batch_size):
        item_states = {layer_k: captured_batch[layer_k][b_idx].clone() for layer_k in sorted_layers}
        per_item_results.append(LayerActivations(states=item_states))

    return per_item_results


def extract_layerwise_hidden_states(
    bundle: LoadedModelBundle,
    inputs_embeds: torch.Tensor,
    layer_stride: int = 1,
    cpu_offload: bool = True,
    use_pinned_memory: bool = True,
    replica_idx: int = 0,
) -> LayerActivations:
    """Single-sequence wrapper around `extract_batched_layerwise_hidden_states`."""
    if inputs_embeds.ndim == 2:
        batch = inputs_embeds.unsqueeze(0)
    elif inputs_embeds.ndim == 3 and inputs_embeds.shape[0] == 1:
        batch = inputs_embeds
    else:
        raise ValueError(f"Expected (seq_len, d) or (1, seq_len, d), got {inputs_embeds.shape}")

    return extract_batched_layerwise_hidden_states(
        bundle=bundle,
        batch_inputs_embeds=batch,
        layer_stride=layer_stride,
        cpu_offload=cpu_offload,
        use_pinned_memory=use_pinned_memory,
        replica_idx=replica_idx,
    )[0]
