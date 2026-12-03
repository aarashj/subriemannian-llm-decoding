"""Shared final-normalization, exact logits, and tangent-pullback utilities for P04 GPU scripts.

HuggingFace CausalLM models output hidden_states[-1] AFTER final normalization, whereas forward
hooks attached to decoder_layers[-1] intercept PRE-final-norm states h_pre. Evaluating W_U @ h_pre
directly without final_norm distorts logits, entropies, top-M sets, and Fisher eigenvectors.
These helpers apply final_norm in float32 inside hooks and pull post-norm directions/factors
back to T_{h_pre} via the exact adjoint Jacobian J_N(h_pre)^T.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


def get_final_norm(model: nn.Module) -> nn.Module | None:
    """Locate the final normalization module applied right before lm_head."""
    candidates = [
        ("model", "norm"),
        ("gpt_neox", "final_layer_norm"),
        ("transformer", "ln_f"),
        ("model", "decoder", "final_layer_norm"),
        ("decoder", "final_layer_norm"),
        ("norm",),
    ]
    for chain in candidates:
        cur: Any = model
        ok = True
        for attr in chain:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, nn.Module):
            return cur
    return None


def _is_layernorm(mod: nn.Module) -> bool:
    return isinstance(mod, nn.LayerNorm) or "LayerNorm" in type(mod).__name__


def _norm_params(mod: nn.Module) -> tuple[str, torch.Tensor | None, torch.Tensor | None, float]:
    w = getattr(mod, "weight", None)
    b = getattr(mod, "bias", None)
    w32 = w.detach().float() if isinstance(w, torch.Tensor) else None
    b32 = b.detach().float() if isinstance(b, torch.Tensor) else None
    eps = float(getattr(mod, "variance_epsilon", getattr(mod, "eps", 1e-6)))
    kind = "layernorm" if (_is_layernorm(mod) or b32 is not None) else "rmsnorm"
    return kind, w32, b32, eps


def apply_final_norm_f32(h_pre: torch.Tensor, final_norm: nn.Module | None) -> torch.Tensor:
    """Apply final_norm in float32 without downcasting h_pre to model bfloat16."""
    h32 = h_pre.float()
    if final_norm is None:
        return h32
    kind, w, b, eps = _norm_params(final_norm)
    if kind == "rmsnorm" and w is not None:
        r = torch.sqrt(h32.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (h32 / r) * w
    if kind == "layernorm":
        mu = h32.mean(dim=-1, keepdim=True)
        var = (h32 - mu).pow(2).mean(dim=-1, keepdim=True)
        out = (h32 - mu) / torch.sqrt(var + eps)
        if w is not None:
            out = out * w
        if b is not None:
            out = out + b
        return out
    return final_norm(h_pre).float()


def pullback_norm_f32(
    h_pre: torch.Tensor,
    z_post: torch.Tensor,
    final_norm: nn.Module | None,
) -> torch.Tensor:
    """Compute exact adjoint Jacobian pullback J_N(h_pre)^T @ z_post in float32.

    Supports h_pre of shape (B, d) and z_post of shape (B, d) or (B, M, d).
    """
    h32 = h_pre.float()
    z32 = z_post.float()
    if final_norm is None:
        return z32

    squeezed = False
    if z32.ndim == 2:
        z_in = z32.unsqueeze(1)
        squeezed = True
    else:
        z_in = z32

    kind, w, _, eps = _norm_params(final_norm)
    if kind == "rmsnorm" and w is not None:
        # r = sqrt(mean(h^2) + eps), y = w * h / r
        r = torch.sqrt(h32.pow(2).mean(dim=-1, keepdim=True) + eps)  # (B, 1)
        u = (h32 / r).unsqueeze(1)  # (B, 1, d)
        wz = z_in * w.view(1, 1, -1)  # (B, M, d)
        dot = (wz * u).mean(dim=-1, keepdim=True)  # (B, M, 1)
        out = (wz - u * dot) / r.unsqueeze(1)
        return out.squeeze(1) if squeezed else out

    if kind == "layernorm":
        mu = h32.mean(dim=-1, keepdim=True)
        var = (h32 - mu).pow(2).mean(dim=-1, keepdim=True)
        r = torch.sqrt(var + eps)
        u = ((h32 - mu) / r).unsqueeze(1)  # (B, 1, d)
        wz = z_in * w.view(1, 1, -1) if w is not None else z_in
        wz_c = wz - wz.mean(dim=-1, keepdim=True)
        dot = (wz_c * u).mean(dim=-1, keepdim=True)
        out = (wz_c - u * dot) / r.unsqueeze(1)
        return out.squeeze(1) if squeezed else out

    # Generic autograd fallback for custom norm layers
    out_rows = []
    with torch.enable_grad():
        for b in range(h32.shape[0]):
            hb = h32[b].detach().requires_grad_(True)
            yb = final_norm(hb.to(next(final_norm.parameters()).dtype)).float()
            rows_b = []
            for m in range(z_in.shape[1]):
                (grad_hb,) = torch.autograd.grad(yb, hb, grad_outputs=z_in[b, m], retain_graph=(m + 1 < z_in.shape[1]))
                rows_b.append(grad_hb.detach())
            out_rows.append(torch.stack(rows_b, dim=0))
    out = torch.stack(out_rows, dim=0)
    return out.squeeze(1) if squeezed else out


def local_fisher_from_pre_state(
    h_pre: torch.Tensor,
    W_U: torch.Tensor,
    final_norm: nn.Module | None,
    *,
    m_top: int = 64,
    r_act: int | None = None,
) -> dict[str, torch.Tensor]:
    """Compute exact decoding logits, entropy, margin, and pre-norm pulled-back SVD frame."""
    h_post = apply_final_norm_f32(h_pre, final_norm)
    logits = h_post @ W_U.t()
    p = torch.softmax(logits, dim=-1)
    topv, topi = torch.topk(p, m_top, dim=-1)
    pm = topv / topv.sum(dim=1, keepdim=True)
    wm = W_U[topi]  # (B, M, d)
    bar = (pm.unsqueeze(-1) * wm).sum(dim=1)
    Z_post = torch.sqrt(pm.unsqueeze(-1)) * (wm - bar.unsqueeze(1))
    Z_pre = pullback_norm_f32(h_pre, Z_post, final_norm)
    hn = h_pre.float() / (h_pre.float().norm(dim=1, keepdim=True) + 1e-12)
    Z_tan = Z_pre - torch.einsum("bmd,bd->bm", Z_pre, hn).unsqueeze(-1) * hn.unsqueeze(1)
    _, S, Vh = torch.linalg.svd(Z_tan, full_matrices=False)
    logp = torch.log(pm + 1e-30)
    H = -(pm * logp).sum(dim=1, keepdim=True)
    l1 = torch.gather(logits, 1, topi[:, :1]).squeeze(1)
    l2 = torch.gather(logits, 1, topi[:, 1:2]).squeeze(1)
    delta12 = l1 - l2
    gH_post = -torch.einsum("bmd,bm->bd", wm, pm * (logp + H))
    gH_pre = pullback_norm_f32(h_pre, gH_post, final_norm)
    gH_tan = gH_pre - torch.einsum("bd,bd->b", gH_pre, hn).unsqueeze(-1) * hn
    v1 = Vh[:, 0, :]
    sign = torch.sign(torch.einsum("bd,bd->b", v1, gH_tan)).unsqueeze(-1)
    sign = torch.where(sign == 0, torch.ones_like(sign), sign)
    v1p = sign * v1
    return {
        "h_post": h_post,
        "logits": logits,
        "topv": pm,
        "topi": topi,
        "S": S,
        "Vh": Vh if r_act is None else Vh[:, :r_act, :],
        "H": H.squeeze(1),
        "delta12": delta12,
        "gH_pre": gH_tan,
        "v1p": v1p,
        "Z_pre": Z_tan,
    }
