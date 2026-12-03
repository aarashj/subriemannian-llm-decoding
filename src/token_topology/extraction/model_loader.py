"""
Dense Transformer loader enforcing BF16/FP16 precision, NVLink-balanced sharding,
dual-GPU data-parallel replication, and MockCausalTransformer for offline testing.
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn

from ..config import ModelConfig
from ..hardware import (
    HardwareProfile,
    MultiGPUMode,
    detect_hardware_profile,
    resolve_multi_gpu_strategy,
)
from ..paths import resolve_hf_hub_dir
from ..reproducibility import stable_hash_int


class _MockDecoderLayer(nn.Module):
    """Lightweight causal transformer layer mimicking LlamaDecoderLayer structure."""

    def __init__(self, hidden_size: int, layer_idx: int, total_layers: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=max(1, hidden_size // 32),
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2, bias=False),
            nn.SiLU(),
            nn.Linear(hidden_size * 2, hidden_size, bias=False),
        )
        self.residual_scale = 0.25 / max(1, total_layers**0.5)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        seq_len = x.shape[1]
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
            diagonal=1,
        )
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed, attn_mask=causal_mask, need_weights=False)
        x = x + self.residual_scale * attn_out
        x = x + self.residual_scale * self.mlp(self.norm2(x))
        return (x,)


class _MockBackbone(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, num_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=1.0 / (hidden_size**0.5))
        self.layers = nn.ModuleList(
            [_MockDecoderLayer(hidden_size, i, num_layers) for i in range(num_layers)]
        )
        self.norm = nn.LayerNorm(hidden_size)


@dataclass
class _MockOutput:
    last_hidden_state: torch.Tensor
    hidden_states: tuple[torch.Tensor, ...] | None = None


class MockCausalTransformer(nn.Module):
    """
    Deterministic Llama-style dense causal transformer for fast verification and CI testing.
    Exposes `.model.layers` and `.get_input_embeddings()` identically to HuggingFace LlamaForCausalLM.
    """

    def __init__(
        self,
        vocab_size: int = 2048,
        hidden_size: int = 128,
        num_layers: int = 8,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.model = _MockBackbone(vocab_size, hidden_size, num_layers)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.to(dtype=dtype)
        self.eval()

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        output_hidden_states: bool = False,
        **kwargs: Any,
    ) -> _MockOutput:
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Either input_ids or inputs_embeds must be provided.")
            x = self.model.embed_tokens(input_ids)
        else:
            x = inputs_embeds.to(dtype=self.model.embed_tokens.weight.dtype)

        all_hidden: list[torch.Tensor] = [x] if output_hidden_states else []
        for layer in self.model.layers:
            x = layer(x)[0]
            if output_hidden_states:
                all_hidden.append(x)
        x = self.model.norm(x)
        return _MockOutput(
            last_hidden_state=x,
            hidden_states=tuple(all_hidden) if output_hidden_states else None,
        )


class MockTokenizer:
    """Deterministic subword-like mock tokenizer for offline testing."""

    def __init__(self, vocab_size: int = 2048) -> None:
        self.vocab_size = vocab_size

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        parts = [p for p in text.replace("-", " - ").split() if p]
        if not parts:
            return [0]
        return [stable_hash_int(p, self.vocab_size) for p in parts]

    def decode(self, token_ids: list[int]) -> str:
        return " ".join(f"tok_{tid}" for tid in token_ids)


@dataclass
class LoadedModelBundle:
    """
    Loaded model (with optional second GPU replica for `data_parallel` mode),
    tokenizer, input embedding matrix, and decoder layer lists.
    """

    model: nn.Module
    tokenizer: Any
    embedding_matrix: torch.Tensor  # (vocab_size, hidden_dim), float32 on CPU
    decoder_layers: nn.ModuleList
    dtype: torch.dtype
    device: torch.device
    multi_gpu_strategy: Literal["data_parallel", "nvlink_sharded", "single_gpu", "cpu"] = "cpu"
    replica_models: list[nn.Module] = field(default_factory=list)
    replica_layers: list[nn.ModuleList] = field(default_factory=list)
    replica_devices: list[torch.device] = field(default_factory=list)
    replica_embedding_matrices: list[torch.Tensor] = field(default_factory=list)
    revision: str | None = None  # resolved HF commit hash (D-014); None if unavailable
    tokenizer_revision: str | None = None  # resolved tokenizer commit hash (D-014)


def _resolve_torch_dtype(precision: str) -> torch.dtype:
    if precision == "bfloat16":
        return torch.bfloat16
    if precision == "float16":
        return torch.float16
    if precision == "float32":
        return torch.float32
    raise ValueError(f"Unsupported precision: {precision}")


def _find_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the transformer block ModuleList across Llama/MiniCPM/Mistral/OPT/GPT-2 architectures."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers  # type: ignore[return-value]
    if hasattr(model, "layers"):
        return model.layers  # type: ignore[return-value]
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h  # type: ignore[return-value]
    if hasattr(model, "transformer") and hasattr(model.transformer, "blocks"):
        return model.transformer.blocks  # type: ignore[return-value]
    if hasattr(model, "model") and hasattr(model.model, "decoder") and hasattr(model.model.decoder, "layers"):
        return model.model.decoder.layers  # type: ignore[return-value]
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return model.gpt_neox.layers  # type: ignore[return-value]
    if hasattr(model, "model") and hasattr(model.model, "gpt_neox") and hasattr(model.model.gpt_neox, "layers"):
        return model.model.gpt_neox.layers  # type: ignore[return-value]
    raise AttributeError(
        "Could not automatically locate decoder layers on model. Expected `model.model.layers`."
    )


def _build_replica_embedding_matrix(
    cpu_embed_weight: torch.Tensor,
    target_device: torch.device,
    gpu_embedding_search: bool,
) -> torch.Tensor:
    """Place a float32 copy of the embedding matrix on `target_device` if VRAM headroom permits."""
    if not gpu_embedding_search or target_device.type != "cuda":
        return cpu_embed_weight
    try:
        free_bytes, _ = torch.cuda.mem_get_info(target_device)
        needed_bytes = cpu_embed_weight.numel() * 4
        # Require at least 2 GB of free VRAM remaining after placing the float32 embedding matrix
        if free_bytes - needed_bytes > 2 * (1024**3):
            return cpu_embed_weight.to(device=target_device, dtype=torch.float32)
    except Exception:
        pass
    return cpu_embed_weight


def resolve_hf_revision(name_or_path: str) -> str | None:
    """Resolve the locally cached HF commit hash from refs/main (D-014).

    Searches configured HF hub locations via ``resolve_hf_hub_dir`` and returns
    the 40-hex commit hash if present, else the newest local snapshot directory
    name if present, or ``None``.
    """
    hub_root = resolve_hf_hub_dir(name_or_path)
    hub_dir = hub_root / ("models--" + name_or_path.replace("/", "--"))
    refs_main = hub_dir / "refs" / "main"
    if refs_main.exists():
        value = refs_main.read_text(encoding="utf-8").strip()
        if len(value) == 40 and all(c in "0123456789abcdef" for c in value):
            return value
    snap_dir = hub_dir / "snapshots"
    if snap_dir.exists():
        snaps = sorted(p.name for p in snap_dir.iterdir() if p.is_dir())
        if snaps:
            return snaps[-1]
    return None


def load_model_and_tokenizer(
    cfg: ModelConfig,
    seed: int = 42,
    hw_profile: HardwareProfile | None = None,
    multi_gpu_mode: MultiGPUMode = "auto",
    gpu_id: int | None = None,
    gpu_embedding_search: bool = True,
) -> LoadedModelBundle:
    """
    Load the dense CausalLM in BF16/FP16 precision across the available GPU topology:
    - `data_parallel`: Loads one replica on `cuda:0` and a second replica on `cuda:1`
      for 2B-class models, doubling probe throughput on 2x RTX A4500.
    - `single_gpu` (or explicit `gpu_id=0` / `gpu_id=1`): Loads exclusively onto the
      selected GPU so two independent runs/models can work on `cuda:0` and `cuda:1` individually.
    - `nvlink_sharded`: Uses `device_map="balanced"` with WDDM-aware `max_memory`
      across `cuda:0` and `cuda:1` connected via 112.5 GB/s NVLink for 7B-14B models.
    """
    cfg.validate()
    dtype = _resolve_torch_dtype(cfg.precision)
    if hw_profile is None:
        hw_profile = detect_hardware_profile()

    effective_mode: MultiGPUMode = (
        "single_gpu"
        if (gpu_id is not None and cfg.device_map != "cpu")
        else (multi_gpu_mode if cfg.device_map != "cpu" else "cpu")
    )
    strategy, max_memory = resolve_multi_gpu_strategy(
        profile=hw_profile,
        requested_mode=effective_mode,
        model_name_or_path=cfg.name_or_path,
        use_mock_model=cfg.use_mock_model,
    )
    target_cuda_idx = gpu_id if gpu_id is not None else 0

    if cfg.use_mock_model:
        torch.manual_seed(seed)
        primary_dev = (
            torch.device(f"cuda:{target_cuda_idx}")
            if (hw_profile.cuda_available and cfg.device_map != "cpu")
            else torch.device("cpu")
        )
        model = MockCausalTransformer(
            vocab_size=cfg.mock_vocab_size,
            hidden_size=cfg.mock_hidden_size,
            num_layers=cfg.mock_num_layers,
            dtype=dtype,
        ).to(primary_dev)
        tokenizer = MockTokenizer(vocab_size=cfg.mock_vocab_size)
        embed_weight = model.get_input_embeddings().weight.detach().to(dtype=torch.float32, device="cpu")
        layers = _find_decoder_layers(model)

        replicas = [model]
        rep_layers = [layers]
        rep_devices = [primary_dev]

        if strategy == "data_parallel" and len(hw_profile.gpus) >= 2 and primary_dev.type == "cuda":
            dev1 = torch.device("cuda:1")
            model_r1 = copy.deepcopy(model).to(dev1)
            model_r1.eval()
            replicas.append(model_r1)
            rep_layers.append(_find_decoder_layers(model_r1))
            rep_devices.append(dev1)

        rep_embeds = [
            _build_replica_embedding_matrix(embed_weight, dev, gpu_embedding_search)
            for dev in rep_devices
        ]

        return LoadedModelBundle(
            model=model,
            tokenizer=tokenizer,
            embedding_matrix=embed_weight,
            decoder_layers=layers,
            dtype=dtype,
            device=primary_dev,
            multi_gpu_strategy=strategy if primary_dev.type == "cuda" else "cpu",
            replica_models=replicas,
            replica_layers=rep_layers,
            replica_devices=rep_devices,
            replica_embedding_matrices=rep_embeds,
        )

    from transformers import AutoModelForCausalLM, AutoTokenizer

    revision = cfg.revision or resolve_hf_revision(cfg.name_or_path)

    def _load_tok(local_only: bool) -> Any:
        kwargs: dict[str, Any] = {"trust_remote_code": cfg.trust_remote_code, "local_files_only": local_only}
        if revision is not None:
            kwargs["revision"] = revision
        return AutoTokenizer.from_pretrained(cfg.name_or_path, **kwargs)

    def _load_causal_lm(local_only: bool, **kwargs: Any) -> Any:
        load_args: dict[str, Any] = {
            "dtype": dtype,
            "trust_remote_code": cfg.trust_remote_code,
            "local_files_only": local_only,
        }
        if revision is not None:
            load_args["revision"] = revision
        load_args.update(kwargs)
        return AutoModelForCausalLM.from_pretrained(cfg.name_or_path, **load_args)

    try:
        tokenizer = _load_tok(local_only=True)
        use_local_only = True
    except Exception:
        tokenizer = _load_tok(local_only=False)
        use_local_only = False

    tokenizer_revision = getattr(getattr(tokenizer, "_tokenizer", None), "commit_hash", None)

    if strategy == "data_parallel" and len(hw_profile.gpus) >= 2:
        # Load full replica 0 on cuda:0 and full replica 1 on cuda:1
        m0 = _load_causal_lm(use_local_only, device_map={"": "cuda:0"})
        m0.eval()
        m1 = _load_causal_lm(use_local_only, device_map={"": "cuda:1"})
        m1.eval()
        embed_weight = m0.get_input_embeddings().weight.detach().to(dtype=torch.float32, device="cpu")
        l0 = _find_decoder_layers(m0)
        l1 = _find_decoder_layers(m1)
        dev0 = torch.device("cuda:0")
        dev1 = torch.device("cuda:1")
        rep_embeds = [
            _build_replica_embedding_matrix(embed_weight, dev0, gpu_embedding_search),
            _build_replica_embedding_matrix(embed_weight, dev1, gpu_embedding_search),
        ]
        return LoadedModelBundle(
            model=m0,
            tokenizer=tokenizer,
            embedding_matrix=embed_weight,
            decoder_layers=l0,
            dtype=dtype,
            device=dev0,
            multi_gpu_strategy="data_parallel",
            replica_models=[m0, m1],
            replica_layers=[l0, l1],
            replica_devices=[dev0, dev1],
            replica_embedding_matrices=rep_embeds,
            revision=revision,
            tokenizer_revision=tokenizer_revision,
        )

    load_kwargs: dict[str, Any] = {}
    if strategy == "nvlink_sharded":
        load_kwargs["device_map"] = "balanced" if cfg.device_map == "auto" else cfg.device_map
        if max_memory is not None:
            load_kwargs["max_memory"] = max_memory
    elif strategy == "single_gpu":
        load_kwargs["device_map"] = {"": f"cuda:{target_cuda_idx}"}

    model = _load_causal_lm(use_local_only, **load_kwargs)
    model.eval()

    embed_module = model.get_input_embeddings()
    embed_weight = embed_module.weight.detach().to(dtype=torch.float32, device="cpu")
    layers = _find_decoder_layers(model)
    first_device = next(model.parameters()).device
    rep_embeds = [_build_replica_embedding_matrix(embed_weight, first_device, gpu_embedding_search)]

    return LoadedModelBundle(
        model=model,
        tokenizer=tokenizer,
        embedding_matrix=embed_weight,
        decoder_layers=layers,
        dtype=dtype,
        device=first_device,
        multi_gpu_strategy=strategy,
        replica_models=[model],
        replica_layers=[layers],
        replica_devices=[first_device],
        replica_embedding_matrices=rep_embeds,
        revision=revision,
        tokenizer_revision=tokenizer_revision,
    )
