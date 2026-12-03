"""
Declarative configuration schema and scientific guardrails for Sub-Riemannian LLM Decoding experiments.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from .hardware import MultiGPUMode

AnchorMode = Literal[
    "token_centroid",
    "phrase_representation",
    "single_token",
    "generic_token",
    "random_token",
    "random_point",
]

ProbeVariant = Literal[
    "synthetic_circle",
    "token_circle",
    "token_annulus_ring",
    "interpolated_token_circle",
    "permuted_token_circle",
    "linear_probe",
    "random_cloud",
    "spindle_path_family",
]

PlaneOrientationMode = Literal["random", "local_pca", "spectral_hierarchy"]

PrecisionType = Literal["bfloat16", "float16", "float32"]


@dataclass
class HardwareRuntimeConfig:
    """
    Hardware, multi-GPU NVLink, CPU parallelism, and storage/registry configuration.

    Tailored for 2x NVIDIA RTX A4500 (2x 20 GB VRAM) connected via 4-Link NVLink (112.5 GB/s),
    6C/12T CPU, 128 GB System RAM, and NVMe/SSD storage.
    """

    multi_gpu_mode: MultiGPUMode = "auto"  # "auto", "data_parallel", "nvlink_sharded", "single_gpu", "cpu"
    gpu_id: int | None = None  # Optional explicit GPU index (0 or 1) to run exclusively on a single GPU
    gpu_embedding_search: bool = True  # Keep a float32 embedding matrix on each GPU for fast k-NN / annulus search
    gpu_superbatch_tasks: int = 6  # Number of grid tasks fused into a single continuous pass per GPU
    batch_variants_on_gpu: bool = True  # Stack all probe variants (B, seq_len, d) into a single GPU pass
    use_pinned_memory: bool = True  # Page-locked DMA buffers in 128 GB RAM for non-blocking GPU->CPU offload
    tda_workers: int = 0  # 0 = auto-select based on physical CPU cores (e.g. 6 workers)
    registry_dir: str = "registry"  # Local SQLite + JSONL experiment/model/data registry


@dataclass
class ModelConfig:
    """Configuration for model loading and activation extraction."""

    name_or_path: str = "openbmb/MiniCPM5-2B"
    revision: str | None = None  # HF commit hash; None = resolve from local cache refs/main when loading offline (D-014)
    precision: PrecisionType = "bfloat16"
    device_map: str = "balanced"  # "balanced" utilizes NVLink P2P across both RTX A4500 GPUs when sharded
    trust_remote_code: bool = True
    use_mock_model: bool = False
    mock_hidden_size: int = 128
    mock_num_layers: int = 8
    mock_vocab_size: int = 2048
    layer_stride: int = 1  # 1 = all layers; e.g. 4 = every 4th layer for 7B/8B VRAM budget
    cpu_offload_activations: bool = True
    compute_jvp_sensitivity: bool = False
    allow_quantization: bool = False

    def validate(self) -> None:
        lower_name = self.name_or_path.lower()
        quant_markers = ("gptq", "awq", "gguf", "4bit", "8bit", "int4", "int8", "2bit")
        if any(m in lower_name for m in quant_markers) and not self.allow_quantization:
            raise ValueError(
                f"Quantized model detected ('{self.name_or_path}'). "
                "Quantization alters representation topology (4-bit causes signal degradation; "
                "2-bit causes computation collapse). Use dense BF16/FP16 weights or set "
                "allow_quantization=True only for quantization-degradation ablation studies."
            )
        if any(arch in lower_name for arch in ("qwen3.5", "gemma-4", "gemma4")):
            warnings.warn(
                f"Model '{self.name_or_path}' uses hybrid attention (Gated DeltaNet) or "
                "Per-Layer Embeddings (PLE), which confounds layer-to-layer topological "
                "comparability. A dense causal stack (e.g., MiniCPM5-2B or Llama-3.1-8B) is recommended.",
                UserWarning,
                stacklevel=2,
            )
        if self.layer_stride < 1:
            raise ValueError(f"layer_stride must be >= 1, got {self.layer_stride}")


@dataclass
class AnchorSpec:
    """Specification for a semantic or control center point c in R^d."""

    label: str
    mode: AnchorMode
    text: str = ""
    target_text: str = ""  # Optional second pole c_B for bifocal spindle path families (e.g. "Algebra" <-> "Persien")
    category: str = "general"  # e.g., "civic_ethics", "zeitgeist_crisis_ai", "exact_science", "existential_emotion", "modern_culture", "concrete_baseline", "null_control"
    language: str = "neutral"  # "de", "en", or "neutral"
    concept_pair_id: str = ""  # Shared identifier linking DE/EN equivalents (e.g. "democracy", "climate_change")
    pooling: Literal["last_token", "mean"] = "mean"
    layer_for_phrase: int = 0  # 0 = input embedding layer, >0 = contextual layer


@dataclass
class ProbeConfig:
    """Geometric probe parameters, OOD controls, and radius sweeps."""

    sample_sizes: list[int] = field(default_factory=lambda: [100])
    include_closing_point: bool = True  # n + 1 positions (closes the loop at theta = 2*pi)
    radii_relative: list[float] = field(default_factory=lambda: [0.1, 0.5, 1.0, 2.0])
    interpolation_alpha: float = 0.7  # For interpolated_token_circle: alpha * t_k + (1 - alpha) * t_{k+1}
    variants: list[ProbeVariant] = field(
        default_factory=lambda: [
            "synthetic_circle",
            "token_circle",
            "token_annulus_ring",
            "interpolated_token_circle",
            "permuted_token_circle",
            "linear_probe",
        ]
    )
    plane_mode: PlaneOrientationMode = "local_pca"  # "local_pca" spans (u,v) in locally token-dense subspace around c; "random" uses isotropic random plane
    num_plane_seeds: int = 3  # Number of independent orthonormal planes (u, v) per condition
    deduplicate_token_nn: bool = True  # Avoid collapsing multiple circle points onto the same token at small radii
    distance_calibration_samples: int = 2000  # Number of random token pairs to estimate mean token distance
    prepend_bos_token: bool = False  # Prepend <s> BOS token so attention-sink dynamics fall on BOS
    bos_token_id: int = 0  # Default BOS token id (0 for MiniCPM/Llama)

    def validate(self, is_smoke_test: bool = False) -> None:
        for n in self.sample_sizes:
            if n < 50 and not is_smoke_test:
                warnings.warn(
                    f"Sample size n={n} is below the recommended TDA stability threshold (n >= 50). "
                    "Persistence diagrams may not reliably capture H1 loop topology.",
                    UserWarning,
                    stacklevel=2,
                )
            if n < 8:
                raise ValueError(f"Sample size n={n} is too small to form a discrete circle (min 8).")
        for r in self.radii_relative:
            if r <= 0:
                raise ValueError(f"Relative radius r must be positive, got {r}")


@dataclass
class TDAConfig:
    """Topological Data Analysis and Intrinsic Dimension parameters."""

    maxdim: int = 1  # Compute H0 and H1
    metric: Literal["euclidean", "cosine"] = "euclidean"
    normalize_distances_by: Literal["median", "max", "mean", "none"] = "median"
    compute_wasserstein_to_input: bool = True
    compute_intrinsic_dimension: bool = True
    exclude_position_zero: bool = False  # Exclude position 0 (known attention sink) from pairwise TDA distance matrix


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration."""

    experiment_name: str = "default_poc"
    description: str = "Layerwise TDA probe of semantic locality and OOD controls"
    seed: int = 42
    output_dir: str = "results/default_poc"
    save_persistence_diagrams: bool = True
    hardware: HardwareRuntimeConfig = field(default_factory=HardwareRuntimeConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    anchors: list[AnchorSpec] = field(
        default_factory=lambda: [
            AnchorSpec(
                label="Navier-Stokes (Centroid)",
                mode="token_centroid",
                text="Navier-Stokes-Gleichung",
            ),
            AnchorSpec(
                label="Navier-Stokes (Phrase)",
                mode="phrase_representation",
                text="Navier-Stokes-Gleichung",
                pooling="last_token",
            ),
            AnchorSpec(
                label="Mathematik (Single Token)",
                mode="single_token",
                text="Mathematik",
            ),
            AnchorSpec(
                label="Generic ('the')",
                mode="generic_token",
                text="the",
            ),
            AnchorSpec(
                label="Random Ambient Point",
                mode="random_point",
                text="",
            ),
        ]
    )
    probes: ProbeConfig = field(default_factory=ProbeConfig)
    tda: TDAConfig = field(default_factory=TDAConfig)

    def validate(self) -> None:
        self.model.validate()
        self.probes.validate(is_smoke_test=self.model.use_mock_model)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        hw_cfg = HardwareRuntimeConfig(**raw.get("hardware", {}))
        model_cfg = ModelConfig(**raw.get("model", {}))
        anchors_cfg = [AnchorSpec(**a) for a in raw.get("anchors", [])] if "anchors" in raw else None
        probes_cfg = ProbeConfig(**raw.get("probes", {}))
        tda_cfg = TDAConfig(**raw.get("tda", {}))

        kwargs: dict[str, Any] = {
            "experiment_name": raw.get("experiment_name", "default_poc"),
            "description": raw.get("description", ""),
            "seed": raw.get("seed", 42),
            "output_dir": raw.get("output_dir", f"results/{raw.get('experiment_name', 'default_poc')}"),
            "save_persistence_diagrams": raw.get("save_persistence_diagrams", True),
            "hardware": hw_cfg,
            "model": model_cfg,
            "probes": probes_cfg,
            "tda": tda_cfg,
        }
        if anchors_cfg is not None:
            kwargs["anchors"] = anchors_cfg

        cfg = cls(**kwargs)
        cfg.validate()
        return cfg
