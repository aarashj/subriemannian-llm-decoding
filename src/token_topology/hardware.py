r"""
Hardware topology detection, NVLink bandwidth profiling, SSD cache routing,
and multi-GPU / multi-core execution optimization.

Specifically engineered to exploit workstations equipped with:
- 2x NVIDIA RTX A4500 (2x 20 GB GDDR6 = 40 GB VRAM, Ampere sm_86)
- 4-Link NVLink Bridge (4 x 14.062 GB/s = 56.25 GB/s unidirectional / 112.5 GB/s bidirectional)
- Multi-core CPU (6 physical cores / 12 logical threads)
- High-capacity System RAM (128 GB) for pinned-memory DMA offloading
- High-speed NVMe/SSD workspace storage
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import psutil
import torch

MultiGPUMode = Literal["auto", "data_parallel", "nvlink_sharded", "single_gpu", "cpu"]


@dataclass
class GPUDeviceSpec:
    index: int
    name: str
    total_vram_gb: float
    free_vram_gb: float
    compute_capability: str
    bf16_supported: bool
    tf32_supported: bool


@dataclass
class NVLinkTopology:
    active: bool
    links_per_gpu: int
    per_link_bw_gb_s: float
    unidirectional_bw_gb_s: float
    bidirectional_bw_gb_s: float
    p2p_supported: bool


@dataclass
class CPUSpec:
    physical_cores: int
    logical_threads: int
    optimal_tda_workers: int
    optimal_torch_threads: int


@dataclass
class MemorySpec:
    total_ram_gb: float
    available_ram_gb: float
    recommended_cpu_offload_gb: int
    use_pinned_memory: bool


@dataclass
class StorageSpec:
    workspace_root: str
    total_ssd_gb: float
    free_ssd_gb: float
    hf_cache_dir: str
    torch_cache_dir: str
    mpl_cache_dir: str


@dataclass
class HardwareProfile:
    cuda_available: bool
    gpus: list[GPUDeviceSpec] = field(default_factory=list)
    nvlink: NVLinkTopology = field(
        default_factory=lambda: NVLinkTopology(False, 0, 0.0, 0.0, 0.0, False)
    )
    cpu: CPUSpec = field(default_factory=lambda: CPUSpec(1, 1, 1, 1))
    memory: MemorySpec = field(default_factory=lambda: MemorySpec(8.0, 4.0, 4, False))
    storage: StorageSpec = field(
        default_factory=lambda: StorageSpec(".", 0.0, 0.0, ".cache/hf", ".cache/torch", ".cache/mpl")
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _probe_nvlink_topology(num_gpus: int) -> NVLinkTopology:
    """Query `nvidia-smi nvlink -s` and CUDA P2P access between GPU 0 and GPU 1."""
    p2p = False
    if num_gpus >= 2 and torch.cuda.is_available():
        try:
            p2p = bool(torch.cuda.can_device_access_peer(0, 1))
        except Exception:
            p2p = False

    try:
        out = subprocess.check_output(
            ["nvidia-smi", "nvlink", "-s"],
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).decode("utf-8", errors="replace")
        # Parse lines like: "Link 0: 14.062 GB/s"
        bw_matches = [float(m) for m in re.findall(r"Link\s+\d+:\s+([0-9.]+)\s*GB/s", out)]
        if bw_matches:
            links_per_gpu = len(bw_matches) // max(1, num_gpus)
            per_link = bw_matches[0]
            uni_bw = round(links_per_gpu * per_link, 3)
            bi_bw = round(2.0 * uni_bw, 3)
            return NVLinkTopology(
                active=True,
                links_per_gpu=links_per_gpu,
                per_link_bw_gb_s=per_link,
                unidirectional_bw_gb_s=uni_bw,
                bidirectional_bw_gb_s=bi_bw,
                p2p_supported=p2p,
            )
    except Exception:
        pass

    return NVLinkTopology(
        active=False,
        links_per_gpu=0,
        per_link_bw_gb_s=0.0,
        unidirectional_bw_gb_s=0.0,
        bidirectional_bw_gb_s=0.0,
        p2p_supported=p2p,
    )


def detect_hardware_profile(workspace_root: str | Path | None = None) -> HardwareProfile:
    """
    Inspect the local workstation hardware: GPUs, VRAM, NVLink bridges, CPU cores,
    System RAM, and SSD storage on the workspace drive.
    """
    root_path = Path(workspace_root or Path.cwd()).resolve()
    cache_base = root_path / ".cache"

    # 1. CPU & RAM
    phys_cores = psutil.cpu_count(logical=False) or 4
    log_threads = psutil.cpu_count(logical=True) or phys_cores
    # Reserve 1-2 cores for GPU dispatch / OS and use remaining physical cores for parallel TDA
    optimal_tda_workers = max(1, min(phys_cores, log_threads - 2))
    optimal_torch_threads = max(1, phys_cores)

    vm = psutil.virtual_memory()
    tot_ram_gb = round(vm.total / (1024**3), 2)
    avail_ram_gb = round(vm.available / (1024**3), 2)
    offload_gb = max(4, int(avail_ram_gb * 0.75))

    # 2. Storage on workspace SSD
    try:
        du = shutil.disk_usage(root_path)
        tot_ssd_gb = round(du.total / (1024**3), 2)
        free_ssd_gb = round(du.free / (1024**3), 2)
    except Exception:
        tot_ssd_gb = 0.0
        free_ssd_gb = 0.0

    storage_spec = StorageSpec(
        workspace_root=str(root_path),
        total_ssd_gb=tot_ssd_gb,
        free_ssd_gb=free_ssd_gb,
        hf_cache_dir=str(cache_base / "huggingface"),
        torch_cache_dir=str(cache_base / "torch"),
        mpl_cache_dir=str(cache_base / "matplotlib"),
    )

    # 3. GPUs & NVLink
    gpus: list[GPUDeviceSpec] = []
    cuda_ok = torch.cuda.is_available()
    if cuda_ok:
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            tot_vram = round(props.total_memory / (1024**3), 2)
            try:
                free_b, _ = torch.cuda.mem_get_info(i)
                free_vram = round(free_b / (1024**3), 2)
            except Exception:
                free_vram = tot_vram
            cc = f"{props.major}.{props.minor}"
            bf16_ok = props.major >= 8  # Ampere (RTX A4500 = 8.6) and newer
            tf32_ok = props.major >= 8
            gpus.append(
                GPUDeviceSpec(
                    index=i,
                    name=props.name,
                    total_vram_gb=tot_vram,
                    free_vram_gb=free_vram,
                    compute_capability=cc,
                    bf16_supported=bf16_ok,
                    tf32_supported=tf32_ok,
                )
            )

    nvlink = _probe_nvlink_topology(len(gpus))

    return HardwareProfile(
        cuda_available=cuda_ok,
        gpus=gpus,
        nvlink=nvlink,
        cpu=CPUSpec(
            physical_cores=phys_cores,
            logical_threads=log_threads,
            optimal_tda_workers=optimal_tda_workers,
            optimal_torch_threads=optimal_torch_threads,
        ),
        memory=MemorySpec(
            total_ram_gb=tot_ram_gb,
            available_ram_gb=avail_ram_gb,
            recommended_cpu_offload_gb=offload_gb,
            use_pinned_memory=cuda_ok and tot_ram_gb >= 16.0,
        ),
        storage=storage_spec,
    )


def configure_hardware_runtime(profile: HardwareProfile) -> None:
    """
    Apply low-level hardware optimizations:
    1. Route HuggingFace, PyTorch, and Matplotlib caches to the fast workspace SSD.
    2. Enable Ampere TensorFloat-32 (TF32) and high-speed BF16/FP16 SDPA kernels.
    3. Configure CPU thread pools to avoid contention with parallel Ripser workers.
    """
    for cache_dir in (
        profile.storage.hf_cache_dir,
        profile.storage.torch_cache_dir,
        profile.storage.mpl_cache_dir,
    ):
        Path(cache_dir).mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HOME", profile.storage.hf_cache_dir)
    os.environ.setdefault("TORCH_HOME", profile.storage.torch_cache_dir)
    os.environ.setdefault("MPLCONFIGDIR", profile.storage.mpl_cache_dir)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    torch.set_num_threads(profile.cpu.optimal_torch_threads)

    if profile.cuda_available:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")


def resolve_multi_gpu_strategy(
    profile: HardwareProfile,
    requested_mode: MultiGPUMode,
    model_name_or_path: str,
    use_mock_model: bool = False,
) -> tuple[Literal["data_parallel", "nvlink_sharded", "single_gpu", "cpu"], dict[int | str, str] | None]:
    """
    Determine the optimal multi-GPU execution strategy and explicit `max_memory` map.

    - For <=3B models (e.g., MiniCPM5-2B, ~5 GB BF16) on 2x 20 GB RTX A4500:
      `data_parallel` places a full replica on `cuda:0` and `cuda:1`, doubling throughput!
    - For >=7B models (e.g., Llama-3.1-8B, ~16 GB BF16) on 2x 20 GB RTX A4500 with NVLink:
      `nvlink_sharded` shards layers across `cuda:0` and `cuda:1` via `device_map="balanced"`
      with WDDM-aware headroom on `cuda:0` and 96 GiB RAM offload reserve.
    """
    if not profile.cuda_available or len(profile.gpus) == 0:
        return "cpu", None

    if len(profile.gpus) == 1 or requested_mode == "single_gpu":
        return "single_gpu", None

    if requested_mode == "cpu":
        return "cpu", None

    # Build WDDM-aware max_memory map for 2x 20GB GPUs + 128GB RAM
    # GPU 0 typically drives display/WDDM (~1.4 GB overhead), so allocate ~85% of free VRAM
    max_memory: dict[int | str, str] = {}
    for g in profile.gpus:
        safe_gib = max(4, int(g.free_vram_gb - 1.5))
        max_memory[g.index] = f"{safe_gib}GiB"
    max_memory["cpu"] = f"{profile.memory.recommended_cpu_offload_gb}GiB"

    if requested_mode in ("data_parallel", "nvlink_sharded"):
        return requested_mode, max_memory

    # Auto mode: inspect model name size indicator
    lower = model_name_or_path.lower()
    is_large_model = any(tag in lower for tag in ("7b", "8b", "9b", "13b", "14b", "32b", "70b"))
    if is_large_model and not use_mock_model:
        return "nvlink_sharded", max_memory

    return "data_parallel", max_memory


def snapshot_gpu_telemetry() -> list[dict[str, float | int]]:
    """Capture instantaneous and peak VRAM usage across all active CUDA devices."""
    if not torch.cuda.is_available():
        return []
    stats = []
    for i in range(torch.cuda.device_count()):
        stats.append(
            {
                "gpu_index": i,
                "allocated_mb": round(torch.cuda.memory_allocated(i) / (1024**2), 2),
                "reserved_mb": round(torch.cuda.memory_reserved(i) / (1024**2), 2),
                "max_allocated_mb": round(torch.cuda.max_memory_allocated(i) / (1024**2), 2),
            }
        )
    return stats
