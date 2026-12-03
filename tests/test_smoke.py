"""Fast CPU smoke tests for `subriemannian-llm-decoding`."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]


class _DummyRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.linspace(0.7, 1.4, dim))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (x / r) * self.weight


def test_sha256sums_integrity() -> None:
    sha_files = sorted(REPO_ROOT.rglob("SHA256SUMS"))
    assert len(sha_files) == 3
    for sf in sha_files:
        checked = 0
        for raw_line in sf.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            expected, rel = line.split(None, 1)
            target = sf.parent / rel.lstrip("*")
            assert target.is_file(), f"Missing checksum target: {target}"
            actual = hashlib.sha256(target.read_bytes()).hexdigest().lower()
            assert actual == expected.lower(), f"SHA-256 mismatch for {target}"
            checked += 1
        assert checked > 0


def test_core_package_imports() -> None:
    import token_topology
    from token_topology import (
        config,
        connection_audit,
        hardware,
        paths,
        reproducibility,
        steering_utils,
    )

    assert hasattr(token_topology, "__version__")
    assert paths.repo_root().resolve() == REPO_ROOT.resolve()
    assert hasattr(config, "HardwareRuntimeConfig")
    assert hasattr(hardware, "detect_hardware_profile")
    assert hasattr(reproducibility, "set_global_seed")
    assert hasattr(steering_utils, "local_fisher_from_pre_state")
    assert hasattr(connection_audit, "audit_connection_bottleneck")


def test_pullback_norm_matches_autograd() -> None:
    from token_topology.steering_utils import apply_final_norm_f32, pullback_norm_f32

    torch.manual_seed(0)
    batch, dim, m_dirs = 3, 16, 4
    h_pre = torch.randn(batch, dim, dtype=torch.float32)
    z_post = torch.randn(batch, m_dirs, dim, dtype=torch.float32)

    for norm_layer in (_DummyRMSNorm(dim), nn.LayerNorm(dim)):
        with torch.no_grad():
            if hasattr(norm_layer, "bias") and norm_layer.bias is not None:
                norm_layer.bias.copy_(torch.linspace(-0.2, 0.2, dim))
            y_analytic = apply_final_norm_f32(h_pre, norm_layer)
            y_ref = norm_layer(h_pre).float()
            assert torch.allclose(y_analytic, y_ref, atol=1e-5, rtol=1e-5)

        pullback = pullback_norm_f32(h_pre, z_post, norm_layer)

        def _norm_fn(x: torch.Tensor) -> torch.Tensor:
            return norm_layer(x)

        vjp_rows = []
        for b in range(batch):
            rows_m = []
            for m in range(m_dirs):
                _, vjp = torch.autograd.functional.vjp(_norm_fn, h_pre[b], z_post[b, m])
                rows_m.append(vjp)
            vjp_rows.append(torch.stack(rows_m, dim=0))
        pullback_ref = torch.stack(vjp_rows, dim=0)
        assert torch.allclose(pullback, pullback_ref, atol=1e-5, rtol=1e-5)


def test_claim_and_lean_manifests() -> None:
    claims = json.loads((REPO_ROOT / "results" / "claim_audit" / "claims_p04.json").read_text(encoding="utf-8"))
    assert len(claims["claims"]) == 35

    report = json.loads((REPO_ROOT / "formal" / "lean4_verification_report.json").read_text(encoding="utf-8"))
    assert report["sorry_count"] == 0
    assert report["custom_axiom_count"] == 0
    assert report["total_verified_theorems"] == 58
    assert len(report["verified_theorems"]) == 58

    lean_src = (REPO_ROOT / "formal" / "P04_SubRiemannian.lean").read_text(encoding="utf-8")
    code_only = re.sub(r"/-.*?-/", " ", lean_src, flags=re.DOTALL)
    code_only = re.sub(r"--[^\n]*", " ", code_only)
    assert re.search(r"\bsorry\b", code_only) is None


def test_remediation_runner_dry_run() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "p04_run_gpu_remediation.py"), "--tier", "all", "--dry-run"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "DRY_RUN_OK" in proc.stdout
