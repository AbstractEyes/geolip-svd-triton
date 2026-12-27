"""
hardware.py — Auto GPU profiling & Colab memory hygiene for A100-40GB, A100-80GB, and G4 (RTX PRO 6000 Blackwell).

Provides deterministic, VRAM-aware configuration presets so reusable Colab notebooks
and benchmark scripts adapt automatically to whichever GPU Colab assigns without
OOMing or requiring manual cell edits.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import gc
import os
from typing import Any, Dict, Optional

import torch


@dataclass(frozen=True)
class GPUProfile:
    """Detected hardware profile and tuned defaults for SVD kernels & text training."""

    tier: str                 # 'g4_blackwell_96g' | 'a100_80g' | 'a100_40g' | 'l4_24g' | 'rtx4090_24g' | 't4_16g' | 'cuda_other' | 'cpu'
    device_name: str
    vram_gb: float
    sm_major: int
    sm_minor: int
    supports_bf16: bool
    supports_fp64_fast: bool  # True on A100 (1:2 FP64 TC), lower ratio on consumer/workstation Blackwell/Ada
    has_triton: bool
    triton_version: str
    # Kernel tuning defaults
    default_block_m: int
    default_num_warps: int
    bench_batch_sizes: tuple[int, ...]
    bench_max_n: int
    # Text optimizer crucible defaults (keep effective tokens/step matched via grad_accum!)
    lm_preset: str            # 'nano_15m' | 'small_45m' | 'med_85m'
    seq_len: int
    micro_batch_size: int
    grad_accum_steps: int
    amp_dtype: str            # 'bfloat16' | 'float16' | 'float32'
    compile_default: bool

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["bench_batch_sizes"] = list(self.bench_batch_sizes)
        return d

    @property
    def tokens_per_step(self) -> int:
        return self.micro_batch_size * self.grad_accum_steps * self.seq_len

    def summary(self) -> str:
        return (
            f"GPUProfile(tier={self.tier}, device={self.device_name!r}, "
            f"vram={self.vram_gb:.1f}GB, sm={self.sm_major}.{self.sm_minor}, "
            f"triton={self.triton_version if self.has_triton else 'none'}, "
            f"lm={self.lm_preset}, bs={self.micro_batch_size}x{self.grad_accum_steps} "
            f"@ seq={self.seq_len} [{self.tokens_per_step:,} tok/step], amp={self.amp_dtype})"
        )


def _detect_triton() -> tuple[bool, str]:
    try:
        import triton
        return True, str(getattr(triton, "__version__", "unknown"))
    except Exception:
        return False, "none"


def detect_gpu_profile(device_index: int = 0) -> GPUProfile:
    """Inspect active CUDA device and return tuned defaults for A100-40G, A100-80G, G4, or fallback."""
    has_triton, triton_ver = _detect_triton()

    if not torch.cuda.is_available():
        return GPUProfile(
            tier="cpu",
            device_name="CPU",
            vram_gb=0.0,
            sm_major=0,
            sm_minor=0,
            supports_bf16=False,
            supports_fp64_fast=True,
            has_triton=False,
            triton_version="none",
            default_block_m=64,
            default_num_warps=4,
            bench_batch_sizes=(16, 64),
            bench_max_n=16,
            lm_preset="nano_15m",
            seq_len=256,
            micro_batch_size=4,
            grad_accum_steps=1,
            amp_dtype="float32",
            compile_default=False,
        )

    props = torch.cuda.get_device_properties(device_index)
    name = props.name
    lname = name.lower()
    vram_gb = props.total_memory / (1024 ** 3)
    sm_major, sm_minor = props.major, props.minor
    bf16_ok = sm_major >= 8 and torch.cuda.is_bf16_supported()

    # Colab G4: NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120, ~95-96 GB VRAM)
    if ("pro 6000" in lname or "blackwell" in lname or sm_major >= 12) and vram_gb >= 75.0:
        return GPUProfile(
            tier="g4_blackwell_96g",
            device_name=name,
            vram_gb=vram_gb,
            sm_major=sm_major,
            sm_minor=sm_minor,
            supports_bf16=bf16_ok,
            supports_fp64_fast=False,
            has_triton=has_triton,
            triton_version=triton_ver,
            default_block_m=128,
            default_num_warps=4,
            bench_batch_sizes=(128, 512, 2048, 8192),
            bench_max_n=32,
            lm_preset="small_45m",
            seq_len=512,
            micro_batch_size=64,
            grad_accum_steps=1,   # 32,768 tok/step — exact parity across A100-40G / A100-80G / G4!
            amp_dtype="bfloat16" if bf16_ok else "float16",
            compile_default=False,
        )

    # Colab A100-80GB (sm_80, ~79-80 GB VRAM, full-rate FP64 Tensor Cores)
    if "a100" in lname and vram_gb >= 65.0:
        return GPUProfile(
            tier="a100_80g",
            device_name=name,
            vram_gb=vram_gb,
            sm_major=sm_major,
            sm_minor=sm_minor,
            supports_bf16=bf16_ok,
            supports_fp64_fast=True,
            has_triton=has_triton,
            triton_version=triton_ver,
            default_block_m=128,
            default_num_warps=4,
            bench_batch_sizes=(128, 512, 2048, 8192),
            bench_max_n=32,
            lm_preset="small_45m",
            seq_len=512,
            micro_batch_size=64,
            grad_accum_steps=1,   # 32,768 tok/step
            amp_dtype="bfloat16" if bf16_ok else "float16",
            compile_default=False,
        )

    # Colab A100-40GB (sm_80, ~39-40 GB VRAM, full-rate FP64 Tensor Cores)
    if "a100" in lname or (sm_major == 8 and vram_gb >= 32.0):
        return GPUProfile(
            tier="a100_40g",
            device_name=name,
            vram_gb=vram_gb,
            sm_major=sm_major,
            sm_minor=sm_minor,
            supports_bf16=bf16_ok,
            supports_fp64_fast=True,
            has_triton=has_triton,
            triton_version=triton_ver,
            default_block_m=128,
            default_num_warps=4,
            bench_batch_sizes=(128, 512, 2048, 4096),
            bench_max_n=32,
            lm_preset="small_45m",
            seq_len=512,
            micro_batch_size=32,
            grad_accum_steps=2,   # 32,768 tok/step — identical effective batch to A100-80G & G4!
            amp_dtype="bfloat16" if bf16_ok else "float16",
            compile_default=False,
        )

    # H100 / H200 / other large datacenter cards
    if vram_gb >= 65.0:
        return GPUProfile(
            tier="datacenter_large",
            device_name=name,
            vram_gb=vram_gb,
            sm_major=sm_major,
            sm_minor=sm_minor,
            supports_bf16=bf16_ok,
            supports_fp64_fast=(sm_major == 9),
            has_triton=has_triton,
            triton_version=triton_ver,
            default_block_m=128,
            default_num_warps=4,
            bench_batch_sizes=(128, 512, 2048, 8192),
            bench_max_n=32,
            lm_preset="small_45m",
            seq_len=512,
            micro_batch_size=64,
            grad_accum_steps=1,
            amp_dtype="bfloat16" if bf16_ok else "float16",
            compile_default=False,
        )

    # L4 / RTX 4090 / 24GB class
    if vram_gb >= 20.0:
        tier = "rtx4090_24g" if "4090" in lname else "l4_24g"
        return GPUProfile(
            tier=tier,
            device_name=name,
            vram_gb=vram_gb,
            sm_major=sm_major,
            sm_minor=sm_minor,
            supports_bf16=bf16_ok,
            supports_fp64_fast=False,
            has_triton=has_triton,
            triton_version=triton_ver,
            default_block_m=128,
            default_num_warps=4,
            bench_batch_sizes=(64, 256, 1024),
            bench_max_n=32,
            lm_preset="small_45m",
            seq_len=512,
            micro_batch_size=16,
            grad_accum_steps=4,   # 32,768 tok/step
            amp_dtype="bfloat16" if bf16_ok else "float16",
            compile_default=False,
        )

    # T4 / 16GB fallback
    return GPUProfile(
        tier="t4_16g" if "t4" in lname else "cuda_other",
        device_name=name,
        vram_gb=vram_gb,
        sm_major=sm_major,
        sm_minor=sm_minor,
        supports_bf16=bf16_ok,
        supports_fp64_fast=False,
        has_triton=has_triton,
        triton_version=triton_ver,
        default_block_m=64,
        default_num_warps=4,
        bench_batch_sizes=(64, 256, 512),
        bench_max_n=16,
        lm_preset="nano_15m",
        seq_len=512,
        micro_batch_size=8,
        grad_accum_steps=8,       # 32,768 tok/step
        amp_dtype="float16",
        compile_default=False,
    )


def get_amp_dtype(profile: GPUProfile) -> torch.dtype:
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[profile.amp_dtype]


from contextlib import contextmanager


@contextmanager
def ieee_fp32_matmul(enabled: bool = True):
    """Temporarily disable TF32 on Ampere/Blackwell CUDA matmuls for strict IEEE-754 fp32 accuracy.

    Leaves global TF32 enabled for fast LM training while ensuring SVD/Polar/Procrustes
    internal `torch.bmm` calls achieve ~1e-6 IEEE fp32 precision instead of ~1.5e-3 TF32 noise.
    """
    if not enabled or not torch.cuda.is_available():
        yield
        return
    prev = bool(torch.backends.cuda.matmul.allow_tf32)
    if not prev:
        yield
        return
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


def cleanup_gpu(synchronize: bool = True) -> Dict[str, float]:
    """Release cached GPU allocations cleanly between tasks without restarting runtime."""
    gc.collect()
    if torch.cuda.is_available():
        try:
            if synchronize:
                torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            return {
                "allocated_mb": torch.cuda.memory_allocated() / (1024 ** 2),
                "reserved_mb": torch.cuda.memory_reserved() / (1024 ** 2),
            }
        except Exception:
            return {"allocated_mb": -1.0, "reserved_mb": -1.0}
    return {"allocated_mb": 0.0, "reserved_mb": 0.0}


def configure_runtime_env(cache_root: Optional[str] = None) -> str:
    """Configure TF32, inductor/triton caches, and allocator behavior on local SSD."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    root = cache_root or os.environ.get("GEOLIP_SVD_CACHE", os.path.expanduser("~/.cache/geolip_svd_triton"))
    os.makedirs(root, exist_ok=True)
    os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(root, "triton_cache"))
    os.makedirs(os.environ["TRITON_CACHE_DIR"], exist_ok=True)
    return root


def query_gpu_telemetry(device_index: int = 0) -> Dict[str, Any]:
    """Query live GPU SM clock (MHz), max SM clock, temperature (C), and power draw (W) via nvidia-smi."""
    if not torch.cuda.is_available():
        return {}
    try:
        import subprocess

        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={device_index}",
                "--query-gpu=clocks.sm,clocks.max.sm,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).decode().strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        if len(parts) >= 4:
            return {
                "sm_mhz": float(parts[0]),
                "max_sm_mhz": float(parts[1]),
                "temp_c": float(parts[2]),
                "power_w": float(parts[3]),
            }
    except Exception:
        pass
    return {}
