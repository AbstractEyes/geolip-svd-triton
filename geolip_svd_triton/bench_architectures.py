"""
bench_architectures.py — Direct GPU speed, parity, and convergence benchmarks across
standard model shapes (Transformers, DiT, ViT, ResNet, ConvNeXt, Diffusion 2D UNet)
and geometric/orthogonal modules (OPLoRALinear, OrthogonalConv2d, OrthogonalLinear,
CayleyLinear, SpectralSVDBottleneck, Batched Procrustes).
"""

from __future__ import annotations

import math
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .dispatch import batched_procrustes, batched_svd, newton_schulz_polar, polar
from .hardware import GPUProfile, cleanup_gpu, detect_gpu_profile, get_amp_dtype, ieee_fp32_matmul
from .optim import NorMuonNS8, SVDTextOptimizer, effective_rank, partition_model_params
from .ortho import (
    CayleyLinear,
    OPLoRALinear,
    OrthogonalConv2d,
    OrthogonalLinear,
    SpectralSVDBottleneck,
)


def _sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _time_fn_ms(fn: Callable[[], Any], *, warmup: int = 3, iters: int = 12) -> float:
    for _ in range(warmup):
        fn()
    _sync_cuda()
    times: List[float] = []
    if torch.cuda.is_available():
        for _ in range(iters):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            fn()
            e1.record()
            torch.cuda.synchronize()
            times.append(float(e0.elapsed_time(e1)))
    else:
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return times[len(times) // 2]


def _peak_vram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated() / (1024 ** 3))


# ---------------------------------------------------------------------------
# Standard & Geometric Benchmark Architectures
# ---------------------------------------------------------------------------


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * rms).to(x.dtype) * self.weight


class _StdTransformerBlock(nn.Module):
    """Standard LLaMA/Qwen/DiT-style Transformer block (QK-RMSNorm + FP32 attn logits + SwiGLU)."""

    def __init__(self, dim: int, n_heads: int, mlp_ratio: float = 2.75):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        hidden = int(dim * mlp_ratio)
        hidden = ((hidden + 63) // 64) * 64
        self.norm1 = _RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = _RMSNorm(self.head_dim)
        self.k_norm = _RMSNorm(self.head_dim)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = _RMSNorm(dim)
        self.w_gate = nn.Linear(dim, hidden, bias=False)
        self.w_up = nn.Linear(dim, hidden, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        B, S, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, S, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q.float(), k.float(), v.float()).to(x.dtype)
        x = x + self.o_proj(attn.transpose(1, 2).reshape(B, S, D))
        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x


class _StdTransformerStack(nn.Module):
    def __init__(self, dim: int, n_layers: int, n_heads: int, out_dim: int = 256):
        super().__init__()
        self.tok_emb = nn.Linear(dim, dim, bias=False)
        self.blocks = nn.ModuleList([_StdTransformerBlock(dim, n_heads) for _ in range(n_layers)])
        self.norm_f = _RMSNorm(dim)
        self.lm_head = nn.Linear(dim, out_dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        h = self.tok_emb(x)
        for blk in self.blocks:
            h = blk(h)
        return self.lm_head(self.norm_f(h))


class _ResNetBasicBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
            if stride != 1 or in_c != out_c
            else nn.Identity()
        )

    def forward(self, x: Tensor) -> Tensor:
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        h = self.bn2(self.conv2(h))
        return F.relu(h + self.shortcut(x), inplace=True)


class _CIFARResNet18(nn.Module):
    """Standard CIFAR-style ResNet-18 (~11.2M params, 3x3 dense convs)."""

    def __init__(self, num_classes: int = 10, base_c: int = 64):
        super().__init__()
        self.conv_in = nn.Conv2d(3, base_c, 3, stride=1, padding=1, bias=False)
        self.bn_in = nn.BatchNorm2d(base_c)
        self.stage1 = nn.Sequential(_ResNetBasicBlock(base_c, base_c), _ResNetBasicBlock(base_c, base_c))
        self.stage2 = nn.Sequential(_ResNetBasicBlock(base_c, base_c * 2, stride=2), _ResNetBasicBlock(base_c * 2, base_c * 2))
        self.stage3 = nn.Sequential(_ResNetBasicBlock(base_c * 2, base_c * 4, stride=2), _ResNetBasicBlock(base_c * 4, base_c * 4))
        self.stage4 = nn.Sequential(_ResNetBasicBlock(base_c * 4, base_c * 8, stride=2), _ResNetBasicBlock(base_c * 8, base_c * 8))
        self.head = nn.Linear(base_c * 8, num_classes)

    def forward(self, x: Tensor, return_feat: bool = False):
        h = F.relu(self.bn_in(self.conv_in(x)), inplace=True)
        h = self.stage4(self.stage3(self.stage2(self.stage1(h))))
        feat = h.mean(dim=(-2, -1))
        logits = self.head(feat)
        if return_feat:
            return logits, feat
        return logits


class _ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, expand: int = 4):
        super().__init__()
        self.dw_conv = nn.Conv2d(dim, dim, 7, padding=3, groups=dim)
        self.norm = nn.GroupNorm(1, dim)
        self.pw1 = nn.Conv2d(dim, dim * expand, 1)
        self.pw2 = nn.Conv2d(dim * expand, dim, 1)
        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), 1e-2))

    def forward(self, x: Tensor) -> Tensor:
        h = self.dw_conv(x)
        h = self.norm(h)
        h = self.pw2(F.gelu(self.pw1(h)))
        return x + self.gamma * h


class _ConvNeXtStageNet(nn.Module):
    def __init__(self, dim: int = 256, depth: int = 6, num_classes: int = 10):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, dim, 4, stride=4), nn.GroupNorm(1, dim))
        self.blocks = nn.Sequential(*[_ConvNeXtBlock(dim) for _ in range(depth)])
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        h = self.blocks(self.stem(x))
        return self.head(h.mean(dim=(-2, -1)))


def _gn_groups(c: int) -> int:
    for g in (32, 16, 8, 4, 2, 1):
        if c % g == 0:
            return g
    return 1


class _UNetResBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.gn1 = nn.GroupNorm(_gn_groups(in_c), in_c)
        self.conv1 = nn.Conv2d(in_c, out_c, 3, padding=1)
        self.gn2 = nn.GroupNorm(_gn_groups(out_c), out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1)
        self.skip = nn.Conv2d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv1(F.silu(self.gn1(x)))
        h = self.conv2(F.silu(self.gn2(h)))
        return h + self.skip(x)


class _DiffusionUNet2D(nn.Module):
    """Diffusion-style 2D Conv + Middle Self-Attention UNet denoiser (~10.5M params at base_c=96)."""

    def __init__(self, in_c: int = 3, base_c: int = 96):
        super().__init__()
        c1, c2, c3 = base_c, base_c * 2, base_c * 3
        self.conv_in = nn.Conv2d(in_c, c1, 3, padding=1)
        self.down1 = _UNetResBlock(c1, c1)
        self.ds1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
        self.down2 = _UNetResBlock(c2, c2)
        self.ds2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
        self.mid1 = _UNetResBlock(c3, c3)
        self.mid_attn = _StdTransformerBlock(c3, n_heads=max(4, c3 // 48), mlp_ratio=2.0)
        self.mid2 = _UNetResBlock(c3, c3)
        self.up2 = _UNetResBlock(c3 + c2, c2)
        self.up1 = _UNetResBlock(c2 + c1, c1)
        self.norm_out = nn.GroupNorm(_gn_groups(c1), c1)
        self.conv_out = nn.Conv2d(c1, in_c, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        h0 = self.conv_in(x)
        h1 = self.down1(h0)
        h2 = self.down2(self.ds1(h1))
        m = self.mid1(self.ds2(h2))
        B, C, H, W = m.shape
        m_seq = self.mid_attn(m.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(B, C, H, W)
        m = self.mid2(m_seq)
        u2 = self.up2(torch.cat([F.interpolate(m, size=h2.shape[-2:], mode="nearest"), h2], dim=1))
        u1 = self.up1(torch.cat([F.interpolate(u2, size=h1.shape[-2:], mode="nearest"), h1], dim=1))
        return self.conv_out(F.silu(self.norm_out(u1)))


class _CIFARViT(nn.Module):
    """Standard Vision Transformer (patch=4, QK-RMSNorm + SwiGLU, ~10M params at dim=384, depth=8)."""

    def __init__(self, img_size: int = 32, patch_size: int = 4, dim: int = 384, depth: int = 8, n_heads: int = 6, num_classes: int = 10):
        super().__init__()
        n_patches = (img_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.randn(1, n_patches, dim) * 0.02)
        self.blocks = nn.ModuleList([_StdTransformerBlock(dim, n_heads, mlp_ratio=2.667) for _ in range(depth)])
        self.norm = _RMSNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: Tensor, return_feat: bool = False):
        h = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        feat = h.mean(dim=1)
        logits = self.head(feat)
        if return_feat:
            return logits, feat
        return logits


class _StandardLoRALinear(nn.Module):
    """Control standard LoRA without orthogonal subspace projection."""

    def __init__(self, base_layer: nn.Linear, rank: int = 16, alpha: float = 16.0):
        super().__init__()
        self.base = base_layer
        for p in self.base.parameters():
            p.requires_grad_(False)
        out_f, in_f = base_layer.weight.shape
        self.scale = float(alpha) / float(rank)
        self.lora_A = nn.Parameter(torch.empty((rank, in_f), dtype=torch.float32, device=base_layer.weight.device))
        self.lora_B = nn.Parameter(torch.zeros((out_f, rank), dtype=torch.float32, device=base_layer.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: Tensor) -> Tensor:
        base_out = self.base(x)
        delta = F.linear(F.linear(x.to(self.lora_A.dtype), self.lora_A), self.lora_B) * self.scale
        return base_out + delta.to(base_out.dtype)


# ---------------------------------------------------------------------------
# Suite 1: Direct Architecture Speed & Parity Benchmarks (Standard + Strange)
# ---------------------------------------------------------------------------


def _build_opt_variant(model: nn.Module, opt_name: str, *, compute_dtype: str = "bf16") -> torch.optim.Optimizer:
    if opt_name == "adamw":
        return SVDTextOptimizer.from_model(
            model, mode="adamw", lr=1e-3, adamw_lr=1e-3, matrix_wd=0.05, readout_wd=0.05, include_convs=True
        )
    if opt_name == "muon_ns5":
        return SVDTextOptimizer.from_model(
            model,
            mode="muon_ns5",
            lr=3e-3,
            adamw_lr=6e-4,
            matrix_wd=0.01,
            ns_steps=5,
            normuon_beta2=0.0,
            compute_dtype=compute_dtype,
            include_convs=True,
        )
    if opt_name == "normuon_ns8":
        return NorMuonNS8.from_model(
            model, lr=3e-3, adamw_lr=6e-4, matrix_wd=0.08, normuon_beta2=0.95, compute_dtype=compute_dtype, samuon=False
        )
    if opt_name == "triton_samuon16":
        return NorMuonNS8.from_model(
            model,
            lr=3e-3,
            adamw_lr=6e-4,
            matrix_wd=0.08,
            normuon_beta2=0.95,
            compute_dtype=compute_dtype,
            samuon=True,
            samuon_gamma=2.0,
            samuon_rank=16,
            samuon_warmup_steps=1,
            samuon_preserve_norm=True,
        )
    raise ValueError(f"Unknown opt_name={opt_name!r}")


def run_architecture_speed_benchmark(
    params: Optional[Dict[str, Any]] = None,
    profile: Optional[GPUProfile] = None,
) -> Dict[str, Any]:
    """Direct speed, VRAM, routing, and parity benchmarks across standard + geometric shapes."""
    params = dict(params or {})
    profile = profile or detect_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dt = get_amp_dtype(profile) if device.type == "cuda" else torch.float32
    opt_compute_dt = "bf16" if (device.type == "cuda" and profile.supports_bf16) else "fp32"
    warmup = int(params.get("warmup", 3))
    iters = int(params.get("iters", 10))
    smoke = bool(params.get("smoke", device.type != "cuda"))

    # --- 1. Standard Transformer & Conv/UNet Optimizer Step Benchmarks ---
    arch_specs: List[Tuple[str, Callable[[], nn.Module], Callable[[], Tensor]]] = []
    if smoke:
        arch_specs = [
            ("Transformer_d128_2L", lambda: _StdTransformerStack(128, 2, 4, 64), lambda: torch.randn(2, 16, 128, device=device)),
            ("ResNet18_Conv2d", lambda: _CIFARResNet18(10, base_c=32), lambda: torch.randn(4, 3, 32, 32, device=device)),
            ("ConvNeXt_DW_PW", lambda: _ConvNeXtStageNet(dim=64, depth=2), lambda: torch.randn(4, 3, 32, 32, device=device)),
            ("Diffusion_UNet2D", lambda: _DiffusionUNet2D(3, base_c=32), lambda: torch.randn(4, 3, 32, 32, device=device)),
            ("ViT_Patch4", lambda: _CIFARViT(32, 4, dim=128, depth=2, n_heads=4), lambda: torch.randn(4, 3, 32, 32, device=device)),
        ]
    else:
        arch_specs = [
            ("Transformer_GPT_ViT_d768_4L", lambda: _StdTransformerStack(768, 4, 12, 256), lambda: torch.randn(8, 256, 768, device=device)),
            ("Transformer_DiT_d1024_4L", lambda: _StdTransformerStack(1024, 4, 16, 256), lambda: torch.randn(8, 256, 1024, device=device)),
            ("Transformer_LLaMA_d2048_2L", lambda: _StdTransformerStack(2048, 2, 16, 256), lambda: torch.randn(4, 256, 2048, device=device)),
            ("Transformer_Qwen_d4096_1L", lambda: _StdTransformerStack(4096, 1, 32, 256), lambda: torch.randn(2, 128, 4096, device=device)),
            ("ResNet18_Conv2d_11M", lambda: _CIFARResNet18(10, base_c=64), lambda: torch.randn(64, 3, 32, 32, device=device)),
            ("ConvNeXt_Base_DW_PW", lambda: _ConvNeXtStageNet(dim=256, depth=6), lambda: torch.randn(32, 3, 64, 64, device=device)),
            ("Diffusion_UNet2D_ConvAttn", lambda: _DiffusionUNet2D(3, base_c=96), lambda: torch.randn(32, 3, 32, 32, device=device)),
            ("ViT_Small_Patch4_8L", lambda: _CIFARViT(32, 4, dim=384, depth=8, n_heads=6), lambda: torch.randn(64, 3, 32, 32, device=device)),
        ]

    optimizer_rows: List[Dict[str, Any]] = []
    for arch_name, build_fn, input_fn in arch_specs:
        torch.manual_seed(42)
        probe_model = build_fn()
        parts = partition_model_params(probe_model, include_convs=True)
        total_p = sum(p.numel() for p in probe_model.parameters())
        muon_p = sum(p.numel() for _, p in parts["matrix_2d"])
        conv_muon_n = sum(1 for _, p in parts["matrix_2d"] if p.ndim >= 3)
        del probe_model

        for opt_name in ("adamw", "muon_ns5", "normuon_ns8", "triton_samuon16"):
            cleanup_gpu()
            torch.manual_seed(42)
            model = build_fn().to(device).train()
            x = input_fn()
            opt = _build_opt_variant(model, opt_name, compute_dtype=opt_compute_dt)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()

            def _full_step():
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device.type == "cuda")):
                    y = model(x)
                    loss = y.float().pow(2).mean()
                loss.backward()
                opt.step()

            step_ms = _time_fn_ms(_full_step, warmup=warmup, iters=iters)

            # Time optimizer.step() alone on live gradients
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device.type == "cuda")):
                model(x).float().pow(2).mean().backward()
            opt_ms = _time_fn_ms(opt.step, warmup=warmup, iters=iters)

            finite = all(bool(torch.isfinite(p).all().item()) for p in model.parameters())
            optimizer_rows.append(
                {
                    "arch": arch_name,
                    "params_m": round(total_p / 1e6, 2),
                    "muon_pct": round(100.0 * muon_p / max(1, total_p), 1),
                    "conv_layers_on_muon": conv_muon_n,
                    "optimizer": opt_name,
                    "step_ms": round(step_ms, 3),
                    "opt_ms": round(opt_ms, 3),
                    "peak_vram_gb": round(_peak_vram_gb(), 3),
                    "finite": finite,
                }
            )
            del model, opt, x

    # --- 2. OPLoRALinear Direct Speed & Parity Benchmarks (Init + Forward/Backward) ---
    oplora_dims = (128,) if smoke else (768, 1024, 2048, 4096)
    oplora_rows: List[Dict[str, Any]] = []
    for d in oplora_dims:
        for rank, top_k in ((8, 16),) if smoke else ((16, 16), (16, 32)):
            cleanup_gpu()
            torch.manual_seed(100 + d + top_k)
            # Construct realistic heavy-tailed pretrained weight (strong top-k spectrum)
            U0, _ = torch.linalg.qr(torch.randn(d, d, device=device))
            V0, _ = torch.linalg.qr(torch.randn(d, d, device=device))
            s0 = torch.cat([
                torch.linspace(8.0, 2.0, top_k, device=device),
                torch.linspace(0.6, 0.05, d - top_k, device=device),
            ])
            W_pre = (U0 * s0.unsqueeze(0)) @ V0.T

            base_exact = nn.Linear(d, d, bias=False, device=device)
            base_fast = nn.Linear(d, d, bias=False, device=device)
            base_std = nn.Linear(d, d, bias=False, device=device)
            with torch.no_grad():
                base_exact.weight.copy_(W_pre)
                base_fast.weight.copy_(W_pre)
                base_std.weight.copy_(W_pre)

            _sync_cuda()
            t0 = time.perf_counter()
            op_exact = OPLoRALinear(base_exact, rank=rank, top_k=top_k, fast_init=False).to(device)
            _sync_cuda()
            init_exact_ms = (time.perf_counter() - t0) * 1000.0

            # Warmup Triton randomized top-k once, then time fresh init
            _ = OPLoRALinear(base_fast, rank=rank, top_k=top_k, fast_init=True).to(device)
            _sync_cuda()
            t0 = time.perf_counter()
            op_fast = OPLoRALinear(base_fast, rank=rank, top_k=top_k, fast_init=True).to(device)
            _sync_cuda()
            init_triton_ms = (time.perf_counter() - t0) * 1000.0

            # Subspace alignment between Triton randomized top-k and exact fp64 SVD
            with torch.no_grad():
                u_align = float((op_exact.U_k.T @ op_fast.U_k).pow(2).sum().item() / top_k)
                v_align = float((op_exact.V_k.T @ op_fast.V_k).pow(2).sum().item() / top_k)

            op_polar = OPLoRALinear(base_fast, rank=rank, top_k=top_k, fast_init=True, polar_a=True).to(device)
            std_lora = _StandardLoRALinear(base_std, rank=rank).to(device)

            # Verify exact zero-birth & zero subspace leak after random B perturbation
            x_probe = torch.randn(4 if smoke else 32, 16 if smoke else 64, d, device=device)
            with torch.no_grad():
                zero_birth_err = float((op_exact(x_probe) - base_exact(x_probe)).abs().max().item())
                op_exact.lora_B.normal_(0.0, 0.05)
                op_polar.lora_B.normal_(0.0, 0.05)
                std_lora.lora_B.normal_(0.0, 0.05)
                leak_exact = float(op_exact.subspace_leak())
                leak_polar = float(op_polar.subspace_leak())

            def _fb(mod: nn.Module):
                mod.zero_grad(set_to_none=True)
                y = mod(x_probe)
                y.pow(2).mean().backward()

            # PyTorch torch.linalg.svd polar-OPLoRA baseline for direct F+B speedup proof
            def _fb_torch_polar():
                op_polar.zero_grad(set_to_none=True)
                U_k = op_polar.U_k
                V_k = op_polar.V_k
                B_p = op_polar.lora_B - U_k @ (U_k.T @ op_polar.lora_B)
                A_p = op_polar.lora_A - (op_polar.lora_A @ V_k) @ V_k.T
                Uu, _, Vvh = torch.linalg.svd(A_p, full_matrices=False)
                A_p = Uu @ Vvh
                A_p = A_p - (A_p @ V_k) @ V_k.T
                y = op_polar.base(x_probe) + F.linear(F.linear(x_probe, A_p), B_p) * op_polar.scale
                y.pow(2).mean().backward()

            std_fb_ms = _time_fn_ms(lambda: _fb(std_lora), warmup=warmup, iters=iters)
            op_fb_ms = _time_fn_ms(lambda: _fb(op_exact), warmup=warmup, iters=iters)
            op_polar_triton_ms = _time_fn_ms(lambda: _fb(op_polar), warmup=warmup, iters=iters)
            op_polar_torch_ms = _time_fn_ms(_fb_torch_polar, warmup=warmup, iters=iters)

            oplora_rows.append(
                {
                    "dim": d,
                    "rank": rank,
                    "top_k": top_k,
                    "init_exact_ms": round(init_exact_ms, 2),
                    "init_triton_ms": round(init_triton_ms, 2),
                    "init_speedup_x": round(init_exact_ms / max(init_triton_ms, 1e-6), 2),
                    "subspace_overlap": round(0.5 * (u_align + v_align), 5),
                    "std_lora_fb_ms": round(std_fb_ms, 3),
                    "oplora_fb_ms": round(op_fb_ms, 3),
                    "polar_oplora_triton_fb_ms": round(op_polar_triton_ms, 3),
                    "polar_oplora_torch_fb_ms": round(op_polar_torch_ms, 3),
                    "polar_oplora_speedup_x": round(op_polar_torch_ms / max(op_polar_triton_ms, 1e-6), 2),
                    "zero_birth_err": zero_birth_err,
                    "leak_exact": round(leak_exact, 8),
                    "leak_polar": round(leak_polar, 8),
                }
            )

    # --- 3. Strange & Geometric Layers: OrthogonalConv2d, OrthogonalLinear, Cayley, SpectralSVDBottleneck, Procrustes ---
    geom_rows: List[Dict[str, Any]] = []

    # 3a. OrthogonalConv2d (K <= 32 Triton polar vs K > 32 NS_8 vs PyTorch torch.linalg.svd polar)
    conv_cases = (
        [("OrthoConv2d_1x1_64x16", 64, 16, 1, 1, 16)]
        if smoke
        else [
            ("OrthoConv2d_1x1_256x16", 256, 16, 1, 1, 32),
            ("OrthoConv2d_1x1_512x32", 512, 32, 1, 1, 32),
            ("OrthoConv2d_3x3_grp_C128_g64_K18", 128, 128, 3, 64, 32),
            ("OrthoConv2d_3x3_dense_C128_NS8", 128, 128, 3, 1, 32),
        ]
    )
    for cname, cin, cout, ks, grp, hw in conv_cases:
        cleanup_gpu()
        layer = OrthogonalConv2d(cin, cout, ks, padding=ks // 2, groups=grp).to(device).train()
        x_c = torch.randn(8 if smoke else 32, cin, hw, hw, device=device)

        def _conv_triton():
            layer.zero_grad(set_to_none=True)
            layer(x_c).pow(2).mean().backward()

        def _conv_torch():
            layer.zero_grad(set_to_none=True)
            w2 = layer.weight.reshape(cout, -1)
            Uu, _, Vvh = torch.linalg.svd(w2, full_matrices=False)
            W_q = (Uu @ Vvh).reshape_as(layer.weight)
            F.conv2d(x_c, W_q, padding=ks // 2, groups=grp).pow(2).mean().backward()

        t_tr = _time_fn_ms(_conv_triton, warmup=warmup, iters=iters)
        t_pt = _time_fn_ms(_conv_torch, warmup=warmup, iters=iters)
        with torch.no_grad():
            W_q = layer.orthogonal_weight().reshape(cout, -1).float()
            gram = (W_q @ W_q.T) if W_q.shape[0] <= W_q.shape[1] else (W_q.T @ W_q)
            orth_err = float((gram - torch.eye(gram.shape[0], device=device)).abs().max().item())
        geom_rows.append(
            {
                "layer": cname,
                "triton_fb_ms": round(t_tr, 3),
                "torch_svd_fb_ms": round(t_pt, 3),
                "speedup_x": round(t_pt / max(t_tr, 1e-6), 2),
                "orth_or_parity_err": round(orth_err, 6),
            }
        )

    # 3b. OrthogonalLinear (N <= 32)
    lin_cases = [(64, 16)] if smoke else [(256, 8), (256, 16), (512, 32), (1024, 16)]
    for in_f, out_f in lin_cases:
        cleanup_gpu()
        ol = OrthogonalLinear(in_f, out_f, svd_method="auto", compute_dtype="fp32").to(device).train()
        x_l = torch.randn(32 if smoke else 256, in_f, device=device)

        def _ol_tr():
            ol.zero_grad(set_to_none=True)
            ol(x_l).pow(2).mean().backward()

        def _ol_pt():
            ol.zero_grad(set_to_none=True)
            Uu, _, Vvh = torch.linalg.svd(ol.weight, full_matrices=False)
            F.linear(x_l, Uu @ Vvh).pow(2).mean().backward()

        t_tr = _time_fn_ms(_ol_tr, warmup=warmup, iters=iters)
        t_pt = _time_fn_ms(_ol_pt, warmup=warmup, iters=iters)
        with torch.no_grad():
            Wq = ol.orthogonal_weight().float()
            orth_err = float((Wq @ Wq.T - torch.eye(out_f, device=device)).abs().max().item())
        geom_rows.append(
            {
                "layer": f"OrthogonalLinear_{in_f}x{out_f}",
                "triton_fb_ms": round(t_tr, 3),
                "torch_svd_fb_ms": round(t_pt, 3),
                "speedup_x": round(t_pt / max(t_tr, 1e-6), 2),
                "orth_or_parity_err": round(orth_err, 6),
            }
        )

    # 3c. SpectralSVDBottleneck & Batched Procrustes across N in {4, 8, 16, 24, 32}
    ns_geom = (4, 8) if smoke else (4, 8, 16, 24, 32)
    B_sp = 8 if smoke else 512
    V_sp = 32 if smoke else 128
    for D in ns_geom:
        cleanup_gpu()
        sb_tr = SpectralSVDBottleneck(D=D, svd_method="auto", compute_dtype="fp32").to(device).train()
        sb_pt = SpectralSVDBottleneck(D=D, svd_method="torch", compute_dtype="fp32").to(device).train()
        sb_pt.load_state_dict(sb_tr.state_dict())
        M_in = torch.randn(B_sp, V_sp, D, device=device)

        def _sb_run(mod: nn.Module):
            mod.zero_grad(set_to_none=True)
            out, _, _ = mod(M_in)
            out.pow(2).mean().backward()

        t_tr = _time_fn_ms(lambda: _sb_run(sb_tr), warmup=warmup, iters=iters)
        t_pt = _time_fn_ms(lambda: _sb_run(sb_pt), warmup=warmup, iters=iters)
        with torch.no_grad():
            o1, _, _ = sb_tr(M_in)
            o2, _, _ = sb_pt(M_in)
            p_err = float((o1 - o2).abs().max().item())
        geom_rows.append(
            {
                "layer": f"SpectralSVDBottleneck_B{B_sp}_V{V_sp}_D{D}",
                "triton_fb_ms": round(t_tr, 3),
                "torch_svd_fb_ms": round(t_pt, 3),
                "speedup_x": round(t_pt / max(t_tr, 1e-6), 2),
                "orth_or_parity_err": round(p_err, 6),
            }
        )

        # Batched Procrustes alignment (B_sp, V_sp, D)
        src = torch.randn(B_sp, V_sp, D, device=device)
        Q_rot, _ = torch.linalg.qr(torch.randn(D, D, device=device))
        tgt = src @ Q_rot
        t_pr_tr = _time_fn_ms(lambda: batched_procrustes(src, tgt, method="auto", compute_dtype="fp32"), warmup=warmup, iters=iters)
        t_pr_pt = _time_fn_ms(lambda: batched_procrustes(src, tgt, method="torch", compute_dtype="fp32"), warmup=warmup, iters=iters)
        aligned_tr, info_tr = batched_procrustes(src, tgt, method="auto", compute_dtype="fp32")
        align_err = float((aligned_tr - tgt).abs().max().item())
        orth_err = float(info_tr["orth_max_err"])
        geom_rows.append(
            {
                "layer": f"BatchedProcrustes_B{B_sp}_M{V_sp}_N{D}",
                "triton_fb_ms": round(t_pr_tr, 3),
                "torch_svd_fb_ms": round(t_pr_pt, 3),
                "speedup_x": round(t_pr_pt / max(t_pr_tr, 1e-6), 2),
                "orth_or_parity_err": round(max(orth_err, align_err), 6),
            }
        )

    # 3d. CayleyLinear (SO(d) exact orthogonality & gradient health)
    for dim_c in (16,) if smoke else (32, 64, 128):
        cleanup_gpu()
        cay = CayleyLinear(dim_c).to(device).train()
        x_cay = torch.randn(32 if smoke else 256, dim_c, device=device)
        t_cay = _time_fn_ms(lambda: (cay.zero_grad(set_to_none=True), cay(x_cay).pow(2).mean().backward()), warmup=warmup, iters=iters)
        with torch.no_grad():
            R = cay.rotation_matrix().double()
            err = float((R @ R.T - torch.eye(dim_c, device=device, dtype=torch.float64)).abs().max().item())
        geom_rows.append(
            {
                "layer": f"CayleyLinear_SO({dim_c})",
                "triton_fb_ms": round(t_cay, 3),
                "torch_svd_fb_ms": round(t_cay, 3),
                "speedup_x": 1.0,
                "orth_or_parity_err": round(err, 8),
            }
        )

    return {
        "passed": all(r["finite"] for r in optimizer_rows),
        "gpu_tier": profile.tier,
        "device_name": profile.device_name,
        "optimizer_rows": optimizer_rows,
        "oplora_rows": oplora_rows,
        "geom_rows": geom_rows,
    }


# ---------------------------------------------------------------------------
# Suite 2: Live Convergence Benchmarks (CIFAR-10 ResNet, ViT, UNet, & OPLoRA)
# ---------------------------------------------------------------------------


def _load_cifar10_tensors(cache_dir: str, device: torch.device, smoke: bool = False) -> Tuple[Tensor, Tensor, Tensor, Tensor, str]:
    """Load CIFAR-10 into RAM/VRAM tensors (fast zero-DataLoader-stall training) with procedural fallback."""
    if not smoke:
        try:
            import torchvision
            root = os.path.join(cache_dir, "cifar10")
            tr = torchvision.datasets.CIFAR10(root=root, train=True, download=True)
            va = torchvision.datasets.CIFAR10(root=root, train=False, download=True)
            x_tr = torch.from_numpy(tr.data).permute(0, 3, 1, 2).float() / 255.0
            y_tr = torch.tensor(tr.targets, dtype=torch.long)
            x_va = torch.from_numpy(va.data).permute(0, 3, 1, 2).float() / 255.0
            y_va = torch.tensor(va.targets, dtype=torch.long)
            mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
            std = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
            x_tr = ((x_tr - mean) / std).to(device)
            y_tr = y_tr.to(device)
            x_va = ((x_va - mean) / std).to(device)
            y_va = y_va.to(device)
            return x_tr, y_tr, x_va, y_va, "cifar10"
        except Exception:
            pass

    # Deterministic structured multi-frequency procedural fallback (for CPU/offline unit tests)
    gen = torch.Generator().manual_seed(12345)
    n_tr, n_va = (64, 32) if smoke else (4096, 1024)
    protos = torch.randn((10, 3, 8, 8), generator=gen)
    protos = F.interpolate(protos, size=(32, 32), mode="bilinear", align_corners=False)

    def _make(n: int):
        y = torch.randint(0, 10, (n,), generator=gen)
        x = protos[y] + 0.65 * torch.randn((n, 3, 32, 32), generator=gen)
        return x.to(device), y.to(device)

    x_tr, y_tr = _make(n_tr)
    x_va, y_va = _make(n_va)
    return x_tr, y_tr, x_va, y_va, "synthetic_32x32"


def _augment_cifar_batch(x: Tensor, gen: torch.Generator) -> Tensor:
    # Fast vectorized random horizontal flip + random 4-px crop on GPU
    B, C, H, W = x.shape
    flip = torch.rand((B, 1, 1, 1), generator=gen, device=x.device) < 0.5
    x = torch.where(flip, x.flip(-1), x)
    xp = F.pad(x, (4, 4, 4, 4), mode="reflect")
    dy = int(torch.randint(0, 9, (1,), generator=gen, device=x.device).item())
    dx = int(torch.randint(0, 9, (1,), generator=gen, device=x.device).item())
    return xp[:, :, dy : dy + H, dx : dx + W].contiguous()


def _set_cosine_lr(opt: torch.optim.Optimizer, base_lrs: List[float], step: int, total_steps: int, warmup_steps: int) -> None:
    if step < warmup_steps:
        mult = float(step + 1) / float(max(1, warmup_steps))
    else:
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    for g, blr in zip(opt.param_groups, base_lrs):
        g["lr"] = blr * mult


def _run_classification_track(
    track_name: str,
    build_model: Callable[[], nn.Module],
    arms: List[Tuple[str, Dict[str, Any]]],
    x_tr: Tensor,
    y_tr: Tensor,
    x_va: Tensor,
    y_va: Tensor,
    *,
    steps: int,
    warmup_steps: int,
    batch_size: int,
    eval_interval: int,
    amp_dt: torch.dtype,
    opt_compute_dt: str,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    device = x_tr.device
    results: List[Dict[str, Any]] = []
    for arm_name, cfg in arms:
        cleanup_gpu()
        torch.manual_seed(seed)
        model = build_model().to(device).train()
        mode = cfg["mode"]
        if mode == "adamw":
            opt = SVDTextOptimizer.from_model(
                model,
                mode="adamw",
                lr=cfg["adamw_lr"],
                adamw_lr=cfg["adamw_lr"],
                matrix_wd=cfg["wd"],
                readout_wd=cfg["wd"],
                include_convs=True,
            )
        else:
            opt = NorMuonNS8.from_model(
                model,
                lr=cfg["lr"],
                adamw_lr=cfg["adamw_lr"],
                matrix_wd=cfg["wd"],
                readout_wd=cfg.get("readout_wd", 0.05),
                ns_steps=cfg.get("ns_steps", 8),
                normuon_beta2=cfg.get("normuon_beta2", 0.95),
                samuon=cfg.get("samuon", False),
                samuon_gamma=cfg.get("samuon_gamma", 2.0),
                samuon_rank=cfg.get("samuon_rank", 16),
                samuon_warmup_steps=min(cfg.get("samuon_warmup_steps", 150), max(1, steps // 5)),
                samuon_preserve_norm=True,
                compute_dtype=opt_compute_dt,
                include_convs=True,
            )
        base_lrs = [float(g["lr"]) for g in opt.param_groups]
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        gen = torch.Generator(device=device).manual_seed(seed + 999)
        n_tr = x_tr.shape[0]
        step_times: List[float] = []
        history: List[Dict[str, Any]] = []
        nonfinite = 0
        best_acc = 0.0
        final_acc = 0.0
        final_loss = 0.0
        final_erank = 0.0

        def _eval_model():
            model.eval()
            tot_loss, tot_ok, tot_n = 0.0, 0, 0
            feats: List[Tensor] = []
            with torch.no_grad():
                for i in range(0, x_va.shape[0], 256):
                    xb = x_va[i : i + 256]
                    yb = y_va[i : i + 256]
                    with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device.type == "cuda")):
                        logits, feat = model(xb, return_feat=True)
                        loss = F.cross_entropy(logits.float(), yb, reduction="sum")
                    tot_loss += float(loss.item())
                    tot_ok += int((logits.argmax(dim=-1) == yb).sum().item())
                    tot_n += int(yb.shape[0])
                    if len(feats) < 4:
                        feats.append(feat.float())
            model.train()
            fmat = torch.cat(feats, dim=0)
            er = float(effective_rank(fmat))
            return tot_loss / max(1, tot_n), 100.0 * tot_ok / max(1, tot_n), er

        for st in range(1, steps + 1):
            _set_cosine_lr(opt, base_lrs, st - 1, steps, warmup_steps)
            idx = torch.randint(0, n_tr, (batch_size,), generator=gen, device=device)
            xb = _augment_cifar_batch(x_tr[idx], gen)
            yb = y_tr[idx]

            _sync_cuda()
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device.type == "cuda")):
                logits = model(xb)
                loss = F.cross_entropy(logits.float(), yb)
            if not torch.isfinite(loss):
                nonfinite += 1
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            _sync_cuda()
            step_times.append((time.perf_counter() - t0) * 1000.0)

            if st % eval_interval == 0 or st == steps:
                vloss, vacc, er = _eval_model()
                best_acc = max(best_acc, vacc)
                final_acc, final_loss, final_erank = vacc, vloss, er
                history.append({"step": st, "val_loss": round(vloss, 5), "val_acc": round(vacc, 2), "erank": round(er, 2)})

        step_times.sort()
        med_ms = step_times[len(step_times) // 2] if step_times else 0.0
        results.append(
            {
                "track": track_name,
                "arm": arm_name,
                "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
                "final_val_acc": round(final_acc, 2),
                "best_val_acc": round(best_acc, 2),
                "final_val_loss": round(final_loss, 5),
                "final_erank": round(final_erank, 2),
                "step_ms_median": round(med_ms, 2),
                "peak_vram_gb": round(_peak_vram_gb(), 3),
                "nonfinite_steps": nonfinite,
                "history": history,
            }
        )
        del model, opt
    return results


def _run_unet_denoising_track(
    x_tr: Tensor,
    x_va: Tensor,
    *,
    steps: int,
    warmup_steps: int,
    batch_size: int,
    eval_interval: int,
    base_c: int,
    amp_dt: torch.dtype,
    opt_compute_dt: str,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    device = x_tr.device
    sigma = 0.50
    arms = [
        ("adamw_lr1e3", dict(mode="adamw", adamw_lr=1e-3, wd=0.02)),
        ("normuon_ns8_conv_attn", dict(mode="muon_ns5", lr=5e-3, adamw_lr=1e-3, wd=0.02, ns_steps=8, normuon_beta2=0.95, samuon=False)),
        ("triton_samuon16_normuon_ns8", dict(mode="muon_ns5", lr=5e-3, adamw_lr=1e-3, wd=0.02, ns_steps=8, normuon_beta2=0.95, samuon=True)),
    ]
    # Fixed deterministic validation noise so PSNR is apples-to-apples across arms
    val_gen = torch.Generator(device=device).manual_seed(7777)
    x_va_sub = x_va[: min(1024, x_va.shape[0])]
    x_va_noisy = x_va_sub + sigma * torch.randn(x_va_sub.shape, generator=val_gen, device=device, dtype=x_va_sub.dtype)
    data_range = float((x_va_sub.max() - x_va_sub.min()).clamp_min(1.0).item())

    results: List[Dict[str, Any]] = []
    for arm_name, cfg in arms:
        cleanup_gpu()
        torch.manual_seed(seed)
        model = _DiffusionUNet2D(in_c=3, base_c=base_c).to(device).train()
        if cfg["mode"] == "adamw":
            opt = SVDTextOptimizer.from_model(
                model, mode="adamw", lr=cfg["adamw_lr"], adamw_lr=cfg["adamw_lr"], matrix_wd=cfg["wd"], readout_wd=cfg["wd"], include_convs=True
            )
        else:
            opt = NorMuonNS8.from_model(
                model,
                lr=cfg["lr"],
                adamw_lr=cfg["adamw_lr"],
                matrix_wd=cfg["wd"],
                readout_wd=0.02,
                ns_steps=8,
                normuon_beta2=0.95,
                samuon=cfg["samuon"],
                samuon_gamma=2.0,
                samuon_rank=16,
                samuon_warmup_steps=min(150, max(1, steps // 5)),
                samuon_preserve_norm=True,
                compute_dtype=opt_compute_dt,
                include_convs=True,
            )
        base_lrs = [float(g["lr"]) for g in opt.param_groups]
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        gen = torch.Generator(device=device).manual_seed(seed + 555)
        n_tr = x_tr.shape[0]
        step_times: List[float] = []
        history: List[Dict[str, Any]] = []
        nonfinite = 0
        final_mse, final_psnr = 0.0, 0.0

        def _eval_unet():
            model.eval()
            tot_mse, tot_n = 0.0, 0
            with torch.no_grad():
                for i in range(0, x_va_sub.shape[0], 128):
                    xc = x_va_sub[i : i + 128]
                    xn = x_va_noisy[i : i + 128]
                    with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device.type == "cuda")):
                        pred = model(xn)
                    tot_mse += float(F.mse_loss(pred.float(), xc.float(), reduction="sum").item())
                    tot_n += int(xc.numel())
            model.train()
            mse = tot_mse / max(1, tot_n)
            psnr = 10.0 * math.log10((data_range * data_range) / max(mse, 1e-12))
            return mse, psnr

        for st in range(1, steps + 1):
            _set_cosine_lr(opt, base_lrs, st - 1, steps, warmup_steps)
            idx = torch.randint(0, n_tr, (batch_size,), generator=gen, device=device)
            xc = x_tr[idx]
            xn = xc + sigma * torch.randn(xc.shape, generator=gen, device=device, dtype=xc.dtype)

            _sync_cuda()
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device.type == "cuda")):
                pred = model(xn)
                loss = F.mse_loss(pred.float(), xc.float())
            if not torch.isfinite(loss):
                nonfinite += 1
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            _sync_cuda()
            step_times.append((time.perf_counter() - t0) * 1000.0)

            if st % eval_interval == 0 or st == steps:
                vmse, vpsnr = _eval_unet()
                final_mse, final_psnr = vmse, vpsnr
                history.append({"step": st, "val_mse": round(vmse, 6), "val_psnr_db": round(vpsnr, 3)})

        step_times.sort()
        med_ms = step_times[len(step_times) // 2] if step_times else 0.0
        results.append(
            {
                "track": "Diffusion_UNet2D_Denoising",
                "arm": arm_name,
                "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
                "final_val_psnr_db": round(final_psnr, 3),
                "final_val_mse": round(final_mse, 6),
                "step_ms_median": round(med_ms, 2),
                "peak_vram_gb": round(_peak_vram_gb(), 3),
                "nonfinite_steps": nonfinite,
                "history": history,
            }
        )
        del model, opt
    return results


def _run_oplora_continual_track(
    *,
    dim: int,
    n_layers: int,
    rank: int,
    top_k: int,
    steps: int,
    device: torch.device,
    opt_compute_dt: str,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Direct continual-learning benchmark: Standard LoRA vs OPLoRA (exact) vs Triton Polar-OPLoRA + NorMuon NS_8.

    Constructs a frozen pretrained stack whose dominant top-k subspace encodes Task A,
    then adapts on Task B (living in the orthogonal complement + mixed probe) and measures:
      - Task B adaptation MSE (lower is better)
      - Task A forgetting drift ||f_adapted(x_A) - f_base(x_A)||_rms (0.0 is exact zero-forgetting!)
      - Exact subspace_leak, init_ms, and step_ms.
    """
    torch.manual_seed(seed)
    # Build chained pretrained stack W_i = Q_{i+1} Sigma_i Q_i^T so the dominant top-k Task A
    # subspace flows cleanly across layers (V_i[:, :top_k] == U_{i-1}[:, :top_k]).
    Q_bases: List[Tensor] = [
        torch.linalg.qr(torch.randn(dim, dim, device=device))[0]
        for _ in range(n_layers + 1)
    ]
    base_weights: List[Tensor] = []
    U_list: List[Tensor] = []
    V_list: List[Tensor] = []
    for i in range(n_layers):
        U = Q_bases[i + 1]
        V = Q_bases[i]
        s = torch.cat([
            torch.linspace(3.0, 1.5, top_k, device=device),
            torch.linspace(0.45, 0.15, dim - top_k, device=device),
        ])
        base_weights.append((U * s.unsqueeze(0)) @ V.T)
        U_list.append(U)
        V_list.append(V)

    # Task A inputs live strictly inside the dominant top-k right subspace Q_0[:, :top_k]
    gen = torch.Generator(device=device).manual_seed(seed + 101)
    cA = torch.randn((256, top_k), generator=gen, device=device)
    x_A = cA @ Q_bases[0][:, :top_k].T  # pure Task A probe

    # Task B inputs live in the orthogonal complement PLUS correlated shared Task A energy
    # (realistic continual learning where Standard LoRA can shortcut via Task A directions and forget!)
    b_dim = min(64, dim - top_k)
    V_perp = Q_bases[0][:, top_k : top_k + b_dim]
    U_perp = Q_bases[-1][:, top_k : top_k + b_dim]
    W_B_true = torch.randn((b_dim, b_dim), generator=gen, device=device) / math.sqrt(float(b_dim))
    W_corr = torch.randn((b_dim, top_k), generator=gen, device=device) / math.sqrt(float(b_dim))

    def _sample_task_b(n: int):
        cB = torch.randn((n, b_dim), generator=gen, device=device)
        c_shared = 0.6 * (cB @ W_corr) + 0.4 * torch.randn((n, top_k), generator=gen, device=device)
        xB = cB @ V_perp.T + c_shared @ Q_bases[0][:, :top_k].T
        yB_delta = (cB @ W_B_true) @ U_perp.T
        return xB, yB_delta

    x_B_val, y_B_val_delta = _sample_task_b(256)

    def _make_base_stack() -> nn.ModuleList:
        layers = nn.ModuleList([nn.Linear(dim, dim, bias=False, device=device) for _ in range(n_layers)])
        with torch.no_grad():
            for lyr, W in zip(layers, base_weights):
                lyr.weight.copy_(W)
        return layers

    # Base model outputs on Task A and Task B (reference before adaptation)
    base_ref = _make_base_stack().eval()

    def _fwd_stack(layers: nn.ModuleList, x: Tensor) -> Tensor:
        h = x
        for lyr in layers:
            h = lyr(h)
        return h

    with torch.no_grad():
        y_A_base = _fwd_stack(base_ref, x_A)
        y_B_val_target = _fwd_stack(base_ref, x_B_val) + y_B_val_delta

    configs = [
        ("standard_lora_adamw", "std", False, False, "adamw"),
        ("oplora_exact_adamw", "op", False, False, "adamw"),
        ("oplora_triton_fast_adamw", "op", True, False, "adamw"),
        ("oplora_triton_polar_normuon_ns8", "op", True, True, "normuon"),
    ]
    results: List[Dict[str, Any]] = []
    for name, kind, fast_init, polar_a, opt_kind in configs:
        cleanup_gpu()
        torch.manual_seed(seed + 7)
        base_layers = _make_base_stack()
        _sync_cuda()
        t0 = time.perf_counter()
        if kind == "std":
            adapted = nn.ModuleList([_StandardLoRALinear(lyr, rank=rank, alpha=float(rank)).to(device) for lyr in base_layers])
        else:
            adapted = nn.ModuleList([
                OPLoRALinear(lyr, rank=rank, alpha=float(rank), top_k=top_k, fast_init=fast_init, polar_a=polar_a).to(device)
                for lyr in base_layers
            ])
        _sync_cuda()
        init_ms = (time.perf_counter() - t0) * 1000.0

        # Audited LoRA routing: lora_B ALWAYS AdamW wd=0.0; lora_A uses AdamW or NorMuon NS_8 (wd=0.0)
        if opt_kind == "adamw":
            opt = torch.optim.AdamW([p for p in adapted.parameters() if p.requires_grad], lr=2e-3, weight_decay=0.0)
        else:
            opt = NorMuonNS8.from_model(
                adapted, lr=6e-3, adamw_lr=2e-3, matrix_wd=0.0, readout_wd=0.0, normuon_beta2=0.95, compute_dtype=opt_compute_dt
            )

        step_times: List[float] = []
        nonfinite = 0
        for st in range(1, steps + 1):
            xB, yB_delta = _sample_task_b(64)
            with torch.no_grad():
                yB_tgt = _fwd_stack(base_ref, xB) + yB_delta
            _sync_cuda()
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            pred = _fwd_stack(adapted, xB)
            loss = F.mse_loss(pred, yB_tgt)
            if not torch.isfinite(loss):
                nonfinite += 1
                continue
            loss.backward()
            opt.step()
            _sync_cuda()
            step_times.append((time.perf_counter() - t0) * 1000.0)

        with torch.no_grad():
            y_A_after = _fwd_stack(adapted, x_A)
            task_a_drift_rms = float((y_A_after - y_A_base).pow(2).mean().sqrt().item())
            task_a_rel_drift = float((y_A_after - y_A_base).norm().item() / y_A_base.norm().clamp_min(1e-12).item())
            task_b_val_mse = float(F.mse_loss(_fwd_stack(adapted, x_B_val), y_B_val_target).item())
            if kind == "op":
                leak = float(max(lyr.subspace_leak() for lyr in adapted))
            else:
                # Measure leak of standard LoRA directly against base top-k subspaces
                leaks = []
                for lyr, U, V in zip(adapted, U_list, V_list):
                    dW = lyr.scale * (lyr.lora_B @ lyr.lora_A)
                    lk = (U[:, :top_k].T @ dW @ V[:, :top_k]).norm().item() / (dW.norm().item() + 1e-12)
                    leaks.append(lk)
                leak = float(max(leaks))

        step_times.sort()
        results.append(
            {
                "track": "OPLoRA_Continual_ZeroForgetting",
                "arm": name,
                "dim": dim,
                "rank": rank,
                "top_k": top_k,
                "init_ms": round(init_ms, 2),
                "step_ms_median": round(step_times[len(step_times) // 2], 3),
                "task_b_val_mse": round(task_b_val_mse, 6),
                "task_a_drift_rms": round(task_a_drift_rms, 7),
                "task_a_rel_drift": round(task_a_rel_drift, 7),
                "max_subspace_leak": round(leak, 7),
                "nonfinite_steps": nonfinite,
            }
        )
        del adapted, opt
    return results


def run_architecture_convergence_benchmark(
    params: Optional[Dict[str, Any]] = None,
    profile: Optional[GPUProfile] = None,
    cache_dir: str = "./data_cache",
) -> Dict[str, Any]:
    """Live convergence shootout across ResNet-18 (Conv2d), ViT-Small, 2D Conv+Attn UNet, and OPLoRALinear."""
    params = dict(params or {})
    profile = profile or detect_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dt = get_amp_dtype(profile) if device.type == "cuda" else torch.float32
    opt_compute_dt = "bf16" if (device.type == "cuda" and profile.supports_bf16) else "fp32"
    smoke = bool(params.get("smoke", device.type != "cuda"))
    seed = int(params.get("seed", 42))

    x_tr, y_tr, x_va, y_va, ds_name = _load_cifar10_tensors(cache_dir, device=device, smoke=smoke)

    cls_steps = int(params.get("cls_steps", 4 if smoke else 1200))
    unet_steps = int(params.get("unet_steps", 4 if smoke else 1000))
    oplora_steps = int(params.get("oplora_steps", 4 if smoke else 500))
    batch_size = int(params.get("batch_size", 16 if smoke else 128))
    eval_interval = int(params.get("eval_interval", 2 if smoke else 300))

    resnet_arms = [
        ("adamw_lr1e3", dict(mode="adamw", adamw_lr=1e-3, wd=0.05)),
        ("normuon_ns8_conv", dict(mode="muon_ns5", lr=5e-3, adamw_lr=1e-3, wd=0.05, ns_steps=8, normuon_beta2=0.95, samuon=False)),
        ("triton_samuon16_normuon_ns8_conv", dict(mode="muon_ns5", lr=5e-3, adamw_lr=1e-3, wd=0.05, ns_steps=8, normuon_beta2=0.95, samuon=True)),
    ]
    resnet_rows = _run_classification_track(
        "ResNet18_Conv2d",
        lambda: _CIFARResNet18(10, base_c=16 if smoke else 64),
        resnet_arms,
        x_tr, y_tr, x_va, y_va,
        steps=cls_steps,
        warmup_steps=max(1, cls_steps // 10),
        batch_size=batch_size,
        eval_interval=eval_interval,
        amp_dt=amp_dt,
        opt_compute_dt=opt_compute_dt,
        seed=seed,
    )

    vit_arms = [
        ("adamw_lr1e3", dict(mode="adamw", adamw_lr=1e-3, wd=0.05)),
        ("muon_ns5", dict(mode="muon_ns5", lr=5e-3, adamw_lr=1e-3, wd=0.01, ns_steps=5, normuon_beta2=0.0, samuon=False)),
        ("normuon_ns8", dict(mode="muon_ns5", lr=5e-3, adamw_lr=1e-3, wd=0.05, ns_steps=8, normuon_beta2=0.95, samuon=False)),
        ("triton_samuon16_normuon_ns8", dict(mode="muon_ns5", lr=5e-3, adamw_lr=1e-3, wd=0.05, ns_steps=8, normuon_beta2=0.95, samuon=True)),
    ]
    vit_rows = _run_classification_track(
        "ViT_Small_Patch4",
        lambda: _CIFARViT(32, 4, dim=64 if smoke else 384, depth=2 if smoke else 8, n_heads=4 if smoke else 6),
        vit_arms,
        x_tr, y_tr, x_va, y_va,
        steps=cls_steps,
        warmup_steps=max(1, cls_steps // 10),
        batch_size=batch_size,
        eval_interval=eval_interval,
        amp_dt=amp_dt,
        opt_compute_dt=opt_compute_dt,
        seed=seed,
    )

    unet_rows = _run_unet_denoising_track(
        x_tr, x_va,
        steps=unet_steps,
        warmup_steps=max(1, unet_steps // 10),
        batch_size=batch_size,
        eval_interval=max(1, unet_steps // 4),
        base_c=16 if smoke else 96,
        amp_dt=amp_dt,
        opt_compute_dt=opt_compute_dt,
        seed=seed,
    )

    oplora_rows = _run_oplora_continual_track(
        dim=128 if smoke else 1024,
        n_layers=2 if smoke else 4,
        rank=8 if smoke else 16,
        top_k=16 if smoke else 32,
        steps=oplora_steps,
        device=device,
        opt_compute_dt=opt_compute_dt,
        seed=seed,
    )

    all_nonfinite = sum(
        int(r.get("nonfinite_steps", 0))
        for r in (resnet_rows + vit_rows + unet_rows + oplora_rows)
    )
    return {
        "passed": all_nonfinite == 0,
        "dataset": ds_name,
        "gpu_tier": profile.tier,
        "device_name": profile.device_name,
        "resnet_rows": resnet_rows,
        "vit_rows": vit_rows,
        "unet_rows": unet_rows,
        "oplora_rows": oplora_rows,
    }
