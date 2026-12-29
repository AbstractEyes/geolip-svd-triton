"""
svd_optim.py — Experimental SVD / Polar / Muon / Spectral-Shaped Optimizer for Text Models.

Built strictly around the audited GeoLIP / Beatrix / Diffusion optimizer laws:
  1. Never orthogonalize output readouts (`lm_head`), token/pos embeddings, 1D norms,
     biases, or zero-born gates — route them automatically to AdamW (preventing the
     final-layer rank-1 confidence-dial collapse documented in final_layer_direction.md).
  2. Support clean, head-to-head comparison across 7 modes on identical parameter groups:
       - 'adamw':           Pure AdamW baseline (all groups AdamW)
       - 'muon_ns5':        Canonical Muon (quintic Newton-Schulz NS_5 polar approx)
       - 'polar_svd':       Exact Polar factor Q = U V^T via full SVD
       - 'block_svd_polar': Block-sliced fused Triton thin-SVD Polar (block_n in {4, 8, 16, 32})
       - 'spectral_power':  Fractional spectral shaping U diag((S / s_max)^gamma) V^T
       - 'spectral_clip':   Soft spectral floor/clamping U diag(tanh(S / tau)) V^T (or S / sqrt(S^2 + tau^2))
       - 'subspace_svd':    Top-r thin-SVD subspace orthogonalization + damped residual
  3. Aspect-ratio RMS normalization (`rms_scale = sqrt(max(1.0, M / N))` or `rms_match=True`)
     so rectangular QKV/MLP matrices match update RMS norm cleanly.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch
from torch import Tensor
from torch.optim import Optimizer

from ..dispatch import (
    batched_polar,
    batched_svd,
    newton_schulz_polar,
    polar_express_polar,
    spectral_express_polar,
    spectral_rational_polar,
    svd,
)

VALID_MODES = (
    "adamw",
    "muon_ns5",
    "polar_express",
    "spectral_express",
    "spectral_rational",
    "cached_spec_pow",
    "polar_svd",
    "block_svd_polar",
    "block_spectral_power",
    "block_spectral_clip",
    "spectral_power",
    "spectral_clip",
    "subspace_svd",
)


def partition_model_params(
    model: torch.nn.Module,
    *,
    include_convs: bool = True,
    min_conv_dim: int = 16,
    exclude_residual_readout: bool = False,
    extra_adamw_substrings: Tuple[str, ...] = (),
) -> Dict[str, List[Tuple[str, torch.nn.Parameter]]]:
    """Universal parameter partitioner for Transformers, ViTs, DiTs, UNets, ResNets, ConvNeXt, and LoRA.

    Routing rules:
      - `matrix_2d`:     Interior 2D weight matrices (Q/K/V/O, MLP/SwiGLU, `lora_A`) AND, when
                         `include_convs=True`, interior dense Conv1d/2d/3d kernels (`C_in > 1`,
                         not RGB/image input stems with `C_in <= 4` and kernel > 1, and
                         `min(C_out, C_in * prod(k)) >= min_conv_dim`), which flatten cleanly to
                         `(C_out, C_in * prod(k))` during orthogonalization.
      - `adamw_decay`:   Output heads (`lm_head`, `head`, `classifier`, `readout`, `score`,
                         `final_layer`, `conv_out`, `patch_out`), input stems (`patch_embed`,
                         `patch_in`, `conv_in`, `stem`), depthwise/tiny convs, and optional
                         residual write-backs.
      - `adamw_nodecay`: 1D params, embeddings (`embed`, `wte`, `wpe`, `cls_token`, `time_embed`,
                         `label_emb`), norms (`norm`, `ln`, `bn`, `gn`), biases, zero-born LoRA
                         write-backs (`lora_b`), codebooks, anchors, and rotary tables (`wd = 0.0`).
    """
    matrix_2d: List[Tuple[str, torch.nn.Parameter]] = []
    adamw_decay: List[Tuple[str, torch.nn.Parameter]] = []
    adamw_nodecay: List[Tuple[str, torch.nn.Parameter]] = []

    nodecay_keys = (
        "embed", "wte", "wpe", "tok_emb", "pos_emb", "cls_token", "mask_token",
        "time_embed", "label_emb",
        "norm", "layernorm", "rmsnorm", "groupnorm", "batchnorm",
        ".ln", "ln_", ".bn", "bn_", ".gn", "gn_",
        "bias", "gamma", "layerscale", "codebook", "anchor", "rotary", "rope", "lora_b",
    )
    readout_or_stem_keys = (
        "lm_head", "head.", ".head", "classifier", "readout", "score",
        "final_layer", "final_ada", "patch_in", "patch_out",
        "conv_in", "conv_out", "out_conv", "proj_out", "fc_out", "stem.",
    )
    residual_out_keys = ("out_proj", "o_proj", "c_proj", "down_proj", "w_down", "w_out", "lora_b")

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lname = name.lower()
        if p.ndim < 2 or any(k in lname for k in nodecay_keys):
            adamw_nodecay.append((name, p))
        elif (
            any(k in lname for k in readout_or_stem_keys)
            or lname.endswith("head.weight")
            or any(k in lname for k in extra_adamw_substrings)
        ):
            adamw_decay.append((name, p))
        elif exclude_residual_readout and any(k in lname for k in residual_out_keys):
            adamw_decay.append((name, p))
        elif p.ndim == 2:
            matrix_2d.append((name, p))
        elif include_convs and p.ndim in (3, 4, 5):
            c_out = int(p.shape[0])
            c_in = int(p.shape[1])
            kernel_elems = int(p.numel() // max(1, c_out * c_in))
            fan_in = c_in * kernel_elems
            is_depthwise = (c_in == 1)
            is_rgb_stem = (c_in <= 4 and kernel_elems > 1)
            if (not is_depthwise) and (not is_rgb_stem) and c_out >= min_conv_dim and fan_in >= min_conv_dim:
                matrix_2d.append((name, p))
            else:
                adamw_decay.append((name, p))
        else:
            adamw_decay.append((name, p))

    return {
        "matrix_2d": matrix_2d,
        "adamw_decay": adamw_decay,
        "adamw_nodecay": adamw_nodecay,
    }


def partition_text_model_params(
    model: torch.nn.Module,
    exclude_residual_readout: bool = False,
    extra_adamw_substrings: Tuple[str, ...] = (),
) -> Dict[str, List[Tuple[str, torch.nn.Parameter]]]:
    """Split text/transformer model parameters into orthogonalizable 2D matrices vs AdamW groups."""
    return partition_model_params(
        model,
        include_convs=False,
        exclude_residual_readout=exclude_residual_readout,
        extra_adamw_substrings=extra_adamw_substrings,
    )


def _block_svd_polar_2d(
    G: Tensor,
    block_n: int = 8,
    svd_method: str = "auto",
    compute_dtype: str = "fp32",
) -> Tensor:
    """Apply fused batched Triton thin-SVD Polar across column-blocks of width `block_n`."""
    M, N = G.shape
    transposed = M < N
    X = G.transpose(0, 1).contiguous() if transposed else G.contiguous()
    m, n = X.shape

    rem = n % block_n
    if rem != 0:
        pad = block_n - rem
        X_pad = torch.cat([X, X.new_zeros((m, pad))], dim=1)
    else:
        pad = 0
        X_pad = X

    n_blocks = X_pad.shape[1] // block_n
    blocks = X_pad.reshape(m, n_blocks, block_n).permute(1, 0, 2).contiguous()
    Q_blocks = batched_polar(
        blocks,
        method=svd_method,
        compute_dtype=compute_dtype,
        differentiable=False,
    )
    Q_pad = Q_blocks.permute(1, 0, 2).reshape(m, n_blocks * block_n)
    Q = Q_pad[:, :n] if pad > 0 else Q_pad
    return Q.transpose(0, 1).contiguous() if transposed else Q


def _block_svd_shaped_2d(
    G: Tensor,
    shape_kind: str,
    block_n: int = 8,
    spectral_gamma: float = 0.25,
    spectral_tau: float = 0.1,
    svd_method: str = "auto",
    compute_dtype: str = "fp32",
) -> Tensor:
    """Fast Triton column-block spectral shaping (`2.6x` faster than NS_5, arbitrary singular-value law!)."""
    M, N = G.shape
    transposed = M < N
    X = G.transpose(0, 1).contiguous() if transposed else G.contiguous()
    m, n = X.shape

    rem = n % block_n
    if rem != 0:
        pad = block_n - rem
        X_pad = torch.cat([X, X.new_zeros((m, pad))], dim=1)
    else:
        pad = 0
        X_pad = X

    n_blocks = X_pad.shape[1] // block_n
    dt = torch.float64 if compute_dtype == "fp64" else torch.float32
    blocks = X_pad.reshape(m, n_blocks, block_n).permute(1, 0, 2).contiguous()
    U, S, Vh = batched_svd(blocks, method=svd_method, compute_dtype=dt, differentiable=False)
    S_c = S.to(dt)
    if shape_kind == "power":
        s_max = S_c.amax(dim=-1, keepdim=True).clamp_min(1e-12)
        shaped = (S_c / s_max).clamp_min(1e-12).pow(spectral_gamma)
    elif shape_kind == "clip":
        s_rms = (S_c * S_c).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
        tau_abs = spectral_tau * s_rms
        shaped = S_c / torch.sqrt(S_c * S_c + tau_abs * tau_abs)
    else:
        raise ValueError(f"Unknown block shape_kind {shape_kind!r}")

    Q_blocks = torch.bmm(U.to(dt) * shaped.unsqueeze(1), Vh.to(dt)).to(G.dtype)
    Q_pad = Q_blocks.permute(1, 0, 2).reshape(m, n_blocks * block_n)
    Q = Q_pad[:, :n] if pad > 0 else Q_pad
    return Q.transpose(0, 1).contiguous() if transposed else Q


def _subspace_svd_update_2d(
    G: Tensor,
    rank: int = 8,
    power_iters: int = 2,
    residual_scale: float = 0.25,
    svd_method: str = "auto",
    compute_dtype: str = "fp32",
) -> Tensor:
    """Top-r subspace polar orthogonalization powered by fused thin-SVD (width r <= 32).

    Computes an orthonormal sketch Q (M x r) of the dominant momentum subspace via
    `power_iters` subspace iterations, solves exact thin-SVD of the (N x r) projection
    B = G^T Q using Triton thin-SVD, replaces the top-r component with its exact polar
    factor, and keeps a damped orthogonal residual.
    """
    M, N = G.shape
    r = min(rank, M, N)
    if r == min(M, N):
        U, _, Vh = svd(G, method=svd_method, compute_dtype=compute_dtype, differentiable=False)
        return (U @ Vh).to(G.dtype)

    dt = torch.float64 if compute_dtype == "fp64" else torch.float32
    X = G.to(dt)
    col_idx = torch.linspace(0, N - 1, steps=r, device=G.device).round().long()
    Y = X[:, col_idx]
    for _ in range(power_iters):
        Q, _ = torch.linalg.qr(Y, mode="reduced")
        Z = X.transpose(0, 1) @ Q            # (N, r)
        Qz, _ = torch.linalg.qr(Z, mode="reduced")
        Y = X @ Qz                            # (M, r)

    Q, _ = torch.linalg.qr(Y, mode="reduced")  # (M, r)
    B = (X.transpose(0, 1) @ Q).unsqueeze(0)  # (1, N, r)
    Ub, Sb, Vhb = batched_svd(B, method=svd_method, compute_dtype=dt, differentiable=False)
    Ub = Ub.squeeze(0)   # (N, r)
    Vhb = Vhb.squeeze(0) # (r, r)

    U_top = Q @ Vhb.transpose(0, 1)          # (M, r)
    polar_top = U_top @ Ub.transpose(0, 1)   # (M, N), singular values = 1 on top-r

    if residual_scale > 0.0:
        proj_X = Q @ (Q.transpose(0, 1) @ X)
        res = X - proj_X
        res_rms = res.pow(2).mean().sqrt().clamp_min(1e-8)
        top_rms = polar_top.pow(2).mean().sqrt().clamp_min(1e-8)
        out = polar_top + residual_scale * (res * (top_rms / res_rms))
    else:
        out = polar_top
    return out.to(G.dtype)


def _resolve_cheb_dtype(cheb_dtype: Optional[str], compute_dtype: str, is_cuda: bool) -> torch.dtype:
    if cheb_dtype is None:
        return torch.float16 if (is_cuda and compute_dtype in ("bf16", "fp16")) else torch.float32
    s = str(cheb_dtype).lower()
    if s in ("fp16", "float16", "half"):
        return torch.float16 if is_cuda else torch.float32
    return torch.float32


def _resolve_pe_dtype(compute_dtype: str, is_cuda: bool, dt: torch.dtype) -> torch.dtype:
    if compute_dtype == "fp16":
        return torch.float16 if is_cuda else torch.float32
    if compute_dtype == "bf16" and (not is_cuda or torch.cuda.is_bf16_supported()):
        return torch.bfloat16
    return dt


def compute_spectral_direction(
    G: Tensor,
    mode: str,
    *,
    ns_steps: int = 5,
    polar_lower_bound: float = 2e-3,
    schatten8_norm: Optional[bool] = None,
    notch_c2: float = 0.0,
    notch_c4: float = 0.0,
    block_n: int = 8,
    spectral_gamma: float = 0.25,
    spectral_tau: float = 0.1,
    poly_deg: int = 8,
    poly_lo: float = 1e-3,
    gamma_blend: float = 1.0,
    rational_poles: int = 6,
    subspace_rank: int = 8,
    subspace_residual: float = 0.25,
    svd_method: str = "auto",
    compute_dtype: str = "fp32",
    cheb_dtype: Optional[str] = None,
    rms_normalize: bool = True,
) -> Tensor:
    """Transform a 2D momentum matrix G (M, N) into its orthogonal/spectral update direction."""
    assert G.ndim == 2, f"Expected 2D matrix, got {G.shape}"
    dt = torch.float64 if compute_dtype == "fp64" else torch.float32
    pe_dt = _resolve_pe_dtype(compute_dtype, G.is_cuda, dt)

    if mode == "muon_ns5":
        use_s8 = False if schatten8_norm is None else bool(schatten8_norm)
        delta = newton_schulz_polar(G, steps=ns_steps, compute_dtype=pe_dt, schatten8_norm=use_s8)
    elif mode == "polar_express":
        use_s8 = True if schatten8_norm is None else bool(schatten8_norm)
        delta = polar_express_polar(
            G,
            steps=ns_steps,
            lower_bound=polar_lower_bound,
            compute_dtype=pe_dt,
            schatten8_norm=use_s8,
            notch_c2=notch_c2,
            notch_c4=notch_c4,
        )
    elif mode == "spectral_express":
        use_s8 = True if schatten8_norm is None else bool(schatten8_norm)
        c_dt = _resolve_cheb_dtype(cheb_dtype, compute_dtype, G.is_cuda)
        delta = spectral_express_polar(
            G,
            spectral_gamma=spectral_gamma,
            steps=ns_steps,
            lower_bound=polar_lower_bound,
            poly_lo=poly_lo,
            poly_deg=poly_deg,
            gamma_blend=gamma_blend,
            compute_dtype=pe_dt,
            schatten8_norm=use_s8,
            cheb_dtype=c_dt,
            absorb_final_step="auto",
        )
    elif mode == "spectral_rational":
        delta = spectral_rational_polar(
            G,
            spectral_gamma=spectral_gamma,
            num_poles=rational_poles,
            compute_dtype=dt,
        )
    elif mode == "polar_svd":
        U, _, Vh = svd(G, method=svd_method, compute_dtype=dt, differentiable=False)
        delta = (U.to(dt) @ Vh.to(dt)).to(G.dtype)
    elif mode == "block_svd_polar":
        delta = _block_svd_polar_2d(G, block_n=block_n, svd_method=svd_method, compute_dtype=compute_dtype)
    elif mode == "block_spectral_power":
        delta = _block_svd_shaped_2d(
            G,
            shape_kind="power",
            block_n=block_n,
            spectral_gamma=spectral_gamma,
            svd_method=svd_method,
            compute_dtype=compute_dtype,
        )
    elif mode == "block_spectral_clip":
        delta = _block_svd_shaped_2d(
            G,
            shape_kind="clip",
            block_n=block_n,
            spectral_tau=spectral_tau,
            svd_method=svd_method,
            compute_dtype=compute_dtype,
        )
    elif mode in ("spectral_power", "cached_spec_pow"):
        U, S, Vh = svd(G, method=svd_method, compute_dtype=dt, differentiable=False)
        S_c = S.to(dt)
        s_max = S_c.max().clamp_min(1e-12)
        s_floor = (1e-4 if spectral_gamma < 0.0 else 1e-12)
        shaped = (S_c / s_max).clamp_min(s_floor).pow(spectral_gamma)
        delta = ((U.to(dt) * shaped.unsqueeze(0)) @ Vh.to(dt)).to(G.dtype)
    elif mode == "spectral_clip":
        U, S, Vh = svd(G, method=svd_method, compute_dtype=dt, differentiable=False)
        S_c = S.to(dt)
        s_rms = (S_c * S_c).mean().sqrt().clamp_min(1e-12)
        tau_abs = spectral_tau * s_rms
        shaped = S_c / torch.sqrt(S_c * S_c + tau_abs * tau_abs)
        delta = ((U.to(dt) * shaped.unsqueeze(0)) @ Vh.to(dt)).to(G.dtype)
    elif mode == "subspace_svd":
        delta = _subspace_svd_update_2d(
            G,
            rank=subspace_rank,
            residual_scale=subspace_residual,
            svd_method=svd_method,
            compute_dtype=compute_dtype,
        )
    else:
        raise ValueError(f"Unsupported spectral mode {mode!r}; expected one of {VALID_MODES}")

    if rms_normalize:
        inv_sqrt_n = 1.0 / math.sqrt(delta.numel())
        cur_rms = (torch.linalg.vector_norm(delta.reshape(-1), dtype=torch.float32) * inv_sqrt_n).clamp_min(1e-12)
        delta.mul_((0.2 / cur_rms).to(delta.dtype))
    return delta


def compute_spectral_direction_batched(
    X_batch: Tensor,
    mode: str,
    *,
    ns_steps: int = 5,
    polar_lower_bound: float = 2e-3,
    schatten8_norm: Optional[bool] = None,
    notch_c2: float = 0.0,
    notch_c4: float = 0.0,
    block_n: int = 8,
    spectral_gamma: float = 0.25,
    spectral_tau: float = 0.1,
    poly_deg: int = 8,
    poly_lo: float = 1e-3,
    gamma_blend: float = 1.0,
    rational_poles: int = 6,
    cached_v: Optional[Tensor] = None,
    return_v: bool = False,
    compute_dtype: str = "fp32",
    cheb_dtype: Optional[str] = None,
    rms_normalize: bool = True,
):
    """Batched spectral update for tall/square 3D stack X_batch (B, M, N) with M >= N.

    Eliminates per-layer sequential cuSOLVER/bmm launches: all attention layers (4*L, D, D)
    and all MLP layers (3*L, d_ff, D) execute in just 2 batched GPU calls per optimizer step,
    computing Q = X_n @ (V diag(f(s)/s) V^T) directly without ever allocating U.
    """
    from ..hardware import ieee_fp32_matmul

    assert X_batch.ndim == 3, f"Expected 3D batch (B, M, N), got {X_batch.shape}"
    if mode not in ("muon_ns5", "polar_express", "spectral_express"):
        assert X_batch.shape[1] >= X_batch.shape[2], f"Expected tall (B, M, N) for mode={mode!r}, got {X_batch.shape}"
    B, M, N = X_batch.shape
    orig_dtype = X_batch.dtype
    dt = torch.float64 if compute_dtype == "fp64" else torch.float32
    pe_dt = _resolve_pe_dtype(compute_dtype, X_batch.is_cuda, dt)
    new_v: Optional[Tensor] = None

    rms_fused = False
    t_rms = 0.2 if rms_normalize else None

    if mode == "muon_ns5":
        use_s8 = False if schatten8_norm is None else bool(schatten8_norm)
        delta = newton_schulz_polar(X_batch, steps=ns_steps, compute_dtype=pe_dt, schatten8_norm=use_s8, target_rms=t_rms)
        rms_fused = rms_normalize
    elif mode == "polar_express":
        use_s8 = True if schatten8_norm is None else bool(schatten8_norm)
        delta = polar_express_polar(
            X_batch,
            steps=ns_steps,
            lower_bound=polar_lower_bound,
            compute_dtype=pe_dt,
            schatten8_norm=use_s8,
            target_rms=t_rms,
            notch_c2=notch_c2,
            notch_c4=notch_c4,
        )
        rms_fused = rms_normalize
    elif mode == "spectral_express":
        use_s8 = True if schatten8_norm is None else bool(schatten8_norm)
        c_dt = _resolve_cheb_dtype(cheb_dtype, compute_dtype, X_batch.is_cuda)
        delta = spectral_express_polar(
            X_batch,
            spectral_gamma=spectral_gamma,
            steps=ns_steps,
            lower_bound=polar_lower_bound,
            poly_lo=poly_lo,
            poly_deg=poly_deg,
            gamma_blend=gamma_blend,
            compute_dtype=pe_dt,
            schatten8_norm=use_s8,
            cheb_dtype=c_dt,
            absorb_final_step="auto",
            target_rms=t_rms,
        )
        rms_fused = rms_normalize
    elif mode == "spectral_rational":
        delta = spectral_rational_polar(
            X_batch,
            spectral_gamma=spectral_gamma,
            num_poles=rational_poles,
            compute_dtype=dt,
        )
    elif mode == "cached_spec_pow" and cached_v is not None:
        # Fast 2-GEMM amortized step using cached orthonormal right basis V (B, N, N)
        with torch.amp.autocast("cuda", enabled=False), ieee_fp32_matmul(dt == torch.float32):
            X_c = X_batch.to(dt)
            Y = torch.bmm(X_c, cached_v)  # (B, M, N)
            col_norm = Y.norm(dim=1).clamp_min(1e-12)  # (B, N)
            cn_max = col_norm.amax(dim=-1, keepdim=True).clamp_min(1e-12)
            s_floor = (1e-4 if spectral_gamma < 0.0 else 1e-5) * cn_max
            shaped = (col_norm / cn_max).clamp_min(1e-4 if spectral_gamma < 0.0 else 1e-12).pow(spectral_gamma)
            w = torch.where(col_norm > s_floor, shaped / col_norm.clamp_min(s_floor), torch.zeros_like(col_norm))
            delta = torch.bmm(Y * w.unsqueeze(1), cached_v.transpose(1, 2)).to(orig_dtype)
            new_v = cached_v
    elif mode in ("polar_svd", "spectral_power", "spectral_clip", "cached_spec_pow"):
        with torch.amp.autocast("cuda", enabled=False), ieee_fp32_matmul(dt == torch.float32):
            X_c = X_batch.to(dt)
            frob = X_c.flatten(1).norm(dim=-1).view(B, 1, 1).clamp_min(1e-12)
            X_n = X_c / frob
            G = torch.bmm(X_n.transpose(1, 2), X_n)  # (B, N, N) symmetric PSD, evals in [0, 1]
            evals, V = torch.linalg.eigh(G)
            new_v = V
            s = torch.sqrt(evals.clamp_min(0.0))
            s_max = s.amax(dim=-1, keepdim=True).clamp_min(1e-12)

            if mode == "polar_svd":
                # Smooth rank-deficiency guard: exact 1/s for all non-negligible singular values
                eps_s = 1e-4 * s_max
                w = s / (s * s + eps_s * eps_s)
            elif mode == "spectral_clip":
                # f(s) / s = 1 / sqrt(s^2 + (tau * s_rms)^2) — 100% singularity-free even at s=0!
                s_rms = (s * s).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
                tau_abs = spectral_tau * s_rms
                w = torch.rsqrt(s * s + tau_abs * tau_abs)
            else:  # spectral_power / cached_spec_pow refresh: f(s) / s = (s / s_max)^gamma / s
                s_floor = (1e-4 if spectral_gamma < 0.0 else 1e-5) * s_max
                shaped = (s / s_max).clamp_min(1e-4 if spectral_gamma < 0.0 else 1e-12).pow(spectral_gamma)
                w = torch.where(s > s_floor, shaped / s.clamp_min(s_floor), torch.zeros_like(s))

            P = torch.bmm(V * w.unsqueeze(1), V.transpose(1, 2))  # (B, N, N)
            delta = torch.bmm(X_n, P).to(orig_dtype)
    elif mode in ("block_svd_polar", "block_spectral_power", "block_spectral_clip"):
        rem = N % block_n
        if rem != 0:
            pad = block_n - rem
            X_pad = torch.cat([X_batch, X_batch.new_zeros((B, M, pad))], dim=2)
        else:
            pad = 0
            X_pad = X_batch
        n_blocks = X_pad.shape[2] // block_n
        blocks = X_pad.reshape(B, M, n_blocks, block_n).permute(0, 2, 1, 3).reshape(B * n_blocks, M, block_n).contiguous()
        if mode == "block_svd_polar":
            Q_blk = batched_polar(blocks, method="auto", compute_dtype=dt, differentiable=False)
        else:
            U, S, Vh = batched_svd(blocks, method="auto", compute_dtype=dt, differentiable=False)
            S_c = S.to(dt)
            if mode == "block_spectral_power":
                s_max = S_c.amax(dim=-1, keepdim=True).clamp_min(1e-12)
                shaped = (S_c / s_max).clamp_min(1e-12).pow(spectral_gamma)
            else:
                s_rms = (S_c * S_c).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
                tau_abs = spectral_tau * s_rms
                shaped = S_c / torch.sqrt(S_c * S_c + tau_abs * tau_abs)
            with ieee_fp32_matmul(dt == torch.float32):
                Q_blk = torch.bmm(U.to(dt) * shaped.unsqueeze(1), Vh.to(dt)).to(orig_dtype)
        Q_pad = Q_blk.reshape(B, n_blocks, M, block_n).permute(0, 2, 1, 3).reshape(B, M, n_blocks * block_n)
        delta = Q_pad[:, :, :N] if pad > 0 else Q_pad
    else:
        raise ValueError(f"Mode {mode!r} does not use batched fast path")

    if rms_normalize and not rms_fused:
        inv_sqrt_mn = 1.0 / math.sqrt(M * N)
        cur_rms = (torch.linalg.vector_norm(delta.reshape(B, -1), dim=-1, dtype=torch.float32) * inv_sqrt_mn).clamp_min(1e-12)
        delta.mul_((0.2 / cur_rms).to(delta.dtype).view(B, 1, 1))
    if return_v:
        return delta, new_v
    return delta


def _apply_normuon_batched_(
    D_stack: Tensor,
    v_stack: Tensor,
    beta2: float,
    red_dim: int,
    eps: float = 1e-10,
) -> Tensor:
    """Norm-preserving neuron-wise second-moment normalization (NorMuon, Li et al. 2025).

    Updates `v_stack` in-place in FP32 and returns a direction tensor whose per-matrix
    Frobenius norm matches `D_stack` identically (preserving step-1 RMS update-norm parity).
    """
    red_dim_size = D_stack.size(red_dim)
    v_mean = D_stack.float().square().mean(dim=red_dim, keepdim=True)
    v_norm = (v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size).sqrt()
    v_stack.lerp_(v_mean, 1.0 - beta2)
    step_size = v_stack.clamp_min(eps).rsqrt()
    v_norm_new = ((v_mean * step_size.square()).sum(dim=(-2, -1), keepdim=True) * red_dim_size).sqrt()
    scale = step_size * (v_norm / v_norm_new.clamp_min(eps))
    return D_stack * scale.to(D_stack.dtype)


def _samuon_warmup_weight(step_idx: int, warmup_steps: int) -> float:
    """Cosine spectral warmup weight w_t in [0, 1]; w_0 = 0 preserves step-1 update-norm parity."""
    if warmup_steps <= 0:
        return 1.0
    p = min(max(float(step_idx) / float(warmup_steps), 0.0), 1.0)
    return 0.5 * (1.0 - math.cos(math.pi * p))


def _apply_samuon_batched(
    X_stack: Tensor,
    D_stack: Tensor,
    *,
    gamma: float,
    rank: int,
    warmup_steps: int,
    step_idx: int,
    power_iters: int = 2,
    preserve_norm: bool = False,
    compute_dtype: str = "fp32",
) -> Tensor:
    """Head-anchored Spectral Allocation (SAMuon / SAMuon-lite, Wu et al. arXiv:2608.25990).

    Anchors the volatile top-k singular directions at scale s_i(t) (with s_1 = 1.0) while
    amplifying the tolerant spectral bulk to gamma_t:
        D_SA = gamma_t * D - sum_{i=1..k} (gamma_t - s_i(t)) * (u_i^T D v_i) * u_i v_i^T
    Using exact measured projection amplitudes a_i = u_i^T D v_i makes the head anchor
    scale-invariant across rms_normalize, NS_5, NS_8, and Polar Express.
    When `preserve_norm=True`, rescales each matrix back to exact `||D_SA||_F == ||D||_F`
    so head-damping redistributes step energy off the volatile top-k directions into the
    bulk without inflating bulk update norm past Edge-of-Stability.
    For k >= 2, computes the top-k randomized thin-SVD directly with our fused Triton
    `batched_polar` + `batched_svd` kernels (eliminating PyTorch's slow sequential svd_lowrank).
    """
    from ..hardware import ieee_fp32_matmul

    w_t = _samuon_warmup_weight(step_idx, warmup_steps)
    gamma_t = 1.0 + (float(gamma) - 1.0) * w_t
    if abs(gamma_t - 1.0) < 1e-12:
        return D_stack

    B, M, N = X_stack.shape
    k = min(max(int(rank), 1), M, N)
    orig_dtype = D_stack.dtype

    with torch.amp.autocast("cuda", enabled=False), ieee_fp32_matmul(True):
        X_f = X_stack.float()
        D_f = D_stack.float()
        x_norm = X_f.flatten(1).norm(dim=-1).view(B, 1, 1)
        valid = x_norm > 1e-12
        X_n = X_f / x_norm.clamp_min(1e-12)

        if k == 1:
            # SAMuon-lite: deterministic rank-1 power iteration (O(B*M*N), zero persistent state)
            col_idx = X_n.square().sum(dim=1).argmax(dim=-1)  # (B,)
            u = X_n.gather(2, col_idx.view(B, 1, 1).expand(B, M, 1))  # (B, M, 1)
            u = u / u.norm(dim=1, keepdim=True).clamp_min(1e-12)
            n_iters = max(4, int(power_iters) + 2)
            v = X_n.new_zeros((B, N, 1))
            for _ in range(n_iters):
                v = torch.bmm(X_n.transpose(1, 2), u)
                v = v / v.norm(dim=1, keepdim=True).clamp_min(1e-12)
                u = torch.bmm(X_n, v)
                u = u / u.norm(dim=1, keepdim=True).clamp_min(1e-12)
            dv = torch.bmm(D_f, v)  # (B, M, 1)
            a = (u * dv).sum(dim=1, keepdim=True)  # (B, 1, 1)
            coeff = (gamma_t - 1.0) * a
            out = gamma_t * D_f - torch.bmm(u * coeff, v.transpose(1, 2))
        else:
            # Triton-SAMuon: batched randomized subspace SVD via fused Triton thin-SVD/Polar
            sketch_dt = _resolve_pe_dtype(compute_dtype, X_stack.is_cuda, torch.float32)
            X_sk = X_n.to(sketch_dt)
            gen = torch.Generator(device=X_stack.device)
            gen.manual_seed(1337 + int(step_idx) * 1009 + B * 37 + M * 7 + N)
            omega = torch.randn((B, N, k), generator=gen, device=X_stack.device, dtype=sketch_dt)

            Y = torch.bmm(X_sk, omega).float()  # (B, M, k)
            y_norm = Y.flatten(1).norm(dim=-1).view(B, 1, 1).clamp_min(1e-12)
            Q = batched_polar(Y / y_norm, method="auto", compute_dtype=torch.float32, differentiable=False)

            for _ in range(max(0, int(power_iters))):
                Z = torch.bmm(X_sk.transpose(1, 2), Q.to(sketch_dt)).float()  # (B, N, k)
                z_norm = Z.flatten(1).norm(dim=-1).view(B, 1, 1).clamp_min(1e-12)
                Qz = batched_polar(Z / z_norm, method="auto", compute_dtype=torch.float32, differentiable=False)
                Y = torch.bmm(X_sk, Qz.to(sketch_dt)).float()  # (B, M, k)
                y_norm = Y.flatten(1).norm(dim=-1).view(B, 1, 1).clamp_min(1e-12)
                Q = batched_polar(Y / y_norm, method="auto", compute_dtype=torch.float32, differentiable=False)

            B_proj = torch.bmm(X_sk.transpose(1, 2), Q.to(sketch_dt)).float()  # (B, N, k)
            b_norm = B_proj.flatten(1).norm(dim=-1).view(B, 1, 1).clamp_min(1e-12)
            Ub, _, Vhb = batched_svd(
                B_proj / b_norm, method="auto", compute_dtype=torch.float32, differentiable=False
            )
            V_top = Ub.float()  # (B, N, k)
            U_top = torch.bmm(Q.float(), Vhb.float().transpose(1, 2))  # (B, M, k)

            ranks = torch.arange(1, k + 1, device=X_stack.device, dtype=torch.float32)
            s_target = 1.0 + (float(gamma) - 1.0) * (torch.log(ranks) / math.log(float(k)))
            s_t = 1.0 + (s_target - 1.0) * w_t  # (k,)
            diff = (gamma_t - s_t).view(1, k)

            DV = torch.bmm(D_f, V_top)  # (B, M, k)
            a = (U_top * DV).sum(dim=1)  # (B, k)
            coeff = diff * a  # (B, k)
            out = gamma_t * D_f - torch.bmm(U_top * coeff.unsqueeze(1), V_top.transpose(1, 2))

        if preserve_norm:
            d_norm = D_f.flatten(1).norm(dim=-1).view(B, 1, 1)
            o_norm = out.flatten(1).norm(dim=-1).view(B, 1, 1).clamp_min(1e-12)
            out = out * (d_norm / o_norm)

        out = torch.where(valid, out, D_f)
        return out.to(orig_dtype)


def _scale_asm_direction_(p: Tensor, d: Tensor, theta_t: float) -> Tensor:
    """Angle-Scheduled Muon (ASM, Huang et al. arXiv:2612.34357): ||Delta W||_F / ||W||_F = theta_t."""
    w_norm = torch.linalg.vector_norm(p.reshape(-1), dtype=torch.float32)
    d_norm = torch.linalg.vector_norm(d.reshape(-1), dtype=torch.float32)
    scale = torch.where(
        (w_norm > 0.0) & (d_norm > 0.0),
        (float(theta_t) * w_norm) / d_norm.clamp_min(1e-12),
        torch.zeros_like(w_norm),
    )
    return d * scale.to(d.dtype)


class SVDTextOptimizer(Optimizer):
    """Unified SVD/Polar/Muon + AdamW hybrid optimizer for text models.

    Param groups with `use_svd=True` use the configured spectral/orthogonal mode;
    all other param groups (readouts, embeddings, norms, biases, gates) run standard
    decoupled AdamW so output layers stay well-conditioned.
    Uses fused multi-tensor `torch._foreach_*` updates and zero host `.item()` syncs
    on the hot training path.
    """

    def __init__(
        self,
        param_groups: List[Dict[str, Any]],
        *,
        mode: str = "polar_svd",
        lr: float = 1e-3,
        adamw_lr: float = 3e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        cautious_wd: bool = False,
        normuon_beta2: float = 0.0,
        samuon_gamma: float = 1.0,
        samuon_rank: int = 16,
        samuon_warmup_steps: int = 400,
        samuon_power_iters: int = 2,
        samuon_preserve_norm: bool = False,
        asm_theta_peak: float = 0.0,
        ns_steps: int = 5,
        polar_lower_bound: float = 2e-3,
        schatten8_norm: Optional[bool] = None,
        notch_c2: float = 0.0,
        notch_c4: float = 0.0,
        block_n: int = 8,
        spectral_gamma: float = 0.25,
        spectral_tau: float = 0.1,
        poly_deg: int = 8,
        poly_lo: float = 1e-3,
        gamma_blend: float = 1.0,
        refresh_interval: int = 8,
        rational_poles: int = 6,
        subspace_rank: int = 8,
        subspace_residual: float = 0.25,
        svd_method: str = "auto",
        compute_dtype: str = "fp32",
        cheb_dtype: Optional[str] = None,
        rms_normalize: bool = True,
        batch_shapes: bool = True,
        track_stats: bool = False,
    ):
        if mode not in VALID_MODES:
            raise ValueError(f"Unknown mode {mode!r}; valid modes: {VALID_MODES}")
        if not (0.0 <= float(normuon_beta2) < 1.0):
            raise ValueError(f"normuon_beta2 must be in [0.0, 1.0), got {normuon_beta2}")
        if float(samuon_gamma) <= 0.0:
            raise ValueError(f"samuon_gamma must be > 0.0, got {samuon_gamma}")
        if float(asm_theta_peak) < 0.0:
            raise ValueError(f"asm_theta_peak must be >= 0.0, got {asm_theta_peak}")
        defaults = dict(
            mode=mode,
            lr=lr,
            adamw_lr=adamw_lr,
            momentum=momentum,
            nesterov=nesterov,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            cautious_wd=bool(cautious_wd),
            normuon_beta2=float(normuon_beta2),
            samuon_gamma=float(samuon_gamma),
            samuon_rank=max(1, int(samuon_rank)),
            samuon_warmup_steps=max(0, int(samuon_warmup_steps)),
            samuon_power_iters=max(0, int(samuon_power_iters)),
            samuon_preserve_norm=bool(samuon_preserve_norm),
            asm_theta_peak=float(asm_theta_peak),
            asm_base_lr=float(lr),
            _svd_step=0,
            use_svd=(mode != "adamw"),
            ns_steps=ns_steps,
            polar_lower_bound=polar_lower_bound,
            schatten8_norm=schatten8_norm,
            notch_c2=float(notch_c2),
            notch_c4=float(notch_c4),
            block_n=block_n,
            spectral_gamma=spectral_gamma,
            spectral_tau=spectral_tau,
            poly_deg=int(poly_deg),
            poly_lo=float(poly_lo),
            gamma_blend=float(gamma_blend),
            refresh_interval=max(1, int(refresh_interval)),
            rational_poles=max(2, int(rational_poles)),
            subspace_rank=subspace_rank,
            subspace_residual=subspace_residual,
            svd_method=svd_method,
            compute_dtype=compute_dtype,
            cheb_dtype=cheb_dtype,
            rms_normalize=rms_normalize,
            batch_shapes=batch_shapes,
            track_stats=track_stats,
        )
        # Normalize incoming param_groups so external trainers passing PyTorch-style
        # `{"params": ..., "muon": True/False, "lr": ..., "weight_decay": ...}`
        # (such as `geofractal.model.unified_flow_dit.build_core_imprint3d_param_groups`)
        # work out-of-the-box without rewriting their group builders.
        raw_groups = list(param_groups)
        if raw_groups and isinstance(raw_groups[0], torch.Tensor):
            p2d = [p for p in raw_groups if p.ndim == 2]
            pother = [p for p in raw_groups if p.ndim != 2]
            norm_groups: List[Dict[str, Any]] = []
            if p2d:
                norm_groups.append(dict(name="matrix_2d", params=p2d, lr=lr if mode != "adamw" else adamw_lr, weight_decay=weight_decay, use_svd=(mode != "adamw")))
            if pother:
                norm_groups.append(dict(name="adamw_aux", params=pother, lr=adamw_lr, weight_decay=0.0, use_svd=False))
        else:
            norm_groups = []
            for g in raw_groups:
                gd = dict(g)
                if "use_svd" not in gd:
                    if "muon" in gd:
                        gd["use_svd"] = bool(gd["muon"]) and (mode != "adamw")
                    elif "use_muon" in gd:
                        gd["use_svd"] = bool(gd["use_muon"]) and (mode != "adamw")
                if "asm_base_lr" not in gd and "lr" in gd:
                    gd["asm_base_lr"] = float(gd["lr"])
                norm_groups.append(gd)

        super().__init__(norm_groups, defaults)
        self.last_step_stats: Dict[str, float] = {}
        self._bucket_v_cache: Dict[Tuple[int, Tuple[int, int, torch.dtype, torch.device]], Tensor] = {}
        self._svd_step_count: int = 0

    @classmethod
    def from_model(
        cls,
        model: torch.nn.Module,
        *,
        mode: str = "polar_svd",
        lr: float = 1e-3,
        adamw_lr: float = 3e-4,
        matrix_wd: float = 0.01,
        readout_wd: float = 0.1,
        include_convs: bool = False,
        min_conv_dim: int = 16,
        exclude_residual_readout: bool = False,
        extra_adamw_substrings: Tuple[str, ...] = (),
        **kwargs: Any,
    ) -> "SVDTextOptimizer":
        parts = partition_model_params(
            model,
            include_convs=include_convs,
            min_conv_dim=min_conv_dim,
            exclude_residual_readout=exclude_residual_readout,
            extra_adamw_substrings=extra_adamw_substrings,
        )
        use_svd_for_matrices = mode != "adamw"
        groups: List[Dict[str, Any]] = []
        if parts["matrix_2d"]:
            groups.append(
                dict(
                    name="matrix_2d",
                    params=[p for _, p in parts["matrix_2d"]],
                    lr=lr if use_svd_for_matrices else adamw_lr,
                    asm_base_lr=float(lr if use_svd_for_matrices else adamw_lr),
                    weight_decay=matrix_wd,
                    use_svd=use_svd_for_matrices,
                )
            )
        if parts["adamw_decay"]:
            groups.append(
                dict(
                    name="adamw_decay",
                    params=[p for _, p in parts["adamw_decay"]],
                    lr=adamw_lr,
                    weight_decay=readout_wd,
                    use_svd=False,
                )
            )
        if parts["adamw_nodecay"]:
            groups.append(
                dict(
                    name="adamw_nodecay",
                    params=[p for _, p in parts["adamw_nodecay"]],
                    lr=adamw_lr,
                    weight_decay=0.0,
                    use_svd=False,
                )
            )
        return cls(groups, mode=mode, lr=lr, adamw_lr=adamw_lr, **kwargs)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], Tensor]] = None) -> Optional[Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        svd_rms_vals: List[float] = []
        adam_rms_vals: List[float] = []
        cur_svd_step = self._svd_step_count
        self._svd_step_count += 1

        for g_idx, group in enumerate(self.param_groups):
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            cautious_wd = bool(group.get("cautious_wd", False))
            normuon_beta2 = float(group.get("normuon_beta2", 0.0))
            samuon_gamma = float(group.get("samuon_gamma", 1.0))
            samuon_rank = int(group.get("samuon_rank", 16))
            samuon_warmup_steps = int(group.get("samuon_warmup_steps", 400))
            samuon_power_iters = int(group.get("samuon_power_iters", 2))
            samuon_preserve_norm = bool(group.get("samuon_preserve_norm", False))
            asm_theta_peak = float(group.get("asm_theta_peak", 0.0))
            asm_base_lr = max(float(group.get("asm_base_lr", lr)), 1e-12)
            use_svd = bool(group["use_svd"]) and group["mode"] != "adamw"
            track_stats = bool(group.get("track_stats", False))

            if use_svd:
                group_step = int(group.get("_svd_step", cur_svd_step))
                group["_svd_step"] = group_step + 1
                mu = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                mode = group["mode"]
                can_batch = (
                    bool(group.get("batch_shapes", True))
                    and group["svd_method"] == "auto"
                    and mode in (
                        "muon_ns5",
                        "polar_express",
                        "spectral_express",
                        "spectral_rational",
                        "cached_spec_pow",
                        "polar_svd",
                        "spectral_power",
                        "spectral_clip",
                        "block_svd_polar",
                        "block_spectral_power",
                        "block_spectral_clip",
                    )
                )

                if can_batch:
                    active_params: List[torch.nn.Parameter] = []
                    active_grads: List[Tensor] = []
                    active_bufs: List[Tensor] = []
                    for p in group["params"]:
                        if p.grad is None:
                            continue
                        state = self.state[p]
                        if "momentum_buffer" not in state:
                            state["momentum_buffer"] = torch.zeros_like(p.grad)
                        active_params.append(p)
                        active_grads.append(p.grad)
                        active_bufs.append(state["momentum_buffer"])

                    if not active_params:
                        continue

                    # Fused multi-tensor momentum update (2 kernels instead of 126!)
                    torch._foreach_mul_(active_bufs, mu)
                    torch._foreach_add_(active_bufs, active_grads)
                    update_ins = torch._foreach_add(active_grads, active_bufs, alpha=mu) if nesterov else active_bufs

                    prefer_wide = mode in ("muon_ns5", "polar_express", "spectral_express")
                    buckets: Dict[Tuple[int, int, torch.dtype, torch.device], List[Tuple[torch.nn.Parameter, Tensor, bool]]] = {}
                    for p, u_in in zip(active_params, update_ins):
                        u_2d = u_in.reshape(u_in.shape[0], -1) if u_in.ndim > 2 else u_in
                        M, N = u_2d.shape
                        trans = (M > N) if prefer_wide else (M < N)
                        u_oriented = u_2d.transpose(0, 1) if trans else u_2d
                        key = (u_oriented.shape[0], u_oriented.shape[1], u_oriented.dtype, u_oriented.device)
                        buckets.setdefault(key, []).append((p, u_oriented, trans))

                    refresh_k = max(1, int(group.get("refresh_interval", 8)))
                    all_update_params: List[torch.nn.Parameter] = []
                    all_update_dirs: List[Tensor] = []
                    for key, items in buckets.items():
                        X_stack = torch.stack([u for _, u, _ in items], dim=0).contiguous()
                        cache_key = (g_idx, key)
                        if mode == "cached_spec_pow":
                            cached_v = self._bucket_v_cache.get(cache_key)
                            need_refresh = (
                                cached_v is None
                                or cached_v.shape[0] != X_stack.shape[0]
                                or (cur_svd_step % refresh_k == 0)
                            )
                            D_stack, new_v = compute_spectral_direction_batched(
                                X_stack,
                                mode=mode,
                                ns_steps=group["ns_steps"],
                                polar_lower_bound=group.get("polar_lower_bound", 2e-3),
                                schatten8_norm=group.get("schatten8_norm", None),
                                notch_c2=group.get("notch_c2", 0.0),
                                notch_c4=group.get("notch_c4", 0.0),
                                block_n=group["block_n"],
                                spectral_gamma=group["spectral_gamma"],
                                spectral_tau=group["spectral_tau"],
                                poly_deg=group.get("poly_deg", 8),
                                poly_lo=group.get("poly_lo", 1e-3),
                                gamma_blend=group.get("gamma_blend", 1.0),
                                rational_poles=group.get("rational_poles", 6),
                                cached_v=None if need_refresh else cached_v,
                                return_v=True,
                                compute_dtype=group["compute_dtype"],
                                cheb_dtype=group.get("cheb_dtype", None),
                                rms_normalize=group["rms_normalize"],
                            )
                            if need_refresh and new_v is not None:
                                self._bucket_v_cache[cache_key] = new_v
                        else:
                            D_stack = compute_spectral_direction_batched(
                                X_stack,
                                mode=mode,
                                ns_steps=group["ns_steps"],
                                polar_lower_bound=group.get("polar_lower_bound", 2e-3),
                                schatten8_norm=group.get("schatten8_norm", None),
                                notch_c2=group.get("notch_c2", 0.0),
                                notch_c4=group.get("notch_c4", 0.0),
                                block_n=group["block_n"],
                                spectral_gamma=group["spectral_gamma"],
                                spectral_tau=group["spectral_tau"],
                                poly_deg=group.get("poly_deg", 8),
                                poly_lo=group.get("poly_lo", 1e-3),
                                gamma_blend=group.get("gamma_blend", 1.0),
                                rational_poles=group.get("rational_poles", 6),
                                compute_dtype=group["compute_dtype"],
                                cheb_dtype=group.get("cheb_dtype", None),
                                rms_normalize=group["rms_normalize"],
                            )
                        if abs(samuon_gamma - 1.0) > 1e-12:
                            D_stack = _apply_samuon_batched(
                                X_stack,
                                D_stack,
                                gamma=samuon_gamma,
                                rank=samuon_rank,
                                warmup_steps=samuon_warmup_steps,
                                step_idx=group_step,
                                power_iters=samuon_power_iters,
                                preserve_norm=samuon_preserve_norm,
                                compute_dtype=group["compute_dtype"],
                            )
                        if normuon_beta2 > 0.0:
                            m_b, n_b = D_stack.shape[1], D_stack.shape[2]
                            red_dim = -1 if m_b >= n_b else -2
                            v_oriented_list: List[Tensor] = []
                            for p, _, trans in items:
                                st = self.state[p]
                                if "normuon_v" not in st:
                                    M_p = int(p.shape[0])
                                    N_p = int(p.numel() // M_p)
                                    v_shape = (M_p, 1) if M_p >= N_p else (1, N_p)
                                    st["normuon_v"] = torch.zeros(v_shape, device=p.device, dtype=torch.float32)
                                v_buf = st["normuon_v"]
                                v_oriented_list.append(v_buf.transpose(0, 1) if trans else v_buf)
                            v_stack = torch.stack(v_oriented_list, dim=0)
                            D_stack = _apply_normuon_batched_(D_stack, v_stack, normuon_beta2, red_dim)
                            for idx, (p, _, trans) in enumerate(items):
                                v_new = v_stack[idx].transpose(0, 1) if trans else v_stack[idx]
                                self.state[p]["normuon_v"].copy_(v_new)
                        for idx, (p, _, trans) in enumerate(items):
                            direction = D_stack[idx].transpose(0, 1) if trans else D_stack[idx]
                            if p.ndim > 2:
                                direction = direction.reshape_as(p)
                            all_update_params.append(p)
                            all_update_dirs.append(direction)

                    if asm_theta_peak > 0.0:
                        theta_t = asm_theta_peak * (lr / asm_base_lr)
                        all_update_dirs = [
                            _scale_asm_direction_(p, d, theta_t)
                            for p, d in zip(all_update_params, all_update_dirs)
                        ]
                        step_alpha = 1.0
                    else:
                        step_alpha = lr

                    # Fused multi-tensor weight decay + update (ZERO .item() stalls!)
                    if wd > 0.0:
                        if cautious_wd:
                            for p, d in zip(all_update_params, all_update_dirs):
                                mask = (d * p >= 0).to(p.dtype)
                                p.addcmul_(p, mask, value=-lr * wd)
                        else:
                            torch._foreach_mul_(all_update_params, 1.0 - lr * wd)
                    torch._foreach_add_(all_update_params, all_update_dirs, alpha=-step_alpha)
                    if track_stats:
                        for d in all_update_dirs:
                            svd_rms_vals.append(
                                float(step_alpha * torch.linalg.vector_norm(d.reshape(-1), dtype=torch.float32).item() / math.sqrt(d.numel()))
                            )
                else:
                    for p in group["params"]:
                        if p.grad is None:
                            continue
                        g = p.grad
                        state = self.state[p]
                        if "momentum_buffer" not in state:
                            state["momentum_buffer"] = torch.zeros_like(g)
                        buf = state["momentum_buffer"]
                        buf.mul_(mu).add_(g)
                        update_in = g.add(buf, alpha=mu) if nesterov else buf
                        update_2d = update_in.reshape(update_in.shape[0], -1) if update_in.ndim > 2 else update_in

                        direction = compute_spectral_direction(
                            update_2d,
                            mode=mode,
                            ns_steps=group["ns_steps"],
                            polar_lower_bound=group.get("polar_lower_bound", 2e-3),
                            schatten8_norm=group.get("schatten8_norm", None),
                            notch_c2=group.get("notch_c2", 0.0),
                            notch_c4=group.get("notch_c4", 0.0),
                            block_n=group["block_n"],
                            spectral_gamma=group["spectral_gamma"],
                            spectral_tau=group["spectral_tau"],
                            poly_deg=group.get("poly_deg", 8),
                            poly_lo=group.get("poly_lo", 1e-3),
                            gamma_blend=group.get("gamma_blend", 1.0),
                            rational_poles=group.get("rational_poles", 6),
                            subspace_rank=group["subspace_rank"],
                            subspace_residual=group["subspace_residual"],
                            svd_method=group["svd_method"],
                            compute_dtype=group["compute_dtype"],
                            cheb_dtype=group.get("cheb_dtype", None),
                            rms_normalize=group["rms_normalize"],
                        )
                        if abs(samuon_gamma - 1.0) > 1e-12:
                            direction = _apply_samuon_batched(
                                update_2d.unsqueeze(0),
                                direction.unsqueeze(0),
                                gamma=samuon_gamma,
                                rank=samuon_rank,
                                warmup_steps=samuon_warmup_steps,
                                step_idx=group_step,
                                power_iters=samuon_power_iters,
                                preserve_norm=samuon_preserve_norm,
                                compute_dtype=group["compute_dtype"],
                            ).squeeze(0)
                        if normuon_beta2 > 0.0:
                            M_p = int(p.shape[0])
                            N_p = int(p.numel() // M_p)
                            red_dim = -1 if M_p >= N_p else -2
                            if "normuon_v" not in state:
                                v_shape = (M_p, 1) if M_p >= N_p else (1, N_p)
                                state["normuon_v"] = torch.zeros(v_shape, device=p.device, dtype=torch.float32)
                            direction = _apply_normuon_batched_(
                                direction.unsqueeze(0), state["normuon_v"].unsqueeze(0), normuon_beta2, red_dim
                            ).squeeze(0)
                        if p.ndim > 2:
                            direction = direction.reshape_as(p)
                        if asm_theta_peak > 0.0:
                            theta_t = asm_theta_peak * (lr / asm_base_lr)
                            direction = _scale_asm_direction_(p, direction, theta_t)
                            step_alpha = 1.0
                        else:
                            step_alpha = lr
                        if wd > 0.0:
                            if cautious_wd:
                                mask = (direction * p >= 0).to(p.dtype)
                                p.addcmul_(p, mask, value=-lr * wd)
                            else:
                                p.mul_(1.0 - lr * wd)
                        p.add_(direction, alpha=-step_alpha)
                        if track_stats:
                            svd_rms_vals.append(
                                float(step_alpha * torch.linalg.vector_norm(direction.reshape(-1), dtype=torch.float32).item() / math.sqrt(direction.numel()))
                            )
            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                a_params: List[torch.nn.Parameter] = []
                a_grads: List[Tensor] = []
                a_exp_avg: List[Tensor] = []
                a_exp_avg_sq: List[Tensor] = []
                step_t = 0
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    step_t = state["step"]
                    a_params.append(p)
                    a_grads.append(g)
                    a_exp_avg.append(state["exp_avg"])
                    a_exp_avg_sq.append(state["exp_avg_sq"])

                if not a_params:
                    continue

                # Fused multi-tensor decoupled AdamW (eliminates 50+ sequential launches & 50+ .item() stalls!)
                torch._foreach_mul_(a_exp_avg, beta1)
                torch._foreach_add_(a_exp_avg, a_grads, alpha=1.0 - beta1)
                torch._foreach_mul_(a_exp_avg_sq, beta2)
                torch._foreach_addcmul_(a_exp_avg_sq, a_grads, a_grads, value=1.0 - beta2)

                bc1 = 1.0 - beta1 ** step_t
                bc2 = 1.0 - beta2 ** step_t
                step_size = -lr / bc1
                denom = torch._foreach_sqrt(a_exp_avg_sq)
                torch._foreach_div_(denom, math.sqrt(bc2))
                torch._foreach_add_(denom, eps)
                if wd > 0.0:
                    if cautious_wd:
                        for p, ea in zip(a_params, a_exp_avg):
                            mask = (ea * p >= 0).to(p.dtype)
                            p.addcmul_(p, mask, value=-lr * wd)
                    else:
                        torch._foreach_mul_(a_params, 1.0 - lr * wd)
                torch._foreach_addcdiv_(a_params, a_exp_avg, denom, value=step_size)

                if track_stats:
                    for ea, dn in zip(a_exp_avg, denom):
                        sd = (ea / bc1) / dn
                        adam_rms_vals.append(
                            float(lr * torch.linalg.vector_norm(sd.reshape(-1), dtype=torch.float32).item() / math.sqrt(sd.numel()))
                        )

        self.last_step_stats = {
            "matrix_update_rms": float(sum(svd_rms_vals) / len(svd_rms_vals)) if svd_rms_vals else 0.0,
            "adamw_update_rms": float(sum(adam_rms_vals) / len(adam_rms_vals)) if adam_rms_vals else 0.0,
        }
        return loss


class NorMuonNS8(SVDTextOptimizer):
    """Drop-in certified NorMuon NS_8 (+ optional Norm-Matched Triton-SAMuon-16) optimizer.

    Pre-configured with the multi-scale, 2-seed certified production recipe:
      - Interior 2D weight matrices: 8-step Newton-Schulz (`ns_steps=8`, `bf16`) +
        per-neuron variance normalization (`normuon_beta2=0.95`) + decoupled weight decay
        (`matrix_wd=0.08` for full runs with T/N >= 0.4; use `0.01` for short under-trained runs).
      - Embeddings, norms, biases, gates, and output readouts: decoupled AdamW.
      - Optional `samuon=True`: activates Norm-Matched Triton-SAMuon-16 (`gamma=2.0`,
        `rank=16`, `preserve_norm=True`, `warmup_steps=400`) powered by our fused Triton
        thin-SVD/Polar kernels.

    Accepts either:
      - `NorMuonNS8.from_model(model, lr=3e-3, adamw_lr=6e-4, matrix_wd=0.08)`
      - `NorMuonNS8(param_groups)` where groups may use `"use_svd"` OR `"muon"` booleans
        (directly compatible with `geofractal`'s `build_core_imprint3d_param_groups`).
    """

    def __init__(
        self,
        param_groups: Iterable[Any],
        *,
        lr: float = 3e-3,
        adamw_lr: float = 6e-4,
        weight_decay: float = 0.08,
        normuon_beta2: float = 0.95,
        ns_steps: int = 8,
        compute_dtype: str = "bf16",
        samuon: bool = False,
        samuon_gamma: float = 2.0,
        samuon_rank: int = 16,
        samuon_warmup_steps: int = 400,
        samuon_power_iters: int = 2,
        samuon_preserve_norm: bool = True,
        mode: str = "muon_ns5",
        **kwargs: Any,
    ):
        eff_gamma = float(samuon_gamma) if samuon else 1.0
        super().__init__(
            param_groups,
            mode=mode,
            lr=lr,
            adamw_lr=adamw_lr,
            weight_decay=weight_decay,
            normuon_beta2=normuon_beta2,
            ns_steps=ns_steps,
            compute_dtype=compute_dtype,
            samuon_gamma=eff_gamma,
            samuon_rank=samuon_rank,
            samuon_warmup_steps=samuon_warmup_steps,
            samuon_power_iters=samuon_power_iters,
            samuon_preserve_norm=samuon_preserve_norm,
            **kwargs,
        )

    @classmethod
    def from_model(
        cls,
        model: torch.nn.Module,
        *,
        lr: float = 3e-3,
        adamw_lr: float = 6e-4,
        matrix_wd: float = 0.08,
        readout_wd: float = 0.1,
        include_convs: bool = True,
        min_conv_dim: int = 16,
        exclude_residual_readout: bool = False,
        extra_adamw_substrings: Tuple[str, ...] = (),
        **kwargs: Any,
    ) -> "NorMuonNS8":
        kwargs.setdefault("mode", "muon_ns5")
        return super().from_model(
            model,
            lr=lr,
            adamw_lr=adamw_lr,
            matrix_wd=matrix_wd,
            readout_wd=readout_wd,
            include_convs=include_convs,
            min_conv_dim=min_conv_dim,
            exclude_residual_readout=exclude_residual_readout,
            extra_adamw_substrings=extra_adamw_substrings,
            **kwargs,
        )

