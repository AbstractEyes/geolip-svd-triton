"""
dispatch.py — High-level differentiable SVD, Polar factor, Procrustes, and Newton-Schulz
primitives for active GeoLIP training and inference systems.
"""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .autograd import (
    PolarFactorFunction,
    ThinSVDFunction,
    _forward_tall_raw,
    certify_or_repair_svd,
    gram_eigh_polar_raw,
    gram_eigh_svd_raw,
    resolve_compute_dtype,
    torch_svd_safe,
)


def batched_svd(
    A: Tensor,
    method: str = "auto",
    compute_dtype: str | torch.dtype = "fp64",
    bwd_method: str = "auto",
    block_m: int = 128,
    jacobi_iters: Optional[int] = None,
    gap_eps: Optional[float] = None,
    differentiable: bool = True,
    guard: Optional[Tensor] = None,
    repair_bad: bool = False,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Differentiable batched thin SVD for 3D tensor A (B, M, N) (supports M >= N and M < N)."""
    assert A.ndim == 3, f"Expected (B, M, N), got {A.shape}"
    dt = resolve_compute_dtype(compute_dtype)
    if differentiable and torch.is_grad_enabled() and A.requires_grad:
        return ThinSVDFunction.apply(
            A, method, dt, bwd_method, block_m, jacobi_iters, gap_eps, guard, repair_bad
        )

    B, M, N = A.shape
    if M < N:
        A_t = A.transpose(-2, -1).contiguous()
        Ut, S, Vht = _forward_tall_raw(
            A_t,
            method=method,
            compute_dtype=dt,
            block_m=block_m,
            jacobi_iters=jacobi_iters,
        )
        if guard is not None or repair_bad:
            Ut, S, Vht, _ = certify_or_repair_svd(
                A_t, Ut, S, Vht, compute_dtype=dt, guard=guard, repair_bad=repair_bad
            )
        return Vht.transpose(-2, -1), S, Ut.transpose(-2, -1)
    U, S, Vh = _forward_tall_raw(A, method=method, compute_dtype=dt, block_m=block_m, jacobi_iters=jacobi_iters)
    if guard is not None or repair_bad:
        U, S, Vh, _ = certify_or_repair_svd(
            A, U, S, Vh, compute_dtype=dt, guard=guard, repair_bad=repair_bad
        )
    return U, S, Vh


def svd(
    A: Tensor,
    method: str = "auto",
    compute_dtype: str | torch.dtype = "fp64",
    bwd_method: str = "auto",
    block_m: int = 128,
    jacobi_iters: Optional[int] = None,
    gap_eps: Optional[float] = None,
    differentiable: bool = True,
    guard: Optional[Tensor] = None,
    repair_bad: bool = False,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Arbitrary-batch-rank differentiable thin SVD for (*, M, N) tensors."""
    assert A.ndim >= 2, f"Expected >= 2D tensor, got {A.shape}"
    lead = A.shape[:-2]
    M, N = A.shape[-2], A.shape[-1]
    K = min(M, N)
    A3 = A.reshape(-1, M, N)
    U, S, Vh = batched_svd(
        A3,
        method=method,
        compute_dtype=compute_dtype,
        bwd_method=bwd_method,
        block_m=block_m,
        jacobi_iters=jacobi_iters,
        gap_eps=gap_eps,
        differentiable=differentiable,
        guard=guard,
        repair_bad=repair_bad,
    )
    return U.reshape(*lead, M, K), S.reshape(*lead, K), Vh.reshape(*lead, K, N)


def batched_polar(
    A: Tensor,
    method: str = "auto",
    compute_dtype: str | torch.dtype = "fp64",
    bwd_method: str = "auto",
    block_m: int = 128,
    jacobi_iters: Optional[int] = None,
    differentiable: bool = True,
) -> Tensor:
    """Exact differentiable polar factor Q = U V^T for 3D tensor A (B, M, N).

    Uses singularity-free 1/(s_i + s_j) backward so gradients stay finite even at exact
    singular-value degeneracy (s_i == s_j).
    """
    assert A.ndim == 3, f"Expected (B, M, N), got {A.shape}"
    dt = resolve_compute_dtype(compute_dtype)
    if differentiable and torch.is_grad_enabled() and A.requires_grad:
        return PolarFactorFunction.apply(A, method, dt, bwd_method, block_m, jacobi_iters)

    from .hardware import ieee_fp32_matmul
    from .kernels import (
        HAS_TRITON_BLOCK,
        HAS_TRITON_HJACOBI,
        HAS_TRITON_JACOBI16,
        HAS_TRITON_SMALL,
        triton_bjacobi16_polar_fwd,
        triton_bjacobi32_polar_fwd,
        triton_block_jacobi_polar,
        triton_hjacobi4_polar_fwd,
        triton_hjacobi8_polar_fwd,
        triton_hjacobi16_polar_fwd,
        triton_hjacobi32_polar_fwd,
        triton_jacobi16_polar_fwd,
        triton_small_polar_fwd,
    )

    B, M, N = A.shape
    transposed = M < N
    A_work = A.transpose(-2, -1).contiguous() if transposed else A
    n_work = A_work.shape[2]

    if (method == "hjacobi4" or (method == "auto" and n_work == 4)) and A_work.is_cuda and HAS_TRITON_HJACOBI and 2 <= n_work <= 4:
        Q_w = triton_hjacobi4_polar_fwd(A_work, compute_dtype=dt, max_sweeps=jacobi_iters)
        if Q_w is not None:
            return Q_w.transpose(-2, -1).contiguous() if transposed else Q_w

    if (method == "hjacobi8" or (method == "auto" and 4 <= n_work <= 8)) and A_work.is_cuda and HAS_TRITON_HJACOBI and 2 <= n_work <= 8:
        Q_w = triton_hjacobi8_polar_fwd(A_work, compute_dtype=dt, max_sweeps=jacobi_iters)
        if Q_w is not None:
            return Q_w.transpose(-2, -1).contiguous() if transposed else Q_w

    if (
        method == "hjacobi16"
        or (method == "auto" and 9 <= n_work <= 16)
    ) and A_work.is_cuda and HAS_TRITON_HJACOBI and 2 <= n_work <= 16:
        Q_w = triton_hjacobi16_polar_fwd(A_work, compute_dtype=dt, max_sweeps=jacobi_iters)
        if Q_w is not None:
            return Q_w.transpose(-2, -1).contiguous() if transposed else Q_w

    if (
        method == "hjacobi32"
        or (method == "auto" and 17 <= n_work <= 32)
    ) and A_work.is_cuda and HAS_TRITON_HJACOBI and 2 <= n_work <= 32:
        Q_w = triton_hjacobi32_polar_fwd(A_work, compute_dtype=dt, max_sweeps=jacobi_iters)
        if Q_w is not None:
            return Q_w.transpose(-2, -1).contiguous() if transposed else Q_w

    if method == "bjacobi32" and A_work.is_cuda and HAS_TRITON_JACOBI16 and 2 <= n_work <= 32:
        Q_w = triton_bjacobi32_polar_fwd(A_work, compute_dtype=dt, max_sweeps=jacobi_iters)
        if Q_w is not None:
            return Q_w.transpose(-2, -1).contiguous() if transposed else Q_w

    if (method == "bjacobi16" or (method == "auto" and 9 <= n_work <= 16)) and A_work.is_cuda and HAS_TRITON_JACOBI16 and 2 <= n_work <= 16:
        Q_w = triton_bjacobi16_polar_fwd(A_work, compute_dtype=dt, max_sweeps=jacobi_iters)
        if Q_w is not None:
            return Q_w.transpose(-2, -1).contiguous() if transposed else Q_w

    if method == "jacobi16" and A_work.is_cuda and HAS_TRITON_JACOBI16 and 2 <= n_work <= 16:
        Q_w = triton_jacobi16_polar_fwd(A_work, compute_dtype=dt, max_sweeps=jacobi_iters)
        if Q_w is not None:
            return Q_w.transpose(-2, -1).contiguous() if transposed else Q_w

    use_fused_small = (
        A_work.is_cuda
        and HAS_TRITON_SMALL
        and 2 <= n_work <= 8
        and (method == "triton" or (method == "auto" and (dt == torch.float32 or n_work <= 6)))
    )
    if use_fused_small:
        Q_w = triton_small_polar_fwd(
            A_work,
            compute_dtype=dt,
            block_m=block_m,
            jacobi_iters=jacobi_iters,
            return_usv=False,
        )
        return Q_w.transpose(-2, -1).contiguous() if transposed else Q_w

    use_block_polar = (
        A_work.is_cuda
        and HAS_TRITON_BLOCK
        and 9 <= n_work <= 64
        and method in ("block_jacobi", "triton")
    )
    if use_block_polar:
        Q_w = triton_block_jacobi_polar(A_work, compute_dtype=dt, jacobi_iters=jacobi_iters)
        return Q_w.transpose(-2, -1).contiguous() if transposed else Q_w

    use_gram_polar = (
        method in ("gram_eigh", "jacobi16", "bjacobi16", "bjacobi32", "hjacobi8", "hjacobi16", "hjacobi32")
        or (
            method == "auto"
            and A_work.is_cuda
            and n_work >= 9
        )
    )
    if use_gram_polar:
        Q_w = gram_eigh_polar_raw(A_work, compute_dtype=dt)
        return Q_w.transpose(-2, -1).contiguous() if transposed else Q_w

    U, _, Vh = batched_svd(
        A,
        method=method,
        compute_dtype=dt,
        block_m=block_m,
        jacobi_iters=jacobi_iters,
        differentiable=False,
    )
    with torch.amp.autocast("cuda", enabled=False), ieee_fp32_matmul(dt == torch.float32):
        return torch.bmm(U.to(dt), Vh.to(dt)).to(A.dtype)


def polar(
    A: Tensor,
    method: str = "auto",
    compute_dtype: str | torch.dtype = "fp64",
    bwd_method: str = "auto",
    block_m: int = 128,
    jacobi_iters: Optional[int] = None,
    differentiable: bool = True,
) -> Tensor:
    """Arbitrary-batch-rank differentiable exact polar factor Q = U V^T for (*, M, N) tensors."""
    assert A.ndim >= 2, f"Expected >= 2D tensor, got {A.shape}"
    lead = A.shape[:-2]
    M, N = A.shape[-2], A.shape[-1]
    Q = batched_polar(
        A.reshape(-1, M, N),
        method=method,
        compute_dtype=compute_dtype,
        bwd_method=bwd_method,
        block_m=block_m,
        jacobi_iters=jacobi_iters,
        differentiable=differentiable,
    )
    return Q.reshape(*lead, M, N)


def _scale_to_wide_buf(
    X_raw: Tensor,
    dt: torch.dtype,
    *,
    transposed: bool,
    scale_num: float,
    eps: float = 1e-7,
    use_triton_ops: bool = True,
) -> Tuple[Tensor, Optional[Tensor]]:
    """Scale `(B, M, N)` to contiguous wide `(B, m_small, n_large)` in `dt` in ONE pass when CUDA+Triton."""
    from .kernels import HAS_TRITON_POLAR_OPS, triton_scale_cast_wide

    B_sz = X_raw.shape[0]
    norm = torch.linalg.vector_norm(X_raw.reshape(B_sz, -1), dim=-1, dtype=torch.float32)
    if dt == torch.float16:
        nonzero = norm > 1e-30
        safe_norm = torch.where(nonzero, norm, torch.ones_like(norm))
        pre_scale = torch.where(nonzero, float(scale_num) / safe_norm, torch.zeros_like(norm))
    else:
        nonzero = None
        pre_scale = float(scale_num) / norm.clamp_min(eps)

    if use_triton_ops and HAS_TRITON_POLAR_OPS and X_raw.is_cuda:
        X = triton_scale_cast_wide(X_raw, pre_scale, dt, transposed=transposed)
        return X, nonzero

    X_w = X_raw.transpose(1, 2) if transposed else X_raw
    if dt == torch.float16:
        X = (X_w.float() * pre_scale.view(B_sz, 1, 1)).to(torch.float16).contiguous()
    else:
        X = (X_w.to(dt) * pre_scale.to(dt).view(B_sz, 1, 1)).contiguous()
    return X, nonzero


def _finalize_wide_out(
    X_wide: Tensor,
    orig_shape,
    orig_dtype: torch.dtype,
    *,
    transposed: bool,
    target_rms: Optional[float] = None,
    use_triton_ops: bool = True,
) -> Tensor:
    """Single-pass coalesced exit: optional RMS scaling + optional transpose + cast to `orig_dtype`."""
    from .kernels import HAS_TRITON_POLAR_OPS, triton_scale_cast_wide

    B_sz, m_w, n_w = X_wide.shape
    post_scale = None
    if target_rms is not None:
        inv_sqrt_mn = 1.0 / math.sqrt(m_w * n_w)
        cur_rms = (
            torch.linalg.vector_norm(X_wide.reshape(B_sz, -1), dim=-1, dtype=torch.float32) * inv_sqrt_mn
        ).clamp_min(1e-12)
        post_scale = float(target_rms) / cur_rms

    if use_triton_ops and HAS_TRITON_POLAR_OPS and X_wide.is_cuda and (transposed or post_scale is not None):
        out = triton_scale_cast_wide(X_wide, post_scale, orig_dtype, transposed=transposed)
        return out.reshape(orig_shape)

    out = X_wide
    if post_scale is not None:
        out = out.float() * post_scale.view(B_sz, 1, 1)
    if transposed:
        out = out.transpose(1, 2)
    return out.reshape(orig_shape).to(orig_dtype)


def newton_schulz_polar(
    G: Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    compute_dtype: Optional[torch.dtype] = None,
    schatten8_norm: bool = False,
    use_triton_ops: bool = True,
    diag_bmm: bool = True,
    target_rms: Optional[float] = None,
) -> Tensor:
    """Canonical Muon quintic Newton-Schulz orthogonalization baseline (Jordan et al., 2024).

    Supports 2D (M, N) or batched (*, M, N). Returns approximate polar factor matching input dtype.
    Uses zero-allocation `vector_norm(..., dtype=float32)`, fused 1-pass Triton pre-scale & Step-1
    Schatten-8 kernels, `triton_add_diag_inplace + bmm` zero-extra-read updates, ping-pong `out=` buffers,
    and coalesced 1-pass exit transpose/RMS/cast.
    """
    from .kernels import HAS_TRITON_POLAR_OPS, triton_add_diag_inplace, triton_s8_step1_poly

    assert G.ndim >= 2, f"Expected >= 2D tensor, got {G.shape}"
    a, b, c = 3.4445, -4.7750, 2.0315
    orig_shape = G.shape
    orig_dtype = G.dtype
    dt = compute_dtype if compute_dtype is not None else (
        torch.bfloat16 if (G.is_cuda and torch.cuda.is_bf16_supported() and orig_dtype == torch.bfloat16) else torch.float32
    )
    use_ops = bool(use_triton_ops and HAS_TRITON_POLAR_OPS and G.is_cuda)
    X_raw = G.reshape(-1, orig_shape[-2], orig_shape[-1])
    B_sz = X_raw.shape[0]
    transposed = X_raw.shape[1] > X_raw.shape[2]
    m_small = X_raw.shape[2] if transposed else X_raw.shape[1]
    scale_num = (float(m_small) ** 0.25) if (dt == torch.float16 and schatten8_norm and steps >= 1) else 1.0
    X, nonzero = _scale_to_wide_buf(
        X_raw, dt, transposed=transposed, scale_num=scale_num, eps=eps, use_triton_ops=use_ops
    )
    A_buf = torch.empty((B_sz, m_small, m_small), device=X.device, dtype=dt)
    B_buf = torch.empty((B_sz, m_small, m_small), device=X.device, dtype=dt)
    X_buf = torch.empty_like(X)
    if schatten8_norm and steps >= 1:
        torch.bmm(X, X.transpose(1, 2), out=A_buf)
        torch.bmm(A_buf, A_buf, out=B_buf)
        s8 = torch.linalg.vector_norm(B_buf.reshape(B_sz, -1), dim=-1, dtype=torch.float32).clamp_min(1e-28).pow(0.25)
        inv_s8_f = 1.0 / (s8 * 1.01)
        if nonzero is not None:
            inv_s8_f = torch.where(nonzero, inv_s8_f, torch.zeros_like(inv_s8_f))
        if use_ops:
            triton_s8_step1_poly(A_buf, B_buf, inv_s8_f, a, b, c)
            torch.bmm(B_buf, X, out=X_buf)
        else:
            inv_s8 = inv_s8_f.to(dt).view(B_sz, 1, 1)
            inv_s8_2 = (inv_s8_f * inv_s8_f).to(dt).view(B_sz, 1, 1)
            X.mul_(inv_s8)
            A_buf.mul_(b * inv_s8_2)
            B_buf.mul_(inv_s8_2).mul_(c * inv_s8_2).add_(A_buf)
            torch.baddbmm(X, B_buf, X, beta=a, alpha=1.0, out=X_buf)
        X, X_buf = X_buf, X
        rem_steps = steps - 1
    else:
        rem_steps = steps
    for _ in range(rem_steps):
        torch.bmm(X, X.transpose(1, 2), out=A_buf)
        torch.baddbmm(A_buf, A_buf, A_buf, beta=b, alpha=c, out=B_buf)
        if diag_bmm and use_ops:
            triton_add_diag_inplace(B_buf, a)
            torch.bmm(B_buf, X, out=X_buf)
        else:
            torch.baddbmm(X, B_buf, X, beta=a, alpha=1.0, out=X_buf)
        X, X_buf = X_buf, X
    return _finalize_wide_out(
        X, orig_shape, orig_dtype, transposed=transposed, target_rms=target_rms, use_triton_ops=use_ops
    )


def _solve_minimax_quintic(lower: float, upper: float = 1.0) -> Tuple[float, float, float, float]:
    """Exact fp64 Remez equioscillation solver for minimax odd degree-5 poly p(x) ~ 1 on [lower, upper]."""
    xs = np.array([lower, lower + 0.25 * (upper - lower), lower + 0.72 * (upper - lower), upper], dtype=np.float64)
    signs = np.array([-1.0, 1.0, -1.0, 1.0], dtype=np.float64)
    a = b = c = eps = 0.0
    for _ in range(40):
        mat = np.column_stack([xs, xs ** 3, xs ** 5, -signs])
        a, b, c, eps = np.linalg.solve(mat, np.ones(4, dtype=np.float64))
        disc = max((3.0 * b) ** 2 - 20.0 * c * a, 0.0)
        y1 = (-3.0 * b - np.sqrt(disc)) / (10.0 * c)
        y2 = (-3.0 * b + np.sqrt(disc)) / (10.0 * c)
        ys = sorted((float(y1), float(y2)))
        q1 = float(np.sqrt(max(ys[0], lower * lower)))
        q2 = float(np.sqrt(min(ys[1], upper * upper)))
        new_xs = np.array([lower, q1, q2, upper], dtype=np.float64)
        if float(np.max(np.abs(new_xs - xs))) < 1e-14:
            break
        xs = new_xs
    return float(a), float(b), float(c), float(abs(eps))


@lru_cache(maxsize=64)
def polar_express_coeffs(
    steps: int = 5,
    lower_bound: float = 2e-3,
    safety: float = 1.01,
) -> Tuple[Tuple[float, float, float], ...]:
    """Return cached per-step minimax optimal Polar Express (a_k, b_k, c_k) coefficients (Amsel et al., 2025).

    Normalizes every intermediate polynomial output by `(1 + eps) * safety` so singular values stay
    strictly inside `[l_next, 1 / safety]` while solving the next Remez step on `[l_next, 1.0]`.
    This eliminates catastrophic TF32/bf16 overshoot at `s ~ 1.0` even on rectangular weights:
      - `steps=5, lower_bound=2e-3`: `sv_ratio ~ 1.05`, `cos ~ 0.9998` under TF32
      - `steps=6, lower_bound=1e-3`: `sv_ratio ~ 1.003`, `cos = 1.0000` under IEEE fp32 & TF32
    """
    assert steps >= 1, f"steps must be >= 1, got {steps}"
    assert 0.0 < lower_bound < 1.0, f"lower_bound must be in (0, 1), got {lower_bound}"
    assert safety >= 1.0, f"safety must be >= 1.0, got {safety}"
    l_cur, u_cur = float(lower_bound), 1.0
    out = []
    for k in range(steps):
        a, b, c, eps = _solve_minimax_quintic(l_cur, u_cur)
        if k < steps - 1:
            scale = (1.0 + eps) * safety
            out.append((a / scale, b / scale, c / scale))
            l_cur = max((1.0 - eps) / scale, 1e-6)
            u_cur = 1.0
        else:
            out.append((a, b, c))
            l_cur = max(1.0 - eps, 1e-6)
            u_cur = 1.0 + eps
    return tuple(out)


def _polar_express_wide_core(
    X_in: Tensor,
    coeffs: Tuple[Tuple[float, float, float], ...],
    *,
    dt: torch.dtype,
    safety: float,
    schatten8_norm: bool,
    nonzero: Optional[Tensor],
    use_ops: bool,
    diag_bmm: bool,
    preserve_input: bool = False,
    notch_c2: float = 0.0,
    notch_c4: float = 0.0,
) -> Tensor:
    """Core Polar Express loop on already pre-scaled contiguous wide `(B, m_small, n_large)` tensor."""
    from .kernels import triton_add_diag_inplace, triton_s8_step1_poly

    B_sz, m_small, _ = X_in.shape
    A_buf = torch.empty((B_sz, m_small, m_small), device=X_in.device, dtype=dt)
    B_buf = torch.empty((B_sz, m_small, m_small), device=X_in.device, dtype=dt)
    X_buf = torch.empty_like(X_in)
    use_notch = bool(notch_c2 != 0.0 or notch_c4 != 0.0)
    Notch_buf: Optional[Tensor] = None

    if schatten8_norm:
        torch.bmm(X_in, X_in.transpose(1, 2), out=A_buf)
        torch.bmm(A_buf, A_buf, out=B_buf)
        s8 = torch.linalg.vector_norm(B_buf.reshape(B_sz, -1), dim=-1, dtype=torch.float32).clamp_min(1e-28).pow(0.25)
        inv_s8_f = 1.0 / (s8 * safety)
        if nonzero is not None:
            inv_s8_f = torch.where(nonzero, inv_s8_f, torch.zeros_like(inv_s8_f))
        a0, b0, c0 = coeffs[0]
        if use_ops:
            if use_notch:
                Notch_buf = torch.empty_like(A_buf)
            triton_s8_step1_poly(
                A_buf,
                B_buf,
                inv_s8_f,
                a0,
                b0,
                c0,
                notch_out=Notch_buf,
                notch_c2=notch_c2,
                notch_c4=notch_c4,
            )
            torch.bmm(B_buf, X_in, out=X_buf)
            X = X_buf
            X_buf = torch.empty_like(X_in) if preserve_input else X_in
        else:
            if use_notch:
                eye = torch.eye(m_small, device=X_in.device, dtype=torch.float32).unsqueeze(0)
                n_f = eye.expand(B_sz, m_small, m_small).clone()
                inv_s8_2_f = (inv_s8_f * inv_s8_f).view(B_sz, 1, 1)
                if notch_c2 != 0.0:
                    n_f.add_(A_buf.float() * (-float(notch_c2) * inv_s8_2_f))
                if notch_c4 != 0.0:
                    n_f.add_(B_buf.float() * (-float(notch_c4) * (inv_s8_2_f * inv_s8_2_f)))
                Notch_buf = n_f.to(dt)
            inv_s8 = inv_s8_f.to(dt).view(B_sz, 1, 1)
            inv_s8_2 = (inv_s8_f * inv_s8_f).to(dt).view(B_sz, 1, 1)
            if preserve_input:
                X = X_in * inv_s8
            else:
                X = X_in
                X.mul_(inv_s8)
            A_buf.mul_(b0 * inv_s8_2)
            B_buf.mul_(inv_s8_2).mul_(c0 * inv_s8_2).add_(A_buf)
            torch.baddbmm(X, B_buf, X, beta=a0, alpha=1.0, out=X_buf)
            X, X_buf = X_buf, X
        rem_coeffs = coeffs[1:]
    else:
        if use_notch:
            torch.bmm(X_in, X_in.transpose(1, 2), out=A_buf)
            eye = torch.eye(m_small, device=X_in.device, dtype=torch.float32).unsqueeze(0)
            n_f = eye.expand(B_sz, m_small, m_small).clone()
            if notch_c2 != 0.0:
                n_f.add_(A_buf.float(), alpha=-float(notch_c2))
            if notch_c4 != 0.0:
                torch.bmm(A_buf, A_buf, out=B_buf)
                n_f.add_(B_buf.float(), alpha=-float(notch_c4))
            Notch_buf = n_f.to(dt)
        X = X_in.clone() if preserve_input else X_in
        rem_coeffs = coeffs

    for a, b, c in rem_coeffs:
        torch.bmm(X, X.transpose(1, 2), out=A_buf)
        torch.baddbmm(A_buf, A_buf, A_buf, beta=b, alpha=c, out=B_buf)
        if diag_bmm and use_ops:
            triton_add_diag_inplace(B_buf, a)
            torch.bmm(B_buf, X, out=X_buf)
        else:
            torch.baddbmm(X, B_buf, X, beta=a, alpha=1.0, out=X_buf)
        X, X_buf = X_buf, X
    if Notch_buf is not None:
        torch.bmm(Notch_buf, X, out=X_buf)
        X, X_buf = X_buf, X
    return X


def polar_express_polar(
    G: Tensor,
    steps: int = 5,
    lower_bound: float = 2e-3,
    safety: float = 1.01,
    eps: float = 1e-7,
    compute_dtype: Optional[torch.dtype] = None,
    schatten8_norm: bool = True,
    use_triton_ops: bool = True,
    diag_bmm: bool = True,
    target_rms: Optional[float] = None,
    notch_c2: float = 0.0,
    notch_c4: float = 0.0,
) -> Tensor:
    """Minimax optimal Polar Express polynomial polar factor (Amsel et al., 2025).

    Uses fused 1-pass Triton pre-scale + transpose + cast (`triton_scale_cast_wide`), fused
    Step-1 Schatten-8 polynomial builder (`triton_s8_step1_poly`), `triton_add_diag_inplace + bmm`
    zero-extra-read updates, ping-pong `out=` buffers, and coalesced 1-pass exit transpose/RMS/cast.
    Supports scale-invariant 312 TFLOPS `torch.float16` (`m^0.25 / ||X||_F` fp32 pre-scaling:
    10x tighter mantissa accuracy than bf16 across 1e-15..1e+15 with zero overflow/underflow).
    Optional `notch_c2`, `notch_c4` apply a fused zero-ripple top-mode damping filter
    `(I - notch_c2 * G_hat - notch_c4 * G_hat^2) @ Q_polar` built inside Step-1 at zero extra launch.
    """
    from .kernels import HAS_TRITON_POLAR_OPS

    assert G.ndim >= 2, f"Expected >= 2D tensor, got {G.shape}"
    coeffs = polar_express_coeffs(steps=steps, lower_bound=lower_bound, safety=safety)
    orig_shape = G.shape
    orig_dtype = G.dtype
    dt = compute_dtype if compute_dtype is not None else (
        torch.bfloat16 if (G.is_cuda and torch.cuda.is_bf16_supported() and orig_dtype == torch.bfloat16) else torch.float32
    )
    use_ops = bool(use_triton_ops and HAS_TRITON_POLAR_OPS and G.is_cuda)
    X_raw = G.reshape(-1, orig_shape[-2], orig_shape[-1])
    transposed = X_raw.shape[1] > X_raw.shape[2]
    m_small = X_raw.shape[2] if transposed else X_raw.shape[1]
    scale_num = (
        (float(m_small) ** 0.25 if schatten8_norm else (1.0 / float(safety)))
        if dt == torch.float16
        else (1.0 if schatten8_norm else (1.0 / float(safety)))
    )
    X, nonzero = _scale_to_wide_buf(
        X_raw, dt, transposed=transposed, scale_num=scale_num, eps=eps, use_triton_ops=use_ops
    )
    X = _polar_express_wide_core(
        X,
        coeffs,
        dt=dt,
        safety=safety,
        schatten8_norm=schatten8_norm,
        nonzero=nonzero,
        use_ops=use_ops,
        diag_bmm=diag_bmm,
        preserve_input=False,
        notch_c2=float(notch_c2),
        notch_c4=float(notch_c4),
    )
    return _finalize_wide_out(
        X, orig_shape, orig_dtype, transposed=transposed, target_rms=target_rms, use_triton_ops=use_ops
    )


@lru_cache(maxsize=128)
def spectral_express_coeffs(
    spectral_gamma: float = -0.10,
    poly_lo: float = 1e-3,
    floor: float = 1e-3,
    poly_deg: int = 8,
) -> Tuple[float, ...]:
    """Cached Lawson-minimax Chebyshev coefficients for f(s) = max(s, floor)^spectral_gamma on [poly_lo, 1.0].

    Supports:
      - `poly_deg=2`:  0 extra GEMMs beyond Schatten-4 `H^2` (`0.9995-0.9998` cos for `gamma in [-0.10, -0.05]`)
      - `poly_deg=4`:  2 tiny `m x m` GEMMs, 0 final `baddbmm` (`0.9997-0.9999` cos!)
      - `poly_deg=8`:  3 tiny `m x m` GEMMs
      - `poly_deg=12`: 5 tiny `m x m` GEMMs (high-precision `kappa >= 1000`)
    """
    deg = int(poly_deg)
    assert deg in (2, 4, 8, 12), f"poly_deg must be 2, 4, 8, or 12, got {deg}"
    grid = np.unique(
        np.concatenate([
            np.geomspace(poly_lo, 1.0, 2500),
            np.linspace(poly_lo, 1.0, 2000),
        ])
    )
    target = np.maximum(grid, floor) ** float(spectral_gamma)
    u = 2.0 * (grid - poly_lo) / (1.0 - poly_lo) - 1.0
    V = np.polynomial.chebyshev.chebvander(u, deg)
    w = np.ones_like(grid) / np.maximum(np.abs(target), 1e-6)
    c = np.zeros(deg + 1, dtype=np.float64)
    for _ in range(35):
        sw = np.sqrt(w)
        c, *_ = np.linalg.lstsq(V * sw[:, None], target * sw, rcond=None)
        err = np.abs(V @ c - target) / np.maximum(np.abs(target), 1e-6)
        w = w * np.maximum(err, 1e-9) ** 0.5
        w /= w.mean()
    return tuple(float(v) for v in c)


def spectral_express_polar(
    G: Tensor,
    spectral_gamma: float = -0.10,
    steps: int = 6,
    lower_bound: float = 2e-3,
    poly_lo: float = 1e-3,
    poly_deg: int = 8,
    gamma_blend: float = 1.0,
    safety: float = 1.01,
    compute_dtype: Optional[torch.dtype] = None,
    schatten8_norm: bool = True,
    use_triton_cheb: bool = True,
    cheb_dtype: Optional[torch.dtype] = None,
    absorb_final_step: bool | str = False,
    exact_h: bool = False,
    use_triton_ops: bool = True,
    diag_bmm: bool = True,
    target_rms: Optional[float] = None,
) -> Tensor:
    """Pure Tensor-Core inverse-spectral whitening U diag(S^gamma) V^T with ZERO eigh/cuSOLVER calls.

    1. Computes Polar factor Q ~= U V^T via single-pass wide-layout Schatten-8 Polar Express in
       `compute_dtype` (scale-invariant `fp16` for 312 TFLOPS + 10-bit TF32-class precision, `bf16`,
       or `fp32/TF32`) with fused Triton pre-scale, Step-1 Schatten-8, and `diag_bmm` kernels.
    2. Evaluates the small (m x m) Hermitian factor H = 0.5*(Q X^T + X Q^T) and Lawson-minimax
       Chebyshev polynomial p(H_n) ~= S^gamma (`poly_deg in {2, 4, 8, 12}`) in fp32/fp64 or
       scale-invariant `cheb_dtype=torch.float16` (skipping redundant H-norm when H is pre-scaled fp16).
    3. When `absorb_final_step=True` (or `"auto"` on rectangular matrices `max(M,N) > 1.2*min(M,N)` with
       `steps >= 2`), algebraically absorbs `W = p(H)` into the final Polar Express step
       (`M = W @ (a_l*I + B_l); D = M @ X`), eliminating one rectangular GEMM and double-reading `W`!
    4. Fuses optional RMS scaling + coalesced 32x32 exit transpose + cast into 1 Triton pass.
    """
    from .kernels import (
        HAS_TRITON_CHEB,
        HAS_TRITON_POLAR_OPS,
        triton_add_diag_inplace,
        triton_cheb2_eval,
        triton_cheb4_eval,
        triton_cheb12_eval,
        triton_cheb8_eval,
        triton_s8_step1_poly,
    )

    assert G.ndim >= 2, f"Expected >= 2D tensor, got {G.shape}"
    orig_shape = G.shape
    orig_dtype = G.dtype
    M_in, N_in = orig_shape[-2], orig_shape[-1]

    dt = compute_dtype if compute_dtype is not None else (
        torch.bfloat16 if (G.is_cuda and torch.cuda.is_bf16_supported() and orig_dtype == torch.bfloat16) else torch.float32
    )
    use_ops = bool(use_triton_ops and HAS_TRITON_POLAR_OPS and G.is_cuda)
    poly_dt = torch.float64 if dt == torch.float64 else torch.float32
    triton_cheb_dt = torch.float32 if cheb_dtype is None else cheb_dtype
    blend = float(gamma_blend)
    skip_poly = abs(float(spectral_gamma)) < 1e-9 or blend <= 1e-4
    use_absorb = (
        (max(M_in, N_in) > int(1.2 * min(M_in, N_in)))
        if absorb_final_step == "auto"
        else bool(absorb_final_step)
    )
    h_is_prescaled_fp16 = bool(dt == torch.float16 and triton_cheb_dt == torch.float16 and schatten8_norm)

    def _eval_cheb_poly(H_raw: Tensor, coeffs: Tuple[float, ...], B_sz: int, n_dim: int) -> Tensor:
        deg_i = int(poly_deg)
        if use_triton_cheb and HAS_TRITON_CHEB and H_raw.is_cuda and deg_i in (2, 4, 8, 12) and poly_dt == torch.float32:
            cheb_fn = {2: triton_cheb2_eval, 4: triton_cheb4_eval, 8: triton_cheb8_eval, 12: triton_cheb12_eval}[deg_i]
            return cheb_fn(
                H_raw,
                coeffs,
                poly_lo=float(poly_lo),
                safety=float(safety),
                out_dtype=dt,
                cheb_dtype=triton_cheb_dt,
                prescaled_fp16=h_is_prescaled_fp16,
            )
        H = H_raw.to(poly_dt)
        H = 0.5 * (H + H.transpose(1, 2))
        H2 = torch.bmm(H, H)
        s4 = torch.linalg.vector_norm(H2.reshape(B_sz, -1), dim=-1, dtype=torch.float32).clamp_min(1e-24).sqrt() * float(safety)
        inv_s4 = (1.0 / s4).to(poly_dt).view(B_sz, 1, 1)
        Hn = H * inv_s4
        Hn2 = H2 * (inv_s4 * inv_s4)

        eye = torch.eye(n_dim, device=G.device, dtype=poly_dt).unsqueeze(0)
        alpha = 2.0 / (1.0 - float(poly_lo))
        beta = -(1.0 + float(poly_lo)) / (1.0 - float(poly_lo))
        U = alpha * Hn + beta * eye
        U2 = (alpha * alpha) * Hn2 + (2.0 * alpha * beta) * Hn + (beta * beta) * eye
        T2 = 2.0 * U2 - eye
        if deg_i == 2:
            c0, c1, c2 = coeffs
            P = c0 * eye + c1 * U + c2 * T2
            return P.to(dt)
        T3 = 2.0 * torch.bmm(U, T2) - U
        T4 = 2.0 * torch.bmm(T2, T2) - eye
        if deg_i == 4:
            c0, c1, c2, c3, c4 = coeffs
            P = c0 * eye + c1 * U + c2 * T2 + c3 * T3 + c4 * T4
            return P.to(dt)
        if deg_i == 8:
            c0, c1, c2, c3, c4, c5, c6, c7, c8 = coeffs
            B_high = c5 * U + c6 * T2 + c7 * T3 + c8 * T4
            P = (
                (c0 - c8) * eye
                + (c1 - c7) * U
                + (c2 - c6) * T2
                + (c3 - c5) * T3
                + c4 * T4
            )
            P.baddbmm_(T4, B_high, beta=1.0, alpha=2.0)
        else:
            c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12 = coeffs
            T8 = 2.0 * torch.bmm(T4, T4) - eye
            B8 = c9 * U + c10 * T2 + c11 * T3 + c12 * T4
            d5, d6, d7, d8 = c5 - c11, c6 - c10, c7 - c9, c8
            B4 = d5 * U + d6 * T2 + d7 * T3 + d8 * T4
            P = (
                (c0 - d8) * eye
                + (c1 - d7) * U
                + (c2 - d6) * T2
                + (c3 - d5) * T3
                + (c4 - c12) * T4
            )
            P.baddbmm_(T4, B4, beta=1.0, alpha=2.0)
            P.baddbmm_(T8, B8, beta=1.0, alpha=2.0)
        return P.to(dt)

    # Single-pass wide-layout pre-scale shared by BOTH absorbed and standard paths (ZERO double norm!)
    X_raw = G.reshape(-1, M_in, N_in)
    B_sz = X_raw.shape[0]
    wide_trans = M_in > N_in
    m_small = N_in if wide_trans else M_in
    scale_num = (
        (float(m_small) ** 0.25 if schatten8_norm else (1.0 / float(safety)))
        if dt == torch.float16
        else (1.0 if schatten8_norm else (1.0 / float(safety)))
    )
    X0_n, nonzero = _scale_to_wide_buf(
        X_raw, dt, transposed=wide_trans, scale_num=scale_num, eps=1e-7, use_triton_ops=use_ops
    )
    pe_coeffs = polar_express_coeffs(steps=steps, lower_bound=lower_bound, safety=safety)

    if skip_poly:
        out = _polar_express_wide_core(
            X0_n,
            pe_coeffs,
            dt=dt,
            safety=safety,
            schatten8_norm=schatten8_norm,
            nonzero=nonzero,
            use_ops=use_ops,
            diag_bmm=diag_bmm,
            preserve_input=False,
        )
        return _finalize_wide_out(
            out, orig_shape, orig_dtype, transposed=wide_trans, target_rms=target_rms, use_triton_ops=use_ops
        )

    raw_coeffs = spectral_express_coeffs(
        spectral_gamma=float(spectral_gamma),
        poly_lo=float(poly_lo),
        floor=float(poly_lo),
        poly_deg=int(poly_deg),
    )
    if abs(blend - 1.0) > 1e-9:
        coeffs = ((1.0 - blend) + blend * raw_coeffs[0],) + tuple(blend * c for c in raw_coeffs[1:])
    else:
        coeffs = raw_coeffs

    if use_absorb and steps >= 2:
        A_buf = torch.empty((B_sz, m_small, m_small), device=G.device, dtype=dt)
        B_buf = torch.empty((B_sz, m_small, m_small), device=G.device, dtype=dt)
        X = torch.empty_like(X0_n)
        X_buf = torch.empty_like(X0_n)

        if schatten8_norm:
            torch.bmm(X0_n, X0_n.transpose(1, 2), out=A_buf)
            torch.bmm(A_buf, A_buf, out=B_buf)
            s8 = torch.linalg.vector_norm(B_buf.reshape(B_sz, -1), dim=-1, dtype=torch.float32).clamp_min(1e-28).pow(0.25)
            inv_s8_f = 1.0 / (s8 * safety)
            if nonzero is not None:
                inv_s8_f = torch.where(nonzero, inv_s8_f, torch.zeros_like(inv_s8_f))
            a0, b0, c0 = pe_coeffs[0]
            if use_ops:
                triton_s8_step1_poly(A_buf, B_buf, inv_s8_f, a0, b0, c0)
                torch.bmm(B_buf, X0_n, out=X)
            else:
                inv_s8 = inv_s8_f.to(dt).view(B_sz, 1, 1)
                inv_s8_2 = (inv_s8_f * inv_s8_f).to(dt).view(B_sz, 1, 1)
                torch.mul(X0_n, inv_s8, out=X)
                A_buf.mul_(b0 * inv_s8_2)
                B_buf.mul_(inv_s8_2).mul_(c0 * inv_s8_2).add_(A_buf)
                torch.baddbmm(X, B_buf, X, beta=a0, alpha=1.0, out=X_buf)
                X, X_buf = X_buf, X
            mid_coeffs = pe_coeffs[1:-1]
        else:
            X.copy_(X0_n)
            mid_coeffs = pe_coeffs[:-1]

        for a, b, c in mid_coeffs:
            torch.bmm(X, X.transpose(1, 2), out=A_buf)
            torch.baddbmm(A_buf, A_buf, A_buf, beta=b, alpha=c, out=B_buf)
            if diag_bmm and use_ops:
                triton_add_diag_inplace(B_buf, a)
                torch.bmm(B_buf, X, out=X_buf)
            else:
                torch.baddbmm(X, B_buf, X, beta=a, alpha=1.0, out=X_buf)
            X, X_buf = X_buf, X

        # Final PE step's A_l, B_l + H_raw = X_{steps-1} @ X0_n^T
        a_l, b_l, c_l = pe_coeffs[-1]
        torch.bmm(X, X.transpose(1, 2), out=A_buf)
        torch.baddbmm(A_buf, A_buf, A_buf, beta=b_l, alpha=c_l, out=B_buf)
        torch.bmm(X, X0_n.transpose(1, 2), out=A_buf)
        if exact_h:
            H_ref = torch.baddbmm(A_buf, B_buf, A_buf, beta=a_l, alpha=1.0)
            W_dt = _eval_cheb_poly(H_ref, coeffs, B_sz, m_small)
        else:
            W_dt = _eval_cheb_poly(A_buf, coeffs, B_sz, m_small)

        # Absorb W into final PE step: M_final = W @ (a_l*I + B_l); D = M_final @ X
        if diag_bmm and use_ops:
            triton_add_diag_inplace(B_buf, a_l)
            torch.bmm(W_dt, B_buf, out=A_buf)
        else:
            torch.baddbmm(W_dt, W_dt, B_buf, beta=a_l, alpha=1.0, out=A_buf)
        torch.bmm(A_buf, X, out=X_buf)
        return _finalize_wide_out(
            X_buf, orig_shape, orig_dtype, transposed=wide_trans, target_rms=target_rms, use_triton_ops=use_ops
        )

    # Standard wide-layout path (ZERO double normalization, ZERO extra transpose!)
    Q_w = _polar_express_wide_core(
        X0_n,
        pe_coeffs,
        dt=dt,
        safety=safety,
        schatten8_norm=schatten8_norm,
        nonzero=nonzero,
        use_ops=use_ops,
        diag_bmm=diag_bmm,
        preserve_input=True,
    )
    H_raw = torch.bmm(Q_w, X0_n.transpose(1, 2))
    P_dt = _eval_cheb_poly(H_raw, coeffs, B_sz, m_small)
    out = torch.bmm(P_dt, Q_w)
    return _finalize_wide_out(
        out, orig_shape, orig_dtype, transposed=wide_trans, target_rms=target_rms, use_triton_ops=use_ops
    )


@lru_cache(maxsize=128)
def spectral_rational_coeffs(
    spectral_gamma: float = -0.10,
    num_poles: int = 6,
    lower_bound: float = 1e-6,
) -> Tuple[float, Tuple[float, ...], Tuple[float, ...]]:
    """Cached Lawson-minimax rational approximation to lam^{-(1 - gamma)/2} on [lower_bound, 1.0].

    Fits f(lam) = c0 + sum_{k=1}^m w_k / (lam + t_k) with strictly positive SPD shifts t_k > 0.
    For m=6 poles on [1e-6, 1.0] (kappa=1000), max relative error is ~1.08% at gamma=-0.10.
    """
    alpha = 0.5 * (1.0 - float(spectral_gamma))
    assert 0.0 < alpha < 1.0, f"spectral_gamma must lie in (-1, 1), got {spectral_gamma}"
    poles = np.geomspace(lower_bound * 0.5, 4.0, int(num_poles))
    grid = np.unique(
        np.concatenate([
            np.geomspace(lower_bound, 1.0, 2500),
            np.linspace(lower_bound, 1.0, 1000),
        ])
    )
    target = grid ** (-alpha)
    A = np.column_stack([np.ones_like(grid)] + [1.0 / (grid + t) for t in poles])
    w = np.ones_like(grid) / target
    c = np.zeros(int(num_poles) + 1, dtype=np.float64)
    for _ in range(40):
        sw = np.sqrt(w)
        c, *_ = np.linalg.lstsq(A * sw[:, None], target * sw, rcond=None)
        err = np.abs(A @ c - target) / target
        w = w * np.maximum(err, 1e-12) ** 0.5
        w /= w.mean()
    return float(c[0]), tuple(float(v) for v in c[1:]), tuple(float(t) for t in poles)


def spectral_rational_polar(
    G: Tensor,
    spectral_gamma: float = -0.10,
    num_poles: int = 6,
    lower_bound: float = 1e-6,
    safety: float = 1.01,
    compute_dtype: Optional[torch.dtype] = None,
) -> Tensor:
    """Direct batched shifted-Cholesky rational operator U diag(S^gamma) V^T = X (X^T X)^{-(1-gamma)/2}.

    Executes ALL m SPD shifts in ONE batched `torch.linalg.cholesky_ex` + ONE `torch.cholesky_solve`
    against I_N (no `eigh`, no `Polar Express`, works for any gamma in (-1, 1) across kappa=1000).
    Uses IEEE fp32 matmul on the single Gram product X_n^T X_n so tiny eigenvalues near lower_bound
    are never perturbed by 10-bit TF32 truncation before shifted Cholesky.
    """
    from .hardware import ieee_fp32_matmul

    assert G.ndim >= 2, f"Expected >= 2D tensor, got {G.shape}"
    orig_shape = G.shape
    orig_dtype = G.dtype
    M_in, N_in = orig_shape[-2], orig_shape[-1]
    X3 = G.reshape(-1, M_in, N_in)
    transposed = M_in < N_in
    if transposed:
        X3 = X3.transpose(1, 2).contiguous()
    B, M, N = X3.shape

    dt = torch.float64 if (compute_dtype == torch.float64 or orig_dtype == torch.float64) else torch.float32
    c0, ws, poles = spectral_rational_coeffs(
        spectral_gamma=float(spectral_gamma),
        num_poles=int(num_poles),
        lower_bound=float(lower_bound),
    )
    m = len(poles)

    with torch.amp.autocast("cuda", enabled=False), ieee_fp32_matmul(dt == torch.float32):
        X_c = X3.to(dt)
        frob = X_c.flatten(1).norm(dim=-1).clamp_min(1e-12).view(B, 1, 1)
        X_n = X_c / frob
        Gram = torch.bmm(X_n.transpose(1, 2), X_n)
        Gram = 0.5 * (Gram + Gram.transpose(1, 2))
        G2 = torch.bmm(Gram, Gram)
        lam_ub = G2.flatten(1).norm(dim=-1).clamp_min(1e-24).sqrt().view(B, 1, 1) * float(safety)
        Gn = Gram / lam_ub

        eye = torch.eye(N, device=G.device, dtype=dt)
        poles_t = torch.tensor(poles, device=G.device, dtype=dt).view(m, 1, 1, 1)
        ws_t = torch.tensor(ws, device=G.device, dtype=dt).view(m, 1, 1, 1)

        G_stack = (Gn.unsqueeze(0) + poles_t * eye.view(1, 1, N, N)).reshape(m * B, N, N)
        L, info = torch.linalg.cholesky_ex(G_stack)
        if bool((info != 0).any().item()):
            # Ultra-rare numerical jitter guard on tiny/rank-deficient inputs
            G_stack = G_stack + (1e-6 * eye).unsqueeze(0)
            L = torch.linalg.cholesky(G_stack)
        eye_rhs = eye.unsqueeze(0).expand(m * B, N, N).contiguous()
        Z = torch.cholesky_solve(eye_rhs, L).view(m, B, N, N)
        P = c0 * eye.unsqueeze(0) + (ws_t * Z).sum(dim=0)
        out = torch.bmm(X_n, P)

    if transposed:
        out = out.transpose(1, 2).contiguous()
    return out.reshape(orig_shape).to(orig_dtype)


def newton_schulz_invsqrt(G: Tensor, iters: int = 10, eps: float = 1e-6) -> Tensor:
    """Batched inverse square root G^{-1/2} for symmetric PSD matrices via coupled Newton-Schulz."""
    d = G.shape[-1]
    orig_dtype = G.dtype
    with torch.amp.autocast("cuda", enabled=False):
        Gc = G.double() if orig_dtype == torch.float64 else G.float()
        I = torch.eye(d, device=G.device, dtype=Gc.dtype).expand_as(Gc)
        Gc = Gc + eps * I
        tr = Gc.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-12)
        scale = tr.unsqueeze(-1).unsqueeze(-1)
        Y = Gc / scale
        Z = I.clone()
        for _ in range(iters):
            T = 0.5 * (3.0 * I - Z @ Y)
            Y = Y @ T
            Z = T @ Z
        out = Z / scale.sqrt()
    return out.to(orig_dtype)


def batched_procrustes(
    source: Tensor,
    target: Tensor,
    whiten: bool = False,
    force_proper_rotation: bool = False,
    compute_dtype: str | torch.dtype = "fp64",
    method: str = "auto",
    schulz_iters: int = 10,
) -> Tuple[Tensor, Dict[str, Any]]:
    """Exact fp64-default orthogonal Procrustes alignment with optional SO(d) determinant guard.

    Fits R = argmin_R ||X R - Y||_F on centered (optionally whitened) pairs using thin SVD.
    Never evaluates fit-set scores as generalization claims; returns explicit R and diagnostics.
    """
    from .hardware import ieee_fp32_matmul

    unbatched = source.ndim == 2
    if unbatched:
        source = source.unsqueeze(0)
        target = target.unsqueeze(0)

    B, n_samples, D = source.shape
    dt = resolve_compute_dtype(compute_dtype)
    orig_dtype = source.dtype

    with torch.amp.autocast("cuda", enabled=False), ieee_fp32_matmul(dt == torch.float32):
        src_c = source.to(dt)
        tgt_c = target.to(dt)
        src_mean = src_c.mean(dim=1, keepdim=True)
        tgt_mean = tgt_c.mean(dim=1, keepdim=True)
        sc = src_c - src_mean
        tc = tgt_c - tgt_mean

        if whiten:
            denom = max(n_samples - 1, 1)
            src_cov = torch.bmm(sc.transpose(1, 2), sc) / denom
            tgt_cov = torch.bmm(tc.transpose(1, 2), tc) / denom
            src_W = newton_schulz_invsqrt(src_cov, iters=schulz_iters)
            tgt_W = newton_schulz_invsqrt(tgt_cov, iters=schulz_iters)
            tgt_W_inv = torch.linalg.pinv(tgt_W)
            s_w = F.normalize(torch.bmm(sc, src_W), dim=-1)
            t_w = F.normalize(torch.bmm(tc, tgt_W), dim=-1)
        else:
            src_W = tgt_W = tgt_W_inv = None
            s_w, t_w = sc, tc

        C = torch.bmm(s_w.transpose(1, 2), t_w)
        U, S, Vh = batched_svd(C, method=method, compute_dtype=dt, differentiable=False)

        if force_proper_rotation:
            # Flip last column of U where det(U Vh) < 0 so det(R) = +1 (SO(D))
            det = torch.linalg.det(torch.bmm(U, Vh))
            sign = torch.where(det < 0, -1.0, 1.0).to(dt)
            U = U.clone()
            U[:, :, -1] = U[:, :, -1] * sign.unsqueeze(-1)

        R = torch.bmm(U, Vh)
        aligned_w = torch.bmm(s_w, R)
        if whiten and tgt_W_inv is not None:
            aligned = torch.bmm(aligned_w, tgt_W_inv) + tgt_mean
        else:
            aligned = aligned_w + tgt_mean

        orth_err = (
            torch.bmm(R.transpose(1, 2), R) - torch.eye(D, device=R.device, dtype=dt).unsqueeze(0)
        ).abs().amax().item()

    info: Dict[str, Any] = {
        "rotation": R.squeeze(0) if unbatched else R,
        "singular_values": S.squeeze(0) if unbatched else S,
        "orth_max_err": orth_err,
        "src_mean": src_mean.squeeze(0) if unbatched else src_mean,
        "tgt_mean": tgt_mean.squeeze(0) if unbatched else tgt_mean,
        "src_W": (src_W.squeeze(0) if unbatched else src_W) if src_W is not None else None,
        "tgt_W_inv": (tgt_W_inv.squeeze(0) if unbatched else tgt_W_inv) if tgt_W_inv is not None else None,
    }
    out = aligned.squeeze(0) if unbatched else aligned
    return out.to(orig_dtype), info


__all__ = [
    "batched_svd",
    "svd",
    "batched_polar",
    "polar",
    "newton_schulz_polar",
    "newton_schulz_invsqrt",
    "batched_procrustes",
    "gram_eigh_svd_raw",
    "torch_svd_safe",
]
