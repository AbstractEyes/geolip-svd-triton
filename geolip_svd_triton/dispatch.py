"""
dispatch.py — High-level differentiable SVD, Polar factor, Procrustes, and Newton-Schulz
primitives for active GeoLIP training and inference systems.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from .autograd import (
    PolarFactorFunction,
    ThinSVDFunction,
    _forward_tall_raw,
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
) -> Tuple[Tensor, Tensor, Tensor]:
    """Differentiable batched thin SVD for 3D tensor A (B, M, N) (supports M >= N and M < N)."""
    assert A.ndim == 3, f"Expected (B, M, N), got {A.shape}"
    dt = resolve_compute_dtype(compute_dtype)
    if differentiable and torch.is_grad_enabled() and A.requires_grad:
        return ThinSVDFunction.apply(A, method, dt, bwd_method, block_m, jacobi_iters, gap_eps)

    B, M, N = A.shape
    if M < N:
        Ut, S, Vht = _forward_tall_raw(
            A.transpose(-2, -1).contiguous(),
            method=method,
            compute_dtype=dt,
            block_m=block_m,
            jacobi_iters=jacobi_iters,
        )
        return Vht.transpose(-2, -1), S, Ut.transpose(-2, -1)
    return _forward_tall_raw(A, method=method, compute_dtype=dt, block_m=block_m, jacobi_iters=jacobi_iters)


def svd(
    A: Tensor,
    method: str = "auto",
    compute_dtype: str | torch.dtype = "fp64",
    bwd_method: str = "auto",
    block_m: int = 128,
    jacobi_iters: Optional[int] = None,
    gap_eps: Optional[float] = None,
    differentiable: bool = True,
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
    from .kernels import HAS_TRITON_SMALL, triton_small_polar_fwd

    B, M, N = A.shape
    transposed = M < N
    A_work = A.transpose(-2, -1).contiguous() if transposed else A
    n_work = A_work.shape[2]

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


def newton_schulz_polar(
    G: Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    compute_dtype: Optional[torch.dtype] = None,
) -> Tensor:
    """Canonical Muon quintic Newton-Schulz orthogonalization baseline (Jordan et al., 2024).

    Supports 2D (M, N) or batched (*, M, N). Returns approximate polar factor matching input dtype.
    """
    assert G.ndim >= 2, f"Expected >= 2D tensor, got {G.shape}"
    a, b, c = 3.4445, -4.7750, 2.0315
    orig_dtype = G.dtype
    dt = compute_dtype if compute_dtype is not None else (
        torch.bfloat16 if (G.is_cuda and torch.cuda.is_bf16_supported() and orig_dtype == torch.bfloat16) else torch.float32
    )
    X = G.to(dt)
    transposed = X.shape[-2] > X.shape[-1]
    if transposed:
        X = X.transpose(-2, -1)
    norm = X.flatten(-2).norm(dim=-1).unsqueeze(-1).unsqueeze(-1).clamp_min(eps)
    X = X / norm
    for _ in range(steps):
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.transpose(-2, -1)
    return X.to(orig_dtype)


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
