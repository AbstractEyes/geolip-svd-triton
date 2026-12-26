"""
autograd.py — Exact differentiable thin-SVD and singularity-free Polar factor autograd
functions backed by fused Triton kernels (forward + backward) with analytic PyTorch
fallbacks for arbitrary N and CPU verification.

Mathematical formulas (tall A = U diag(S) V^T, shape (B, M, N), M >= N):
  1. Thin-SVD backward (Giles 2008 / Townsend 2016 / Ionescu et al. 2015):
       C_U = U^T dU,  C_V = V^T dV
       F_ij = (s_j^2 - s_i^2) / ((s_j^2 - s_i^2)^2 + gap_eps^2)   (i != j; F_ii = 0)
       K = diag(dS) + (F * (C_U - C_U^T)) diag(S) + diag(S) (F * (C_V - C_V^T))
       dA = U (K - C_U diag(S^{-1})) V^T + dU diag(S^{-1}) V^T

  2. Polar factor Q = U V^T backward (singularity-free!):
       B = U^T dQ V
       K_pol[i, j] = (B_ij - B_ji) / max(s_i + s_j, s_min)        (0 on diagonal)
       dA = U (K_pol - B diag(S^{-1})) V^T + dQ (V diag(S^{-1}) V^T)
     Because (s_j - s_i) / (s_j^2 - s_i^2) = 1 / (s_i + s_j), the spectral-gap
     singularity cancels identically — zero NaNs even when s_i == s_j!

Wide matrices (M < N) are handled transparently via A^T = V diag(S) U^T in both
forward and backward.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor

from .hardware import ieee_fp32_matmul
from .kernels import (
    HAS_TRITON_BLOCK,
    HAS_TRITON_HESTENES,
    HAS_TRITON_MEDIUM_BWD,
    HAS_TRITON_SMALL,
    dtype_tolerances,
    qr_hestenes_svd,
    triton_block_jacobi_svd,
    triton_hestenes_svd,
    triton_medium_polar_bwd,
    triton_medium_svd_bwd,
    triton_small_polar_bwd,
    triton_small_polar_fwd,
    triton_small_svd_bwd,
    triton_small_svd_fwd,
)


def resolve_compute_dtype(compute_dtype: str | torch.dtype) -> torch.dtype:
    if isinstance(compute_dtype, torch.dtype):
        if compute_dtype not in (torch.float32, torch.float64):
            raise ValueError(f"compute_dtype must be fp32 or fp64, got {compute_dtype}")
        return compute_dtype
    mapping = {
        "fp64": torch.float64,
        "float64": torch.float64,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if compute_dtype not in mapping:
        raise ValueError(f"Unknown compute_dtype {compute_dtype!r}; expected 'fp64' or 'fp32'")
    return mapping[compute_dtype]


def torch_svd_safe(A: Tensor, compute_dtype: torch.dtype = torch.float64) -> Tuple[Tensor, Tensor, Tensor]:
    """Fixed torch.linalg.svd fallback supporting fp16/bf16/fp32/fp64 cleanly (no recursion bug!)."""
    orig_dtype = A.dtype
    with torch.amp.autocast("cuda", enabled=False):
        U, S, Vh = torch.linalg.svd(A.to(compute_dtype), full_matrices=False)
    return U.to(orig_dtype), S.to(orig_dtype), Vh.to(orig_dtype)


def gram_eigh_svd_raw(A: Tensor, compute_dtype: torch.dtype = torch.float64) -> Tuple[Tensor, Tensor, Tensor]:
    """Thin SVD via Gram matrix G = A^T A + torch.linalg.eigh (tall A: B, M, N)."""
    orig_dtype = A.dtype
    _, s_min, _ = dtype_tolerances(compute_dtype)
    with torch.amp.autocast("cuda", enabled=False), ieee_fp32_matmul(compute_dtype == torch.float32):
        A_c = A.to(compute_dtype)
        G = torch.bmm(A_c.transpose(1, 2), A_c)
        evals, V = torch.linalg.eigh(G)
        evals = evals.flip(-1)
        V = V.flip(-1)
        S = torch.sqrt(evals.clamp_min(0.0))
        inv_s = torch.where(S > s_min, 1.0 / S.clamp_min(s_min), torch.zeros_like(S))
        U = torch.bmm(A_c, V) * inv_s.unsqueeze(1)
        Vh = V.transpose(-2, -1).contiguous()
    return U.to(orig_dtype), S.to(orig_dtype), Vh.to(orig_dtype)


def gram_eigh_polar_raw(A: Tensor, compute_dtype: torch.dtype = torch.float64) -> Tensor:
    """Sort-free, U-free Polar factor Q = A (V S^{-1} V^T) via Gram matrix G = A^T A + eigh."""
    orig_dtype = A.dtype
    _, s_min, _ = dtype_tolerances(compute_dtype)
    with torch.amp.autocast("cuda", enabled=False), ieee_fp32_matmul(compute_dtype == torch.float32):
        A_c = A.to(compute_dtype)
        G = torch.bmm(A_c.transpose(1, 2), A_c)
        evals, V = torch.linalg.eigh(G)
        S = torch.sqrt(evals.clamp_min(0.0))
        inv_s = torch.where(S > s_min, 1.0 / S.clamp_min(s_min), torch.zeros_like(S))
        P = torch.bmm(V * inv_s.unsqueeze(1), V.transpose(-2, -1))
        Q = torch.bmm(A_c, P)
    return Q.to(orig_dtype)


def _forward_tall_raw(
    A: Tensor,
    method: str,
    compute_dtype: torch.dtype,
    block_m: int,
    jacobi_iters: Optional[int],
) -> Tuple[Tensor, Tensor, Tensor]:
    """Compute thin SVD of tall A (B, M, N) with M >= N without building an autograd graph."""
    B, M, N = A.shape
    if method == "torch":
        return torch_svd_safe(A, compute_dtype=compute_dtype)
    if method == "gram_eigh":
        return gram_eigh_svd_raw(A, compute_dtype=compute_dtype)
    if method == "hestenes":
        return triton_hestenes_svd(A, compute_dtype=compute_dtype, jacobi_iters=jacobi_iters, block_m=block_m)
    if method == "qr_hestenes":
        return qr_hestenes_svd(A, compute_dtype=compute_dtype, jacobi_iters=jacobi_iters)
    if method == "block_jacobi":
        return triton_block_jacobi_svd(A, compute_dtype=compute_dtype, jacobi_iters=jacobi_iters)
    if method == "triton":
        if 2 <= N <= 8 and HAS_TRITON_SMALL and A.is_cuda:
            return triton_small_svd_fwd(A, compute_dtype=compute_dtype, block_m=block_m, jacobi_iters=jacobi_iters)
        if 9 <= N <= 64 and HAS_TRITON_BLOCK and A.is_cuda:
            return triton_block_jacobi_svd(A, compute_dtype=compute_dtype, jacobi_iters=jacobi_iters)
        raise ValueError(
            f"method='triton' requires CUDA + Triton and N in 2..64 (got N={N}, cuda={A.is_cuda}, "
            f"triton_small={HAS_TRITON_SMALL}, triton_block={HAS_TRITON_BLOCK})"
        )
    if method != "auto":
        raise ValueError(
            f"Unknown method {method!r}; expected one of "
            "'auto', 'triton', 'block_jacobi', 'hestenes', 'qr_hestenes', 'gram_eigh', 'torch'"
        )

    # Empirically optimal A100-40GB dispatch ladder (measured in SVD003 across N=2..64):
    #   fp32 CUDA: 2..8 -> triton_small (472-2331x), 9..16 -> block_jacobi (251-303x), >=17 -> gram_eigh (261-322x)
    #   fp64 CUDA: 2..6 -> triton_small (511-2239x), 7..8 -> hestenes (363x, kappa-safe), 9..12 -> block_jacobi (335x), >=13 -> gram_eigh (295-377x)
    if A.is_cuda:
        if compute_dtype == torch.float32:
            if 2 <= N <= 8 and HAS_TRITON_SMALL:
                return triton_small_svd_fwd(A, compute_dtype=compute_dtype, block_m=block_m, jacobi_iters=jacobi_iters)
            if 9 <= N <= 16 and HAS_TRITON_BLOCK:
                return triton_block_jacobi_svd(A, compute_dtype=compute_dtype, jacobi_iters=jacobi_iters)
            if N >= 2:
                return gram_eigh_svd_raw(A, compute_dtype=compute_dtype)
        else:
            if 2 <= N <= 6 and HAS_TRITON_SMALL:
                return triton_small_svd_fwd(A, compute_dtype=compute_dtype, block_m=block_m, jacobi_iters=jacobi_iters)
            if 7 <= N <= 8 and HAS_TRITON_HESTENES:
                return triton_hestenes_svd(A, compute_dtype=compute_dtype, jacobi_iters=jacobi_iters, block_m=block_m)
            if 9 <= N <= 12 and HAS_TRITON_BLOCK:
                return triton_block_jacobi_svd(A, compute_dtype=compute_dtype, jacobi_iters=jacobi_iters)
            if N >= 2:
                return gram_eigh_svd_raw(A, compute_dtype=compute_dtype)
    return torch_svd_safe(A, compute_dtype=compute_dtype)


def svd_backward_pytorch(
    U: Tensor,
    S: Tensor,
    Vh: Tensor,
    dU: Optional[Tensor],
    dS: Optional[Tensor],
    dVh: Optional[Tensor],
    compute_dtype: torch.dtype = torch.float64,
    gap_eps: Optional[float] = None,
) -> Tensor:
    """Exact analytic thin-SVD backward in PyTorch (works for any N, CPU & CUDA, fp32 & fp64)."""
    orig_dtype = U.dtype
    B, M, N = U.shape
    _, s_min, default_gap = dtype_tolerances(compute_dtype)
    eff_gap = default_gap if gap_eps is None else float(gap_eps)

    with torch.amp.autocast("cuda", enabled=False), ieee_fp32_matmul(compute_dtype == torch.float32):
        U_c = U.to(compute_dtype)
        S_c = S.to(compute_dtype)
        V_c = Vh.to(compute_dtype).transpose(-2, -1)  # (B, N, N)
        inv_s = torch.where(S_c > s_min, 1.0 / S_c.clamp_min(s_min), torch.zeros_like(S_c))

        # Skew-symmetric Lorentzian spectral-gap matrix F_ij = (s_j^2 - s_i^2) / ((s_j^2 - s_i^2)^2 + gap_eps^2)
        s2 = S_c * S_c
        diff = s2.unsqueeze(-2) - s2.unsqueeze(-1)  # (B, N, N): entry (i, j) = s_j^2 - s_i^2
        if eff_gap > 0.0:
            F_mat = diff / (diff * diff + eff_gap * eff_gap)
        else:
            F_mat = torch.where(diff.abs() > s_min * s_min, 1.0 / torch.where(diff != 0, diff, torch.ones_like(diff)), torch.zeros_like(diff))
        F_mat.diagonal(dim1=-2, dim2=-1).zero_()

        K = torch.zeros((B, N, N), dtype=compute_dtype, device=U.device)
        if dS is not None:
            K.diagonal(dim1=-2, dim2=-1).add_(dS.to(compute_dtype))

        C_U = None
        dU_c = None
        if dU is not None:
            dU_c = dU.to(compute_dtype)
            C_U = torch.bmm(U_c.transpose(-2, -1), dU_c)
            M_U = F_mat * (C_U - C_U.transpose(-2, -1))
            K = K + M_U * S_c.unsqueeze(-2)  # right-multiply by diag(S)

        if dVh is not None:
            dV_c = dVh.to(compute_dtype).transpose(-2, -1)
            C_V = torch.bmm(V_c.transpose(-2, -1), dV_c)
            M_V = F_mat * (C_V - C_V.transpose(-2, -1))
            K = K + S_c.unsqueeze(-1) * M_V  # left-multiply by diag(S)

        Vt_c = V_c.transpose(-2, -1)
        if C_U is not None and dU_c is not None:
            M_eff = K - C_U * inv_s.unsqueeze(-2)
            W = torch.bmm(M_eff, Vt_c)
            Z = inv_s.unsqueeze(-1) * Vt_c
            dA = torch.bmm(U_c, W) + torch.bmm(dU_c, Z)
        else:
            W = torch.bmm(K, Vt_c)
            dA = torch.bmm(U_c, W)

    return dA.to(orig_dtype)


def polar_backward_pytorch(
    U: Tensor,
    S: Tensor,
    Vh: Tensor,
    dQ: Tensor,
    compute_dtype: torch.dtype = torch.float64,
) -> Tensor:
    """Exact singularity-free backward for Polar factor Q = U V^T (tall A: B, M, N)."""
    orig_dtype = U.dtype
    _, s_min, _ = dtype_tolerances(compute_dtype)

    with torch.amp.autocast("cuda", enabled=False), ieee_fp32_matmul(compute_dtype == torch.float32):
        U_c = U.to(compute_dtype)
        S_c = S.to(compute_dtype)
        Vt_c = Vh.to(compute_dtype)
        V_c = Vt_c.transpose(-2, -1)
        dQ_c = dQ.to(compute_dtype)

        inv_s = torch.where(S_c > s_min, 1.0 / S_c.clamp_min(s_min), torch.zeros_like(S_c))

        # P = U^T dQ, B = P V = U^T dQ V
        P = torch.bmm(U_c.transpose(-2, -1), dQ_c)
        B_mat = torch.bmm(P, V_c)

        # K_pol[i, j] = (B_ij - B_ji) / max(s_i + s_j, s_min) — 0 on diagonal, NO singularity at s_i == s_j!
        s_sum = (S_c.unsqueeze(-1) + S_c.unsqueeze(-2)).clamp_min(s_min)
        K_pol = (B_mat - B_mat.transpose(-2, -1)) / s_sum

        M_pol = K_pol - B_mat * inv_s.unsqueeze(-2)
        W_pol = torch.bmm(M_pol, Vt_c)
        Z_pol = torch.bmm(V_c * inv_s.unsqueeze(-2), Vt_c)  # V diag(S^{-1}) V^T

        dA = torch.bmm(U_c, W_pol) + torch.bmm(dQ_c, Z_pol)

    return dA.to(orig_dtype)


def _backward_tall_dispatch(
    U: Tensor,
    S: Tensor,
    Vh: Tensor,
    dU: Optional[Tensor],
    dS: Optional[Tensor],
    dVh: Optional[Tensor],
    compute_dtype: torch.dtype,
    bwd_method: str,
    block_m: int,
    gap_eps: Optional[float],
) -> Tensor:
    N = U.shape[2]
    # Empirically optimal backward dispatch (measured on A100 in Task 19):
    #   - fp64 N=6..64: single-kernel DMMA tiled `triton_medium_svd_bwd` hits 0.080ms at N=16 (3.8x faster than scalar N=8!)
    #   - fp32 N=8..64: single-kernel IEEE tiled `triton_medium_svd_bwd` hits 0.080-0.093ms (1.5x faster than scalar N=8!)
    #   - fp32 N=2..7, fp64 N=2..5: register-resident scalar `triton_small_svd_bwd` is fastest.
    use_medium_svd = HAS_TRITON_MEDIUM_BWD and (
        (compute_dtype == torch.float64 and 6 <= N <= 64)
        or (compute_dtype == torch.float32 and 8 <= N <= 64)
    )
    if bwd_method == "triton":
        if use_medium_svd and U.is_cuda:
            return triton_medium_svd_bwd(
                U, S, Vh, dU, dS, dVh,
                compute_dtype=compute_dtype, block_m=min(block_m, 64), gap_eps=gap_eps,
            )
        if 2 <= N <= 8 and HAS_TRITON_SMALL and U.is_cuda:
            return triton_small_svd_bwd(
                U, S, Vh, dU, dS, dVh,
                compute_dtype=compute_dtype, block_m=block_m, gap_eps=gap_eps,
            )
        raise ValueError(f"bwd_method='triton' requires CUDA + Triton and N in 2..64 (got N={N})")
    if bwd_method == "auto" and U.is_cuda:
        if use_medium_svd:
            return triton_medium_svd_bwd(
                U, S, Vh, dU, dS, dVh,
                compute_dtype=compute_dtype, block_m=min(block_m, 64), gap_eps=gap_eps,
            )
        if 2 <= N <= 8 and HAS_TRITON_SMALL:
            return triton_small_svd_bwd(
                U, S, Vh, dU, dS, dVh,
                compute_dtype=compute_dtype, block_m=block_m, gap_eps=gap_eps,
            )
    return svd_backward_pytorch(U, S, Vh, dU, dS, dVh, compute_dtype=compute_dtype, gap_eps=gap_eps)


class ThinSVDFunction(torch.autograd.Function):
    """Differentiable batched thin SVD supporting tall/wide shapes, Triton fwd/bwd, and fp64/fp32."""

    @staticmethod
    def forward(
        ctx,
        A: Tensor,
        method: str = "auto",
        compute_dtype: torch.dtype = torch.float64,
        bwd_method: str = "auto",
        block_m: int = 128,
        jacobi_iters: Optional[int] = None,
        gap_eps: Optional[float] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        assert A.ndim == 3, f"Expected 3D (B, M, N), got {A.shape}"
        B, M, N = A.shape
        transposed = M < N
        A_work = A.transpose(-2, -1).contiguous() if transposed else A

        U_w, S_w, Vh_w = _forward_tall_raw(
            A_work,
            method=method,
            compute_dtype=compute_dtype,
            block_m=block_m,
            jacobi_iters=jacobi_iters,
        )

        ctx.save_for_backward(U_w, S_w, Vh_w)
        ctx.transposed = transposed
        ctx.compute_dtype = compute_dtype
        ctx.bwd_method = bwd_method
        ctx.block_m = block_m
        ctx.gap_eps = gap_eps

        if transposed:
            # A^T = U_w S_w Vh_w  =>  A = (Vh_w^T) S_w (U_w^T)
            return Vh_w.transpose(-2, -1), S_w, U_w.transpose(-2, -1)
        return U_w, S_w, Vh_w

    @staticmethod
    def backward(ctx, dU: Optional[Tensor], dS: Optional[Tensor], dVh: Optional[Tensor]):
        U_w, S_w, Vh_w = ctx.saved_tensors
        if ctx.transposed:
            # Output was (U = Vh_w^T, S = S_w, Vh = U_w^T)
            # So d(U_w) = dVh^T, d(Vh_w) = dU^T
            dU_w = dVh.transpose(-2, -1).contiguous() if dVh is not None else None
            dVh_w = dU.transpose(-2, -1).contiguous() if dU is not None else None
        else:
            dU_w = dU
            dVh_w = dVh

        if dU_w is None and dS is None and dVh_w is None:
            dA = torch.zeros(
                (U_w.shape[0], U_w.shape[2], U_w.shape[1]) if ctx.transposed else U_w.shape,
                dtype=U_w.dtype,
                device=U_w.device,
            )
            return dA, None, None, None, None, None, None

        dA_w = _backward_tall_dispatch(
            U_w, S_w, Vh_w, dU_w, dS, dVh_w,
            compute_dtype=ctx.compute_dtype,
            bwd_method=ctx.bwd_method,
            block_m=ctx.block_m,
            gap_eps=ctx.gap_eps,
        )
        dA = dA_w.transpose(-2, -1).contiguous() if ctx.transposed else dA_w
        return dA, None, None, None, None, None, None


class PolarFactorFunction(torch.autograd.Function):
    """Differentiable exact Polar factor Q = U V^T with singularity-free 1/(s_i + s_j) backward.

    For M >= N: Q^T Q = I_N (orthonormal columns).
    For M < N:  Q Q^T = I_M (orthonormal rows).
    """

    @staticmethod
    def forward(
        ctx,
        A: Tensor,
        method: str = "auto",
        compute_dtype: torch.dtype = torch.float64,
        bwd_method: str = "auto",
        block_m: int = 128,
        jacobi_iters: Optional[int] = None,
    ) -> Tensor:
        assert A.ndim == 3, f"Expected 3D (B, M, N), got {A.shape}"
        B, M, N = A.shape
        transposed = M < N
        A_work = A.transpose(-2, -1).contiguous() if transposed else A
        n_work = A_work.shape[2]

        use_fused_small = (
            A_work.is_cuda
            and HAS_TRITON_SMALL
            and 2 <= n_work <= 8
            and (method == "triton" or (method == "auto" and (compute_dtype == torch.float32 or n_work <= 6)))
        )
        if use_fused_small:
            Q_w, U_w, S_w, Vh_w = triton_small_polar_fwd(
                A_work,
                compute_dtype=compute_dtype,
                block_m=block_m,
                jacobi_iters=jacobi_iters,
                return_usv=True,
            )
        else:
            U_w, S_w, Vh_w = _forward_tall_raw(
                A_work,
                method=method,
                compute_dtype=compute_dtype,
                block_m=block_m,
                jacobi_iters=jacobi_iters,
            )
            with torch.amp.autocast("cuda", enabled=False), ieee_fp32_matmul(compute_dtype == torch.float32):
                Q_w = torch.bmm(U_w.to(compute_dtype), Vh_w.to(compute_dtype)).to(A.dtype)

        ctx.save_for_backward(U_w, S_w, Vh_w)
        ctx.transposed = transposed
        ctx.compute_dtype = compute_dtype
        ctx.bwd_method = bwd_method
        ctx.block_m = block_m

        return Q_w.transpose(-2, -1).contiguous() if transposed else Q_w

    @staticmethod
    def backward(ctx, dQ: Tensor):
        U_w, S_w, Vh_w = ctx.saved_tensors
        dQ_w = dQ.transpose(-2, -1).contiguous() if ctx.transposed else dQ
        N = U_w.shape[2]

        use_medium_pol = HAS_TRITON_MEDIUM_BWD and (
            (ctx.compute_dtype == torch.float64 and 7 <= N <= 64)
            or (ctx.compute_dtype == torch.float32 and 9 <= N <= 64)
        )
        if ctx.bwd_method == "triton":
            if use_medium_pol and U_w.is_cuda:
                dA_w = triton_medium_polar_bwd(
                    U_w, S_w, Vh_w, dQ_w,
                    compute_dtype=ctx.compute_dtype,
                    block_m=min(ctx.block_m, 64),
                )
            elif 2 <= N <= 8 and HAS_TRITON_SMALL and U_w.is_cuda:
                dA_w = triton_small_polar_bwd(
                    U_w, S_w, Vh_w, dQ_w,
                    compute_dtype=ctx.compute_dtype,
                    block_m=ctx.block_m,
                )
            else:
                raise ValueError(f"bwd_method='triton' requires CUDA + Triton and N in 2..64 (got N={N})")
        elif ctx.bwd_method == "auto" and U_w.is_cuda:
            if use_medium_pol:
                dA_w = triton_medium_polar_bwd(
                    U_w, S_w, Vh_w, dQ_w,
                    compute_dtype=ctx.compute_dtype,
                    block_m=min(ctx.block_m, 64),
                )
            elif 2 <= N <= 8 and HAS_TRITON_SMALL:
                dA_w = triton_small_polar_bwd(
                    U_w, S_w, Vh_w, dQ_w,
                    compute_dtype=ctx.compute_dtype,
                    block_m=ctx.block_m,
                )
            else:
                dA_w = polar_backward_pytorch(U_w, S_w, Vh_w, dQ_w, compute_dtype=ctx.compute_dtype)
        else:
            dA_w = polar_backward_pytorch(U_w, S_w, Vh_w, dQ_w, compute_dtype=ctx.compute_dtype)

        dA = dA_w.transpose(-2, -1).contiguous() if ctx.transposed else dA_w
        return dA, None, None, None, None, None
