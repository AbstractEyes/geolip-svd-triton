"""
triton_small.py — Python wrappers for register-resident fused Triton thin-SVD forward,
fused thin-SVD backward, and singularity-free Polar backward (N = 2..8).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor

from ._gen_fwd_n2_6 import FWD_KERNELS as _FWD_2_6, HAS_TRITON_FWD as _HAS_FWD_2_6
from ._gen_fwd_n7_8 import FWD_KERNELS as _FWD_7_8, HAS_TRITON_FWD as _HAS_FWD_7_8
from ._gen_bwd_n2_6 import (
    HAS_TRITON_BWD as _HAS_BWD_2_6,
    POLAR_BWD_KERNELS as _POL_BWD_2_6,
    SVD_BWD_KERNELS as _SVD_BWD_2_6,
)
from ._gen_bwd_n7_8 import (
    HAS_TRITON_BWD as _HAS_BWD_7_8,
    POLAR_BWD_KERNELS as _POL_BWD_7_8,
    SVD_BWD_KERNELS as _SVD_BWD_7_8,
)

HAS_TRITON_SMALL = bool(_HAS_FWD_2_6 and _HAS_FWD_7_8 and _HAS_BWD_2_6 and _HAS_BWD_7_8)

FWD_KERNELS = {**_FWD_2_6, **_FWD_7_8}
SVD_BWD_KERNELS = {**_SVD_BWD_2_6, **_SVD_BWD_7_8}
POLAR_BWD_KERNELS = {**_POL_BWD_2_6, **_POL_BWD_7_8}

DEFAULT_SMALL_JACOBI_ITERS = {
    2: 1,
    3: 6,
    4: 6,
    5: 6,
    6: 12,
    7: 14,
    8: 16,
}


def _tl_dtype(compute_dtype: torch.dtype):
    import triton.language as tl

    if compute_dtype == torch.float64:
        return tl.float64
    if compute_dtype == torch.float32:
        return tl.float32
    raise TypeError(f"compute_dtype must be float32 or float64, got {compute_dtype}")


def dtype_tolerances(compute_dtype: torch.dtype) -> Tuple[float, float, float]:
    """Return (rot_eps, s_min, default_rtol) tailored to fp32 vs fp64.

    Setting `default_rtol ~= sqrt(eps_mach)` (1e-7 fp64, 1e-4 fp32) guarantees zero bias
    for distinct singular values while preventing machine-epsilon rounding amplification
    `(eps_mach / rtol^2) * eps_mach ~= eps_mach` at exact singular-value ties `s_i == s_j`.
    """
    if compute_dtype == torch.float64:
        return 1e-30, 1e-15, 1e-7
    return 1e-12, 1e-7, 1e-4


def scale_floor_abs(compute_dtype: torch.dtype) -> float:
    """Absolute underflow guard below which a matrix is treated as identically zero."""
    if compute_dtype == torch.float64:
        return 1e-150
    return 1e-24


def triton_small_svd_fwd(
    A: Tensor,
    compute_dtype: torch.dtype = torch.float64,
    block_m: int = 128,
    jacobi_iters: Optional[int] = None,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Launch register-resident Triton thin-SVD forward for tall A (B, M, N), N in 2..8.

    Supports fp16/bf16/fp32/fp64 input A with fused per-matrix max(|A|) pre-scaling,
    upcast into compute_dtype, and direct store in A.dtype (zero extra tensor copies).
    """
    assert HAS_TRITON_SMALL and A.is_cuda, "Triton small-N forward requires CUDA + Triton."
    assert A.ndim == 3 and A.shape[1] >= A.shape[2], f"Expected tall (B, M, N), got {A.shape}"
    B, M, N = A.shape
    if N not in FWD_KERNELS:
        raise ValueError(f"Register-resident forward supports N=2..8, got N={N}")

    A_c = A.contiguous()
    U = torch.empty((B, M, N), dtype=A.dtype, device=A.device)
    S = torch.empty((B, N), dtype=A.dtype, device=A.device)
    Vh = torch.empty((B, N, N), dtype=A.dtype, device=A.device)

    rot_eps, s_min, _ = dtype_tolerances(compute_dtype)
    iters = DEFAULT_SMALL_JACOBI_ITERS[N] if jacobi_iters is None else int(jacobi_iters)

    FWD_KERNELS[N][(B,)](
        A_c,
        U,
        S,
        Vh,
        U,  # dummy non-null Q_ptr (unused when WRITE_Q=False)
        M,
        iters,
        BLOCK_M=block_m,
        WRITE_USV=True,
        WRITE_Q=False,
        DTYPE=_tl_dtype(compute_dtype),
        EPS=rot_eps,
        S_MIN=s_min,
    )
    return U, S, Vh


def triton_small_polar_fwd(
    A: Tensor,
    compute_dtype: torch.dtype = torch.float64,
    block_m: int = 128,
    jacobi_iters: Optional[int] = None,
    return_usv: bool = False,
):
    """Single-kernel fused Triton Polar factor Q = U V^T for tall A (B, M, N), N in 2..8.

    When `return_usv=False` (inference / optimizer block_svd_polar): skips sorting and skips
    storing U/S/Vh entirely — computes symmetric P = V S^{-1} V^T in registers and writes only Q.
    When `return_usv=True` (PolarFactorFunction autograd): writes Q, U, S, Vh in ONE kernel pass.
    """
    assert HAS_TRITON_SMALL and A.is_cuda, "Triton small-N polar forward requires CUDA + Triton."
    assert A.ndim == 3 and A.shape[1] >= A.shape[2], f"Expected tall (B, M, N), got {A.shape}"
    B, M, N = A.shape
    if N not in FWD_KERNELS:
        raise ValueError(f"Register-resident Polar forward supports N=2..8, got N={N}")

    A_c = A.contiguous()
    Q = torch.empty((B, M, N), dtype=A.dtype, device=A.device)
    rot_eps, s_min, _ = dtype_tolerances(compute_dtype)
    iters = DEFAULT_SMALL_JACOBI_ITERS[N] if jacobi_iters is None else int(jacobi_iters)

    if return_usv:
        U = torch.empty((B, M, N), dtype=A.dtype, device=A.device)
        S = torch.empty((B, N), dtype=A.dtype, device=A.device)
        Vh = torch.empty((B, N, N), dtype=A.dtype, device=A.device)
        FWD_KERNELS[N][(B,)](
            A_c, U, S, Vh, Q,
            M, iters,
            BLOCK_M=block_m,
            WRITE_USV=True,
            WRITE_Q=True,
            DTYPE=_tl_dtype(compute_dtype),
            EPS=rot_eps,
            S_MIN=s_min,
        )
        return Q, U, S, Vh

    FWD_KERNELS[N][(B,)](
        A_c, Q, Q, Q, Q,  # dummy non-null U/S/Vh ptrs (unused when WRITE_USV=False)
        M, iters,
        BLOCK_M=block_m,
        WRITE_USV=False,
        WRITE_Q=True,
        DTYPE=_tl_dtype(compute_dtype),
        EPS=rot_eps,
        S_MIN=s_min,
    )
    return Q


def triton_small_svd_bwd(
    U: Tensor,
    S: Tensor,
    Vh: Tensor,
    dU: Optional[Tensor],
    dS: Optional[Tensor],
    dVh: Optional[Tensor],
    compute_dtype: torch.dtype = torch.float64,
    block_m: int = 128,
    gap_eps: Optional[float] = None,
    num_warps: Optional[int] = None,
    block_m_override: Optional[int] = None,
) -> Tensor:
    """Launch register-resident fused Triton thin-SVD backward for tall (B, M, N), N in 2..8.

    Uses the overflow/underflow-proof factored sum-difference VJP (never squares S).
    Single-warp (`num_warps=1`) launch eliminates all `N^2` cross-warp SMEM reductions & barriers!
    """
    assert HAS_TRITON_SMALL and U.is_cuda, "Triton small-N backward requires CUDA + Triton."
    B, M, N = U.shape
    if N not in SVD_BWD_KERNELS:
        raise ValueError(f"Register-resident SVD backward supports N=2..8, got N={N}")

    U_c = U.contiguous()
    S_c = S.contiguous()
    Vh_c = Vh.contiguous()

    has_du = dU is not None
    has_ds = dS is not None
    has_dvh = dVh is not None
    dU_c = dU.contiguous() if has_du else U_c
    dS_c = dS.contiguous() if has_ds else S_c
    dVh_c = dVh.contiguous() if has_dvh else Vh_c

    dA = torch.empty((B, M, N), dtype=U.dtype, device=U.device)
    _, _, default_rtol = dtype_tolerances(compute_dtype)
    s_abs_min = scale_floor_abs(compute_dtype)
    eff_gap = -1.0 if gap_eps is None else float(gap_eps)
    eff_bm = (
        int(block_m_override)
        if block_m_override is not None
        else (64 if ((M <= 64 and not (N == 4 and M >= 33)) or (compute_dtype == torch.float32 and N < 8 and N != 4)) else block_m)
    )
    eff_nw = int(num_warps) if num_warps is not None else 1
    single_pass = bool(M <= eff_bm and (N <= 4 or (N <= 6 and compute_dtype == torch.float32)))

    SVD_BWD_KERNELS[N][(B,)](
        U_c,
        S_c,
        Vh_c,
        dU_c,
        dS_c,
        dVh_c,
        dA,
        M,
        BLOCK_M=eff_bm,
        HAS_DU=has_du,
        HAS_DS=has_ds,
        HAS_DVH=has_dvh,
        DTYPE=_tl_dtype(compute_dtype),
        GAP_EPS=eff_gap,
        RTOL=default_rtol,
        S_MIN=s_abs_min,
        SINGLE_PASS=single_pass,
        num_warps=eff_nw,
    )
    return dA


def triton_small_polar_bwd(
    U: Tensor,
    S: Tensor,
    Vh: Tensor,
    dQ: Tensor,
    compute_dtype: torch.dtype = torch.float64,
    block_m: int = 128,
    num_warps: Optional[int] = None,
    block_m_override: Optional[int] = None,
) -> Tensor:
    """Launch scale-invariant singularity-free Triton Polar backward (Q = U V^T) for tall (B, M, N), N in 2..8."""
    assert HAS_TRITON_SMALL and U.is_cuda, "Triton small-N Polar backward requires CUDA + Triton."
    B, M, N = U.shape
    if N not in POLAR_BWD_KERNELS:
        raise ValueError(f"Register-resident Polar backward supports N=2..8, got N={N}")

    U_c = U.contiguous()
    S_c = S.contiguous()
    Vh_c = Vh.contiguous()
    dQ_c = dQ.contiguous()
    dA = torch.empty((B, M, N), dtype=U.dtype, device=U.device)

    _, _, default_rtol = dtype_tolerances(compute_dtype)
    s_abs_min = scale_floor_abs(compute_dtype)
    eff_bm = (
        int(block_m_override)
        if block_m_override is not None
        else (64 if ((M <= 64 and not (N == 4 and M >= 33)) or (compute_dtype == torch.float32 and N < 8 and N != 4)) else block_m)
    )
    eff_nw = int(num_warps) if num_warps is not None else 1
    single_pass = bool(M <= eff_bm and (N <= 4 or (N <= 6 and compute_dtype == torch.float32)))
    POLAR_BWD_KERNELS[N][(B,)](
        U_c,
        S_c,
        Vh_c,
        dQ_c,
        dA,
        M,
        BLOCK_M=eff_bm,
        DTYPE=_tl_dtype(compute_dtype),
        RTOL=default_rtol,
        S_MIN=s_abs_min,
        SINGLE_PASS=single_pass,
        num_warps=eff_nw,
    )
    return dA
