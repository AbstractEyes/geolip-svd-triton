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
    HAS_TRITON_GRAM_FWD,
    HAS_TRITON_HESTENES,
    HAS_TRITON_HJACOBI,
    HAS_TRITON_JACOBI16,
    HAS_TRITON_MEDIUM_BWD,
    HAS_TRITON_SMALL,
    dtype_tolerances,
    qr_hestenes_svd,
    triton_bjacobi16_polar_fwd,
    triton_bjacobi16_svd_fwd,
    triton_bjacobi32_polar_fwd,
    triton_bjacobi32_svd_fwd,
    triton_block_jacobi_svd,
    triton_gram_eigh_polar_fwd,
    triton_gram_eigh_svd_fwd,
    triton_hestenes_svd,
    triton_hjacobi4_polar_fwd,
    triton_hjacobi4_svd_fwd,
    triton_hjacobi8_polar_fwd,
    triton_hjacobi8_svd_fwd,
    triton_hjacobi16_polar_fwd,
    triton_hjacobi16_svd_fwd,
    triton_hjacobi32_polar_fwd,
    triton_hjacobi32_svd_fwd,
    triton_jacobi16_polar_fwd,
    triton_jacobi16_svd_fwd,
    triton_medium_polar_bwd,
    triton_medium_svd_bwd,
    triton_small_polar_bwd,
    triton_small_polar_fwd,
    triton_small_svd_bwd,
    triton_small_svd_fwd,
)
from .kernels.triton_small import scale_floor_abs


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


def gram_eigh_svd_raw(
    A: Tensor,
    compute_dtype: torch.dtype = torch.float64,
    *,
    use_triton: bool = True,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Thin SVD via per-matrix max(|A|) pre-scaled Gram matrix G = A_n^T A_n + torch.linalg.eigh (tall A: B, M, N)."""
    if use_triton and HAS_TRITON_GRAM_FWD and A.is_cuda:
        res = triton_gram_eigh_svd_fwd(A, compute_dtype=compute_dtype)
        if res is not None:
            return res
    orig_dtype = A.dtype
    _, s_min, _ = dtype_tolerances(compute_dtype)
    with torch.amp.autocast("cuda", enabled=False), ieee_fp32_matmul(compute_dtype == torch.float32):
        A_c = A.to(compute_dtype)
        scale = A_c.abs().amax(dim=(1, 2), keepdim=True)
        nonzero = scale > 0.0
        safe_scale = torch.where(nonzero, scale, torch.ones_like(scale))
        A_n = A_c / safe_scale
        G = torch.bmm(A_n.transpose(1, 2), A_n)
        evals, V = torch.linalg.eigh(G)
        evals = evals.flip(-1)
        V = V.flip(-1)
        S_n = torch.sqrt(evals.clamp_min(0.0))
        s_n_max = S_n.amax(dim=-1, keepdim=True)
        s_floor = torch.maximum(s_min * s_n_max, torch.full_like(s_n_max, s_min))
        inv_sn = torch.where((S_n > s_floor) & nonzero.squeeze(-1), 1.0 / S_n.clamp_min(s_min), torch.zeros_like(S_n))
        U = torch.bmm(A_n, V) * inv_sn.unsqueeze(1)
        Vh = V.transpose(-2, -1).contiguous()
        S = S_n * scale.squeeze(-1)
    return U.to(orig_dtype), S.to(orig_dtype), Vh.to(orig_dtype)


def gram_eigh_polar_raw(
    A: Tensor,
    compute_dtype: torch.dtype = torch.float64,
    *,
    use_triton: bool = True,
) -> Tensor:
    """Sort-free, U-free Polar factor Q = A_n (V S_n^{-1} V^T) via pre-scaled Gram matrix G = A_n^T A_n + eigh."""
    if use_triton and HAS_TRITON_GRAM_FWD and A.is_cuda:
        res = triton_gram_eigh_polar_fwd(A, compute_dtype=compute_dtype)
        if res is not None:
            return res
    orig_dtype = A.dtype
    _, s_min, _ = dtype_tolerances(compute_dtype)
    with torch.amp.autocast("cuda", enabled=False), ieee_fp32_matmul(compute_dtype == torch.float32):
        A_c = A.to(compute_dtype)
        scale = A_c.abs().amax(dim=(1, 2), keepdim=True)
        nonzero = scale > 0.0
        safe_scale = torch.where(nonzero, scale, torch.ones_like(scale))
        A_n = A_c / safe_scale
        G = torch.bmm(A_n.transpose(1, 2), A_n)
        evals, V = torch.linalg.eigh(G)
        S_n = torch.sqrt(evals.clamp_min(0.0))
        s_n_max = S_n.amax(dim=-1, keepdim=True)
        s_floor = torch.maximum(s_min * s_n_max, torch.full_like(s_n_max, s_min))
        inv_sn = torch.where((S_n > s_floor) & nonzero.squeeze(-1), 1.0 / S_n.clamp_min(s_min), torch.zeros_like(S_n))
        P = torch.bmm(V * inv_sn.unsqueeze(1), V.transpose(-2, -1))
        Q = torch.bmm(A_n, P)
    return Q.to(orig_dtype)


def certify_or_repair_svd(
    A: Tensor,
    U: Tensor,
    S: Tensor,
    Vh: Tensor,
    *,
    compute_dtype: torch.dtype = torch.float64,
    guard: Optional[Tensor] = None,
    repair_bad: bool = False,
    orth_tol: Optional[float] = None,
    cond_ratio: Optional[float] = None,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Verify U^T U ~= I, conditioning, and finiteness; optionally latch a CUDA-Graph guard or selectively repair bad rows.

    - `guard` (0-D bool tensor on A.device): updated in-place via `guard.logical_or_(bad.any())`
      with ZERO host synchronization (CUDA Graph safe).
    - `repair_bad=True`: in eager mode, runs `torch.linalg.svd` ONLY on flagged rows `A[bad]`.
    Returns `(U, S, Vh, bad_mask)`.
    """
    B, M, N = A.shape
    eff_orth = (1e-11 if compute_dtype == torch.float64 else 5e-5) if orth_tol is None else float(orth_tol)
    eff_cond = (1e-6 if compute_dtype == torch.float64 else 1e-2) if cond_ratio is None else float(cond_ratio)
    with torch.amp.autocast("cuda", enabled=False), ieee_fp32_matmul(compute_dtype == torch.float32):
        U_c = U.to(compute_dtype)
        S_c = S.to(compute_dtype)
        Vh_c = Vh.to(compute_dtype)
        finite = (
            torch.isfinite(S_c).all(dim=-1)
            & torch.isfinite(U_c).all(dim=(1, 2))
            & torch.isfinite(Vh_c).all(dim=(1, 2))
        )
        eye = torch.eye(N, device=A.device, dtype=compute_dtype).unsqueeze(0)
        utu_err = (torch.bmm(U_c.transpose(1, 2), U_c) - eye).abs().amax(dim=(1, 2))
        s_max = S_c.amax(dim=-1)
        s_min_val = S_c.amin(dim=-1)
        nonzero = A.abs().amax(dim=(1, 2)) > 0.0
        bad_orth = nonzero & (utu_err > eff_orth)
        bad_cond = nonzero & (s_max > 0.0) & (s_min_val <= eff_cond * s_max)
        bad = (~finite) | bad_orth | bad_cond

        if guard is not None:
            guard.logical_or_(bad.any())

        if repair_bad and bool(bad.any().item()):
            idx = torch.nonzero(bad, as_tuple=False).squeeze(-1)
            U_rep, S_rep, Vh_rep = torch_svd_safe(A.index_select(0, idx), compute_dtype=compute_dtype)
            U = U.clone()
            S = S.clone()
            Vh = Vh.clone()
            U.index_copy_(0, idx, U_rep)
            S.index_copy_(0, idx, S_rep)
            Vh.index_copy_(0, idx, Vh_rep)
    return U, S, Vh, bad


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
    if method == "hjacobi4":
        res = triton_hjacobi4_svd_fwd(A, compute_dtype=compute_dtype, max_sweeps=jacobi_iters)
        if res is not None:
            return res
        return gram_eigh_svd_raw(A, compute_dtype=compute_dtype)
    if method == "hjacobi8":
        res = triton_hjacobi8_svd_fwd(A, compute_dtype=compute_dtype, max_sweeps=jacobi_iters)
        if res is not None:
            return res
        return gram_eigh_svd_raw(A, compute_dtype=compute_dtype)
    if method == "hjacobi16":
        res = triton_hjacobi16_svd_fwd(A, compute_dtype=compute_dtype, max_sweeps=jacobi_iters)
        if res is not None:
            return res
        return gram_eigh_svd_raw(A, compute_dtype=compute_dtype)
    if method == "hjacobi32":
        res = triton_hjacobi32_svd_fwd(A, compute_dtype=compute_dtype, max_sweeps=jacobi_iters)
        if res is not None:
            return res
        return gram_eigh_svd_raw(A, compute_dtype=compute_dtype)
    if method == "bjacobi32":
        res = triton_bjacobi32_svd_fwd(A, compute_dtype=compute_dtype, max_sweeps=jacobi_iters)
        if res is not None:
            return res
        return gram_eigh_svd_raw(A, compute_dtype=compute_dtype)
    if method == "bjacobi16":
        res = triton_bjacobi16_svd_fwd(A, compute_dtype=compute_dtype, max_sweeps=jacobi_iters)
        if res is not None:
            return res
        return gram_eigh_svd_raw(A, compute_dtype=compute_dtype)
    if method == "jacobi16":
        res = triton_jacobi16_svd_fwd(A, compute_dtype=compute_dtype, max_sweeps=jacobi_iters)
        if res is not None:
            return res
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
            "'auto', 'triton', 'hjacobi4', 'hjacobi8', 'hjacobi16', 'hjacobi32', 'bjacobi16', 'bjacobi32', 'jacobi16', "
            "'block_jacobi', 'hestenes', 'qr_hestenes', 'gram_eigh', 'torch'"
        )

    # Empirically optimal A100-40GB dispatch ladder:
    #   fp32 CUDA:
    #     2..3   -> triton_small (exact closed-form / 3-pair)
    #     4      -> hjacobi4 (native 4x4 3-round Hypercube Jacobi, single-pass for M<=64, ZERO cuSOLVER!)
    #     5..8   -> hjacobi8 (ZERO cuSOLVER!)
    #     9..16  -> hjacobi16 (nw=2 for B<=1024, nw=1 for B>1024; beats bjacobi16 at all B!)
    #     17..32 -> hjacobi32 (nw=2, 0-div rsqrt Givens + inv_scale, ZERO cuSOLVER!)
    #     >=33   -> triton_gram_fwd + eigh
    #   fp64 CUDA:
    #     2..3   -> triton_small
    #     4      -> hjacobi4 (native 4x4 3-round Hypercube Jacobi, single-pass for M<=64, ZERO cuSOLVER!)
    #     5..8   -> hjacobi8 (ZERO cuSOLVER!)
    #     9..16  -> hjacobi16 (beats bjacobi16 at all B in fp64 after Wave 27 1-div Givens!)
    #     >=17   -> hjacobi32 (during CUDAGraph capture) / triton_gram_fwd + eigh
    if A.is_cuda:
        if compute_dtype == torch.float32:
            if 2 <= N <= 3 and HAS_TRITON_SMALL:
                return triton_small_svd_fwd(A, compute_dtype=compute_dtype, block_m=block_m, jacobi_iters=jacobi_iters)
            if N == 4 and HAS_TRITON_HJACOBI:
                res = triton_hjacobi4_svd_fwd(A, compute_dtype=compute_dtype, max_sweeps=jacobi_iters)
                if res is not None:
                    return res
            if 4 <= N <= 8 and HAS_TRITON_HJACOBI:
                res = triton_hjacobi8_svd_fwd(A, compute_dtype=compute_dtype, max_sweeps=jacobi_iters)
                if res is not None:
                    return res
            if 2 <= N <= 8 and HAS_TRITON_SMALL:
                return triton_small_svd_fwd(A, compute_dtype=compute_dtype, block_m=block_m, jacobi_iters=jacobi_iters)
            if 9 <= N <= 16:
                if HAS_TRITON_HJACOBI:
                    res = triton_hjacobi16_svd_fwd(A, compute_dtype=compute_dtype, max_sweeps=jacobi_iters)
                    if res is not None:
                        return res
                if HAS_TRITON_JACOBI16:
                    res = triton_bjacobi16_svd_fwd(A, compute_dtype=compute_dtype, max_sweeps=jacobi_iters)
                    if res is not None:
                        return res
            if 17 <= N <= 32 and HAS_TRITON_HJACOBI:
                res = triton_hjacobi32_svd_fwd(A, compute_dtype=compute_dtype, max_sweeps=jacobi_iters)
                if res is not None:
                    return res
            if N >= 2:
                return gram_eigh_svd_raw(A, compute_dtype=compute_dtype)
        else:
            if 2 <= N <= 3 and HAS_TRITON_SMALL:
                return triton_small_svd_fwd(A, compute_dtype=compute_dtype, block_m=block_m, jacobi_iters=jacobi_iters)
            if N == 4 and HAS_TRITON_HJACOBI:
                res = triton_hjacobi4_svd_fwd(A, compute_dtype=compute_dtype, max_sweeps=jacobi_iters)
                if res is not None:
                    return res
            if 4 <= N <= 8 and HAS_TRITON_HJACOBI:
                res = triton_hjacobi8_svd_fwd(A, compute_dtype=compute_dtype, max_sweeps=jacobi_iters)
                if res is not None:
                    return res
            if 2 <= N <= 6 and HAS_TRITON_SMALL:
                return triton_small_svd_fwd(A, compute_dtype=compute_dtype, block_m=block_m, jacobi_iters=jacobi_iters)
            if 7 <= N <= 8 and HAS_TRITON_HESTENES:
                return triton_hestenes_svd(A, compute_dtype=compute_dtype, jacobi_iters=jacobi_iters, block_m=block_m)
            if 9 <= N <= 16:
                if A.dtype == torch.float64 and A.shape[0] > 1024 and HAS_TRITON_JACOBI16:
                    res = triton_bjacobi16_svd_fwd(A, compute_dtype=compute_dtype, max_sweeps=jacobi_iters)
                    if res is not None:
                        return res
                if HAS_TRITON_HJACOBI:
                    res = triton_hjacobi16_svd_fwd(A, compute_dtype=compute_dtype, max_sweeps=jacobi_iters)
                    if res is not None:
                        return res
                if HAS_TRITON_JACOBI16:
                    res = triton_bjacobi16_svd_fwd(A, compute_dtype=compute_dtype, max_sweeps=jacobi_iters)
                    if res is not None:
                        return res
            if 17 <= N <= 32 and HAS_TRITON_HJACOBI:
                res = triton_hjacobi32_svd_fwd(A, compute_dtype=compute_dtype, max_sweeps=jacobi_iters)
                if res is not None:
                    return res
            if N >= 2:
                return gram_eigh_svd_raw(A, compute_dtype=compute_dtype)
    return torch_svd_safe(A, compute_dtype=compute_dtype)


def _clamped_recip(x: Tensor, floor: Tensor) -> Tensor:
    """Overflow/underflow-proof regularized reciprocal: exact 1/x for |x| >= floor, linear to 0 inside."""
    h = torch.maximum(x.abs(), floor)
    return (x / h) / h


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
    """Exact overflow/underflow-proof factored sum-difference thin-SVD backward in PyTorch.

    Uses K_ij = 0.5*(A_ij + B_ij)*r(s_j - s_i) + 0.5*(A_ij - B_ij)*r_sum(s_j, s_i),
    which never squares S (safe across 10^(+-20) in fp32 and 10^(+-100) in fp64) and
    preserves the exact finite sum term 1/(s_j + s_i) even at singular-value ties s_i == s_j.
    """
    orig_dtype = U.dtype
    B, M, N = U.shape
    _, _, default_rtol = dtype_tolerances(compute_dtype)
    s_abs_min = scale_floor_abs(compute_dtype)

    with torch.amp.autocast("cuda", enabled=False), ieee_fp32_matmul(compute_dtype == torch.float32):
        U_c = U.to(compute_dtype)
        S_c = S.to(compute_dtype)
        Vt_c = Vh.to(compute_dtype)
        V_c = Vt_c.transpose(-2, -1)  # (B, N, N)

        s_max = S_c.amax(dim=-1, keepdim=True)  # (B, 1)
        scale_ok = s_max > s_abs_min
        if gap_eps is None:
            t_floor = (default_rtol * s_max).clamp_min(s_abs_min)
        elif gap_eps == 0.0:
            t_floor = torch.full_like(s_max, s_abs_min)
        else:
            t_floor = torch.maximum(default_rtol * s_max, torch.full_like(s_max, float(gap_eps))).clamp_min(s_abs_min)

        inv_s = torch.where(scale_ok, _clamped_recip(S_c, t_floor), torch.zeros_like(S_c))

        # Off-diagonal factored reciprocals (ZERO S^2 squaring; half-sum avoids FLT_MAX overflow!)
        t_mat = t_floor.unsqueeze(-1)
        ok_mat = scale_ok.unsqueeze(-1)
        s_diff = S_c.unsqueeze(-2) - S_c.unsqueeze(-1)
        half_sum = 0.5 * S_c.unsqueeze(-2) + 0.5 * S_c.unsqueeze(-1)
        r_diff = torch.where(ok_mat, _clamped_recip(s_diff, t_mat), torch.zeros_like(s_diff))
        r_sum = torch.where(ok_mat, 0.5 * _clamped_recip(half_sum, 0.5 * t_mat), torch.zeros_like(half_sum))
        r_diff.diagonal(dim1=-2, dim2=-1).zero_()
        r_sum.diagonal(dim1=-2, dim2=-1).zero_()

        K = torch.zeros((B, N, N), dtype=compute_dtype, device=U.device)
        if dS is not None:
            K.diagonal(dim1=-2, dim2=-1).add_(dS.to(compute_dtype))

        C_U = None
        dU_c = None
        A_skew = torch.zeros((B, N, N), dtype=compute_dtype, device=U.device)
        if dU is not None:
            dU_c = dU.to(compute_dtype)
            C_U = torch.bmm(U_c.transpose(-2, -1), dU_c)
            A_skew = C_U - C_U.transpose(-2, -1)

        B_skew = torch.zeros((B, N, N), dtype=compute_dtype, device=U.device)
        if dVh is not None:
            dV_c = dVh.to(compute_dtype).transpose(-2, -1)
            C_V = torch.bmm(V_c.transpose(-2, -1), dV_c)
            B_skew = C_V - C_V.transpose(-2, -1)

        if dU is not None or dVh is not None:
            K = K + 0.5 * (A_skew + B_skew) * r_diff + 0.5 * (A_skew - B_skew) * r_sum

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
    """Exact scale-invariant singularity-free backward for Polar factor Q = U V^T (tall A: B, M, N)."""
    orig_dtype = U.dtype
    _, _, default_rtol = dtype_tolerances(compute_dtype)
    s_abs_min = scale_floor_abs(compute_dtype)

    with torch.amp.autocast("cuda", enabled=False), ieee_fp32_matmul(compute_dtype == torch.float32):
        U_c = U.to(compute_dtype)
        S_c = S.to(compute_dtype)
        Vt_c = Vh.to(compute_dtype)
        V_c = Vt_c.transpose(-2, -1)
        dQ_c = dQ.to(compute_dtype)

        s_max = S_c.amax(dim=-1, keepdim=True)
        scale_ok = s_max > s_abs_min
        t_floor = (default_rtol * s_max).clamp_min(s_abs_min)
        inv_s = torch.where(scale_ok, _clamped_recip(S_c, t_floor), torch.zeros_like(S_c))

        # P = U^T dQ, B = P V = U^T dQ V
        P = torch.bmm(U_c.transpose(-2, -1), dQ_c)
        B_mat = torch.bmm(P, V_c)

        # Half-sum scale-invariant K_pol[i, j] = (B_ij - B_ji) / (s_i + s_j) — NO singularity at s_i == s_j!
        half_sum = 0.5 * S_c.unsqueeze(-1) + 0.5 * S_c.unsqueeze(-2)
        r_sum = torch.where(
            scale_ok.unsqueeze(-1),
            0.5 * _clamped_recip(half_sum, 0.5 * t_floor.unsqueeze(-1)),
            torch.zeros_like(half_sum),
        )
        K_pol = (B_mat - B_mat.transpose(-2, -1)) * r_sum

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
    # Empirically optimal backward dispatch (measured on A100 in Waves 19–38):
    #   - fp64 N=6..64: single-kernel DMMA tiled `triton_medium_svd_bwd` (nw=2 for N<=8 or N<=16 & B<=1024; 0.117ms at N=8 vs 0.146ms scalar)
    #   - fp32 N=9..64: single-kernel IEEE tiled `triton_medium_svd_bwd`
    #   - fp32 N=2..8, fp64 N=2..5: coalesced nw=1 register-resident `triton_small_svd_bwd` (0.082ms at fp32 N=8 vs 0.141ms medium, -41.6%!)
    use_medium_svd = HAS_TRITON_MEDIUM_BWD and (
        (compute_dtype == torch.float64 and 6 <= N <= 64)
        or (compute_dtype == torch.float32 and 9 <= N <= 64)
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
        guard: Optional[Tensor] = None,
        repair_bad: bool = False,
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
        if guard is not None or repair_bad:
            U_w, S_w, Vh_w, _ = certify_or_repair_svd(
                A_work,
                U_w,
                S_w,
                Vh_w,
                compute_dtype=compute_dtype,
                guard=guard,
                repair_bad=repair_bad,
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
            return dA, None, None, None, None, None, None, None, None

        dA_w = _backward_tall_dispatch(
            U_w, S_w, Vh_w, dU_w, dS, dVh_w,
            compute_dtype=ctx.compute_dtype,
            bwd_method=ctx.bwd_method,
            block_m=ctx.block_m,
            gap_eps=ctx.gap_eps,
        )
        dA = dA_w.transpose(-2, -1).contiguous() if ctx.transposed else dA_w
        return dA, None, None, None, None, None, None, None, None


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
