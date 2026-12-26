"""
triton_hestenes.py — One-Sided Hestenes Jacobi SVD & Thin-QR + Hestenes Hybrid.

Why One-Sided Hestenes Jacobi matters for GeoLIP / SVAE / Optimizer stability:
  - Gram-based SVD forms G = A^T A, which squares the condition number: kappa(G) = kappa(A)^2.
    In fp32 (mantissa ~1e-7), singular values below ~1e-3.5 * s_max vanish into noise,
    triggering the historical SVAE fp32 collapse at s_0 / s_D ~ 6.5 under Adam gradients.
  - One-sided Hestenes Jacobi orthogonalizes the columns of A DIRECTLY via right Givens
    rotations A <- A J, V <- V J without ever forming A^T A. Singular values are read
    directly as column norms s_i = ||a_i||_2, preserving full kappa(A) precision in fp32!
  - For tall matrices (M >> N), Thin-QR + Hestenes first computes A = Q R (M x N, N x N)
    via Householder QR (which also preserves kappa(R) = kappa(A)), then runs L1-resident
    Triton Hestenes Jacobi on the tiny (N x N) factor R — combining O(M N^2) cuBLAS QR
    speed with kappa(A) numerical conditioning and zero cuSOLVER eigh serialization!
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor

HAS_TRITON_HESTENES = False
_hestenes_svd_kernel = None

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _hestenes_svd_kernel(
        W_ptr,
        S_ptr,
        Vh_ptr,
        M,
        N,
        JACOBI_ITERS,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        DTYPE: tl.constexpr,
        EPS: tl.constexpr,
        S_MIN: tl.constexpr,
    ):
        """One-sided Hestenes Jacobi on W = A^T (B, N, M) in-place; writes normalized U^T into W_ptr, S, Vh."""
        bid = tl.program_id(0)
        w_base = bid * N * M
        vh_base = bid * N * N
        s_base = bid * N

        offs_n = tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        # Initialize Vh = I_N (contiguous rows = columns of V)
        for r in range(0, N):
            row_init = tl.where(
                offs_n == r,
                tl.full([BLOCK_N], 1.0, dtype=DTYPE),
                tl.zeros([BLOCK_N], dtype=DTYPE),
            )
            tl.store(Vh_ptr + vh_base + r * N + offs_n, row_init, mask=mask_n)

        # One-sided Jacobi sweeps directly on rows of W (= columns of A)
        for _ in range(0, JACOBI_ITERS):
            for p in range(0, N - 1):
                for q in range(p + 1, N):
                    alpha = tl.zeros([], dtype=DTYPE)
                    beta = tl.zeros([], dtype=DTYPE)
                    gamma = tl.zeros([], dtype=DTYPE)
                    for m_start in range(0, M, BLOCK_M):
                        offs_m = m_start + tl.arange(0, BLOCK_M)
                        mask_m = offs_m < M
                        wp = tl.load(W_ptr + w_base + p * M + offs_m, mask=mask_m, other=0.0).to(DTYPE)
                        wq = tl.load(W_ptr + w_base + q * M + offs_m, mask=mask_m, other=0.0).to(DTYPE)
                        alpha += tl.sum(wp * wp)
                        beta += tl.sum(wq * wq)
                        gamma += tl.sum(wp * wq)

                    # Scale-invariant relative orthogonality criterion: |gamma| > EPS * sqrt(alpha * beta)
                    abs_g = tl.abs(gamma)
                    denom_scale = tl.sqrt(tl.maximum(alpha * beta, 0.0))
                    do_rot = abs_g > tl.maximum(EPS * denom_scale, EPS * EPS)

                    safe_g = tl.where(do_rot, gamma, 1.0)
                    tau = tl.where(do_rot, (beta - alpha) / (2.0 * safe_g), 0.0)
                    t = tl.where(
                        do_rot,
                        tl.where(tau >= 0.0, 1.0, -1.0) / (tl.abs(tau) + tl.sqrt(1.0 + tau * tau)),
                        0.0,
                    )
                    c = 1.0 / tl.sqrt(1.0 + t * t)
                    s = t * c

                    # Rotate rows p, q of W (= columns p, q of A)
                    for m_start in range(0, M, BLOCK_M):
                        offs_m = m_start + tl.arange(0, BLOCK_M)
                        mask_m = offs_m < M
                        wp = tl.load(W_ptr + w_base + p * M + offs_m, mask=mask_m, other=0.0).to(DTYPE)
                        wq = tl.load(W_ptr + w_base + q * M + offs_m, mask=mask_m, other=0.0).to(DTYPE)
                        tl.store(W_ptr + w_base + p * M + offs_m, c * wp - s * wq, mask=mask_m)
                        tl.store(W_ptr + w_base + q * M + offs_m, s * wp + c * wq, mask=mask_m)

                    # Rotate rows p, q of Vh (= columns p, q of V)
                    vp = tl.load(Vh_ptr + vh_base + p * N + offs_n, mask=mask_n, other=0.0).to(DTYPE)
                    vq = tl.load(Vh_ptr + vh_base + q * N + offs_n, mask=mask_n, other=0.0).to(DTYPE)
                    tl.store(Vh_ptr + vh_base + p * N + offs_n, c * vp - s * vq, mask=mask_n)
                    tl.store(Vh_ptr + vh_base + q * N + offs_n, s * vp + c * vq, mask=mask_n)

        # Compute singular values as exact column norms ||w_i||_2 and normalize into U^T
        for i in range(0, N):
            norm_sq = tl.zeros([], dtype=DTYPE)
            for m_start in range(0, M, BLOCK_M):
                offs_m = m_start + tl.arange(0, BLOCK_M)
                mask_m = offs_m < M
                wi = tl.load(W_ptr + w_base + i * M + offs_m, mask=mask_m, other=0.0).to(DTYPE)
                norm_sq += tl.sum(wi * wi)
            si = tl.sqrt(tl.maximum(norm_sq, 0.0))
            tl.store(S_ptr + s_base + i, si)
            inv_si = tl.where(si > S_MIN, 1.0 / si, 0.0)
            for m_start in range(0, M, BLOCK_M):
                offs_m = m_start + tl.arange(0, BLOCK_M)
                mask_m = offs_m < M
                wi = tl.load(W_ptr + w_base + i * M + offs_m, mask=mask_m, other=0.0).to(DTYPE)
                tl.store(W_ptr + w_base + i * M + offs_m, wi * inv_si, mask=mask_m)

        # Descending sort on S, swapping rows of W (= cols of U) and rows of Vh
        for i in range(0, N - 1):
            for j in range(i + 1, N):
                si = tl.load(S_ptr + s_base + i).to(DTYPE)
                sj = tl.load(S_ptr + s_base + j).to(DTYPE)
                do_swap = si < sj
                tl.store(S_ptr + s_base + i, tl.where(do_swap, sj, si))
                tl.store(S_ptr + s_base + j, tl.where(do_swap, si, sj))

                vi = tl.load(Vh_ptr + vh_base + i * N + offs_n, mask=mask_n, other=0.0).to(DTYPE)
                vj = tl.load(Vh_ptr + vh_base + j * N + offs_n, mask=mask_n, other=0.0).to(DTYPE)
                tl.store(Vh_ptr + vh_base + i * N + offs_n, tl.where(do_swap, vj, vi), mask=mask_n)
                tl.store(Vh_ptr + vh_base + j * N + offs_n, tl.where(do_swap, vi, vj), mask=mask_n)

                for m_start in range(0, M, BLOCK_M):
                    offs_m = m_start + tl.arange(0, BLOCK_M)
                    mask_m = offs_m < M
                    wi = tl.load(W_ptr + w_base + i * M + offs_m, mask=mask_m, other=0.0).to(DTYPE)
                    wj = tl.load(W_ptr + w_base + j * M + offs_m, mask=mask_m, other=0.0).to(DTYPE)
                    tl.store(W_ptr + w_base + i * M + offs_m, tl.where(do_swap, wj, wi), mask=mask_m)
                    tl.store(W_ptr + w_base + j * M + offs_m, tl.where(do_swap, wi, wj), mask=mask_m)

    HAS_TRITON_HESTENES = True
except ImportError:
    pass


def hestenes_svd_reference(
    A: Tensor,
    compute_dtype: torch.dtype = torch.float64,
    jacobi_iters: int | None = None,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Exact pure-PyTorch reference for One-Sided Hestenes Jacobi SVD (kappa(A) conditioning)."""
    assert A.ndim == 3 and A.shape[1] >= A.shape[2], f"Expected tall (B, M, N), got {A.shape}"
    B, M, N = A.shape
    orig_dtype = A.dtype
    eps = 1e-15 if compute_dtype == torch.float64 else 1e-7
    s_min = 1e-15 if compute_dtype == torch.float64 else 1e-7
    iters = jacobi_iters if jacobi_iters is not None else (8 if N <= 8 else 10)

    with torch.amp.autocast("cuda", enabled=False):
        W = A.to(compute_dtype).transpose(1, 2).contiguous().clone()  # (B, N, M)
        Vh = torch.eye(N, device=A.device, dtype=compute_dtype).unsqueeze(0).expand(B, -1, -1).clone()

        for _ in range(iters):
            for p in range(N - 1):
                for q in range(p + 1, N):
                    wp = W[:, p, :]
                    wq = W[:, q, :]
                    alpha = (wp * wp).sum(dim=-1)
                    beta = (wq * wq).sum(dim=-1)
                    gamma = (wp * wq).sum(dim=-1)
                    abs_g = gamma.abs()
                    denom_scale = torch.sqrt((alpha * beta).clamp_min(0.0))
                    do_rot = abs_g > torch.maximum(eps * denom_scale, torch.full_like(abs_g, eps * eps))

                    safe_g = torch.where(do_rot, gamma, torch.ones_like(gamma))
                    tau = torch.where(do_rot, (beta - alpha) / (2.0 * safe_g), torch.zeros_like(gamma))
                    t = torch.where(
                        do_rot,
                        torch.where(tau >= 0.0, 1.0, -1.0) / (tau.abs() + torch.sqrt(1.0 + tau * tau)),
                        torch.zeros_like(gamma),
                    )
                    c = (1.0 / torch.sqrt(1.0 + t * t)).unsqueeze(-1)
                    s = (t * c.squeeze(-1)).unsqueeze(-1)

                    wp_old = wp.clone()
                    wq_old = wq.clone()
                    W[:, p, :] = c * wp_old - s * wq_old
                    W[:, q, :] = s * wp_old + c * wq_old

                    vp_old = Vh[:, p, :].clone()
                    vq_old = Vh[:, q, :].clone()
                    Vh[:, p, :] = c * vp_old - s * vq_old
                    Vh[:, q, :] = s * vp_old + c * vq_old

        S = torch.linalg.vector_norm(W, dim=-1)
        inv_s = torch.where(S > s_min, 1.0 / S.clamp_min(s_min), torch.zeros_like(S))
        Ut = W * inv_s.unsqueeze(-1)

        S, perm = torch.sort(S, dim=-1, descending=True)
        Ut = torch.gather(Ut, dim=1, index=perm.unsqueeze(-1).expand(-1, -1, M))
        Vh = torch.gather(Vh, dim=1, index=perm.unsqueeze(-1).expand(-1, -1, N))
        U = Ut.transpose(1, 2).contiguous()

    return U.to(orig_dtype), S.to(orig_dtype), Vh.to(orig_dtype)


def triton_hestenes_svd(
    A: Tensor,
    compute_dtype: torch.dtype = torch.float64,
    jacobi_iters: int | None = None,
    block_m: int = 128,
) -> Tuple[Tensor, Tensor, Tensor]:
    """One-sided Hestenes Jacobi SVD via Triton (falls back to exact PyTorch reference on CPU)."""
    assert A.ndim == 3 and A.shape[1] >= A.shape[2], f"Expected tall (B, M, N), got {A.shape}"
    B, M, N = A.shape
    if not HAS_TRITON_HESTENES or not A.is_cuda or N > 64:
        return hestenes_svd_reference(A, compute_dtype=compute_dtype, jacobi_iters=jacobi_iters)

    orig_dtype = A.dtype
    eps = 1e-15 if compute_dtype == torch.float64 else 1e-7
    s_min = 1e-15 if compute_dtype == torch.float64 else 1e-7
    tl_dtype = tl.float64 if compute_dtype == torch.float64 else tl.float32
    iters = jacobi_iters if jacobi_iters is not None else (8 if N <= 8 else 10)
    block_n = triton.next_power_of_2(N)
    eff_block_m = min(block_m, triton.next_power_of_2(max(M, 16)))

    with torch.amp.autocast("cuda", enabled=False):
        W = A.to(compute_dtype).transpose(1, 2).contiguous()  # (B, N, M)
        S = torch.empty((B, N), dtype=compute_dtype, device=A.device)
        Vh = torch.empty((B, N, N), dtype=compute_dtype, device=A.device)
        _hestenes_svd_kernel[(B,)](
            W,
            S,
            Vh,
            M=M,
            N=N,
            BLOCK_M=eff_block_m,
            BLOCK_N=block_n,
            JACOBI_ITERS=iters,
            DTYPE=tl_dtype,
            EPS=eps,
            S_MIN=s_min,
        )
        U = W.transpose(1, 2).contiguous()

    return U.to(orig_dtype), S.to(orig_dtype), Vh.to(orig_dtype)


def qr_hestenes_svd(
    A: Tensor,
    compute_dtype: torch.dtype = torch.float64,
    jacobi_iters: int | None = None,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Thin-QR + One-Sided Hestenes Jacobi SVD.

    For tall matrices (M > 2 * N), Householder QR reduces A = Q R (Q: M x N, R: N x N)
    with kappa(R) = kappa(A). Hestenes Jacobi then runs on the tiny L1-resident (N x N)
    R matrix, avoiding both Gram squaring and O(M) inner sweeps!
    """
    assert A.ndim == 3 and A.shape[1] >= A.shape[2], f"Expected tall (B, M, N), got {A.shape}"
    B, M, N = A.shape
    orig_dtype = A.dtype
    with torch.amp.autocast("cuda", enabled=False):
        A_c = A.to(compute_dtype)
        if M <= 2 * N:
            U, S, Vh = triton_hestenes_svd(A_c, compute_dtype=compute_dtype, jacobi_iters=jacobi_iters)
        else:
            Q, R = torch.linalg.qr(A_c, mode="reduced")
            U_r, S, Vh = triton_hestenes_svd(R, compute_dtype=compute_dtype, jacobi_iters=jacobi_iters)
            U = torch.bmm(Q, U_r)
    return U.to(orig_dtype), S.to(orig_dtype), Vh.to(orig_dtype)
