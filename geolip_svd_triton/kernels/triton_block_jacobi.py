"""
triton_block_jacobi.py — Deep-N (N = 9..32, up to 64) L1-vectorized Triton Jacobi
eigensolver for batched Gram matrices G = A^T A, paired with cuBLAS GEMM for Gram
and U recovery.

Why this architecture unlocks N = 9..32 (including Fresnel D=16, CV-cliff D=24, and
32-wide attention heads / LoRA ranks):
  - Scalar-register unrolling requires ~1.5 * N^2 scalar variables, spilling registers
    past N=8 (N=16 needs ~392 scalar slots).
  - Instead, for N <= 64, an (N x N) Gram matrix is only 1-16 KB (L1-resident per SM).
    We compute G = A^T A using cuBLAS Tensor Cores / IEEE GEMM, then run one Triton
    program per batch item performing 1D-vectorized (`BLOCK_N = next_pow2(N)`) Givens
    row/column similarity rotations directly in L1 cache, storing Vh = V^T row-major
    so every eigenvector rotation and descending sort swap is a contiguous 1D vector op.
  - Works identically in fp32 and fp64, compiles in <1s, and never hits cuSOLVER
    batched-eigh serialization stalls.
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor

HAS_TRITON_BLOCK = False
_block_jacobi_eigh_kernel = None

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _block_jacobi_eigh_kernel(
        G_ptr,
        S_ptr,
        Vh_ptr,
        N,
        JACOBI_ITERS,
        BLOCK_N: tl.constexpr,
        DTYPE: tl.constexpr,
        EPS: tl.constexpr,
    ):
        """Diagonalize symmetric PSD matrix G[bid] (N x N) in-place; write descending S and Vh = V^T."""
        bid = tl.program_id(0)
        g_base = bid * N * N
        s_base = bid * N
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N
        zero_s = tl.zeros([], dtype=DTYPE)

        # Initialize Vh = I_N (row r of Vh is column r of V -> contiguous row ops!)
        for r in range(0, N):
            row_init = tl.where(offs == r, tl.full([BLOCK_N], 1.0, dtype=DTYPE), tl.zeros([BLOCK_N], dtype=DTYPE))
            tl.store(Vh_ptr + g_base + r * N + offs, row_init, mask=mask)

        # Cyclic Jacobi sweeps: G <- J^T G J, Vh <- J^T Vh
        # Running with num_warps=1 means all 32 lanes share identical scalar `abs_off > thresh`,
        # so the conditional branch skips 14 memory ops on already-converged pairs with zero divergence!
        for _ in range(0, JACOBI_ITERS):
            for p in range(0, N - 1):
                for q in range(p + 1, N):
                    g_pp = tl.load(G_ptr + g_base + p * N + p).to(DTYPE)
                    g_qq = tl.load(G_ptr + g_base + q * N + q).to(DTYPE)
                    g_pq = tl.load(G_ptr + g_base + p * N + q).to(DTYPE)
                    abs_off = tl.abs(g_pq)

                    thresh = tl.maximum(EPS * tl.sqrt(tl.maximum(g_pp * g_qq, 0.0)), EPS)
                    if abs_off > thresh:
                        tau = (g_qq - g_pp) / (2.0 * g_pq)
                        t = tl.where(tau >= 0.0, 1.0, -1.0) / (tl.abs(tau) + tl.sqrt(1.0 + tau * tau))
                        c = 1.0 / tl.sqrt(1.0 + t * t)
                        s = t * c

                        # Left multiply: rows p, q of G <- J^T @ G
                        rp = tl.load(G_ptr + g_base + p * N + offs, mask=mask, other=0.0).to(DTYPE)
                        rq = tl.load(G_ptr + g_base + q * N + offs, mask=mask, other=0.0).to(DTYPE)
                        tl.store(G_ptr + g_base + p * N + offs, c * rp - s * rq, mask=mask)
                        tl.store(G_ptr + g_base + q * N + offs, s * rp + c * rq, mask=mask)

                        # Right multiply: cols p, q of G <- (J^T G) @ J
                        cp = tl.load(G_ptr + g_base + offs * N + p, mask=mask, other=0.0).to(DTYPE)
                        cq = tl.load(G_ptr + g_base + offs * N + q, mask=mask, other=0.0).to(DTYPE)
                        tl.store(G_ptr + g_base + offs * N + p, c * cp - s * cq, mask=mask)
                        tl.store(G_ptr + g_base + offs * N + q, s * cp + c * cq, mask=mask)

                        # Enforce exact zero off-diagonal on (p, q) & (q, p)
                        tl.store(G_ptr + g_base + p * N + q, zero_s)
                        tl.store(G_ptr + g_base + q * N + p, zero_s)

                        # Update Vh rows p, q (contiguous!)
                        vp = tl.load(Vh_ptr + g_base + p * N + offs, mask=mask, other=0.0).to(DTYPE)
                        vq = tl.load(Vh_ptr + g_base + q * N + offs, mask=mask, other=0.0).to(DTYPE)
                        tl.store(Vh_ptr + g_base + p * N + offs, c * vp - s * vq, mask=mask)
                        tl.store(Vh_ptr + g_base + q * N + offs, s * vp + c * vq, mask=mask)

        # Extract singular values from diagonal of G (descending sort runs in O(N log N) outside kernel)
        for i in range(0, N):
            g_ii = tl.load(G_ptr + g_base + i * N + i).to(DTYPE)
            tl.store(S_ptr + s_base + i, tl.sqrt(tl.maximum(g_ii, 0.0)))

    HAS_TRITON_BLOCK = True
except ImportError:
    pass


def default_block_jacobi_iters(n: int, compute_dtype: torch.dtype) -> int:
    """Calibrated sweep counts for deep-N cyclic Jacobi (quadratic convergence ~4-6 sweeps)."""
    if n <= 8:
        return 8 if compute_dtype == torch.float64 else 10
    if n <= 16:
        return 8 if compute_dtype == torch.float64 else 9
    return 10 if compute_dtype == torch.float64 else 11


def block_jacobi_svd_reference(
    A: Tensor,
    compute_dtype: torch.dtype = torch.float64,
    jacobi_iters: int | None = None,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Exact pure-PyTorch reference implementation of the L1 block-Jacobi algorithm (CPU/CUDA testable)."""
    assert A.ndim == 3 and A.shape[1] >= A.shape[2], f"Expected tall (B, M, N), got {A.shape}"
    B, M, N = A.shape
    orig_dtype = A.dtype
    eps = 1e-30 if compute_dtype == torch.float64 else 1e-12
    s_min = 1e-15 if compute_dtype == torch.float64 else 1e-7
    iters = jacobi_iters if jacobi_iters is not None else default_block_jacobi_iters(N, compute_dtype)

    with torch.amp.autocast("cuda", enabled=False):
        A_c = A.to(compute_dtype)
        G = torch.bmm(A_c.transpose(1, 2), A_c)
        Vh = torch.eye(N, device=A.device, dtype=compute_dtype).unsqueeze(0).expand(B, -1, -1).clone()

        for _ in range(iters):
            for p in range(N - 1):
                for q in range(p + 1, N):
                    g_pp = G[:, p, p]
                    g_qq = G[:, q, q]
                    g_pq = G[:, p, q]
                    abs_off = g_pq.abs()
                    thresh = torch.maximum(eps * torch.sqrt((g_pp * g_qq).clamp_min(0.0)), torch.full_like(abs_off, eps))
                    do_rot = abs_off > thresh

                    safe_pq = torch.where(do_rot, g_pq, torch.ones_like(g_pq))
                    tau = torch.where(do_rot, (g_qq - g_pp) / (2.0 * safe_pq), torch.zeros_like(g_pq))
                    t = torch.where(
                        do_rot,
                        torch.where(tau >= 0.0, 1.0, -1.0) / (tau.abs() + torch.sqrt(1.0 + tau * tau)),
                        torch.zeros_like(g_pq),
                    )
                    c = (1.0 / torch.sqrt(1.0 + t * t)).unsqueeze(-1)
                    s = (t * c.squeeze(-1)).unsqueeze(-1)

                    rp = G[:, p, :].clone()
                    rq = G[:, q, :].clone()
                    G[:, p, :] = c * rp - s * rq
                    G[:, q, :] = s * rp + c * rq

                    cp = G[:, :, p].clone()
                    cq = G[:, :, q].clone()
                    G[:, :, p] = c * cp - s * cq
                    G[:, :, q] = s * cp + c * cq

                    G[:, p, q] = torch.where(do_rot, torch.zeros_like(g_pq), g_pq)
                    G[:, q, p] = torch.where(do_rot, torch.zeros_like(g_pq), g_pq)

                    vp = Vh[:, p, :].clone()
                    vq = Vh[:, q, :].clone()
                    Vh[:, p, :] = c * vp - s * vq
                    Vh[:, q, :] = s * vp + c * vq

        S = torch.sqrt(G.diagonal(dim1=-2, dim2=-1).clamp_min(0.0))
        S, perm = torch.sort(S, dim=-1, descending=True)
        Vh = torch.gather(Vh, dim=1, index=perm.unsqueeze(-1).expand(-1, -1, N))

        V = Vh.transpose(-2, -1)
        inv_s = torch.where(S > s_min, 1.0 / S.clamp_min(s_min), torch.zeros_like(S))
        U = torch.bmm(A_c, V) * inv_s.unsqueeze(1)

    return U.to(orig_dtype), S.to(orig_dtype), Vh.to(orig_dtype)


def triton_block_jacobi_svd(
    A: Tensor,
    compute_dtype: torch.dtype = torch.float64,
    jacobi_iters: int | None = None,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Batched thin SVD for N in [2..64] via cuBLAS Gram + L1-vectorized Triton Jacobi."""
    assert A.ndim == 3 and A.shape[1] >= A.shape[2], f"Expected tall (B, M, N), got {A.shape}"
    B, M, N = A.shape
    if not HAS_TRITON_BLOCK or not A.is_cuda or N > 64:
        return block_jacobi_svd_reference(A, compute_dtype=compute_dtype, jacobi_iters=jacobi_iters)

    orig_dtype = A.dtype
    eps = 1e-30 if compute_dtype == torch.float64 else 1e-12
    s_min = 1e-15 if compute_dtype == torch.float64 else 1e-7
    tl_dtype = tl.float64 if compute_dtype == torch.float64 else tl.float32
    iters = jacobi_iters if jacobi_iters is not None else default_block_jacobi_iters(N, compute_dtype)
    block_n = triton.next_power_of_2(N)

    from ..hardware import ieee_fp32_matmul

    with torch.amp.autocast("cuda", enabled=False), ieee_fp32_matmul(compute_dtype == torch.float32):
        A_c = A.to(compute_dtype).contiguous()
        G = torch.bmm(A_c.transpose(1, 2), A_c).contiguous()
        S = torch.empty((B, N), dtype=compute_dtype, device=A.device)
        Vh = torch.empty((B, N, N), dtype=compute_dtype, device=A.device)

        # num_warps=1 guarantees strict lockstep intra-warp memory ordering up to N=64
        # and maximizes SM occupancy across batched small matrices.
        _block_jacobi_eigh_kernel[(B,)](
            G,
            S,
            Vh,
            N=N,
            BLOCK_N=block_n,
            JACOBI_ITERS=iters,
            DTYPE=tl_dtype,
            EPS=eps,
            num_warps=1,
        )

        # Fast descending sort outside kernel (avoids O(N^2) in-kernel global-memory swaps)
        S, perm = torch.sort(S, dim=-1, descending=True)
        Vh = torch.gather(Vh, dim=1, index=perm.unsqueeze(-1).expand(-1, -1, N))

        inv_s = torch.where(S > s_min, 1.0 / S.clamp_min(s_min), torch.zeros_like(S))
        U = torch.bmm(A_c, Vh.transpose(-2, -1)) * inv_s.unsqueeze(1)

    return U.to(orig_dtype), S.to(orig_dtype), Vh.to(orig_dtype)


def triton_block_jacobi_polar(
    A: Tensor,
    compute_dtype: torch.dtype = torch.float64,
    jacobi_iters: int | None = None,
) -> Tensor:
    """Sort-free, U-free Polar factor Q = A (V S^{-1} V^T) for tall A (B, M, N), N in [2..64].

    Because P = V diag(S^{-1}) V^T is permutation-invariant, skips sorting, gathering, and
    allocating U — replacing two (B, M, N) GEMMs with one tiny (B, N, N) GEMM + one (B, M, N) GEMM.
    """
    assert A.ndim == 3 and A.shape[1] >= A.shape[2], f"Expected tall (B, M, N), got {A.shape}"
    B, M, N = A.shape
    if not HAS_TRITON_BLOCK or not A.is_cuda or N > 64:
        U, _, Vh = block_jacobi_svd_reference(A, compute_dtype=compute_dtype, jacobi_iters=jacobi_iters)
        return torch.bmm(U.to(compute_dtype), Vh.to(compute_dtype)).to(A.dtype)

    orig_dtype = A.dtype
    eps = 1e-30 if compute_dtype == torch.float64 else 1e-12
    s_min = 1e-15 if compute_dtype == torch.float64 else 1e-7
    tl_dtype = tl.float64 if compute_dtype == torch.float64 else tl.float32
    iters = jacobi_iters if jacobi_iters is not None else default_block_jacobi_iters(N, compute_dtype)
    block_n = triton.next_power_of_2(N)

    from ..hardware import ieee_fp32_matmul

    with torch.amp.autocast("cuda", enabled=False), ieee_fp32_matmul(compute_dtype == torch.float32):
        A_c = A.to(compute_dtype).contiguous()
        G = torch.bmm(A_c.transpose(1, 2), A_c).contiguous()
        S = torch.empty((B, N), dtype=compute_dtype, device=A.device)
        Vh = torch.empty((B, N, N), dtype=compute_dtype, device=A.device)

        _block_jacobi_eigh_kernel[(B,)](
            G,
            S,
            Vh,
            N=N,
            BLOCK_N=block_n,
            JACOBI_ITERS=iters,
            DTYPE=tl_dtype,
            EPS=eps,
            num_warps=1,
        )
        inv_s = torch.where(S > s_min, 1.0 / S.clamp_min(s_min), torch.zeros_like(S))
        P = torch.bmm(Vh.transpose(-2, -1) * inv_s.unsqueeze(1), Vh)
        Q = torch.bmm(A_c, P)

    return Q.to(orig_dtype)

