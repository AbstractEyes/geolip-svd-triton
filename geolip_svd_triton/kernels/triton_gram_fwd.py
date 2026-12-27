"""
triton_gram_fwd.py — Fused Triton pre-scaled Gram build + fused U/S/Vh & Polar reconstruction
for medium/deep thin-SVD (`N = 2..64`, `fp32` IEEE and Ampere `fp64` DMMA).

Replaces 20 separate PyTorch kernel launches and ~700 MB of intermediate HBM traffic
(`A.double()`, `scale`, `A_n`, `bmm`, `flip`, `flip`, `sqrt`, `bmm`, `* inv_s`, `Vh.contiguous()`,
3 dtype casts) on `PatchSVAE` (`2048 x 256 x 16`) with 2 single-pass Triton kernels flanking
`torch.linalg.eigh(G)`:
  1. `triton_prescaled_gram`: streams `A` in `orig_dtype` (arbitrary strides, zero `.contiguous()`
     copy), computes per-matrix `scale = max(|A|)` and `G = (A/scale)^T (A/scale)` in `fp32` IEEE
     or `fp64` DMMA with ZERO `A_n` HBM allocation.
  2. `triton_gram_reconstruct_usv`: reads column-major `eigh` eigenvectors `V` directly via
     strides in reversed descending order (zero `V.contiguous()`, zero `.flip(-1)` copies), forms
     `S = S_n * scale`, `Vh = V_rev^T`, and streams `U = (A/scale) @ (V_rev * inv_sn)` straight
     back in `orig_dtype`.
  3. `triton_gram_reconstruct_polar`: sort-free `Q = (A/scale) @ (V diag(inv_sn) V^T)` straight
     back in `orig_dtype` with zero `V.contiguous()` copy.

Preserves exact extreme-scale (`1e-20..1e+20` fp32, `1e-100..1e+100` fp64) and zero-matrix parity.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor

from .triton_small import dtype_tolerances

HAS_TRITON_GRAM_FWD = False
_FP64_GRAM_DOT_OK: Optional[bool] = None

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _prescaled_gram_fp32_kernel(
        A_ptr,
        G_ptr,
        Scale_ptr,
        M,
        N,
        stride_ab,
        stride_am,
        stride_an,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        bid = tl.program_id(0).to(tl.int64)
        base_a = bid * stride_ab
        base_nn = bid * N * N

        n_offs = tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        nn_mask = n_mask[:, None] & n_mask[None, :]
        n64 = n_offs[None, :].to(tl.int64)

        scale = tl.full([], 0.0, dtype=tl.float32)
        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
            tile_max = tl.max(tl.max(tl.abs(a_t), axis=0), axis=0)
            scale = tl.maximum(scale, tile_max)

        tl.store(Scale_ptr + bid, scale)
        nonzero = scale > 0.0
        safe_scale = tl.where(nonzero, scale, 1.0)
        inv_scale = tl.where(nonzero, 1.0 / safe_scale, 0.0)

        G = tl.zeros([BLOCK_N, BLOCK_N], dtype=tl.float32)
        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
            a_n = a_t * inv_scale
            G = tl.dot(tl.trans(a_n), a_n, acc=G, input_precision="ieee")

        tl.store(
            G_ptr + base_nn + n_offs[:, None].to(tl.int64) * N + n_offs[None, :],
            G,
            mask=nn_mask,
        )

    @triton.jit
    def _prescaled_gram_fp64_kernel(
        A_ptr,
        G_ptr,
        Scale_ptr,
        M,
        N,
        stride_ab,
        stride_am,
        stride_an,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        bid = tl.program_id(0).to(tl.int64)
        base_a = bid * stride_ab
        base_nn = bid * N * N

        n_offs = tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        nn_mask = n_mask[:, None] & n_mask[None, :]
        n64 = n_offs[None, :].to(tl.int64)

        scale = tl.full([], 0.0, dtype=tl.float64)
        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
            tile_max = tl.max(tl.max(tl.abs(a_t), axis=0), axis=0)
            scale = tl.maximum(scale, tile_max)

        tl.store(Scale_ptr + bid, scale)
        nonzero = scale > 0.0
        safe_scale = tl.where(nonzero, scale, 1.0)
        inv_scale = tl.where(nonzero, 1.0 / safe_scale, 0.0)

        G = tl.zeros([BLOCK_N, BLOCK_N], dtype=tl.float64)
        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
            a_n = a_t * inv_scale
            G = tl.dot(tl.trans(a_n), a_n, acc=G)

        tl.store(
            G_ptr + base_nn + n_offs[:, None].to(tl.int64) * N + n_offs[None, :],
            G,
            mask=nn_mask,
        )

    @triton.jit
    def _reconstruct_usv_fp32_kernel(
        A_ptr,
        Evals_ptr,
        V_ptr,
        Scale_ptr,
        U_ptr,
        S_ptr,
        Vh_ptr,
        M,
        N,
        stride_ab,
        stride_am,
        stride_an,
        stride_eb,
        stride_en,
        stride_vb,
        stride_vr,
        stride_vc,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        S_MIN: tl.constexpr,
    ):
        bid = tl.program_id(0).to(tl.int64)
        base_a = bid * stride_ab
        base_e = bid * stride_eb
        base_v = bid * stride_vb
        base_mn = bid * M * N
        base_nn = bid * N * N
        base_n = bid * N

        n_offs = tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        nn_mask = n_mask[:, None] & n_mask[None, :]
        rev_n = tl.where(n_mask, (N - 1) - n_offs, 0)
        n64 = n_offs[None, :].to(tl.int64)

        scale = tl.load(Scale_ptr + bid).to(tl.float32)
        nonzero = scale > 0.0
        safe_scale = tl.where(nonzero, scale, 1.0)
        inv_scale = tl.where(nonzero, 1.0 / safe_scale, 0.0)

        ev = tl.load(Evals_ptr + base_e + rev_n.to(tl.int64) * stride_en, mask=n_mask, other=0.0).to(tl.float32)
        s_n = tl.sqrt(tl.maximum(ev, 0.0))
        s_n_max = tl.max(s_n, axis=0)
        s_min_c = tl.full([], S_MIN, dtype=tl.float32)
        s_floor = tl.maximum(s_min_c * s_n_max, s_min_c)
        inv_sn = tl.where(n_mask & nonzero & (s_n > s_floor), 1.0 / tl.maximum(s_n, s_min_c), 0.0)

        s_out = s_n * scale
        tl.store(S_ptr + base_n + n_offs, s_out.to(S_ptr.dtype.element_ty), mask=n_mask)

        # Load strided V (typically column-major from eigh) with reversed column order: V_rev[r, c] = V[r, N - 1 - c]
        v_idx = base_v + n_offs[:, None].to(tl.int64) * stride_vr + rev_n[None, :].to(tl.int64) * stride_vc
        v_rev = tl.load(V_ptr + v_idx, mask=nn_mask, other=0.0).to(tl.float32)
        vh_out = tl.trans(v_rev)
        tl.store(
            Vh_ptr + base_nn + n_offs[:, None].to(tl.int64) * N + n_offs[None, :],
            vh_out.to(Vh_ptr.dtype.element_ty),
            mask=nn_mask,
        )

        v_scaled = v_rev * inv_sn[None, :]
        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            m64 = m_offs[:, None].to(tl.int64)
            a_idx = base_a + m64 * stride_am + n64 * stride_an
            u_idx = base_mn + m64 * N + n_offs[None, :]
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
            a_n = a_t * inv_scale
            u_t = tl.dot(a_n, v_scaled, input_precision="ieee")
            tl.store(U_ptr + u_idx, u_t.to(U_ptr.dtype.element_ty), mask=mn_mask)

    @triton.jit
    def _reconstruct_usv_fp64_kernel(
        A_ptr,
        Evals_ptr,
        V_ptr,
        Scale_ptr,
        U_ptr,
        S_ptr,
        Vh_ptr,
        M,
        N,
        stride_ab,
        stride_am,
        stride_an,
        stride_eb,
        stride_en,
        stride_vb,
        stride_vr,
        stride_vc,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        S_MIN: tl.constexpr,
    ):
        bid = tl.program_id(0).to(tl.int64)
        base_a = bid * stride_ab
        base_e = bid * stride_eb
        base_v = bid * stride_vb
        base_mn = bid * M * N
        base_nn = bid * N * N
        base_n = bid * N

        n_offs = tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        nn_mask = n_mask[:, None] & n_mask[None, :]
        rev_n = tl.where(n_mask, (N - 1) - n_offs, 0)
        n64 = n_offs[None, :].to(tl.int64)

        scale = tl.load(Scale_ptr + bid).to(tl.float64)
        nonzero = scale > 0.0
        safe_scale = tl.where(nonzero, scale, 1.0)
        inv_scale = tl.where(nonzero, 1.0 / safe_scale, 0.0)

        ev = tl.load(Evals_ptr + base_e + rev_n.to(tl.int64) * stride_en, mask=n_mask, other=0.0).to(tl.float64)
        s_n = tl.sqrt(tl.maximum(ev, 0.0))
        s_n_max = tl.max(s_n, axis=0)
        s_min_c = tl.full([], S_MIN, dtype=tl.float64)
        s_floor = tl.maximum(s_min_c * s_n_max, s_min_c)
        inv_sn = tl.where(n_mask & nonzero & (s_n > s_floor), 1.0 / tl.maximum(s_n, s_min_c), 0.0)

        s_out = s_n * scale
        tl.store(S_ptr + base_n + n_offs, s_out.to(S_ptr.dtype.element_ty), mask=n_mask)

        v_idx = base_v + n_offs[:, None].to(tl.int64) * stride_vr + rev_n[None, :].to(tl.int64) * stride_vc
        v_rev = tl.load(V_ptr + v_idx, mask=nn_mask, other=0.0).to(tl.float64)
        vh_out = tl.trans(v_rev)
        tl.store(
            Vh_ptr + base_nn + n_offs[:, None].to(tl.int64) * N + n_offs[None, :],
            vh_out.to(Vh_ptr.dtype.element_ty),
            mask=nn_mask,
        )

        v_scaled = v_rev * inv_sn[None, :]
        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            m64 = m_offs[:, None].to(tl.int64)
            a_idx = base_a + m64 * stride_am + n64 * stride_an
            u_idx = base_mn + m64 * N + n_offs[None, :]
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
            a_n = a_t * inv_scale
            u_t = tl.dot(a_n, v_scaled)
            tl.store(U_ptr + u_idx, u_t.to(U_ptr.dtype.element_ty), mask=mn_mask)

    @triton.jit
    def _reconstruct_polar_fp32_kernel(
        A_ptr,
        Evals_ptr,
        V_ptr,
        Scale_ptr,
        Q_ptr,
        M,
        N,
        stride_ab,
        stride_am,
        stride_an,
        stride_eb,
        stride_en,
        stride_vb,
        stride_vr,
        stride_vc,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        S_MIN: tl.constexpr,
    ):
        bid = tl.program_id(0).to(tl.int64)
        base_a = bid * stride_ab
        base_e = bid * stride_eb
        base_v = bid * stride_vb
        base_mn = bid * M * N

        n_offs = tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        nn_mask = n_mask[:, None] & n_mask[None, :]
        n64 = n_offs[None, :].to(tl.int64)

        scale = tl.load(Scale_ptr + bid).to(tl.float32)
        nonzero = scale > 0.0
        safe_scale = tl.where(nonzero, scale, 1.0)
        inv_scale = tl.where(nonzero, 1.0 / safe_scale, 0.0)

        ev = tl.load(Evals_ptr + base_e + n_offs.to(tl.int64) * stride_en, mask=n_mask, other=0.0).to(tl.float32)
        s_n = tl.sqrt(tl.maximum(ev, 0.0))
        s_n_max = tl.max(s_n, axis=0)
        s_min_c = tl.full([], S_MIN, dtype=tl.float32)
        s_floor = tl.maximum(s_min_c * s_n_max, s_min_c)
        inv_sn = tl.where(n_mask & nonzero & (s_n > s_floor), 1.0 / tl.maximum(s_n, s_min_c), 0.0)

        v_idx = base_v + n_offs[:, None].to(tl.int64) * stride_vr + n64 * stride_vc
        v = tl.load(V_ptr + v_idx, mask=nn_mask, other=0.0).to(tl.float32)
        p_mat = tl.dot(v * inv_sn[None, :], tl.trans(v), input_precision="ieee")

        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            m64 = m_offs[:, None].to(tl.int64)
            a_idx = base_a + m64 * stride_am + n64 * stride_an
            q_idx = base_mn + m64 * N + n_offs[None, :]
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
            a_n = a_t * inv_scale
            q_t = tl.dot(a_n, p_mat, input_precision="ieee")
            tl.store(Q_ptr + q_idx, q_t.to(Q_ptr.dtype.element_ty), mask=mn_mask)

    @triton.jit
    def _reconstruct_polar_fp64_kernel(
        A_ptr,
        Evals_ptr,
        V_ptr,
        Scale_ptr,
        Q_ptr,
        M,
        N,
        stride_ab,
        stride_am,
        stride_an,
        stride_eb,
        stride_en,
        stride_vb,
        stride_vr,
        stride_vc,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        S_MIN: tl.constexpr,
    ):
        bid = tl.program_id(0).to(tl.int64)
        base_a = bid * stride_ab
        base_e = bid * stride_eb
        base_v = bid * stride_vb
        base_mn = bid * M * N

        n_offs = tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        nn_mask = n_mask[:, None] & n_mask[None, :]
        n64 = n_offs[None, :].to(tl.int64)

        scale = tl.load(Scale_ptr + bid).to(tl.float64)
        nonzero = scale > 0.0
        safe_scale = tl.where(nonzero, scale, 1.0)
        inv_scale = tl.where(nonzero, 1.0 / safe_scale, 0.0)

        ev = tl.load(Evals_ptr + base_e + n_offs.to(tl.int64) * stride_en, mask=n_mask, other=0.0).to(tl.float64)
        s_n = tl.sqrt(tl.maximum(ev, 0.0))
        s_n_max = tl.max(s_n, axis=0)
        s_min_c = tl.full([], S_MIN, dtype=tl.float64)
        s_floor = tl.maximum(s_min_c * s_n_max, s_min_c)
        inv_sn = tl.where(n_mask & nonzero & (s_n > s_floor), 1.0 / tl.maximum(s_n, s_min_c), 0.0)

        v_idx = base_v + n_offs[:, None].to(tl.int64) * stride_vr + n64 * stride_vc
        v = tl.load(V_ptr + v_idx, mask=nn_mask, other=0.0).to(tl.float64)
        p_mat = tl.dot(v * inv_sn[None, :], tl.trans(v))

        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            m64 = m_offs[:, None].to(tl.int64)
            a_idx = base_a + m64 * stride_am + n64 * stride_an
            q_idx = base_mn + m64 * N + n_offs[None, :]
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
            a_n = a_t * inv_scale
            q_t = tl.dot(a_n, p_mat)
            tl.store(Q_ptr + q_idx, q_t.to(Q_ptr.dtype.element_ty), mask=mn_mask)

    HAS_TRITON_GRAM_FWD = True
except ImportError:
    pass


def triton_gram_eigh_svd_fwd(
    A: Tensor,
    compute_dtype: torch.dtype = torch.float64,
) -> Optional[Tuple[Tensor, Tensor, Tensor]]:
    """Fused Triton Gram-build + eigh + zero-copy strided U/S/Vh reconstruction for tall (B, M, N), N in 2..64.

    Returns `None` if Triton / fp64 DMMA is unavailable so caller seamlessly falls back to PyTorch.
    """
    global _FP64_GRAM_DOT_OK
    if not (HAS_TRITON_GRAM_FWD and A.is_cuda):
        return None
    B, M, N = A.shape
    if compute_dtype == torch.float32 and not (2 <= N <= 64):
        return None
    if compute_dtype == torch.float64 and (not (2 <= N <= 32) or _FP64_GRAM_DOT_OK is False):
        return None

    _, s_min, _ = dtype_tolerances(compute_dtype)
    block_n = max(16, triton.next_power_of_2(N))
    G = torch.empty((B, N, N), device=A.device, dtype=compute_dtype)
    scale = torch.empty((B,), device=A.device, dtype=compute_dtype)
    U = torch.empty((B, M, N), device=A.device, dtype=A.dtype)
    S = torch.empty((B, N), device=A.device, dtype=A.dtype)
    Vh = torch.empty((B, N, N), device=A.device, dtype=A.dtype)

    sab, sam, san = A.stride(0), A.stride(1), A.stride(2)

    if compute_dtype == torch.float32:
        eff_block_m = 32 if block_n >= 64 else 64
        n_warps = 8 if block_n >= 64 else 4
        _prescaled_gram_fp32_kernel[(B,)](
            A, G, scale, M, N, sab, sam, san,
            BLOCK_M=eff_block_m, BLOCK_N=block_n, num_warps=n_warps,
        )
        with torch.amp.autocast("cuda", enabled=False):
            evals, V = torch.linalg.eigh(G)
        _reconstruct_usv_fp32_kernel[(B,)](
            A, evals, V, scale, U, S, Vh, M, N,
            sab, sam, san,
            evals.stride(0), evals.stride(1),
            V.stride(0), V.stride(1), V.stride(2),
            BLOCK_M=eff_block_m, BLOCK_N=block_n, S_MIN=s_min, num_warps=n_warps,
        )
        return U, S, Vh

    try:
        eff_block_m = 32
        n_warps = 8 if block_n >= 32 else 4
        _prescaled_gram_fp64_kernel[(B,)](
            A, G, scale, M, N, sab, sam, san,
            BLOCK_M=eff_block_m, BLOCK_N=block_n, num_warps=n_warps,
        )
        with torch.amp.autocast("cuda", enabled=False):
            evals, V = torch.linalg.eigh(G)
        _reconstruct_usv_fp64_kernel[(B,)](
            A, evals, V, scale, U, S, Vh, M, N,
            sab, sam, san,
            evals.stride(0), evals.stride(1),
            V.stride(0), V.stride(1), V.stride(2),
            BLOCK_M=eff_block_m, BLOCK_N=block_n, S_MIN=s_min, num_warps=n_warps,
        )
        _FP64_GRAM_DOT_OK = True
        return U, S, Vh
    except Exception:
        _FP64_GRAM_DOT_OK = False
        return None


def triton_gram_eigh_polar_fwd(
    A: Tensor,
    compute_dtype: torch.dtype = torch.float64,
) -> Optional[Tensor]:
    """Fused Triton Gram-build + eigh + zero-copy strided sort-free Polar reconstruction for tall (B, M, N)."""
    global _FP64_GRAM_DOT_OK
    if not (HAS_TRITON_GRAM_FWD and A.is_cuda):
        return None
    B, M, N = A.shape
    if compute_dtype == torch.float32 and not (2 <= N <= 64):
        return None
    if compute_dtype == torch.float64 and (not (2 <= N <= 32) or _FP64_GRAM_DOT_OK is False):
        return None

    _, s_min, _ = dtype_tolerances(compute_dtype)
    block_n = max(16, triton.next_power_of_2(N))
    G = torch.empty((B, N, N), device=A.device, dtype=compute_dtype)
    scale = torch.empty((B,), device=A.device, dtype=compute_dtype)
    Q = torch.empty((B, M, N), device=A.device, dtype=A.dtype)

    sab, sam, san = A.stride(0), A.stride(1), A.stride(2)

    if compute_dtype == torch.float32:
        eff_block_m = 32 if block_n >= 64 else 64
        n_warps = 8 if block_n >= 64 else 4
        _prescaled_gram_fp32_kernel[(B,)](
            A, G, scale, M, N, sab, sam, san,
            BLOCK_M=eff_block_m, BLOCK_N=block_n, num_warps=n_warps,
        )
        with torch.amp.autocast("cuda", enabled=False):
            evals, V = torch.linalg.eigh(G)
        _reconstruct_polar_fp32_kernel[(B,)](
            A, evals, V, scale, Q, M, N,
            sab, sam, san,
            evals.stride(0), evals.stride(1),
            V.stride(0), V.stride(1), V.stride(2),
            BLOCK_M=eff_block_m, BLOCK_N=block_n, S_MIN=s_min, num_warps=n_warps,
        )
        return Q

    try:
        eff_block_m = 32
        n_warps = 8 if block_n >= 32 else 4
        _prescaled_gram_fp64_kernel[(B,)](
            A, G, scale, M, N, sab, sam, san,
            BLOCK_M=eff_block_m, BLOCK_N=block_n, num_warps=n_warps,
        )
        with torch.amp.autocast("cuda", enabled=False):
            evals, V = torch.linalg.eigh(G)
        _reconstruct_polar_fp64_kernel[(B,)](
            A, evals, V, scale, Q, M, N,
            sab, sam, san,
            evals.stride(0), evals.stride(1),
            V.stride(0), V.stride(1), V.stride(2),
            BLOCK_M=eff_block_m, BLOCK_N=block_n, S_MIN=s_min, num_warps=n_warps,
        )
        _FP64_GRAM_DOT_OK = True
        return Q
    except Exception:
        _FP64_GRAM_DOT_OK = False
        return None
