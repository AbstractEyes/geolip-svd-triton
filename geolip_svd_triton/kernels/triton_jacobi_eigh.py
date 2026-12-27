"""
triton_jacobi_eigh.py — Single-kernel register-resident Circle-Tournament Jacobi-16 thin-SVD &
sort-free Polar forward (`N = 2..16`, `fp32` IEEE and Ampere `fp64` DMMA) with ZERO cuSOLVER calls.

Eliminates `cuSOLVER torch.linalg.eigh` (71-81% of PatchSVAE 2048x256x16 forward time) and ALL
intermediate `G` / `V` HBM round-trips by running the entire pipeline inside ONE Triton kernel:
  1. Stream `A` (arbitrary strides, `orig_dtype`) -> `scale = max(|A|)` + `G = (A/scale)^T (A/scale)`
     in registers (`16x16` tile, exact zero-padding for `N < 16`).
  2. Register-resident Circle-Tournament parallel symmetric Jacobi eigensolver:
     - Each round rotates all 8 disjoint anti-diagonal pairs `(k, 15 - k)` simultaneously via an
       exact orthogonal Givens matrix `J`, fused with the fixed circle permutation `Pi` (fixing 0,
       cycling `1..15`) into ONE orthogonal `Q = J @ Pi` (`G <- Q^T G Q`, `V <- V Q`).
     - Rutishauser relative threshold + per-sweep symmetry polish + zero-divergence early exit
       converges to `~3e-6` (`fp32`) / `~5e-15` (`fp64`) in 4-6 sweeps on SV-AE matrices (`0` sweeps
       on degenerate/zero matrices).
  3. 10-stage register-resident Bitonic descending sort (SVD only; Polar skips sorting completely!).
  4. Stream `U = (A/scale) @ (V * inv_sn)` (or `Q = (A/scale) @ (V diag(inv_sn) V^T)`) straight back
     in `orig_dtype`.

100% CUDA-Graph capture safe, extreme-scale safe (`1e-20..1e+20` fp32, `1e-100..1e+100` fp64).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor

from .triton_small import dtype_tolerances

HAS_TRITON_JACOBI16 = False
_FP64_JACOBI16_OK: Optional[bool] = None

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _bitonic_stage_fp32(
        ev_sort,
        V,
        idx,
        col,
        diag_mask,
        K_SIZE: tl.constexpr,
        J_STEP: tl.constexpr,
    ):
        partner = idx ^ J_STEP
        dir_desc = (idx & K_SIZE) == 0
        pmask = col == partner[:, None]
        ev_p = tl.sum(tl.where(pmask, ev_sort[None, :], 0.0), axis=1)
        want_swap_lo = tl.where(dir_desc, ev_sort < ev_p, ev_sort > ev_p)
        want_swap_hi = tl.where(dir_desc, ev_p < ev_sort, ev_p > ev_sort)
        do_swap = tl.where(idx < partner, want_swap_lo, want_swap_hi)
        ev_out = tl.where(do_swap, ev_p, ev_sort)
        P_st = tl.where(
            do_swap[None, :],
            tl.where(pmask, 1.0, 0.0),
            tl.where(diag_mask, 1.0, 0.0),
        ).to(tl.float32)
        V_out = tl.dot(V, P_st, input_precision="ieee")
        return ev_out, V_out

    @triton.jit
    def _bitonic_stage_fp64(
        ev_sort,
        V,
        idx,
        col,
        diag_mask,
        K_SIZE: tl.constexpr,
        J_STEP: tl.constexpr,
    ):
        z64 = tl.full([], 0.0, dtype=tl.float64)
        o64 = tl.full([], 1.0, dtype=tl.float64)
        partner = idx ^ J_STEP
        dir_desc = (idx & K_SIZE) == 0
        pmask = col == partner[:, None]
        ev_p = tl.sum(tl.where(pmask, ev_sort[None, :], z64), axis=1)
        want_swap_lo = tl.where(dir_desc, ev_sort < ev_p, ev_sort > ev_p)
        want_swap_hi = tl.where(dir_desc, ev_p < ev_sort, ev_p > ev_sort)
        do_swap = tl.where(idx < partner, want_swap_lo, want_swap_hi)
        ev_out = tl.where(do_swap, ev_p, ev_sort)
        P_st = tl.where(
            do_swap[None, :],
            tl.where(pmask, o64, z64),
            tl.where(diag_mask, o64, z64),
        )
        V_out = tl.dot(V, P_st)
        return ev_out, V_out

    @triton.jit
    def _jacobi16_svd_fp32_kernel(
        A_ptr,
        U_ptr,
        S_ptr,
        Vh_ptr,
        M,
        N,
        stride_ab,
        stride_am,
        stride_an,
        BLOCK_M: tl.constexpr,
        MAX_SWEEPS: tl.constexpr,
        S_MIN: tl.constexpr,
    ):
        bid = tl.program_id(0).to(tl.int64)
        base_a = bid * stride_ab
        base_mn = bid * M * N
        base_nn = bid * N * N
        base_n = bid * N

        idx = tl.arange(0, 16)
        n_mask = idx < N
        nn_mask = n_mask[:, None] & n_mask[None, :]
        row = idx[:, None]
        col = idx[None, :]
        n64 = idx[None, :].to(tl.int64)

        # 1. Stream A -> scale = max(|A|) and G = (A/scale)^T (A/scale) in registers
        scale = tl.full([], 0.0, dtype=tl.float32)
        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
            scale = tl.maximum(scale, tl.max(tl.max(tl.abs(a_t), axis=0), axis=0))

        nonzero = scale > 0.0
        safe_scale = tl.where(nonzero, scale, 1.0)
        inv_scale = tl.where(nonzero, 1.0 / safe_scale, 0.0)

        G = tl.zeros([16, 16], dtype=tl.float32)
        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
            a_n = a_t * inv_scale
            G = tl.dot(tl.trans(a_n), a_n, acc=G, input_precision="ieee")

        # 2. Circle-Tournament parallel Jacobi eigensolver in registers (0 HBM traffic!)
        diag_mask = row == col
        off_mask = row != col
        anti_mask = (row + col) == 15
        pi_col = tl.where(col == 0, 0, tl.where(col == 15, 1, col + 1))
        q_diag_mask = row == pi_col
        q_anti_mask = (row + pi_col) == 15
        is_lo = idx < 8

        V = tl.where(diag_mask, 1.0, 0.0).to(tl.float32)
        eps_c = tl.full([], 1e-14, dtype=tl.float32)
        rot_tol = tl.full([], 1e-7, dtype=tl.float32)
        stop_tol = tl.full([], 2e-6, dtype=tl.float32)

        for _sw in range(MAX_SWEEPS):
            d_max = tl.max(tl.max(tl.where(diag_mask, tl.abs(G), 0.0), axis=0), axis=0)
            off_max = tl.max(tl.max(tl.where(off_mask, tl.abs(G), 0.0), axis=0), axis=0)
            if off_max > stop_tol * tl.maximum(d_max, eps_c):
                for _r in range(15):
                    d = tl.sum(tl.where(diag_mask, G, 0.0), axis=1)
                    d_rev = tl.sum(tl.where(anti_mask, d[None, :], 0.0), axis=1)
                    g_pq = tl.sum(tl.where(anti_mask, G, 0.0), axis=1)
                    active = tl.abs(g_pq) > (rot_tol * tl.maximum(tl.abs(d) + tl.abs(d_rev), eps_c))
                    safe_g = tl.where(active, g_pq, 1.0)
                    tau = (d_rev - d) / (2.0 * safe_g)
                    sgn = tl.where(tau > 0.0, 1.0, tl.where(tau < 0.0, -1.0, tl.where(is_lo, 1.0, -1.0)))
                    t = tl.where(active, sgn / (tl.abs(tau) + tl.sqrt(1.0 + tau * tau)), 0.0)
                    c = 1.0 / tl.sqrt(1.0 + t * t)
                    s = t * c
                    Q = tl.where(q_diag_mask, c[:, None], 0.0) + tl.where(q_anti_mask, s[:, None], 0.0)
                    G = tl.dot(tl.trans(Q), tl.dot(G, Q, input_precision="ieee"), input_precision="ieee")
                    V = tl.dot(V, Q, input_precision="ieee")
                G = 0.5 * (G + tl.trans(G))

        # 3. 10-stage register Bitonic sort (descending, pushing padded lanes >= N to bottom)
        ev = tl.sum(tl.where(diag_mask, G, 0.0), axis=1)
        ev_s = tl.where(n_mask, ev, -1e30)
        ev_s, V = _bitonic_stage_fp32(ev_s, V, idx, col, diag_mask, 2, 1)
        ev_s, V = _bitonic_stage_fp32(ev_s, V, idx, col, diag_mask, 4, 2)
        ev_s, V = _bitonic_stage_fp32(ev_s, V, idx, col, diag_mask, 4, 1)
        ev_s, V = _bitonic_stage_fp32(ev_s, V, idx, col, diag_mask, 8, 4)
        ev_s, V = _bitonic_stage_fp32(ev_s, V, idx, col, diag_mask, 8, 2)
        ev_s, V = _bitonic_stage_fp32(ev_s, V, idx, col, diag_mask, 8, 1)
        ev_s, V = _bitonic_stage_fp32(ev_s, V, idx, col, diag_mask, 16, 8)
        ev_s, V = _bitonic_stage_fp32(ev_s, V, idx, col, diag_mask, 16, 4)
        ev_s, V = _bitonic_stage_fp32(ev_s, V, idx, col, diag_mask, 16, 2)
        ev_s, V = _bitonic_stage_fp32(ev_s, V, idx, col, diag_mask, 16, 1)

        # 4. Reconstruct S, Vh, and stream U straight back in orig_dtype
        s_n = tl.sqrt(tl.maximum(tl.where(n_mask, ev_s, 0.0), 0.0))
        s_n_max = tl.max(s_n, axis=0)
        s_min_c = tl.full([], S_MIN, dtype=tl.float32)
        s_floor = tl.maximum(s_min_c * s_n_max, s_min_c)
        inv_sn = tl.where(n_mask & nonzero & (s_n > s_floor), 1.0 / tl.maximum(s_n, s_min_c), 0.0)

        s_out = s_n * scale
        tl.store(S_ptr + base_n + idx, s_out.to(S_ptr.dtype.element_ty), mask=n_mask)

        vh_out = tl.trans(V)
        tl.store(
            Vh_ptr + base_nn + row.to(tl.int64) * N + col,
            vh_out.to(Vh_ptr.dtype.element_ty),
            mask=nn_mask,
        )

        v_scaled = tl.where(nn_mask, V * inv_sn[None, :], 0.0)
        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            m64 = m_offs[:, None].to(tl.int64)
            a_idx = base_a + m64 * stride_am + n64 * stride_an
            u_idx = base_mn + m64 * N + col
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
            a_n = a_t * inv_scale
            u_t = tl.dot(a_n, v_scaled, input_precision="ieee")
            tl.store(U_ptr + u_idx, u_t.to(U_ptr.dtype.element_ty), mask=mn_mask)

    @triton.jit
    def _jacobi16_svd_fp64_kernel(
        A_ptr,
        U_ptr,
        S_ptr,
        Vh_ptr,
        M,
        N,
        stride_ab,
        stride_am,
        stride_an,
        BLOCK_M: tl.constexpr,
        MAX_SWEEPS: tl.constexpr,
        S_MIN: tl.constexpr,
    ):
        bid = tl.program_id(0).to(tl.int64)
        base_a = bid * stride_ab
        base_mn = bid * M * N
        base_nn = bid * N * N
        base_n = bid * N

        z64 = tl.full([], 0.0, dtype=tl.float64)
        o64 = tl.full([], 1.0, dtype=tl.float64)
        m1_64 = tl.full([], -1.0, dtype=tl.float64)
        two64 = tl.full([], 2.0, dtype=tl.float64)
        half64 = tl.full([], 0.5, dtype=tl.float64)

        idx = tl.arange(0, 16)
        n_mask = idx < N
        nn_mask = n_mask[:, None] & n_mask[None, :]
        row = idx[:, None]
        col = idx[None, :]
        n64 = idx[None, :].to(tl.int64)

        scale = z64
        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
            scale = tl.maximum(scale, tl.max(tl.max(tl.abs(a_t), axis=0), axis=0))

        nonzero = scale > z64
        safe_scale = tl.where(nonzero, scale, o64)
        inv_scale = tl.where(nonzero, o64 / safe_scale, z64)

        G = tl.zeros([16, 16], dtype=tl.float64)
        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
            a_n = a_t * inv_scale
            G = tl.dot(tl.trans(a_n), a_n, acc=G)

        diag_mask = row == col
        off_mask = row != col
        anti_mask = (row + col) == 15
        pi_col = tl.where(col == 0, 0, tl.where(col == 15, 1, col + 1))
        q_diag_mask = row == pi_col
        q_anti_mask = (row + pi_col) == 15
        is_lo = idx < 8

        V = tl.where(diag_mask, o64, z64)
        eps_c = tl.full([], 1e-30, dtype=tl.float64)
        rot_tol = tl.full([], 1e-15, dtype=tl.float64)
        stop_tol = tl.full([], 1e-13, dtype=tl.float64)

        for _sw in range(MAX_SWEEPS):
            d_max = tl.max(tl.max(tl.where(diag_mask, tl.abs(G), z64), axis=0), axis=0)
            off_max = tl.max(tl.max(tl.where(off_mask, tl.abs(G), z64), axis=0), axis=0)
            if off_max > stop_tol * tl.maximum(d_max, eps_c):
                for _r in range(15):
                    d = tl.sum(tl.where(diag_mask, G, z64), axis=1)
                    d_rev = tl.sum(tl.where(anti_mask, d[None, :], z64), axis=1)
                    g_pq = tl.sum(tl.where(anti_mask, G, z64), axis=1)
                    active = tl.abs(g_pq) > (rot_tol * tl.maximum(tl.abs(d) + tl.abs(d_rev), eps_c))
                    safe_g = tl.where(active, g_pq, o64)
                    tau = (d_rev - d) / (two64 * safe_g)
                    sgn = tl.where(tau > z64, o64, tl.where(tau < z64, m1_64, tl.where(is_lo, o64, m1_64)))
                    t = tl.where(active, sgn / (tl.abs(tau) + tl.sqrt(o64 + tau * tau)), z64)
                    c = o64 / tl.sqrt(o64 + t * t)
                    s = t * c
                    Q = tl.where(q_diag_mask, c[:, None], z64) + tl.where(q_anti_mask, s[:, None], z64)
                    G = tl.dot(tl.trans(Q), tl.dot(G, Q))
                    V = tl.dot(V, Q)
                G = half64 * (G + tl.trans(G))

        ev = tl.sum(tl.where(diag_mask, G, z64), axis=1)
        ev_s = tl.where(n_mask, ev, tl.full([], -1e300, dtype=tl.float64))
        ev_s, V = _bitonic_stage_fp64(ev_s, V, idx, col, diag_mask, 2, 1)
        ev_s, V = _bitonic_stage_fp64(ev_s, V, idx, col, diag_mask, 4, 2)
        ev_s, V = _bitonic_stage_fp64(ev_s, V, idx, col, diag_mask, 4, 1)
        ev_s, V = _bitonic_stage_fp64(ev_s, V, idx, col, diag_mask, 8, 4)
        ev_s, V = _bitonic_stage_fp64(ev_s, V, idx, col, diag_mask, 8, 2)
        ev_s, V = _bitonic_stage_fp64(ev_s, V, idx, col, diag_mask, 8, 1)
        ev_s, V = _bitonic_stage_fp64(ev_s, V, idx, col, diag_mask, 16, 8)
        ev_s, V = _bitonic_stage_fp64(ev_s, V, idx, col, diag_mask, 16, 4)
        ev_s, V = _bitonic_stage_fp64(ev_s, V, idx, col, diag_mask, 16, 2)
        ev_s, V = _bitonic_stage_fp64(ev_s, V, idx, col, diag_mask, 16, 1)

        s_n = tl.sqrt(tl.maximum(tl.where(n_mask, ev_s, z64), z64))
        s_n_max = tl.max(s_n, axis=0)
        s_min_c = tl.full([], S_MIN, dtype=tl.float64)
        s_floor = tl.maximum(s_min_c * s_n_max, s_min_c)
        inv_sn = tl.where(n_mask & nonzero & (s_n > s_floor), o64 / tl.maximum(s_n, s_min_c), z64)

        s_out = s_n * scale
        tl.store(S_ptr + base_n + idx, s_out.to(S_ptr.dtype.element_ty), mask=n_mask)

        vh_out = tl.trans(V)
        tl.store(
            Vh_ptr + base_nn + row.to(tl.int64) * N + col,
            vh_out.to(Vh_ptr.dtype.element_ty),
            mask=nn_mask,
        )

        v_scaled = tl.where(nn_mask, V * inv_sn[None, :], z64)
        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            m64 = m_offs[:, None].to(tl.int64)
            a_idx = base_a + m64 * stride_am + n64 * stride_an
            u_idx = base_mn + m64 * N + col
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
            a_n = a_t * inv_scale
            u_t = tl.dot(a_n, v_scaled)
            tl.store(U_ptr + u_idx, u_t.to(U_ptr.dtype.element_ty), mask=mn_mask)

    @triton.jit
    def _jacobi16_polar_fp32_kernel(
        A_ptr,
        Q_ptr,
        M,
        N,
        stride_ab,
        stride_am,
        stride_an,
        BLOCK_M: tl.constexpr,
        MAX_SWEEPS: tl.constexpr,
        S_MIN: tl.constexpr,
    ):
        bid = tl.program_id(0).to(tl.int64)
        base_a = bid * stride_ab
        base_mn = bid * M * N

        idx = tl.arange(0, 16)
        n_mask = idx < N
        nn_mask = n_mask[:, None] & n_mask[None, :]
        row = idx[:, None]
        col = idx[None, :]
        n64 = idx[None, :].to(tl.int64)

        scale = tl.full([], 0.0, dtype=tl.float32)
        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
            scale = tl.maximum(scale, tl.max(tl.max(tl.abs(a_t), axis=0), axis=0))

        nonzero = scale > 0.0
        safe_scale = tl.where(nonzero, scale, 1.0)
        inv_scale = tl.where(nonzero, 1.0 / safe_scale, 0.0)

        G = tl.zeros([16, 16], dtype=tl.float32)
        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
            a_n = a_t * inv_scale
            G = tl.dot(tl.trans(a_n), a_n, acc=G, input_precision="ieee")

        diag_mask = row == col
        off_mask = row != col
        anti_mask = (row + col) == 15
        pi_col = tl.where(col == 0, 0, tl.where(col == 15, 1, col + 1))
        q_diag_mask = row == pi_col
        q_anti_mask = (row + pi_col) == 15
        is_lo = idx < 8

        V = tl.where(diag_mask, 1.0, 0.0).to(tl.float32)
        eps_c = tl.full([], 1e-14, dtype=tl.float32)
        rot_tol = tl.full([], 1e-7, dtype=tl.float32)
        stop_tol = tl.full([], 2e-6, dtype=tl.float32)

        for _sw in range(MAX_SWEEPS):
            d_max = tl.max(tl.max(tl.where(diag_mask, tl.abs(G), 0.0), axis=0), axis=0)
            off_max = tl.max(tl.max(tl.where(off_mask, tl.abs(G), 0.0), axis=0), axis=0)
            if off_max > stop_tol * tl.maximum(d_max, eps_c):
                for _r in range(15):
                    d = tl.sum(tl.where(diag_mask, G, 0.0), axis=1)
                    d_rev = tl.sum(tl.where(anti_mask, d[None, :], 0.0), axis=1)
                    g_pq = tl.sum(tl.where(anti_mask, G, 0.0), axis=1)
                    active = tl.abs(g_pq) > (rot_tol * tl.maximum(tl.abs(d) + tl.abs(d_rev), eps_c))
                    safe_g = tl.where(active, g_pq, 1.0)
                    tau = (d_rev - d) / (2.0 * safe_g)
                    sgn = tl.where(tau > 0.0, 1.0, tl.where(tau < 0.0, -1.0, tl.where(is_lo, 1.0, -1.0)))
                    t = tl.where(active, sgn / (tl.abs(tau) + tl.sqrt(1.0 + tau * tau)), 0.0)
                    c = 1.0 / tl.sqrt(1.0 + t * t)
                    s = t * c
                    Q = tl.where(q_diag_mask, c[:, None], 0.0) + tl.where(q_anti_mask, s[:, None], 0.0)
                    G = tl.dot(tl.trans(Q), tl.dot(G, Q, input_precision="ieee"), input_precision="ieee")
                    V = tl.dot(V, Q, input_precision="ieee")
                G = 0.5 * (G + tl.trans(G))

        # Sort-free Polar: P = V diag(inv_sn) V^T
        ev = tl.sum(tl.where(diag_mask, G, 0.0), axis=1)
        s_n = tl.sqrt(tl.maximum(tl.where(n_mask, ev, 0.0), 0.0))
        s_n_max = tl.max(s_n, axis=0)
        s_min_c = tl.full([], S_MIN, dtype=tl.float32)
        s_floor = tl.maximum(s_min_c * s_n_max, s_min_c)
        inv_sn = tl.where(n_mask & nonzero & (s_n > s_floor), 1.0 / tl.maximum(s_n, s_min_c), 0.0)
        V_act = tl.where(nn_mask, V, 0.0)
        p_mat = tl.dot(V_act * inv_sn[None, :], tl.trans(V_act), input_precision="ieee")

        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            m64 = m_offs[:, None].to(tl.int64)
            a_idx = base_a + m64 * stride_am + n64 * stride_an
            q_idx = base_mn + m64 * N + col
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
            a_n = a_t * inv_scale
            q_t = tl.dot(a_n, p_mat, input_precision="ieee")
            tl.store(Q_ptr + q_idx, q_t.to(Q_ptr.dtype.element_ty), mask=mn_mask)

    @triton.jit
    def _jacobi16_polar_fp64_kernel(
        A_ptr,
        Q_ptr,
        M,
        N,
        stride_ab,
        stride_am,
        stride_an,
        BLOCK_M: tl.constexpr,
        MAX_SWEEPS: tl.constexpr,
        S_MIN: tl.constexpr,
    ):
        bid = tl.program_id(0).to(tl.int64)
        base_a = bid * stride_ab
        base_mn = bid * M * N

        z64 = tl.full([], 0.0, dtype=tl.float64)
        o64 = tl.full([], 1.0, dtype=tl.float64)
        m1_64 = tl.full([], -1.0, dtype=tl.float64)
        two64 = tl.full([], 2.0, dtype=tl.float64)
        half64 = tl.full([], 0.5, dtype=tl.float64)

        idx = tl.arange(0, 16)
        n_mask = idx < N
        nn_mask = n_mask[:, None] & n_mask[None, :]
        row = idx[:, None]
        col = idx[None, :]
        n64 = idx[None, :].to(tl.int64)

        scale = z64
        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
            scale = tl.maximum(scale, tl.max(tl.max(tl.abs(a_t), axis=0), axis=0))

        nonzero = scale > z64
        safe_scale = tl.where(nonzero, scale, o64)
        inv_scale = tl.where(nonzero, o64 / safe_scale, z64)

        G = tl.zeros([16, 16], dtype=tl.float64)
        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
            a_n = a_t * inv_scale
            G = tl.dot(tl.trans(a_n), a_n, acc=G)

        diag_mask = row == col
        off_mask = row != col
        anti_mask = (row + col) == 15
        pi_col = tl.where(col == 0, 0, tl.where(col == 15, 1, col + 1))
        q_diag_mask = row == pi_col
        q_anti_mask = (row + pi_col) == 15
        is_lo = idx < 8

        V = tl.where(diag_mask, o64, z64)
        eps_c = tl.full([], 1e-30, dtype=tl.float64)
        rot_tol = tl.full([], 1e-15, dtype=tl.float64)
        stop_tol = tl.full([], 1e-13, dtype=tl.float64)

        for _sw in range(MAX_SWEEPS):
            d_max = tl.max(tl.max(tl.where(diag_mask, tl.abs(G), z64), axis=0), axis=0)
            off_max = tl.max(tl.max(tl.where(off_mask, tl.abs(G), z64), axis=0), axis=0)
            if off_max > stop_tol * tl.maximum(d_max, eps_c):
                for _r in range(15):
                    d = tl.sum(tl.where(diag_mask, G, z64), axis=1)
                    d_rev = tl.sum(tl.where(anti_mask, d[None, :], z64), axis=1)
                    g_pq = tl.sum(tl.where(anti_mask, G, z64), axis=1)
                    active = tl.abs(g_pq) > (rot_tol * tl.maximum(tl.abs(d) + tl.abs(d_rev), eps_c))
                    safe_g = tl.where(active, g_pq, o64)
                    tau = (d_rev - d) / (two64 * safe_g)
                    sgn = tl.where(tau > z64, o64, tl.where(tau < z64, m1_64, tl.where(is_lo, o64, m1_64)))
                    t = tl.where(active, sgn / (tl.abs(tau) + tl.sqrt(o64 + tau * tau)), z64)
                    c = o64 / tl.sqrt(o64 + t * t)
                    s = t * c
                    Q = tl.where(q_diag_mask, c[:, None], z64) + tl.where(q_anti_mask, s[:, None], z64)
                    G = tl.dot(tl.trans(Q), tl.dot(G, Q))
                    V = tl.dot(V, Q)
                G = half64 * (G + tl.trans(G))

        ev = tl.sum(tl.where(diag_mask, G, z64), axis=1)
        s_n = tl.sqrt(tl.maximum(tl.where(n_mask, ev, z64), z64))
        s_n_max = tl.max(s_n, axis=0)
        s_min_c = tl.full([], S_MIN, dtype=tl.float64)
        s_floor = tl.maximum(s_min_c * s_n_max, s_min_c)
        inv_sn = tl.where(n_mask & nonzero & (s_n > s_floor), o64 / tl.maximum(s_n, s_min_c), z64)
        V_act = tl.where(nn_mask, V, z64)
        p_mat = tl.dot(V_act * inv_sn[None, :], tl.trans(V_act))

        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            m64 = m_offs[:, None].to(tl.int64)
            a_idx = base_a + m64 * stride_am + n64 * stride_an
            q_idx = base_mn + m64 * N + col
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
            a_n = a_t * inv_scale
            q_t = tl.dot(a_n, p_mat)
            tl.store(Q_ptr + q_idx, q_t.to(Q_ptr.dtype.element_ty), mask=mn_mask)

    @triton.jit
    def _xor_swap_cols_16(X, STRIDE: tl.constexpr, mask_half):
        """Swap column pairs (i, i ^ STRIDE) of a [16, 16] register tile with ZERO tl.dot!"""
        if STRIDE == 2:
            xp = tl.permute(tl.reshape(X, (16, 4, 2, 2)), (0, 1, 3, 2))
            a, b = tl.split(xp)
            m = tl.reshape(mask_half, (4, 2))[None, :, :]
            a2 = tl.where(m, b, a)
            b2 = tl.where(m, a, b)
            return tl.reshape(tl.permute(tl.join(a2, b2), (0, 1, 3, 2)), (16, 16))
        if STRIDE == 4:
            xp = tl.permute(tl.reshape(X, (16, 2, 2, 4)), (0, 1, 3, 2))
            a, b = tl.split(xp)
            m = tl.reshape(mask_half, (2, 4))[None, :, :]
            a2 = tl.where(m, b, a)
            b2 = tl.where(m, a, b)
            return tl.reshape(tl.permute(tl.join(a2, b2), (0, 1, 3, 2)), (16, 16))
        # STRIDE == 8
        xp = tl.permute(tl.reshape(X, (16, 2, 8)), (0, 2, 1))
        a, b = tl.split(xp)
        m = mask_half[None, :]
        a2 = tl.where(m, b, a)
        b2 = tl.where(m, a, b)
        return tl.reshape(tl.permute(tl.join(a2, b2), (0, 2, 1)), (16, 16))

    @triton.jit
    def _rotate_perm_ab_16(a, b, c, s, m1, m2, m4, m8):
        """Apply 8 disjoint 2x2 Givens rotations on pre-split (a, b) [16, 8] + exact 120/120 15-cycle Pi."""
        a_r = c[None, :] * a - s[None, :] * b
        b_r = s[None, :] * a + c[None, :] * b
        # Fuse stride-1 swap M1 into Givens output for FREE (minimal live register footprint!)
        m1_b = m1[None, :]
        a_p = tl.where(m1_b, b_r, a_r)
        b_p = tl.where(m1_b, a_r, b_r)
        Y = tl.reshape(tl.join(a_p, b_p), (16, 16))
        Y = _xor_swap_cols_16(Y, 2, m2)
        Y = _xor_swap_cols_16(Y, 4, m4)
        Y = _xor_swap_cols_16(Y, 8, m8)
        return Y

    @triton.jit
    def _apply_givens_perm_cols_16(X, c, s, m1, m2, m4, m8):
        """Apply 8 disjoint 2x2 Givens rotations (2k, 2k+1) + exact 120/120 15-cycle Pi with ZERO tl.dot!"""
        a, b = tl.split(tl.reshape(X, (16, 8, 2)))
        return _rotate_perm_ab_16(a, b, c, s, m1, m2, m4, m8)

    @triton.jit
    def _bitonic_nodot_stage_16(ev, V, K_SIZE: tl.constexpr, J_STEP: tl.constexpr):
        """Register-only bitonic sort stage for (ev[16], V[16, 16]) with ZERO tl.dot and ZERO tl.sum!"""
        if J_STEP == 1:
            ev_lo, ev_hi = tl.split(tl.reshape(ev, (8, 2)))
            lo_idx = tl.arange(0, 8) * 2
            dir_desc = (lo_idx & K_SIZE) == 0
            do_swap = tl.where(dir_desc, ev_lo < ev_hi, ev_lo > ev_hi)
            ev_out = tl.reshape(
                tl.join(tl.where(do_swap, ev_hi, ev_lo), tl.where(do_swap, ev_lo, ev_hi)),
                (16,),
            )
            va, vb = tl.split(tl.reshape(V, (16, 8, 2)))
            sw = do_swap[None, :]
            V_out = tl.reshape(tl.join(tl.where(sw, vb, va), tl.where(sw, va, vb)), (16, 16))
            return ev_out, V_out
        if J_STEP == 2:
            ev_lo, ev_hi = tl.split(tl.permute(tl.reshape(ev, (4, 2, 2)), (0, 2, 1)))
            lo_idx = tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 2)[None, :]
            dir_desc = (lo_idx & K_SIZE) == 0
            do_swap = tl.where(dir_desc, ev_lo < ev_hi, ev_lo > ev_hi)
            ev_out = tl.reshape(
                tl.permute(
                    tl.join(tl.where(do_swap, ev_hi, ev_lo), tl.where(do_swap, ev_lo, ev_hi)),
                    (0, 2, 1),
                ),
                (16,),
            )
            va, vb = tl.split(tl.permute(tl.reshape(V, (16, 4, 2, 2)), (0, 1, 3, 2)))
            sw = do_swap[None, :, :]
            V_out = tl.reshape(
                tl.permute(tl.join(tl.where(sw, vb, va), tl.where(sw, va, vb)), (0, 1, 3, 2)),
                (16, 16),
            )
            return ev_out, V_out
        if J_STEP == 4:
            ev_lo, ev_hi = tl.split(tl.permute(tl.reshape(ev, (2, 2, 4)), (0, 2, 1)))
            lo_idx = tl.arange(0, 2)[:, None] * 8 + tl.arange(0, 4)[None, :]
            dir_desc = (lo_idx & K_SIZE) == 0
            do_swap = tl.where(dir_desc, ev_lo < ev_hi, ev_lo > ev_hi)
            ev_out = tl.reshape(
                tl.permute(
                    tl.join(tl.where(do_swap, ev_hi, ev_lo), tl.where(do_swap, ev_lo, ev_hi)),
                    (0, 2, 1),
                ),
                (16,),
            )
            va, vb = tl.split(tl.permute(tl.reshape(V, (16, 2, 2, 4)), (0, 1, 3, 2)))
            sw = do_swap[None, :, :]
            V_out = tl.reshape(
                tl.permute(tl.join(tl.where(sw, vb, va), tl.where(sw, va, vb)), (0, 1, 3, 2)),
                (16, 16),
            )
            return ev_out, V_out
        # J_STEP == 8
        ev_lo, ev_hi = tl.split(tl.permute(tl.reshape(ev, (2, 8)), (1, 0)))
        lo_idx = tl.arange(0, 8)
        dir_desc = (lo_idx & K_SIZE) == 0
        do_swap = tl.where(dir_desc, ev_lo < ev_hi, ev_lo > ev_hi)
        ev_out = tl.reshape(
            tl.permute(
                tl.join(tl.where(do_swap, ev_hi, ev_lo), tl.where(do_swap, ev_lo, ev_hi)),
                (1, 0),
            ),
            (16,),
        )
        va, vb = tl.split(tl.permute(tl.reshape(V, (16, 2, 8)), (0, 2, 1)))
        sw = do_swap[None, :]
        V_out = tl.reshape(
            tl.permute(tl.join(tl.where(sw, vb, va), tl.where(sw, va, vb)), (0, 2, 1)),
            (16, 16),
        )
        return ev_out, V_out

    @triton.jit
    def _bjacobi16_svd_fp32_kernel(
        A_ptr,
        U_ptr,
        S_ptr,
        Vh_ptr,
        M,
        N,
        stride_ab,
        stride_am,
        stride_an,
        BLOCK_M: tl.constexpr,
        MAX_SWEEPS: tl.constexpr,
        S_MIN: tl.constexpr,
    ):
        bid = tl.program_id(0).to(tl.int64)
        base_a = bid * stride_ab
        base_mn = bid * M * N
        base_nn = bid * N * N
        base_n = bid * N

        idx = tl.arange(0, 16)
        n_mask = idx < N
        nn_mask = n_mask[:, None] & n_mask[None, :]
        row = idx[:, None]
        col = idx[None, :]
        n64 = idx[None, :].to(tl.int64)

        scale = tl.full([], 0.0, dtype=tl.float32)
        G = tl.zeros([16, 16], dtype=tl.float32)
        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
            scale = tl.maximum(scale, tl.max(tl.max(tl.abs(a_t), axis=0), axis=0))
            G = tl.dot(tl.trans(a_t), a_t, acc=G, input_precision="ieee")

        nonzero = scale > 0.0
        safe_scale = tl.where(nonzero, scale, 1.0)
        inv_scale = tl.where(nonzero, 1.0 / safe_scale, 0.0)
        need_rescale = tl.where(nonzero & ((scale > 1e14) | (scale < 1e-12)), tl.full([], 1, dtype=tl.int32), tl.full([], 0, dtype=tl.int32))
        if need_rescale != 0:
            G = tl.zeros([16, 16], dtype=tl.float32)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
                a_n = a_t * inv_scale
                G = tl.dot(tl.trans(a_n), a_n, acc=G, input_precision="ieee")
        else:
            G = G * (inv_scale * inv_scale)

        # Zero-tl.dot Butterfly-Jacobi-16 eigensolver (exact 120/120 15-round Circle Tournament!)
        diag_mask = row == col
        off_mask = row != col
        k8 = tl.arange(0, 8)
        pair_mask = (row >> 1) == k8[None, :]
        m1 = (k8 == 2) | (k8 == 5) | (k8 == 6)
        m2 = (k8 == 2) | (k8 == 5) | (k8 == 7)
        m4 = (k8 == 2) | (k8 == 4) | (k8 == 7)
        m8 = (k8 == 1) | (k8 == 3) | (k8 == 5) | (k8 == 6) | (k8 == 7)

        V = tl.where(diag_mask, 1.0, 0.0).to(tl.float32)
        eps_c = tl.full([], 1e-14, dtype=tl.float32)
        rot_tol = tl.full([], 1e-7, dtype=tl.float32)
        stop_tol = tl.full([], 2e-6, dtype=tl.float32)
        # Monotonic pre-loop g_stop (d_max is non-decreasing under Jacobi) + early-exit flag
        d_max_0 = tl.max(tl.max(tl.where(diag_mask, tl.abs(G), 0.0), axis=0), axis=0)
        g_stop = stop_tol * tl.maximum(d_max_0, eps_c)
        one_i32 = tl.full([], 1, dtype=tl.int32)
        zero_i32 = tl.full([], 0, dtype=tl.int32)
        active_sw = one_i32

        for _sw in range(MAX_SWEEPS):
            if active_sw != 0:
                off_max = tl.max(tl.max(tl.where(off_mask, tl.abs(G), 0.0), axis=0), axis=0)
                active_sw = tl.where(off_max > g_stop, one_i32, zero_i32)
                if active_sw != 0:
                    for _r in range(15):
                        a, b = tl.split(tl.reshape(G, (16, 8, 2)))
                        ag_vec = tl.sum(tl.where(pair_mask, a, 0.0), axis=1)
                        bg_vec = tl.sum(tl.where(pair_mask, b, 0.0), axis=1)
                        d_e, g_qp = tl.split(tl.reshape(ag_vec, (8, 2)))
                        g_pq_b, d_o = tl.split(tl.reshape(bg_vec, (8, 2)))
                        g_pq = 0.5 * (g_pq_b + g_qp)
                        abs_g = tl.abs(g_pq)
                        active = (abs_g > (rot_tol * (tl.abs(d_e) + tl.abs(d_o)))) & (abs_g > 1e-15)
                        h = 0.5 * (d_o - d_e)
                        r = tl.sqrt(h * h + g_pq * g_pq)
                        den = r + tl.abs(h)
                        sgn_h = tl.where(h >= 0.0, 1.0, -1.0)
                        inv_norm = tl.where(active, tl.rsqrt(tl.maximum(2.0 * r * den, 1e-30)), 0.0)
                        c = tl.where(active, den * inv_norm, 1.0)
                        s = sgn_h * g_pq * inv_norm
                        G = _rotate_perm_ab_16(a, b, c, s, m1, m2, m4, m8)
                        G = tl.trans(_apply_givens_perm_cols_16(tl.trans(G), c, s, m1, m2, m4, m8))
                        V = _apply_givens_perm_cols_16(V, c, s, m1, m2, m4, m8)
                    G = 0.5 * (G + tl.trans(G))

        # Zero-tl.dot 10-stage Bitonic descending sort
        ev = tl.sum(tl.where(diag_mask, G, 0.0), axis=1)
        ev_s = tl.where(n_mask, ev, -1e30)
        ev_s, V = _bitonic_nodot_stage_16(ev_s, V, 2, 1)
        ev_s, V = _bitonic_nodot_stage_16(ev_s, V, 4, 2)
        ev_s, V = _bitonic_nodot_stage_16(ev_s, V, 4, 1)
        ev_s, V = _bitonic_nodot_stage_16(ev_s, V, 8, 4)
        ev_s, V = _bitonic_nodot_stage_16(ev_s, V, 8, 2)
        ev_s, V = _bitonic_nodot_stage_16(ev_s, V, 8, 1)
        ev_s, V = _bitonic_nodot_stage_16(ev_s, V, 16, 8)
        ev_s, V = _bitonic_nodot_stage_16(ev_s, V, 16, 4)
        ev_s, V = _bitonic_nodot_stage_16(ev_s, V, 16, 2)
        ev_s, V = _bitonic_nodot_stage_16(ev_s, V, 16, 1)

        s_n = tl.sqrt(tl.maximum(tl.where(n_mask, ev_s, 0.0), 0.0))
        s_n_max = tl.max(s_n, axis=0)
        s_min_c = tl.full([], S_MIN, dtype=tl.float32)
        s_floor = tl.maximum(s_min_c * s_n_max, s_min_c)
        inv_sn = tl.where(n_mask & nonzero & (s_n > s_floor), 1.0 / tl.maximum(s_n, s_min_c), 0.0)

        s_out = s_n * scale
        tl.store(S_ptr + base_n + idx, s_out.to(S_ptr.dtype.element_ty), mask=n_mask)

        vh_out = tl.trans(V)
        tl.store(
            Vh_ptr + base_nn + row.to(tl.int64) * N + col,
            vh_out.to(Vh_ptr.dtype.element_ty),
            mask=nn_mask,
        )

        v_scaled = tl.where(nn_mask, V * (inv_sn * inv_scale)[None, :], 0.0)
        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            m64 = m_offs[:, None].to(tl.int64)
            a_idx = base_a + m64 * stride_am + n64 * stride_an
            u_idx = base_mn + m64 * N + col
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
            u_t = tl.dot(a_t, v_scaled, input_precision="ieee")
            tl.store(U_ptr + u_idx, u_t.to(U_ptr.dtype.element_ty), mask=mn_mask)

    @triton.jit
    def _bjacobi16_svd_fp64_kernel(
        A_ptr,
        U_ptr,
        S_ptr,
        Vh_ptr,
        M,
        N,
        stride_ab,
        stride_am,
        stride_an,
        BLOCK_M: tl.constexpr,
        MAX_SWEEPS: tl.constexpr,
        S_MIN: tl.constexpr,
        SPEC_1PASS: tl.constexpr = False,
    ):
        bid = tl.program_id(0).to(tl.int64)
        base_a = bid * stride_ab
        base_mn = bid * M * N
        base_nn = bid * N * N
        base_n = bid * N

        z64 = tl.full([], 0.0, dtype=tl.float64)
        o64 = tl.full([], 1.0, dtype=tl.float64)
        m1_64 = tl.full([], -1.0, dtype=tl.float64)
        two64 = tl.full([], 2.0, dtype=tl.float64)
        half64 = tl.full([], 0.5, dtype=tl.float64)

        idx = tl.arange(0, 16)
        n_mask = idx < N
        nn_mask = n_mask[:, None] & n_mask[None, :]
        row = idx[:, None]
        col = idx[None, :]
        n64 = idx[None, :].to(tl.int64)

        if SPEC_1PASS:
            scale = z64
            G = tl.zeros([16, 16], dtype=tl.float64)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
                scale = tl.maximum(scale, tl.max(tl.max(tl.abs(a_t), axis=0), axis=0))
                G = tl.dot(tl.trans(a_t), a_t, acc=G)

            nonzero = scale > z64
            safe_scale = tl.where(nonzero, scale, o64)
            inv_scale = tl.where(nonzero, o64 / safe_scale, z64)
            hi_safe64 = tl.full([], 1e120, dtype=tl.float64)
            lo_safe64 = tl.full([], 1e-110, dtype=tl.float64)
            need_rescale = tl.where(nonzero & ((scale > hi_safe64) | (scale < lo_safe64)), tl.full([], 1, dtype=tl.int32), tl.full([], 0, dtype=tl.int32))
            if need_rescale != 0:
                G = tl.zeros([16, 16], dtype=tl.float64)
                for m0 in range(0, M, BLOCK_M):
                    m_offs = m0 + tl.arange(0, BLOCK_M)
                    mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                    a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                    a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
                    a_n = a_t * inv_scale
                    G = tl.dot(tl.trans(a_n), a_n, acc=G)
            else:
                G = G * (inv_scale * inv_scale)
        else:
            scale = z64
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
                scale = tl.maximum(scale, tl.max(tl.max(tl.abs(a_t), axis=0), axis=0))
            nonzero = scale > z64
            safe_scale = tl.where(nonzero, scale, o64)
            inv_scale = tl.where(nonzero, o64 / safe_scale, z64)
            G = tl.zeros([16, 16], dtype=tl.float64)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
                a_n = a_t * inv_scale
                G = tl.dot(tl.trans(a_n), a_n, acc=G)

        diag_mask = row == col
        off_mask = row != col
        k8 = tl.arange(0, 8)
        pair_mask = (row >> 1) == k8[None, :]
        m1 = (k8 == 2) | (k8 == 5) | (k8 == 6)
        m2 = (k8 == 2) | (k8 == 5) | (k8 == 7)
        m4 = (k8 == 2) | (k8 == 4) | (k8 == 7)
        m8 = (k8 == 1) | (k8 == 3) | (k8 == 5) | (k8 == 6) | (k8 == 7)

        V = tl.where(diag_mask, o64, z64)
        eps_c = tl.full([], 1e-30, dtype=tl.float64)
        rot_tol = tl.full([], 1e-15, dtype=tl.float64)
        stop_tol = tl.full([], 1e-13, dtype=tl.float64)
        min_g64 = tl.full([], 1e-100, dtype=tl.float64)
        min_n2_64 = tl.full([], 1e-200, dtype=tl.float64)
        # Monotonic pre-loop g_stop (d_max is non-decreasing under Jacobi) + early-exit flag
        d_max_0 = tl.max(tl.max(tl.where(diag_mask, tl.abs(G), z64), axis=0), axis=0)
        g_stop = stop_tol * tl.maximum(d_max_0, eps_c)
        one_i32 = tl.full([], 1, dtype=tl.int32)
        zero_i32 = tl.full([], 0, dtype=tl.int32)
        active_sw = one_i32

        for _sw in range(MAX_SWEEPS):
            if active_sw != 0:
                off_max = tl.max(tl.max(tl.where(off_mask, tl.abs(G), z64), axis=0), axis=0)
                active_sw = tl.where(off_max > g_stop, one_i32, zero_i32)
                if active_sw != 0:
                    for _r in range(15):
                        a, b = tl.split(tl.reshape(G, (16, 8, 2)))
                        ag_vec = tl.sum(tl.where(pair_mask, a, z64), axis=1)
                        bg_vec = tl.sum(tl.where(pair_mask, b, z64), axis=1)
                        d_e, g_qp = tl.split(tl.reshape(ag_vec, (8, 2)))
                        g_pq_b, d_o = tl.split(tl.reshape(bg_vec, (8, 2)))
                        g_pq = half64 * (g_pq_b + g_qp)
                        abs_g = tl.abs(g_pq)
                        active = (abs_g > (rot_tol * (tl.abs(d_e) + tl.abs(d_o)))) & (abs_g > min_g64)
                        h = half64 * (d_o - d_e)
                        r = tl.sqrt(h * h + g_pq * g_pq)
                        den = r + tl.abs(h)
                        sgn_h = tl.where(h >= z64, o64, m1_64)
                        inv_norm = tl.where(active, o64 / tl.sqrt(tl.maximum(two64 * r * den, min_n2_64)), z64)
                        c = tl.where(active, den * inv_norm, o64)
                        s = sgn_h * g_pq * inv_norm
                        G = _rotate_perm_ab_16(a, b, c, s, m1, m2, m4, m8)
                        G = tl.trans(_apply_givens_perm_cols_16(tl.trans(G), c, s, m1, m2, m4, m8))
                        V = _apply_givens_perm_cols_16(V, c, s, m1, m2, m4, m8)
                    G = half64 * (G + tl.trans(G))

        ev = tl.sum(tl.where(diag_mask, G, z64), axis=1)
        ev_s = tl.where(n_mask, ev, tl.full([], -1e300, dtype=tl.float64))
        ev_s, V = _bitonic_nodot_stage_16(ev_s, V, 2, 1)
        ev_s, V = _bitonic_nodot_stage_16(ev_s, V, 4, 2)
        ev_s, V = _bitonic_nodot_stage_16(ev_s, V, 4, 1)
        ev_s, V = _bitonic_nodot_stage_16(ev_s, V, 8, 4)
        ev_s, V = _bitonic_nodot_stage_16(ev_s, V, 8, 2)
        ev_s, V = _bitonic_nodot_stage_16(ev_s, V, 8, 1)
        ev_s, V = _bitonic_nodot_stage_16(ev_s, V, 16, 8)
        ev_s, V = _bitonic_nodot_stage_16(ev_s, V, 16, 4)
        ev_s, V = _bitonic_nodot_stage_16(ev_s, V, 16, 2)
        ev_s, V = _bitonic_nodot_stage_16(ev_s, V, 16, 1)

        s_n = tl.sqrt(tl.maximum(tl.where(n_mask, ev_s, z64), z64))
        s_n_max = tl.max(s_n, axis=0)
        s_min_c = tl.full([], S_MIN, dtype=tl.float64)
        s_floor = tl.maximum(s_min_c * s_n_max, s_min_c)
        inv_sn = tl.where(n_mask & nonzero & (s_n > s_floor), o64 / tl.maximum(s_n, s_min_c), z64)

        s_out = s_n * scale
        tl.store(S_ptr + base_n + idx, s_out.to(S_ptr.dtype.element_ty), mask=n_mask)

        vh_out = tl.trans(V)
        tl.store(
            Vh_ptr + base_nn + row.to(tl.int64) * N + col,
            vh_out.to(Vh_ptr.dtype.element_ty),
            mask=nn_mask,
        )

        v_scaled = tl.where(nn_mask, V * inv_sn[None, :], z64)
        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            m64 = m_offs[:, None].to(tl.int64)
            a_idx = base_a + m64 * stride_am + n64 * stride_an
            u_idx = base_mn + m64 * N + col
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
            a_n = a_t * inv_scale
            u_t = tl.dot(a_n, v_scaled)
            tl.store(U_ptr + u_idx, u_t.to(U_ptr.dtype.element_ty), mask=mn_mask)

    @triton.jit
    def _bjacobi16_polar_fp32_kernel(
        A_ptr,
        Q_ptr,
        M,
        N,
        stride_ab,
        stride_am,
        stride_an,
        BLOCK_M: tl.constexpr,
        MAX_SWEEPS: tl.constexpr,
        S_MIN: tl.constexpr,
    ):
        bid = tl.program_id(0).to(tl.int64)
        base_a = bid * stride_ab
        base_mn = bid * M * N

        idx = tl.arange(0, 16)
        n_mask = idx < N
        nn_mask = n_mask[:, None] & n_mask[None, :]
        row = idx[:, None]
        col = idx[None, :]
        n64 = idx[None, :].to(tl.int64)

        scale = tl.full([], 0.0, dtype=tl.float32)
        G = tl.zeros([16, 16], dtype=tl.float32)
        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
            scale = tl.maximum(scale, tl.max(tl.max(tl.abs(a_t), axis=0), axis=0))
            G = tl.dot(tl.trans(a_t), a_t, acc=G, input_precision="ieee")

        nonzero = scale > 0.0
        safe_scale = tl.where(nonzero, scale, 1.0)
        inv_scale = tl.where(nonzero, 1.0 / safe_scale, 0.0)
        need_rescale = tl.where(nonzero & ((scale > 1e14) | (scale < 1e-12)), tl.full([], 1, dtype=tl.int32), tl.full([], 0, dtype=tl.int32))
        if need_rescale != 0:
            G = tl.zeros([16, 16], dtype=tl.float32)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
                a_n = a_t * inv_scale
                G = tl.dot(tl.trans(a_n), a_n, acc=G, input_precision="ieee")
        else:
            G = G * (inv_scale * inv_scale)

        diag_mask = row == col
        off_mask = row != col
        k8 = tl.arange(0, 8)
        pair_mask = (row >> 1) == k8[None, :]
        m1 = (k8 == 2) | (k8 == 5) | (k8 == 6)
        m2 = (k8 == 2) | (k8 == 5) | (k8 == 7)
        m4 = (k8 == 2) | (k8 == 4) | (k8 == 7)
        m8 = (k8 == 1) | (k8 == 3) | (k8 == 5) | (k8 == 6) | (k8 == 7)

        V = tl.where(diag_mask, 1.0, 0.0).to(tl.float32)
        eps_c = tl.full([], 1e-14, dtype=tl.float32)
        rot_tol = tl.full([], 1e-7, dtype=tl.float32)
        stop_tol = tl.full([], 2e-6, dtype=tl.float32)
        # Monotonic pre-loop g_stop (d_max is non-decreasing under Jacobi) + early-exit flag
        d_max_0 = tl.max(tl.max(tl.where(diag_mask, tl.abs(G), 0.0), axis=0), axis=0)
        g_stop = stop_tol * tl.maximum(d_max_0, eps_c)
        one_i32 = tl.full([], 1, dtype=tl.int32)
        zero_i32 = tl.full([], 0, dtype=tl.int32)
        active_sw = one_i32

        for _sw in range(MAX_SWEEPS):
            if active_sw != 0:
                off_max = tl.max(tl.max(tl.where(off_mask, tl.abs(G), 0.0), axis=0), axis=0)
                active_sw = tl.where(off_max > g_stop, one_i32, zero_i32)
                if active_sw != 0:
                    for _r in range(15):
                        a, b = tl.split(tl.reshape(G, (16, 8, 2)))
                        ag_vec = tl.sum(tl.where(pair_mask, a, 0.0), axis=1)
                        bg_vec = tl.sum(tl.where(pair_mask, b, 0.0), axis=1)
                        d_e, g_qp = tl.split(tl.reshape(ag_vec, (8, 2)))
                        g_pq_b, d_o = tl.split(tl.reshape(bg_vec, (8, 2)))
                        g_pq = 0.5 * (g_pq_b + g_qp)
                        abs_g = tl.abs(g_pq)
                        active = (abs_g > (rot_tol * (tl.abs(d_e) + tl.abs(d_o)))) & (abs_g > 1e-15)
                        h = 0.5 * (d_o - d_e)
                        r = tl.sqrt(h * h + g_pq * g_pq)
                        den = r + tl.abs(h)
                        sgn_h = tl.where(h >= 0.0, 1.0, -1.0)
                        inv_norm = tl.where(active, tl.rsqrt(tl.maximum(2.0 * r * den, 1e-30)), 0.0)
                        c = tl.where(active, den * inv_norm, 1.0)
                        s = sgn_h * g_pq * inv_norm
                        G = _rotate_perm_ab_16(a, b, c, s, m1, m2, m4, m8)
                        G = tl.trans(_apply_givens_perm_cols_16(tl.trans(G), c, s, m1, m2, m4, m8))
                        V = _apply_givens_perm_cols_16(V, c, s, m1, m2, m4, m8)
                    G = 0.5 * (G + tl.trans(G))

        ev = tl.sum(tl.where(diag_mask, G, 0.0), axis=1)
        s_n = tl.sqrt(tl.maximum(tl.where(n_mask, ev, 0.0), 0.0))
        s_n_max = tl.max(s_n, axis=0)
        s_min_c = tl.full([], S_MIN, dtype=tl.float32)
        s_floor = tl.maximum(s_min_c * s_n_max, s_min_c)
        inv_sn = tl.where(n_mask & nonzero & (s_n > s_floor), 1.0 / tl.maximum(s_n, s_min_c), 0.0)
        V_act = tl.where(nn_mask, V, 0.0)
        p_mat = tl.dot(V_act * (inv_sn * inv_scale)[None, :], tl.trans(V_act), input_precision="ieee")

        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            m64 = m_offs[:, None].to(tl.int64)
            a_idx = base_a + m64 * stride_am + n64 * stride_an
            q_idx = base_mn + m64 * N + col
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
            q_t = tl.dot(a_t, p_mat, input_precision="ieee")
            tl.store(Q_ptr + q_idx, q_t.to(Q_ptr.dtype.element_ty), mask=mn_mask)

    @triton.jit
    def _bjacobi16_polar_fp64_kernel(
        A_ptr,
        Q_ptr,
        M,
        N,
        stride_ab,
        stride_am,
        stride_an,
        BLOCK_M: tl.constexpr,
        MAX_SWEEPS: tl.constexpr,
        S_MIN: tl.constexpr,
        SPEC_1PASS: tl.constexpr = False,
    ):
        bid = tl.program_id(0).to(tl.int64)
        base_a = bid * stride_ab
        base_mn = bid * M * N

        z64 = tl.full([], 0.0, dtype=tl.float64)
        o64 = tl.full([], 1.0, dtype=tl.float64)
        m1_64 = tl.full([], -1.0, dtype=tl.float64)
        two64 = tl.full([], 2.0, dtype=tl.float64)
        half64 = tl.full([], 0.5, dtype=tl.float64)

        idx = tl.arange(0, 16)
        n_mask = idx < N
        nn_mask = n_mask[:, None] & n_mask[None, :]
        row = idx[:, None]
        col = idx[None, :]
        n64 = idx[None, :].to(tl.int64)

        if SPEC_1PASS:
            scale = z64
            G = tl.zeros([16, 16], dtype=tl.float64)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
                scale = tl.maximum(scale, tl.max(tl.max(tl.abs(a_t), axis=0), axis=0))
                G = tl.dot(tl.trans(a_t), a_t, acc=G)

            nonzero = scale > z64
            safe_scale = tl.where(nonzero, scale, o64)
            inv_scale = tl.where(nonzero, o64 / safe_scale, z64)
            hi_safe64 = tl.full([], 1e120, dtype=tl.float64)
            lo_safe64 = tl.full([], 1e-110, dtype=tl.float64)
            need_rescale = tl.where(nonzero & ((scale > hi_safe64) | (scale < lo_safe64)), tl.full([], 1, dtype=tl.int32), tl.full([], 0, dtype=tl.int32))
            if need_rescale != 0:
                G = tl.zeros([16, 16], dtype=tl.float64)
                for m0 in range(0, M, BLOCK_M):
                    m_offs = m0 + tl.arange(0, BLOCK_M)
                    mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                    a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                    a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
                    a_n = a_t * inv_scale
                    G = tl.dot(tl.trans(a_n), a_n, acc=G)
            else:
                G = G * (inv_scale * inv_scale)
        else:
            scale = z64
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
                scale = tl.maximum(scale, tl.max(tl.max(tl.abs(a_t), axis=0), axis=0))
            nonzero = scale > z64
            safe_scale = tl.where(nonzero, scale, o64)
            inv_scale = tl.where(nonzero, o64 / safe_scale, z64)
            G = tl.zeros([16, 16], dtype=tl.float64)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
                a_n = a_t * inv_scale
                G = tl.dot(tl.trans(a_n), a_n, acc=G)

        diag_mask = row == col
        off_mask = row != col
        k8 = tl.arange(0, 8)
        pair_mask = (row >> 1) == k8[None, :]
        m1 = (k8 == 2) | (k8 == 5) | (k8 == 6)
        m2 = (k8 == 2) | (k8 == 5) | (k8 == 7)
        m4 = (k8 == 2) | (k8 == 4) | (k8 == 7)
        m8 = (k8 == 1) | (k8 == 3) | (k8 == 5) | (k8 == 6) | (k8 == 7)

        V = tl.where(diag_mask, o64, z64)
        eps_c = tl.full([], 1e-30, dtype=tl.float64)
        rot_tol = tl.full([], 1e-15, dtype=tl.float64)
        stop_tol = tl.full([], 1e-13, dtype=tl.float64)
        min_g64 = tl.full([], 1e-100, dtype=tl.float64)
        min_n2_64 = tl.full([], 1e-200, dtype=tl.float64)
        # Monotonic pre-loop g_stop (d_max is non-decreasing under Jacobi) + early-exit flag
        d_max_0 = tl.max(tl.max(tl.where(diag_mask, tl.abs(G), z64), axis=0), axis=0)
        g_stop = stop_tol * tl.maximum(d_max_0, eps_c)
        one_i32 = tl.full([], 1, dtype=tl.int32)
        zero_i32 = tl.full([], 0, dtype=tl.int32)
        active_sw = one_i32

        for _sw in range(MAX_SWEEPS):
            if active_sw != 0:
                off_max = tl.max(tl.max(tl.where(off_mask, tl.abs(G), z64), axis=0), axis=0)
                active_sw = tl.where(off_max > g_stop, one_i32, zero_i32)
                if active_sw != 0:
                    for _r in range(15):
                        a, b = tl.split(tl.reshape(G, (16, 8, 2)))
                        ag_vec = tl.sum(tl.where(pair_mask, a, z64), axis=1)
                        bg_vec = tl.sum(tl.where(pair_mask, b, z64), axis=1)
                        d_e, g_qp = tl.split(tl.reshape(ag_vec, (8, 2)))
                        g_pq_b, d_o = tl.split(tl.reshape(bg_vec, (8, 2)))
                        g_pq = half64 * (g_pq_b + g_qp)
                        abs_g = tl.abs(g_pq)
                        active = (abs_g > (rot_tol * (tl.abs(d_e) + tl.abs(d_o)))) & (abs_g > min_g64)
                        h = half64 * (d_o - d_e)
                        r = tl.sqrt(h * h + g_pq * g_pq)
                        den = r + tl.abs(h)
                        sgn_h = tl.where(h >= z64, o64, m1_64)
                        inv_norm = tl.where(active, o64 / tl.sqrt(tl.maximum(two64 * r * den, min_n2_64)), z64)
                        c = tl.where(active, den * inv_norm, o64)
                        s = sgn_h * g_pq * inv_norm
                        G = _rotate_perm_ab_16(a, b, c, s, m1, m2, m4, m8)
                        G = tl.trans(_apply_givens_perm_cols_16(tl.trans(G), c, s, m1, m2, m4, m8))
                        V = _apply_givens_perm_cols_16(V, c, s, m1, m2, m4, m8)
                    G = half64 * (G + tl.trans(G))

        ev = tl.sum(tl.where(diag_mask, G, z64), axis=1)
        s_n = tl.sqrt(tl.maximum(tl.where(n_mask, ev, z64), z64))
        s_n_max = tl.max(s_n, axis=0)
        s_min_c = tl.full([], S_MIN, dtype=tl.float64)
        s_floor = tl.maximum(s_min_c * s_n_max, s_min_c)
        inv_sn = tl.where(n_mask & nonzero & (s_n > s_floor), o64 / tl.maximum(s_n, s_min_c), z64)
        V_act = tl.where(nn_mask, V, z64)
        p_mat = tl.dot(V_act * inv_sn[None, :], tl.trans(V_act))

        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            m64 = m_offs[:, None].to(tl.int64)
            a_idx = base_a + m64 * stride_am + n64 * stride_an
            q_idx = base_mn + m64 * N + col
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
            a_n = a_t * inv_scale
            q_t = tl.dot(a_n, p_mat)
            tl.store(Q_ptr + q_idx, q_t.to(Q_ptr.dtype.element_ty), mask=mn_mask)

    # =========================================================================
    # 5-Stage Zero-tl.dot Butterfly-Jacobi-32 (Exact 496/496 31-Round Tournament!)
    # Masks (m1=0x3980, m2=0x6FC6, m4=0x2E6F, m8=0x2AED, m16=0x368D):
    #   - Exact 496/496 pairs in 31 rounds, returns to exact identity at round 31
    #   - Fuses m1 into Givens for FREE + 4 paired self-inverse XOR-swaps (0 unpaired permutes!)
    #   - Single rolled `for _r in range(31):` loop (~25x smaller SASS than unrolled hjacobi32!)
    # =========================================================================

    @triton.jit
    def _xor_swap_cols_32(X, STRIDE: tl.constexpr, mask_half):
        """Swap column pairs (i, i ^ STRIDE) of a [32, 32] register tile with paired inverse permute."""
        if STRIDE == 2:
            xp = tl.permute(tl.reshape(X, (32, 8, 2, 2)), (0, 1, 3, 2))
            a, b = tl.split(xp)
            m = tl.reshape(mask_half, (8, 2))[None, :, :]
            a2 = tl.where(m, b, a)
            b2 = tl.where(m, a, b)
            out = tl.reshape(tl.permute(tl.join(a2, b2), (0, 1, 3, 2)), (32, 32))
        elif STRIDE == 4:
            xp = tl.permute(tl.reshape(X, (32, 4, 2, 4)), (0, 1, 3, 2))
            a, b = tl.split(xp)
            m = tl.reshape(mask_half, (4, 4))[None, :, :]
            a2 = tl.where(m, b, a)
            b2 = tl.where(m, a, b)
            out = tl.reshape(tl.permute(tl.join(a2, b2), (0, 1, 3, 2)), (32, 32))
        elif STRIDE == 8:
            xp = tl.permute(tl.reshape(X, (32, 2, 2, 8)), (0, 1, 3, 2))
            a, b = tl.split(xp)
            m = tl.reshape(mask_half, (2, 8))[None, :, :]
            a2 = tl.where(m, b, a)
            b2 = tl.where(m, a, b)
            out = tl.reshape(tl.permute(tl.join(a2, b2), (0, 1, 3, 2)), (32, 32))
        else:
            xp = tl.permute(tl.reshape(X, (32, 2, 16)), (0, 2, 1))
            a, b = tl.split(xp)
            m = mask_half[None, :]
            a2 = tl.where(m, b, a)
            b2 = tl.where(m, a, b)
            out = tl.reshape(tl.permute(tl.join(a2, b2), (0, 2, 1)), (32, 32))
        return out

    @triton.jit
    def _rotate_perm_ab_32(a, b, c, s, m1, m2, m4, m8, m16):
        """Apply 16 disjoint 2x2 Givens rotations on pre-split (a, b) [32, 16] + exact 496/496 31-cycle Pi."""
        a_r = c[None, :] * a - s[None, :] * b
        b_r = s[None, :] * a + c[None, :] * b
        m1_b = m1[None, :]
        a_p = tl.where(m1_b, b_r, a_r)
        b_p = tl.where(m1_b, a_r, b_r)
        Y = tl.reshape(tl.join(a_p, b_p), (32, 32))
        Y = _xor_swap_cols_32(Y, 2, m2)
        Y = _xor_swap_cols_32(Y, 4, m4)
        Y = _xor_swap_cols_32(Y, 8, m8)
        Y = _xor_swap_cols_32(Y, 16, m16)
        return Y

    @triton.jit
    def _apply_givens_perm_cols_32(X, c, s, m1, m2, m4, m8, m16):
        """Apply 16 disjoint 2x2 Givens rotations (2k, 2k+1) + exact 496/496 31-cycle Pi with ZERO tl.dot!"""
        a, b = tl.split(tl.reshape(X, (32, 16, 2)))
        return _rotate_perm_ab_32(a, b, c, s, m1, m2, m4, m8, m16)

    @triton.jit
    def _bitonic_nodot_stage_32(ev, V, K_SIZE: tl.constexpr, J_STEP: tl.constexpr):
        """Register-only bitonic sort stage for (ev[32], V[32, 32]) with strict tl.constexpr branches."""
        if J_STEP == 1:
            ev_lo, ev_hi = tl.split(tl.reshape(ev, (16, 2)))
            lo_idx = tl.arange(0, 16) * 2
            dir_desc = (lo_idx & K_SIZE) == 0
            do_swap = tl.where(dir_desc, ev_lo < ev_hi, ev_lo > ev_hi)
            ev_out = tl.reshape(
                tl.join(tl.where(do_swap, ev_hi, ev_lo), tl.where(do_swap, ev_lo, ev_hi)),
                (32,),
            )
            va, vb = tl.split(tl.reshape(V, (32, 16, 2)))
            sw = do_swap[None, :]
            V_out = tl.reshape(tl.join(tl.where(sw, vb, va), tl.where(sw, va, vb)), (32, 32))
        elif J_STEP == 2:
            ev_lo, ev_hi = tl.split(tl.permute(tl.reshape(ev, (8, 2, 2)), (0, 2, 1)))
            lo_idx = tl.arange(0, 8)[:, None] * 4 + tl.arange(0, 2)[None, :]
            dir_desc = (lo_idx & K_SIZE) == 0
            do_swap = tl.where(dir_desc, ev_lo < ev_hi, ev_lo > ev_hi)
            ev_out = tl.reshape(
                tl.permute(tl.join(tl.where(do_swap, ev_hi, ev_lo), tl.where(do_swap, ev_lo, ev_hi)), (0, 2, 1)),
                (32,),
            )
            va, vb = tl.split(tl.permute(tl.reshape(V, (32, 8, 2, 2)), (0, 1, 3, 2)))
            sw = do_swap[None, :, :]
            V_out = tl.reshape(
                tl.permute(tl.join(tl.where(sw, vb, va), tl.where(sw, va, vb)), (0, 1, 3, 2)),
                (32, 32),
            )
        elif J_STEP == 4:
            ev_lo, ev_hi = tl.split(tl.permute(tl.reshape(ev, (4, 2, 4)), (0, 2, 1)))
            lo_idx = tl.arange(0, 4)[:, None] * 8 + tl.arange(0, 4)[None, :]
            dir_desc = (lo_idx & K_SIZE) == 0
            do_swap = tl.where(dir_desc, ev_lo < ev_hi, ev_lo > ev_hi)
            ev_out = tl.reshape(
                tl.permute(tl.join(tl.where(do_swap, ev_hi, ev_lo), tl.where(do_swap, ev_lo, ev_hi)), (0, 2, 1)),
                (32,),
            )
            va, vb = tl.split(tl.permute(tl.reshape(V, (32, 4, 2, 4)), (0, 1, 3, 2)))
            sw = do_swap[None, :, :]
            V_out = tl.reshape(
                tl.permute(tl.join(tl.where(sw, vb, va), tl.where(sw, va, vb)), (0, 1, 3, 2)),
                (32, 32),
            )
        elif J_STEP == 8:
            ev_lo, ev_hi = tl.split(tl.permute(tl.reshape(ev, (2, 2, 8)), (0, 2, 1)))
            lo_idx = tl.arange(0, 2)[:, None] * 16 + tl.arange(0, 8)[None, :]
            dir_desc = (lo_idx & K_SIZE) == 0
            do_swap = tl.where(dir_desc, ev_lo < ev_hi, ev_lo > ev_hi)
            ev_out = tl.reshape(
                tl.permute(tl.join(tl.where(do_swap, ev_hi, ev_lo), tl.where(do_swap, ev_lo, ev_hi)), (0, 2, 1)),
                (32,),
            )
            va, vb = tl.split(tl.permute(tl.reshape(V, (32, 2, 2, 8)), (0, 1, 3, 2)))
            sw = do_swap[None, :, :]
            V_out = tl.reshape(
                tl.permute(tl.join(tl.where(sw, vb, va), tl.where(sw, va, vb)), (0, 1, 3, 2)),
                (32, 32),
            )
        else:
            ev_lo, ev_hi = tl.split(tl.permute(tl.reshape(ev, (2, 16)), (1, 0)))
            lo_idx = tl.arange(0, 16)
            dir_desc = (lo_idx & K_SIZE) == 0
            do_swap = tl.where(dir_desc, ev_lo < ev_hi, ev_lo > ev_hi)
            ev_out = tl.reshape(
                tl.permute(tl.join(tl.where(do_swap, ev_hi, ev_lo), tl.where(do_swap, ev_lo, ev_hi)), (1, 0)),
                (32,),
            )
            va, vb = tl.split(tl.permute(tl.reshape(V, (32, 2, 16)), (0, 2, 1)))
            sw = do_swap[None, :]
            V_out = tl.reshape(
                tl.permute(tl.join(tl.where(sw, vb, va), tl.where(sw, va, vb)), (0, 2, 1)),
                (32, 32),
            )
        return ev_out, V_out

    @triton.jit
    def _bjacobi32_svd_fp32_kernel(
        A_ptr,
        U_ptr,
        S_ptr,
        Vh_ptr,
        M,
        N,
        stride_ab,
        stride_am,
        stride_an,
        BLOCK_M: tl.constexpr,
        MAX_SWEEPS: tl.constexpr,
        S_MIN: tl.constexpr,
        SPEC_1PASS: tl.constexpr = True,
    ):
        bid = tl.program_id(0).to(tl.int64)
        base_a = bid * stride_ab
        base_mn = bid * M * N
        base_nn = bid * N * N
        base_n = bid * N

        idx = tl.arange(0, 32)
        n_mask = idx < N
        nn_mask = n_mask[:, None] & n_mask[None, :]
        row = idx[:, None]
        col = idx[None, :]
        n64 = idx[None, :].to(tl.int64)

        if SPEC_1PASS:
            scale = tl.full([], 0.0, dtype=tl.float32)
            G = tl.zeros([32, 32], dtype=tl.float32)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
                scale = tl.maximum(scale, tl.max(tl.max(tl.abs(a_t), axis=0), axis=0))
                G = tl.dot(tl.trans(a_t), a_t, acc=G, input_precision="ieee")
            nonzero = scale > 0.0
            safe_scale = tl.where(nonzero, scale, 1.0)
            inv_scale = tl.where(nonzero, 1.0 / safe_scale, 0.0)
            need_rescale = tl.where(nonzero & ((scale > 1e14) | (scale < 1e-12)), tl.full([], 1, dtype=tl.int32), tl.full([], 0, dtype=tl.int32))
            if need_rescale != 0:
                G = tl.zeros([32, 32], dtype=tl.float32)
                for m0 in range(0, M, BLOCK_M):
                    m_offs = m0 + tl.arange(0, BLOCK_M)
                    mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                    a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                    a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
                    a_n = a_t * inv_scale
                    G = tl.dot(tl.trans(a_n), a_n, acc=G, input_precision="ieee")
            else:
                G = G * (inv_scale * inv_scale)
        else:
            scale = tl.full([], 0.0, dtype=tl.float32)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
                scale = tl.maximum(scale, tl.max(tl.max(tl.abs(a_t), axis=0), axis=0))
            nonzero = scale > 0.0
            safe_scale = tl.where(nonzero, scale, 1.0)
            inv_scale = tl.where(nonzero, 1.0 / safe_scale, 0.0)
            G = tl.zeros([32, 32], dtype=tl.float32)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
                a_n = a_t * inv_scale
                G = tl.dot(tl.trans(a_n), a_n, acc=G, input_precision="ieee")

        diag_mask = row == col
        off_mask = row != col
        k16 = tl.arange(0, 16)
        pair_mask = (row >> 1) == k16[None, :]
        m1 = ((tl.full([16], 0x3980, dtype=tl.int32) >> k16) & 1) != 0
        m2 = ((tl.full([16], 0x6FC6, dtype=tl.int32) >> k16) & 1) != 0
        m4 = ((tl.full([16], 0x2E6F, dtype=tl.int32) >> k16) & 1) != 0
        m8 = ((tl.full([16], 0x2AED, dtype=tl.int32) >> k16) & 1) != 0
        m16 = ((tl.full([16], 0x368D, dtype=tl.int32) >> k16) & 1) != 0

        eps_c = tl.full([], 1e-14, dtype=tl.float32)
        rot_tol = tl.full([], 1e-7, dtype=tl.float32)
        stop_tol = tl.full([], 2e-6, dtype=tl.float32)
        d_max_0 = tl.max(tl.max(tl.where(diag_mask, tl.abs(G), 0.0), axis=0), axis=0)
        g_stop = stop_tol * tl.maximum(d_max_0, eps_c)
        G = tl.where(diag_mask & (~n_mask[:, None]), -1.0, G)

        V = tl.where(diag_mask, 1.0, 0.0).to(tl.float32)
        one_i32 = tl.full([], 1, dtype=tl.int32)
        zero_i32 = tl.full([], 0, dtype=tl.int32)
        active_sw = one_i32

        for _sw in range(MAX_SWEEPS):
            if active_sw != 0:
                off_max = tl.max(tl.max(tl.where(off_mask, tl.abs(G), 0.0), axis=0), axis=0)
                active_sw = tl.where(off_max > g_stop, one_i32, zero_i32)
                if active_sw != 0:
                    for _r in range(31):
                        a, b = tl.split(tl.reshape(G, (32, 16, 2)))
                        ag_vec = tl.sum(tl.where(pair_mask, a, 0.0), axis=1)
                        bg_vec = tl.sum(tl.where(pair_mask, b, 0.0), axis=1)
                        d_e, g_qp = tl.split(tl.reshape(ag_vec, (16, 2)))
                        g_pq_b, d_o = tl.split(tl.reshape(bg_vec, (16, 2)))
                        g_pq = 0.5 * (g_pq_b + g_qp)
                        abs_g = tl.abs(g_pq)
                        active = (abs_g > (rot_tol * (tl.abs(d_e) + tl.abs(d_o)))) & (abs_g > 1e-15)
                        h = 0.5 * (d_o - d_e)
                        r = tl.sqrt(h * h + g_pq * g_pq)
                        den = r + tl.abs(h)
                        sgn_h = tl.where(h >= 0.0, 1.0, -1.0)
                        inv_norm = tl.where(active, tl.rsqrt(tl.maximum(2.0 * r * den, 1e-30)), 0.0)
                        c = tl.where(active, den * inv_norm, 1.0)
                        s = sgn_h * g_pq * inv_norm
                        G = _rotate_perm_ab_32(a, b, c, s, m1, m2, m4, m8, m16)
                        G = tl.trans(_apply_givens_perm_cols_32(tl.trans(G), c, s, m1, m2, m4, m8, m16))
                        V = _apply_givens_perm_cols_32(V, c, s, m1, m2, m4, m8, m16)
                    G = 0.5 * (G + tl.trans(G))

        ev_s = tl.sum(tl.where(diag_mask, G, 0.0), axis=1)
        ev_s, V = _bitonic_nodot_stage_32(ev_s, V, 2, 1)
        ev_s, V = _bitonic_nodot_stage_32(ev_s, V, 4, 2)
        ev_s, V = _bitonic_nodot_stage_32(ev_s, V, 4, 1)
        ev_s, V = _bitonic_nodot_stage_32(ev_s, V, 8, 4)
        ev_s, V = _bitonic_nodot_stage_32(ev_s, V, 8, 2)
        ev_s, V = _bitonic_nodot_stage_32(ev_s, V, 8, 1)
        ev_s, V = _bitonic_nodot_stage_32(ev_s, V, 16, 8)
        ev_s, V = _bitonic_nodot_stage_32(ev_s, V, 16, 4)
        ev_s, V = _bitonic_nodot_stage_32(ev_s, V, 16, 2)
        ev_s, V = _bitonic_nodot_stage_32(ev_s, V, 16, 1)
        ev_s, V = _bitonic_nodot_stage_32(ev_s, V, 32, 16)
        ev_s, V = _bitonic_nodot_stage_32(ev_s, V, 32, 8)
        ev_s, V = _bitonic_nodot_stage_32(ev_s, V, 32, 4)
        ev_s, V = _bitonic_nodot_stage_32(ev_s, V, 32, 2)
        ev_s, V = _bitonic_nodot_stage_32(ev_s, V, 32, 1)

        s_n = tl.sqrt(tl.maximum(tl.where(n_mask, ev_s, 0.0), 0.0))
        s_n_max = tl.max(s_n, axis=0)
        s_min_c = tl.full([], S_MIN, dtype=tl.float32)
        s_floor = tl.maximum(s_min_c * s_n_max, s_min_c)
        inv_sn = tl.where(n_mask & nonzero & (s_n > s_floor), 1.0 / tl.maximum(s_n, s_min_c), 0.0)

        s_out = s_n * scale
        tl.store(S_ptr + base_n + idx, s_out.to(S_ptr.dtype.element_ty), mask=n_mask)
        vh_out = tl.trans(V)
        tl.store(Vh_ptr + base_nn + row.to(tl.int64) * N + col, vh_out.to(Vh_ptr.dtype.element_ty), mask=nn_mask)

        v_scaled = tl.where(nn_mask, V * (inv_sn * inv_scale)[None, :], 0.0)
        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            m64 = m_offs[:, None].to(tl.int64)
            a_idx = base_a + m64 * stride_am + n64 * stride_an
            u_idx = base_mn + m64 * N + col
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
            u_t = tl.dot(a_t, v_scaled, input_precision="ieee")
            tl.store(U_ptr + u_idx, u_t.to(U_ptr.dtype.element_ty), mask=mn_mask)

    @triton.jit
    def _bjacobi32_svd_fp64_kernel(
        A_ptr,
        U_ptr,
        S_ptr,
        Vh_ptr,
        M,
        N,
        stride_ab,
        stride_am,
        stride_an,
        BLOCK_M: tl.constexpr,
        MAX_SWEEPS: tl.constexpr,
        S_MIN: tl.constexpr,
        SPEC_1PASS: tl.constexpr = False,
    ):
        bid = tl.program_id(0).to(tl.int64)
        base_a = bid * stride_ab
        base_mn = bid * M * N
        base_nn = bid * N * N
        base_n = bid * N

        z64 = tl.full([], 0.0, dtype=tl.float64)
        o64 = tl.full([], 1.0, dtype=tl.float64)
        m1_64 = tl.full([], -1.0, dtype=tl.float64)
        two64 = tl.full([], 2.0, dtype=tl.float64)
        half64 = tl.full([], 0.5, dtype=tl.float64)

        idx = tl.arange(0, 32)
        n_mask = idx < N
        nn_mask = n_mask[:, None] & n_mask[None, :]
        row = idx[:, None]
        col = idx[None, :]
        n64 = idx[None, :].to(tl.int64)

        if SPEC_1PASS:
            scale = z64
            G = tl.zeros([32, 32], dtype=tl.float64)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
                scale = tl.maximum(scale, tl.max(tl.max(tl.abs(a_t), axis=0), axis=0))
                G = tl.dot(tl.trans(a_t), a_t, acc=G)
            nonzero = scale > z64
            safe_scale = tl.where(nonzero, scale, o64)
            inv_scale = tl.where(nonzero, o64 / safe_scale, z64)
            hi_safe64 = tl.full([], 1e120, dtype=tl.float64)
            lo_safe64 = tl.full([], 1e-110, dtype=tl.float64)
            need_rescale = tl.where(nonzero & ((scale > hi_safe64) | (scale < lo_safe64)), tl.full([], 1, dtype=tl.int32), tl.full([], 0, dtype=tl.int32))
            if need_rescale != 0:
                G = tl.zeros([32, 32], dtype=tl.float64)
                for m0 in range(0, M, BLOCK_M):
                    m_offs = m0 + tl.arange(0, BLOCK_M)
                    mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                    a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                    a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
                    a_n = a_t * inv_scale
                    G = tl.dot(tl.trans(a_n), a_n, acc=G)
            else:
                G = G * (inv_scale * inv_scale)
        else:
            scale = z64
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
                scale = tl.maximum(scale, tl.max(tl.max(tl.abs(a_t), axis=0), axis=0))
            nonzero = scale > z64
            safe_scale = tl.where(nonzero, scale, o64)
            inv_scale = tl.where(nonzero, o64 / safe_scale, z64)
            G = tl.zeros([32, 32], dtype=tl.float64)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
                a_n = a_t * inv_scale
                G = tl.dot(tl.trans(a_n), a_n, acc=G)

        diag_mask = row == col
        off_mask = row != col
        k16 = tl.arange(0, 16)
        pair_mask = (row >> 1) == k16[None, :]
        m1 = ((tl.full([16], 0x3980, dtype=tl.int32) >> k16) & 1) != 0
        m2 = ((tl.full([16], 0x6FC6, dtype=tl.int32) >> k16) & 1) != 0
        m4 = ((tl.full([16], 0x2E6F, dtype=tl.int32) >> k16) & 1) != 0
        m8 = ((tl.full([16], 0x2AED, dtype=tl.int32) >> k16) & 1) != 0
        m16 = ((tl.full([16], 0x368D, dtype=tl.int32) >> k16) & 1) != 0

        eps_c = tl.full([], 1e-30, dtype=tl.float64)
        rot_tol = tl.full([], 1e-15, dtype=tl.float64)
        stop_tol = tl.full([], 1e-13, dtype=tl.float64)
        min_g64 = tl.full([], 1e-100, dtype=tl.float64)
        min_n2_64 = tl.full([], 1e-200, dtype=tl.float64)
        d_max_0 = tl.max(tl.max(tl.where(diag_mask, tl.abs(G), z64), axis=0), axis=0)
        g_stop = stop_tol * tl.maximum(d_max_0, eps_c)
        G = tl.where(diag_mask & (~n_mask[:, None]), m1_64, G)

        V = tl.where(diag_mask, o64, z64)
        one_i32 = tl.full([], 1, dtype=tl.int32)
        zero_i32 = tl.full([], 0, dtype=tl.int32)
        active_sw = one_i32

        for _sw in range(MAX_SWEEPS):
            if active_sw != 0:
                off_max = tl.max(tl.max(tl.where(off_mask, tl.abs(G), z64), axis=0), axis=0)
                active_sw = tl.where(off_max > g_stop, one_i32, zero_i32)
                if active_sw != 0:
                    for _r in range(31):
                        a, b = tl.split(tl.reshape(G, (32, 16, 2)))
                        ag_vec = tl.sum(tl.where(pair_mask, a, z64), axis=1)
                        bg_vec = tl.sum(tl.where(pair_mask, b, z64), axis=1)
                        d_e, g_qp = tl.split(tl.reshape(ag_vec, (16, 2)))
                        g_pq_b, d_o = tl.split(tl.reshape(bg_vec, (16, 2)))
                        g_pq = half64 * (g_pq_b + g_qp)
                        abs_g = tl.abs(g_pq)
                        active = (abs_g > (rot_tol * (tl.abs(d_e) + tl.abs(d_o)))) & (abs_g > min_g64)
                        h = half64 * (d_o - d_e)
                        r = tl.sqrt(h * h + g_pq * g_pq)
                        den = r + tl.abs(h)
                        sgn_h = tl.where(h >= z64, o64, m1_64)
                        inv_norm = tl.where(active, o64 / tl.sqrt(tl.maximum(two64 * r * den, min_n2_64)), z64)
                        c = tl.where(active, den * inv_norm, o64)
                        s = sgn_h * g_pq * inv_norm
                        G = _rotate_perm_ab_32(a, b, c, s, m1, m2, m4, m8, m16)
                        G = tl.trans(_apply_givens_perm_cols_32(tl.trans(G), c, s, m1, m2, m4, m8, m16))
                        V = _apply_givens_perm_cols_32(V, c, s, m1, m2, m4, m8, m16)
                    G = half64 * (G + tl.trans(G))

        ev_s = tl.sum(tl.where(diag_mask, G, z64), axis=1)
        ev_s, V = _bitonic_nodot_stage_32(ev_s, V, 2, 1)
        ev_s, V = _bitonic_nodot_stage_32(ev_s, V, 4, 2)
        ev_s, V = _bitonic_nodot_stage_32(ev_s, V, 4, 1)
        ev_s, V = _bitonic_nodot_stage_32(ev_s, V, 8, 4)
        ev_s, V = _bitonic_nodot_stage_32(ev_s, V, 8, 2)
        ev_s, V = _bitonic_nodot_stage_32(ev_s, V, 8, 1)
        ev_s, V = _bitonic_nodot_stage_32(ev_s, V, 16, 8)
        ev_s, V = _bitonic_nodot_stage_32(ev_s, V, 16, 4)
        ev_s, V = _bitonic_nodot_stage_32(ev_s, V, 16, 2)
        ev_s, V = _bitonic_nodot_stage_32(ev_s, V, 16, 1)
        ev_s, V = _bitonic_nodot_stage_32(ev_s, V, 32, 16)
        ev_s, V = _bitonic_nodot_stage_32(ev_s, V, 32, 8)
        ev_s, V = _bitonic_nodot_stage_32(ev_s, V, 32, 4)
        ev_s, V = _bitonic_nodot_stage_32(ev_s, V, 32, 2)
        ev_s, V = _bitonic_nodot_stage_32(ev_s, V, 32, 1)

        s_n = tl.sqrt(tl.maximum(tl.where(n_mask, ev_s, z64), z64))
        s_n_max = tl.max(s_n, axis=0)
        s_min_c = tl.full([], S_MIN, dtype=tl.float64)
        s_floor = tl.maximum(s_min_c * s_n_max, s_min_c)
        inv_sn = tl.where(n_mask & nonzero & (s_n > s_floor), o64 / tl.maximum(s_n, s_min_c), z64)

        s_out = s_n * scale
        tl.store(S_ptr + base_n + idx, s_out.to(S_ptr.dtype.element_ty), mask=n_mask)
        vh_out = tl.trans(V)
        tl.store(Vh_ptr + base_nn + row.to(tl.int64) * N + col, vh_out.to(Vh_ptr.dtype.element_ty), mask=nn_mask)

        v_scaled = tl.where(nn_mask, V * (inv_sn * inv_scale)[None, :], z64)
        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            m64 = m_offs[:, None].to(tl.int64)
            a_idx = base_a + m64 * stride_am + n64 * stride_an
            u_idx = base_mn + m64 * N + col
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
            u_t = tl.dot(a_t, v_scaled)
            tl.store(U_ptr + u_idx, u_t.to(U_ptr.dtype.element_ty), mask=mn_mask)

    @triton.jit
    def _bjacobi32_polar_fp32_kernel(
        A_ptr,
        Q_ptr,
        M,
        N,
        stride_ab,
        stride_am,
        stride_an,
        BLOCK_M: tl.constexpr,
        MAX_SWEEPS: tl.constexpr,
        S_MIN: tl.constexpr,
        SPEC_1PASS: tl.constexpr = True,
    ):
        bid = tl.program_id(0).to(tl.int64)
        base_a = bid * stride_ab
        base_mn = bid * M * N

        idx = tl.arange(0, 32)
        n_mask = idx < N
        row = idx[:, None]
        col = idx[None, :]
        n64 = idx[None, :].to(tl.int64)

        if SPEC_1PASS:
            scale = tl.full([], 0.0, dtype=tl.float32)
            G = tl.zeros([32, 32], dtype=tl.float32)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
                scale = tl.maximum(scale, tl.max(tl.max(tl.abs(a_t), axis=0), axis=0))
                G = tl.dot(tl.trans(a_t), a_t, acc=G, input_precision="ieee")
            nonzero = scale > 0.0
            safe_scale = tl.where(nonzero, scale, 1.0)
            inv_scale = tl.where(nonzero, 1.0 / safe_scale, 0.0)
            need_rescale = tl.where(nonzero & ((scale > 1e14) | (scale < 1e-12)), tl.full([], 1, dtype=tl.int32), tl.full([], 0, dtype=tl.int32))
            if need_rescale != 0:
                G = tl.zeros([32, 32], dtype=tl.float32)
                for m0 in range(0, M, BLOCK_M):
                    m_offs = m0 + tl.arange(0, BLOCK_M)
                    mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                    a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                    a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
                    a_n = a_t * inv_scale
                    G = tl.dot(tl.trans(a_n), a_n, acc=G, input_precision="ieee")
            else:
                G = G * (inv_scale * inv_scale)
        else:
            scale = tl.full([], 0.0, dtype=tl.float32)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
                scale = tl.maximum(scale, tl.max(tl.max(tl.abs(a_t), axis=0), axis=0))
            nonzero = scale > 0.0
            safe_scale = tl.where(nonzero, scale, 1.0)
            inv_scale = tl.where(nonzero, 1.0 / safe_scale, 0.0)
            G = tl.zeros([32, 32], dtype=tl.float32)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
                a_n = a_t * inv_scale
                G = tl.dot(tl.trans(a_n), a_n, acc=G, input_precision="ieee")

        diag_mask = row == col
        off_mask = row != col
        k16 = tl.arange(0, 16)
        pair_mask = (row >> 1) == k16[None, :]
        m1 = ((tl.full([16], 0x3980, dtype=tl.int32) >> k16) & 1) != 0
        m2 = ((tl.full([16], 0x6FC6, dtype=tl.int32) >> k16) & 1) != 0
        m4 = ((tl.full([16], 0x2E6F, dtype=tl.int32) >> k16) & 1) != 0
        m8 = ((tl.full([16], 0x2AED, dtype=tl.int32) >> k16) & 1) != 0
        m16 = ((tl.full([16], 0x368D, dtype=tl.int32) >> k16) & 1) != 0

        eps_c = tl.full([], 1e-14, dtype=tl.float32)
        rot_tol = tl.full([], 1e-7, dtype=tl.float32)
        stop_tol = tl.full([], 2e-6, dtype=tl.float32)
        d_max_0 = tl.max(tl.max(tl.where(diag_mask, tl.abs(G), 0.0), axis=0), axis=0)
        g_stop = stop_tol * tl.maximum(d_max_0, eps_c)
        G = tl.where(diag_mask & (~n_mask[:, None]), -1.0, G)

        V = tl.where(diag_mask, 1.0, 0.0).to(tl.float32)
        one_i32 = tl.full([], 1, dtype=tl.int32)
        zero_i32 = tl.full([], 0, dtype=tl.int32)
        active_sw = one_i32

        for _sw in range(MAX_SWEEPS):
            if active_sw != 0:
                off_max = tl.max(tl.max(tl.where(off_mask, tl.abs(G), 0.0), axis=0), axis=0)
                active_sw = tl.where(off_max > g_stop, one_i32, zero_i32)
                if active_sw != 0:
                    for _r in range(31):
                        a, b = tl.split(tl.reshape(G, (32, 16, 2)))
                        ag_vec = tl.sum(tl.where(pair_mask, a, 0.0), axis=1)
                        bg_vec = tl.sum(tl.where(pair_mask, b, 0.0), axis=1)
                        d_e, g_qp = tl.split(tl.reshape(ag_vec, (16, 2)))
                        g_pq_b, d_o = tl.split(tl.reshape(bg_vec, (16, 2)))
                        g_pq = 0.5 * (g_pq_b + g_qp)
                        abs_g = tl.abs(g_pq)
                        active = (abs_g > (rot_tol * (tl.abs(d_e) + tl.abs(d_o)))) & (abs_g > 1e-15)
                        h = 0.5 * (d_o - d_e)
                        r = tl.sqrt(h * h + g_pq * g_pq)
                        den = r + tl.abs(h)
                        sgn_h = tl.where(h >= 0.0, 1.0, -1.0)
                        inv_norm = tl.where(active, tl.rsqrt(tl.maximum(2.0 * r * den, 1e-30)), 0.0)
                        c = tl.where(active, den * inv_norm, 1.0)
                        s = sgn_h * g_pq * inv_norm
                        G = _rotate_perm_ab_32(a, b, c, s, m1, m2, m4, m8, m16)
                        G = tl.trans(_apply_givens_perm_cols_32(tl.trans(G), c, s, m1, m2, m4, m8, m16))
                        V = _apply_givens_perm_cols_32(V, c, s, m1, m2, m4, m8, m16)
                    G = 0.5 * (G + tl.trans(G))

        ev = tl.sum(tl.where(diag_mask, G, 0.0), axis=1)
        is_real = ev > -0.5
        s_n = tl.sqrt(tl.maximum(tl.where(is_real, ev, 0.0), 0.0))
        s_n_max = tl.max(s_n, axis=0)
        s_min_c = tl.full([], S_MIN, dtype=tl.float32)
        s_floor = tl.maximum(s_min_c * s_n_max, s_min_c)
        inv_sn = tl.where(is_real & nonzero & (s_n > s_floor), 1.0 / tl.maximum(s_n, s_min_c), 0.0)
        V_act = tl.where(n_mask[:, None] & is_real[None, :], V, 0.0)
        p_mat = tl.dot(V_act * (inv_sn * inv_scale)[None, :], tl.trans(V_act), input_precision="ieee")

        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            m64 = m_offs[:, None].to(tl.int64)
            a_idx = base_a + m64 * stride_am + n64 * stride_an
            q_idx = base_mn + m64 * N + col
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
            q_t = tl.dot(a_t, p_mat, input_precision="ieee")
            tl.store(Q_ptr + q_idx, q_t.to(Q_ptr.dtype.element_ty), mask=mn_mask)

    @triton.jit
    def _bjacobi32_polar_fp64_kernel(
        A_ptr,
        Q_ptr,
        M,
        N,
        stride_ab,
        stride_am,
        stride_an,
        BLOCK_M: tl.constexpr,
        MAX_SWEEPS: tl.constexpr,
        S_MIN: tl.constexpr,
        SPEC_1PASS: tl.constexpr = False,
    ):
        bid = tl.program_id(0).to(tl.int64)
        base_a = bid * stride_ab
        base_mn = bid * M * N

        z64 = tl.full([], 0.0, dtype=tl.float64)
        o64 = tl.full([], 1.0, dtype=tl.float64)
        m1_64 = tl.full([], -1.0, dtype=tl.float64)
        two64 = tl.full([], 2.0, dtype=tl.float64)
        half64 = tl.full([], 0.5, dtype=tl.float64)
        mhalf64 = tl.full([], -0.5, dtype=tl.float64)

        idx = tl.arange(0, 32)
        n_mask = idx < N
        row = idx[:, None]
        col = idx[None, :]
        n64 = idx[None, :].to(tl.int64)

        if SPEC_1PASS:
            scale = z64
            G = tl.zeros([32, 32], dtype=tl.float64)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
                scale = tl.maximum(scale, tl.max(tl.max(tl.abs(a_t), axis=0), axis=0))
                G = tl.dot(tl.trans(a_t), a_t, acc=G)
            nonzero = scale > z64
            safe_scale = tl.where(nonzero, scale, o64)
            inv_scale = tl.where(nonzero, o64 / safe_scale, z64)
            hi_safe64 = tl.full([], 1e120, dtype=tl.float64)
            lo_safe64 = tl.full([], 1e-110, dtype=tl.float64)
            need_rescale = tl.where(nonzero & ((scale > hi_safe64) | (scale < lo_safe64)), tl.full([], 1, dtype=tl.int32), tl.full([], 0, dtype=tl.int32))
            if need_rescale != 0:
                G = tl.zeros([32, 32], dtype=tl.float64)
                for m0 in range(0, M, BLOCK_M):
                    m_offs = m0 + tl.arange(0, BLOCK_M)
                    mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                    a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                    a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
                    a_n = a_t * inv_scale
                    G = tl.dot(tl.trans(a_n), a_n, acc=G)
            else:
                G = G * (inv_scale * inv_scale)
        else:
            scale = z64
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
                scale = tl.maximum(scale, tl.max(tl.max(tl.abs(a_t), axis=0), axis=0))
            nonzero = scale > z64
            safe_scale = tl.where(nonzero, scale, o64)
            inv_scale = tl.where(nonzero, o64 / safe_scale, z64)
            G = tl.zeros([32, 32], dtype=tl.float64)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
                a_n = a_t * inv_scale
                G = tl.dot(tl.trans(a_n), a_n, acc=G)

        diag_mask = row == col
        off_mask = row != col
        k16 = tl.arange(0, 16)
        pair_mask = (row >> 1) == k16[None, :]
        m1 = ((tl.full([16], 0x3980, dtype=tl.int32) >> k16) & 1) != 0
        m2 = ((tl.full([16], 0x6FC6, dtype=tl.int32) >> k16) & 1) != 0
        m4 = ((tl.full([16], 0x2E6F, dtype=tl.int32) >> k16) & 1) != 0
        m8 = ((tl.full([16], 0x2AED, dtype=tl.int32) >> k16) & 1) != 0
        m16 = ((tl.full([16], 0x368D, dtype=tl.int32) >> k16) & 1) != 0

        eps_c = tl.full([], 1e-30, dtype=tl.float64)
        rot_tol = tl.full([], 1e-15, dtype=tl.float64)
        stop_tol = tl.full([], 1e-13, dtype=tl.float64)
        min_g64 = tl.full([], 1e-100, dtype=tl.float64)
        min_n2_64 = tl.full([], 1e-200, dtype=tl.float64)
        d_max_0 = tl.max(tl.max(tl.where(diag_mask, tl.abs(G), z64), axis=0), axis=0)
        g_stop = stop_tol * tl.maximum(d_max_0, eps_c)
        G = tl.where(diag_mask & (~n_mask[:, None]), m1_64, G)

        V = tl.where(diag_mask, o64, z64)
        one_i32 = tl.full([], 1, dtype=tl.int32)
        zero_i32 = tl.full([], 0, dtype=tl.int32)
        active_sw = one_i32

        for _sw in range(MAX_SWEEPS):
            if active_sw != 0:
                off_max = tl.max(tl.max(tl.where(off_mask, tl.abs(G), z64), axis=0), axis=0)
                active_sw = tl.where(off_max > g_stop, one_i32, zero_i32)
                if active_sw != 0:
                    for _r in range(31):
                        a, b = tl.split(tl.reshape(G, (32, 16, 2)))
                        ag_vec = tl.sum(tl.where(pair_mask, a, z64), axis=1)
                        bg_vec = tl.sum(tl.where(pair_mask, b, z64), axis=1)
                        d_e, g_qp = tl.split(tl.reshape(ag_vec, (16, 2)))
                        g_pq_b, d_o = tl.split(tl.reshape(bg_vec, (16, 2)))
                        g_pq = half64 * (g_pq_b + g_qp)
                        abs_g = tl.abs(g_pq)
                        active = (abs_g > (rot_tol * (tl.abs(d_e) + tl.abs(d_o)))) & (abs_g > min_g64)
                        h = half64 * (d_o - d_e)
                        r = tl.sqrt(h * h + g_pq * g_pq)
                        den = r + tl.abs(h)
                        sgn_h = tl.where(h >= z64, o64, m1_64)
                        inv_norm = tl.where(active, o64 / tl.sqrt(tl.maximum(two64 * r * den, min_n2_64)), z64)
                        c = tl.where(active, den * inv_norm, o64)
                        s = sgn_h * g_pq * inv_norm
                        G = _rotate_perm_ab_32(a, b, c, s, m1, m2, m4, m8, m16)
                        G = tl.trans(_apply_givens_perm_cols_32(tl.trans(G), c, s, m1, m2, m4, m8, m16))
                        V = _apply_givens_perm_cols_32(V, c, s, m1, m2, m4, m8, m16)
                    G = half64 * (G + tl.trans(G))

        ev = tl.sum(tl.where(diag_mask, G, z64), axis=1)
        is_real = ev > mhalf64
        s_n = tl.sqrt(tl.maximum(tl.where(is_real, ev, z64), z64))
        s_n_max = tl.max(s_n, axis=0)
        s_min_c = tl.full([], S_MIN, dtype=tl.float64)
        s_floor = tl.maximum(s_min_c * s_n_max, s_min_c)
        inv_sn = tl.where(is_real & nonzero & (s_n > s_floor), o64 / tl.maximum(s_n, s_min_c), z64)
        V_act = tl.where(n_mask[:, None] & is_real[None, :], V, z64)
        p_mat = tl.dot(V_act * (inv_sn * inv_scale)[None, :], tl.trans(V_act))

        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            m64 = m_offs[:, None].to(tl.int64)
            a_idx = base_a + m64 * stride_am + n64 * stride_an
            q_idx = base_mn + m64 * N + col
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
            q_t = tl.dot(a_t, p_mat)
            tl.store(Q_ptr + q_idx, q_t.to(Q_ptr.dtype.element_ty), mask=mn_mask)

    HAS_TRITON_JACOBI16 = True
except ImportError:
    pass


_BJACOBI16_FP32_OK: Optional[bool] = None
_BJACOBI16_FP64_OK: Optional[bool] = None
_BJACOBI32_FP32_OK: Optional[bool] = None
_BJACOBI32_FP64_OK: Optional[bool] = None


def triton_jacobi16_svd_fwd(
    A: Tensor,
    compute_dtype: torch.dtype = torch.float64,
    max_sweeps: Optional[int] = None,
) -> Optional[Tuple[Tensor, Tensor, Tensor]]:
    """Single-kernel register-resident Circle-Tournament Jacobi-16 thin-SVD for tall (B, M, N), N in 2..16."""
    global _FP64_JACOBI16_OK
    if not (HAS_TRITON_JACOBI16 and A.is_cuda):
        return None
    B, M, N = A.shape
    if not (2 <= N <= 16):
        return None
    if compute_dtype == torch.float64 and _FP64_JACOBI16_OK is False:
        return None

    _, s_min, _ = dtype_tolerances(compute_dtype)
    U = torch.empty((B, M, N), device=A.device, dtype=A.dtype)
    S = torch.empty((B, N), device=A.device, dtype=A.dtype)
    Vh = torch.empty((B, N, N), device=A.device, dtype=A.dtype)
    sab, sam, san = A.stride(0), A.stride(1), A.stride(2)

    if compute_dtype == torch.float32:
        sw = 8 if max_sweeps is None else int(max_sweeps)
        _jacobi16_svd_fp32_kernel[(B,)](
            A, U, S, Vh, M, N, sab, sam, san,
            BLOCK_M=64, MAX_SWEEPS=sw, S_MIN=s_min, num_warps=4,
        )
        return U, S, Vh

    try:
        sw = 9 if max_sweeps is None else int(max_sweeps)
        _jacobi16_svd_fp64_kernel[(B,)](
            A, U, S, Vh, M, N, sab, sam, san,
            BLOCK_M=32, MAX_SWEEPS=sw, S_MIN=s_min, num_warps=4,
        )
        _FP64_JACOBI16_OK = True
        return U, S, Vh
    except Exception:
        _FP64_JACOBI16_OK = False
        return None


def triton_jacobi16_polar_fwd(
    A: Tensor,
    compute_dtype: torch.dtype = torch.float64,
    max_sweeps: Optional[int] = None,
) -> Optional[Tensor]:
    """Single-kernel sort-free Circle-Tournament Jacobi-16 Polar forward for tall (B, M, N), N in 2..16."""
    global _FP64_JACOBI16_OK
    if not (HAS_TRITON_JACOBI16 and A.is_cuda):
        return None
    B, M, N = A.shape
    if not (2 <= N <= 16):
        return None
    if compute_dtype == torch.float64 and _FP64_JACOBI16_OK is False:
        return None

    _, s_min, _ = dtype_tolerances(compute_dtype)
    Q = torch.empty((B, M, N), device=A.device, dtype=A.dtype)
    sab, sam, san = A.stride(0), A.stride(1), A.stride(2)

    if compute_dtype == torch.float32:
        sw = 8 if max_sweeps is None else int(max_sweeps)
        _jacobi16_polar_fp32_kernel[(B,)](
            A, Q, M, N, sab, sam, san,
            BLOCK_M=64, MAX_SWEEPS=sw, S_MIN=s_min, num_warps=4,
        )
        return Q

    try:
        sw = 9 if max_sweeps is None else int(max_sweeps)
        _jacobi16_polar_fp64_kernel[(B,)](
            A, Q, M, N, sab, sam, san,
            BLOCK_M=32, MAX_SWEEPS=sw, S_MIN=s_min, num_warps=4,
        )
        _FP64_JACOBI16_OK = True
        return Q
    except Exception:
        _FP64_JACOBI16_OK = False
        return None


def triton_bjacobi16_svd_fwd(
    A: Tensor,
    compute_dtype: torch.dtype = torch.float64,
    max_sweeps: Optional[int] = None,
    num_warps: Optional[int] = None,
    block_m_override: Optional[int] = None,
    num_stages: Optional[int] = None,
) -> Optional[Tuple[Tensor, Tensor, Tensor]]:
    """Zero-tl.dot Butterfly-Jacobi-16 thin-SVD (25x fewer solver FLOPs, zero-dot Bitonic sort, N in 2..16)."""
    global _BJACOBI16_FP32_OK, _BJACOBI16_FP64_OK
    if not (HAS_TRITON_JACOBI16 and A.is_cuda):
        return None
    B, M, N = A.shape
    if not (2 <= N <= 16):
        return None

    _, s_min, _ = dtype_tolerances(compute_dtype)
    U = torch.empty((B, M, N), device=A.device, dtype=A.dtype)
    S = torch.empty((B, N), device=A.device, dtype=A.dtype)
    Vh = torch.empty((B, N, N), device=A.device, dtype=A.dtype)
    sab, sam, san = A.stride(0), A.stride(1), A.stride(2)

    if compute_dtype == torch.float32:
        if _BJACOBI16_FP32_OK is False and num_warps is None:
            return triton_jacobi16_svd_fwd(A, compute_dtype=compute_dtype, max_sweeps=max_sweeps)
        nw = 1 if num_warps is None else int(num_warps)
        sw = 8 if max_sweeps is None else int(max_sweeps)
        try:
            bm32 = 64 if block_m_override is None else int(block_m_override)
            st32 = 2 if num_stages is None else int(num_stages)
            _bjacobi16_svd_fp32_kernel[(B,)](
                A, U, S, Vh, M, N, sab, sam, san,
                BLOCK_M=bm32, MAX_SWEEPS=sw, S_MIN=s_min, num_warps=nw, num_stages=st32,
            )
            if num_warps is None:
                _BJACOBI16_FP32_OK = True
            return U, S, Vh
        except Exception:
            if num_warps is None:
                _BJACOBI16_FP32_OK = False
                return triton_jacobi16_svd_fwd(A, compute_dtype=compute_dtype, max_sweeps=max_sweeps)
            return None

    if _BJACOBI16_FP64_OK is False and num_warps is None:
        return triton_jacobi16_svd_fwd(A, compute_dtype=compute_dtype, max_sweeps=max_sweeps)
    nw = 1 if num_warps is None else int(num_warps)
    sw = 9 if max_sweeps is None else int(max_sweeps)
    try:
        bm64 = 32 if block_m_override is None else int(block_m_override)
        extra64 = {"num_stages": int(num_stages)} if num_stages is not None else {}
        _bjacobi16_svd_fp64_kernel[(B,)](
            A, U, S, Vh, M, N, sab, sam, san,
            BLOCK_M=bm64, MAX_SWEEPS=sw, S_MIN=s_min, num_warps=nw, **extra64,
        )
        if num_warps is None:
            _BJACOBI16_FP64_OK = True
        return U, S, Vh
    except Exception:
        if num_warps is None:
            _BJACOBI16_FP64_OK = False
            return triton_jacobi16_svd_fwd(A, compute_dtype=compute_dtype, max_sweeps=max_sweeps)
        return None


def triton_bjacobi16_polar_fwd(
    A: Tensor,
    compute_dtype: torch.dtype = torch.float64,
    max_sweeps: Optional[int] = None,
    num_warps: Optional[int] = None,
) -> Optional[Tensor]:
    """Zero-tl.dot sort-free Butterfly-Jacobi-16 Polar forward for tall (B, M, N), N in 2..16."""
    global _BJACOBI16_FP32_OK, _BJACOBI16_FP64_OK
    if not (HAS_TRITON_JACOBI16 and A.is_cuda):
        return None
    B, M, N = A.shape
    if not (2 <= N <= 16):
        return None

    _, s_min, _ = dtype_tolerances(compute_dtype)
    Q = torch.empty((B, M, N), device=A.device, dtype=A.dtype)
    sab, sam, san = A.stride(0), A.stride(1), A.stride(2)

    if compute_dtype == torch.float32:
        if _BJACOBI16_FP32_OK is False and num_warps is None:
            return triton_jacobi16_polar_fwd(A, compute_dtype=compute_dtype, max_sweeps=max_sweeps)
        nw = 1 if num_warps is None else int(num_warps)
        sw = 8 if max_sweeps is None else int(max_sweeps)
        try:
            _bjacobi16_polar_fp32_kernel[(B,)](
                A, Q, M, N, sab, sam, san,
                BLOCK_M=64, MAX_SWEEPS=sw, S_MIN=s_min, num_warps=nw, num_stages=2,
            )
            if num_warps is None:
                _BJACOBI16_FP32_OK = True
            return Q
        except Exception:
            if num_warps is None:
                _BJACOBI16_FP32_OK = False
                return triton_jacobi16_polar_fwd(A, compute_dtype=compute_dtype, max_sweeps=max_sweeps)
            return None

    if _BJACOBI16_FP64_OK is False and num_warps is None:
        return triton_jacobi16_polar_fwd(A, compute_dtype=compute_dtype, max_sweeps=max_sweeps)
    nw = 1 if num_warps is None else int(num_warps)
    sw = 9 if max_sweeps is None else int(max_sweeps)
    try:
        _bjacobi16_polar_fp64_kernel[(B,)](
            A, Q, M, N, sab, sam, san,
            BLOCK_M=32, MAX_SWEEPS=sw, S_MIN=s_min, num_warps=nw,
        )
        if num_warps is None:
            _BJACOBI16_FP64_OK = True
        return Q
    except Exception:
        if num_warps is None:
            _BJACOBI16_FP64_OK = False
            return triton_jacobi16_polar_fwd(A, compute_dtype=compute_dtype, max_sweeps=max_sweeps)
        return None


def triton_bjacobi32_svd_fwd(
    A: Tensor,
    compute_dtype: torch.dtype = torch.float64,
    max_sweeps: Optional[int] = None,
    num_warps: Optional[int] = None,
    block_m_override: Optional[int] = None,
    num_stages: Optional[int] = None,
    spec_1pass: Optional[bool] = None,
) -> Optional[Tuple[Tensor, Tensor, Tensor]]:
    """5-Stage Zero-tl.dot Butterfly-Jacobi-32 thin-SVD (exact 496/496 single L0 I-cache loop, N in 2..32)."""
    global _BJACOBI32_FP32_OK, _BJACOBI32_FP64_OK
    if not (HAS_TRITON_JACOBI16 and A.is_cuda):
        return None
    B, M, N = A.shape
    if not (2 <= N <= 32):
        return None

    is_default = (
        num_warps is None
        and block_m_override is None
        and num_stages is None
        and spec_1pass is None
    )
    _, s_min, _ = dtype_tolerances(compute_dtype)
    U = torch.empty((B, M, N), device=A.device, dtype=A.dtype)
    S = torch.empty((B, N), device=A.device, dtype=A.dtype)
    Vh = torch.empty((B, N, N), device=A.device, dtype=A.dtype)
    sab, sam, san = A.stride(0), A.stride(1), A.stride(2)

    if compute_dtype == torch.float32:
        if _BJACOBI32_FP32_OK is False and is_default:
            return None
        nw = 2 if num_warps is None else int(num_warps)
        sw = 12 if max_sweeps is None else int(max_sweeps)
        bm = 64 if block_m_override is None else int(block_m_override)
        st = 2 if num_stages is None else int(num_stages)
        sp1 = True if spec_1pass is None else bool(spec_1pass)
        try:
            _bjacobi32_svd_fp32_kernel[(B,)](
                A, U, S, Vh, M, N, sab, sam, san,
                BLOCK_M=bm, MAX_SWEEPS=sw, S_MIN=s_min, SPEC_1PASS=sp1, num_warps=nw, num_stages=st,
            )
            if is_default:
                _BJACOBI32_FP32_OK = True
            return U, S, Vh
        except Exception:
            if is_default:
                _BJACOBI32_FP32_OK = False
            return None

    if _BJACOBI32_FP64_OK is False and is_default:
        return None
    nw = 2 if num_warps is None else int(num_warps)
    sw = 14 if max_sweeps is None else int(max_sweeps)
    bm = 32 if block_m_override is None else int(block_m_override)
    sp1 = False if spec_1pass is None else bool(spec_1pass)
    extra64 = {"num_stages": int(num_stages)} if num_stages is not None else {}
    try:
        _bjacobi32_svd_fp64_kernel[(B,)](
            A, U, S, Vh, M, N, sab, sam, san,
            BLOCK_M=bm, MAX_SWEEPS=sw, S_MIN=s_min, SPEC_1PASS=sp1, num_warps=nw, **extra64,
        )
        if is_default:
            _BJACOBI32_FP64_OK = True
        return U, S, Vh
    except Exception:
        if is_default:
            _BJACOBI32_FP64_OK = False
        return None


def triton_bjacobi32_polar_fwd(
    A: Tensor,
    compute_dtype: torch.dtype = torch.float64,
    max_sweeps: Optional[int] = None,
    num_warps: Optional[int] = None,
    spec_1pass: Optional[bool] = None,
) -> Optional[Tensor]:
    """5-Stage Zero-tl.dot sort-free Butterfly-Jacobi-32 Polar forward (exact 496/496 single loop, N in 2..32)."""
    global _BJACOBI32_FP32_OK, _BJACOBI32_FP64_OK
    if not (HAS_TRITON_JACOBI16 and A.is_cuda):
        return None
    B, M, N = A.shape
    if not (2 <= N <= 32):
        return None

    is_default = (num_warps is None and spec_1pass is None)
    _, s_min, _ = dtype_tolerances(compute_dtype)
    Q = torch.empty((B, M, N), device=A.device, dtype=A.dtype)
    sab, sam, san = A.stride(0), A.stride(1), A.stride(2)

    if compute_dtype == torch.float32:
        if _BJACOBI32_FP32_OK is False and is_default:
            return None
        nw = 2 if num_warps is None else int(num_warps)
        sw = 12 if max_sweeps is None else int(max_sweeps)
        sp1 = True if spec_1pass is None else bool(spec_1pass)
        try:
            _bjacobi32_polar_fp32_kernel[(B,)](
                A, Q, M, N, sab, sam, san,
                BLOCK_M=64, MAX_SWEEPS=sw, S_MIN=s_min, SPEC_1PASS=sp1, num_warps=nw, num_stages=2,
            )
            if is_default:
                _BJACOBI32_FP32_OK = True
            return Q
        except Exception:
            if is_default:
                _BJACOBI32_FP32_OK = False
            return None

    if _BJACOBI32_FP64_OK is False and is_default:
        return None
    nw = 2 if num_warps is None else int(num_warps)
    sw = 14 if max_sweeps is None else int(max_sweeps)
    sp1 = False if spec_1pass is None else bool(spec_1pass)
    try:
        _bjacobi32_polar_fp64_kernel[(B,)](
            A, Q, M, N, sab, sam, san,
            BLOCK_M=32, MAX_SWEEPS=sw, S_MIN=s_min, SPEC_1PASS=sp1, num_warps=nw,
        )
        if is_default:
            _BJACOBI32_FP64_OK = True
        return Q
    except Exception:
        if is_default:
            _BJACOBI32_FP64_OK = False
        return None

