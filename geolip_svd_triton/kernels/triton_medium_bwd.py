"""
triton_medium_bwd.py — Fused Triton SVD & Polar backward kernels for medium/deep N (N = 9..64).

Architecture:
  1. Single-kernel fully fused 2D-tiled IEEE-FP32 backward (`N = 9..32`, `BLOCK_N in {16, 32}`):
     - Computes `P = U^T dQ` (or `C_U = U^T dU`, `C_V = Vh dVh^T`), forms the exact coupling
       matrices (`K_pol` / `K`, `W`, `Z`) entirely in registers with ZERO intermediate HBM
       allocations, and streams `dA = U W + dQ Z` (or `U W + dU Z`) straight back in `orig_dtype`.
     - Uses `tl.dot(..., input_precision="ieee")` on every matmul so A100/Blackwell TF32
       never truncates gradients (strict IEEE-FP32 parity ~1e-6).
     - Collapses 12+ PyTorch kernel launches & 8 intermediate allocations into 1 single kernel!

  2. Fused Triton `N x N` coupling + cuBLAS `bmm`/`baddbmm` backward (`fp64` for `N = 9..64`,
     and `fp32` for `N = 33..64`):
     - Avoids `tl.dot` fp64 constraints while still fusing the entire Lorentzian gap / Polar
       coupling + `inv_s` + `Z` construction into a single 2D Triton kernel paired with cuBLAS
       GEMMs and allocation-free `torch.baddbmm`.

Both paths preserve exact `bf16`/`fp16`/`fp32`/`fp64` I/O dtypes and pass `torch.autograd.gradcheck`.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from ..hardware import ieee_fp32_matmul
from .triton_small import dtype_tolerances, scale_floor_abs

HAS_TRITON_MEDIUM_BWD = False
_tiled_polar_bwd_fp32_kernel = None
_tiled_svd_bwd_fp32_kernel = None
_medium_polar_coupling_kernel = None
_medium_svd_coupling_kernel = None

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _rcp_fp64_fast(x):
        """Exponent-normalized SIMD fp64 reciprocal 1/x (x > 0): fp32 SFU rcp + 2 NR steps (<3.3e-16 across [1e-250, 1e+250])."""
        bits = x.to(tl.int64, bitcast=True)
        exp_mask = tl.full([], 0x7FF0000000000000, dtype=tl.int64)
        bias = tl.full([], 0x3FF0000000000000, dtype=tl.int64)
        exp = bits & exp_mask
        x_norm = (bits - exp + bias).to(tl.float64, bitcast=True)
        y = (tl.full([], 1.0, dtype=tl.float32) / x_norm.to(tl.float32)).to(tl.float64)
        two = tl.full([], 2.0, dtype=tl.float64)
        y = y * (two - x_norm * y)
        y = y * (two - x_norm * y)
        return (y.to(tl.int64, bitcast=True) - exp + bias).to(tl.float64, bitcast=True)

    @triton.jit
    def _tiled_polar_bwd_fp32_kernel(
        U_ptr,
        S_ptr,
        Vh_ptr,
        dQ_ptr,
        dA_ptr,
        M,
        N,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        RTOL: tl.constexpr,
        S_MIN: tl.constexpr,
    ):
        """Single-kernel IEEE-FP32 fused scale-invariant Polar backward for tall (B, M, N), N in 2..64."""
        bid = tl.program_id(0).to(tl.int64)
        base_mn = bid * M * N
        base_nn = bid * N * N
        base_n = bid * N

        n_offs = tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        nn_mask = n_mask[:, None] & n_mask[None, :]

        zero_1d = tl.zeros([BLOCK_N], dtype=tl.float32)
        zero_2d = tl.zeros([BLOCK_N, BLOCK_N], dtype=tl.float32)

        S = tl.load(S_ptr + base_n + n_offs, mask=n_mask, other=0.0).to(tl.float32)
        Vt = tl.load(
            Vh_ptr + base_nn + n_offs[:, None] * N + n_offs[None, :],
            mask=nn_mask,
            other=0.0,
        ).to(tl.float32)
        V = tl.trans(Vt)

        s_max = tl.max(S, axis=0)
        s_min_c = tl.full([], S_MIN, dtype=tl.float32)
        scale_ok = s_max > s_min_c
        t_floor = tl.maximum(RTOL * s_max, s_min_c)
        half_t = 0.5 * t_floor

        # Pass 1: P = U^T @ dQ  (BLOCK_N x BLOCK_N), exact zero outside [0:N, 0:N]
        P = tl.zeros([BLOCK_N, BLOCK_N], dtype=tl.float32)
        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            mn_idx = base_mn + m_offs[:, None].to(tl.int64) * N + n_offs[None, :]
            U_t = tl.load(U_ptr + mn_idx, mask=mn_mask, other=0.0).to(tl.float32)
            dQ_t = tl.load(dQ_ptr + mn_idx, mask=mn_mask, other=0.0).to(tl.float32)
            P = tl.dot(tl.trans(U_t), dQ_t, acc=P, input_precision="ieee")

        # Register-resident scale-invariant singularity-free Polar coupling (0 HBM traffic)
        B_mat = tl.dot(P, V, input_precision="ieee")
        half_sum = 0.5 * S[:, None] + 0.5 * S[None, :]
        h_sum = tl.maximum(tl.abs(half_sum), half_t)
        inv_hsum = 1.0 / h_sum
        r_sum = tl.where(nn_mask & scale_ok, 0.5 * ((half_sum * inv_hsum) * inv_hsum), zero_2d)
        K_pol = (B_mat - tl.trans(B_mat)) * r_sum
        hs = tl.maximum(tl.abs(S), t_floor)
        inv_hs = 1.0 / hs
        inv_s = tl.where(n_mask & scale_ok, (S * inv_hs) * inv_hs, zero_1d)
        M_pol = K_pol - B_mat * inv_s[None, :]
        W_pol = tl.dot(M_pol, Vt, input_precision="ieee")
        Z_pol = tl.dot(V * inv_s[None, :], Vt, input_precision="ieee")

        # Pass 2: dA = U @ W_pol + dQ @ Z_pol
        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            mn_idx = base_mn + m_offs[:, None].to(tl.int64) * N + n_offs[None, :]
            U_t = tl.load(U_ptr + mn_idx, mask=mn_mask, other=0.0).to(tl.float32)
            dQ_t = tl.load(dQ_ptr + mn_idx, mask=mn_mask, other=0.0).to(tl.float32)
            dA_t = tl.dot(U_t, W_pol, input_precision="ieee")
            dA_t = tl.dot(dQ_t, Z_pol, acc=dA_t, input_precision="ieee")
            tl.store(dA_ptr + mn_idx, dA_t.to(dA_ptr.dtype.element_ty), mask=mn_mask)

    @triton.jit
    def _tiled_svd_bwd_fp32_kernel(
        U_ptr,
        S_ptr,
        Vh_ptr,
        dU_ptr,
        dS_ptr,
        dVh_ptr,
        dA_ptr,
        M,
        N,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_DU: tl.constexpr,
        HAS_DS: tl.constexpr,
        HAS_DVH: tl.constexpr,
        GAP_EPS: tl.constexpr,
        RTOL: tl.constexpr,
        S_MIN: tl.constexpr,
        SINGLE_PASS: tl.constexpr = False,
    ):
        """Single-kernel IEEE-FP32 factored sum-difference thin-SVD backward for tall (B, M, N), N in 2..64."""
        bid = tl.program_id(0).to(tl.int64)
        base_mn = bid * M * N
        base_nn = bid * N * N
        base_n = bid * N

        n_offs = tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        nn_mask = n_mask[:, None] & n_mask[None, :]
        diag_mask = (n_offs[:, None] == n_offs[None, :]) & n_mask[:, None]
        off_mask = nn_mask & (n_offs[:, None] != n_offs[None, :])

        zero_1d = tl.zeros([BLOCK_N], dtype=tl.float32)
        zero_2d = tl.zeros([BLOCK_N, BLOCK_N], dtype=tl.float32)

        S = tl.load(S_ptr + base_n + n_offs, mask=n_mask, other=0.0).to(tl.float32)
        Vt = tl.load(
            Vh_ptr + base_nn + n_offs[:, None] * N + n_offs[None, :],
            mask=nn_mask,
            other=0.0,
        ).to(tl.float32)
        if HAS_DS:
            dS = tl.load(dS_ptr + base_n + n_offs, mask=n_mask, other=0.0).to(tl.float32)
        if HAS_DVH:
            dVt = tl.load(
                dVh_ptr + base_nn + n_offs[:, None] * N + n_offs[None, :],
                mask=nn_mask,
                other=0.0,
            ).to(tl.float32)

        # Pass 1 runs with S/Vt/dS/dVt HBM loads overlapped, BEFORE materializing 2x (BLOCK_N x BLOCK_N) r_diff/r_sum tiles!
        if HAS_DU:
            if SINGLE_PASS:
                sp_m = tl.arange(0, BLOCK_M)
                sp_mask = (sp_m[:, None] < M) & n_mask[None, :]
                sp_idx = base_mn + sp_m[:, None].to(tl.int64) * N + n_offs[None, :]
                U_sp = tl.load(U_ptr + sp_idx, mask=sp_mask, other=0.0).to(tl.float32)
                dU_sp = tl.load(dU_ptr + sp_idx, mask=sp_mask, other=0.0).to(tl.float32)
                C_U = tl.dot(tl.trans(U_sp), dU_sp, input_precision="ieee")
            else:
                C_U = tl.zeros([BLOCK_N, BLOCK_N], dtype=tl.float32)
                for m0 in range(0, M, BLOCK_M):
                    m_offs = m0 + tl.arange(0, BLOCK_M)
                    mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                    mn_idx = base_mn + m_offs[:, None].to(tl.int64) * N + n_offs[None, :]
                    U_t = tl.load(U_ptr + mn_idx, mask=mn_mask, other=0.0).to(tl.float32)
                    dU_t = tl.load(dU_ptr + mn_idx, mask=mn_mask, other=0.0).to(tl.float32)
                    C_U = tl.dot(tl.trans(U_t), dU_t, acc=C_U, input_precision="ieee")
            A_skew = C_U - tl.trans(C_U)
        else:
            A_skew = zero_2d

        if HAS_DVH:
            C_V = tl.dot(Vt, tl.trans(dVt), input_precision="ieee")
            B_skew = C_V - tl.trans(C_V)
        else:
            B_skew = zero_2d

        s_max = tl.max(S, axis=0)
        s_min_c = tl.full([], S_MIN, dtype=tl.float32)
        scale_ok = s_max > s_min_c
        if GAP_EPS < 0.0:
            t_floor = tl.maximum(RTOL * s_max, s_min_c)
        elif GAP_EPS == 0.0:
            t_floor = s_min_c
        else:
            t_floor = tl.maximum(tl.maximum(RTOL * s_max, tl.full([], GAP_EPS, dtype=tl.float32)), s_min_c)
        half_t = 0.5 * t_floor

        hs = tl.maximum(tl.abs(S), t_floor)
        inv_hs = 1.0 / hs
        inv_s = tl.where(n_mask & scale_ok, (S * inv_hs) * inv_hs, zero_1d)

        if HAS_DS:
            K = tl.where(diag_mask, dS[:, None], zero_2d)
        else:
            K = zero_2d

        if HAS_DU or HAS_DVH:
            # Parallel ILP in fp32 (both 2D tiles fit in registers without spilling; hides division latency!)
            s_diff = S[None, :] - S[:, None]
            h_diff = tl.maximum(tl.abs(s_diff), t_floor)
            inv_hd = 1.0 / h_diff
            r_diff = tl.where(off_mask & scale_ok, (s_diff * inv_hd) * inv_hd, zero_2d)

            half_sum = 0.5 * S[None, :] + 0.5 * S[:, None]
            h_sum = tl.maximum(tl.abs(half_sum), half_t)
            inv_hsum = 1.0 / h_sum
            r_sum = tl.where(off_mask & scale_ok, 0.5 * ((half_sum * inv_hsum) * inv_hsum), zero_2d)

            if HAS_DU and HAS_DVH:
                K = K + 0.5 * (A_skew + B_skew) * r_diff + 0.5 * (A_skew - B_skew) * r_sum
            elif HAS_DU:
                K = K + 0.5 * A_skew * (r_diff + r_sum)
            else:
                K = K + 0.5 * B_skew * (r_diff - r_sum)

        if HAS_DU:
            # Non-chained Pass 2 (keeps dA in MMA accumulator layout; avoids per-tile dot_op stall!)
            M_eff = K - C_U * inv_s[None, :]
            W = tl.dot(M_eff, Vt, input_precision="ieee")
            Z = inv_s[:, None] * Vt
            if SINGLE_PASS:
                dA_sp = tl.dot(U_sp, W, input_precision="ieee")
                dA_sp = tl.dot(dU_sp, Z, acc=dA_sp, input_precision="ieee")
                tl.store(dA_ptr + sp_idx, dA_sp.to(dA_ptr.dtype.element_ty), mask=sp_mask)
            else:
                for m0 in range(0, M, BLOCK_M):
                    m_offs = m0 + tl.arange(0, BLOCK_M)
                    mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                    mn_idx = base_mn + m_offs[:, None].to(tl.int64) * N + n_offs[None, :]
                    U_t = tl.load(U_ptr + mn_idx, mask=mn_mask, other=0.0).to(tl.float32)
                    dU_t = tl.load(dU_ptr + mn_idx, mask=mn_mask, other=0.0).to(tl.float32)
                    dA_t = tl.dot(U_t, W, input_precision="ieee")
                    dA_t = tl.dot(dU_t, Z, acc=dA_t, input_precision="ieee")
                    tl.store(dA_ptr + mn_idx, dA_t.to(dA_ptr.dtype.element_ty), mask=mn_mask)
        else:
            W = tl.dot(K, Vt, input_precision="ieee")
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                mn_idx = base_mn + m_offs[:, None].to(tl.int64) * N + n_offs[None, :]
                U_t = tl.load(U_ptr + mn_idx, mask=mn_mask, other=0.0).to(tl.float32)
                dA_t = tl.dot(U_t, W, input_precision="ieee")
                tl.store(dA_ptr + mn_idx, dA_t.to(dA_ptr.dtype.element_ty), mask=mn_mask)

    @triton.jit
    def _medium_polar_coupling_kernel(
        B_ptr,
        S_ptr,
        M_pol_ptr,
        inv_s_ptr,
        N,
        BLOCK_N: tl.constexpr,
        DTYPE: tl.constexpr,
        RTOL: tl.constexpr,
        S_MIN: tl.constexpr,
    ):
        """Fused N x N scale-invariant Polar coupling kernel (fp32 or fp64, N <= 64): B -> M_pol & inv_s."""
        bid = tl.program_id(0).to(tl.int64)
        base_nn = bid * N * N
        base_n = bid * N

        n_offs = tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        nn_mask = n_mask[:, None] & n_mask[None, :]
        nn_idx = base_nn + n_offs[:, None] * N + n_offs[None, :]

        zero_1d = tl.zeros([BLOCK_N], dtype=DTYPE)
        zero_2d = tl.zeros([BLOCK_N, BLOCK_N], dtype=DTYPE)

        S = tl.load(S_ptr + base_n + n_offs, mask=n_mask, other=0.0).to(DTYPE)
        B_mat = tl.load(B_ptr + nn_idx, mask=nn_mask, other=0.0).to(DTYPE)

        s_max = tl.max(S, axis=0)
        s_min_c = tl.full([], S_MIN, dtype=DTYPE)
        scale_ok = s_max > s_min_c
        t_floor = tl.maximum(RTOL * s_max, s_min_c)
        half_t = 0.5 * t_floor

        half_sum = 0.5 * S[:, None] + 0.5 * S[None, :]
        h_sum = tl.maximum(tl.abs(half_sum), half_t)
        inv_hsum = 1.0 / h_sum
        r_sum = tl.where(nn_mask & scale_ok, 0.5 * ((half_sum * inv_hsum) * inv_hsum), zero_2d)
        K_pol = (B_mat - tl.trans(B_mat)) * r_sum
        hs = tl.maximum(tl.abs(S), t_floor)
        inv_hs = 1.0 / hs
        inv_s = tl.where(n_mask & scale_ok, (S * inv_hs) * inv_hs, zero_1d)
        M_pol = K_pol - B_mat * inv_s[None, :]

        tl.store(M_pol_ptr + nn_idx, M_pol, mask=nn_mask)
        tl.store(inv_s_ptr + base_n + n_offs, inv_s, mask=n_mask)

    @triton.jit
    def _medium_svd_coupling_kernel(
        S_ptr,
        Vh_ptr,
        CU_ptr,
        CV_ptr,
        dS_ptr,
        M_eff_ptr,
        Z_ptr,
        N,
        BLOCK_N: tl.constexpr,
        HAS_DU: tl.constexpr,
        HAS_DS: tl.constexpr,
        HAS_DVH: tl.constexpr,
        DTYPE: tl.constexpr,
        GAP_EPS: tl.constexpr,
        RTOL: tl.constexpr,
        S_MIN: tl.constexpr,
    ):
        """Fused N x N factored sum-difference thin-SVD coupling kernel (fp32 or fp64, N <= 64)."""
        bid = tl.program_id(0).to(tl.int64)
        base_nn = bid * N * N
        base_n = bid * N

        n_offs = tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        nn_mask = n_mask[:, None] & n_mask[None, :]
        nn_idx = base_nn + n_offs[:, None] * N + n_offs[None, :]
        diag_mask = (n_offs[:, None] == n_offs[None, :]) & n_mask[:, None]
        off_mask = nn_mask & (n_offs[:, None] != n_offs[None, :])

        zero_1d = tl.zeros([BLOCK_N], dtype=DTYPE)
        zero_2d = tl.zeros([BLOCK_N, BLOCK_N], dtype=DTYPE)

        S = tl.load(S_ptr + base_n + n_offs, mask=n_mask, other=0.0).to(DTYPE)
        s_max = tl.max(S, axis=0)
        s_min_c = tl.full([], S_MIN, dtype=DTYPE)
        scale_ok = s_max > s_min_c
        if GAP_EPS < 0.0:
            t_floor = tl.maximum(RTOL * s_max, s_min_c)
        elif GAP_EPS == 0.0:
            t_floor = s_min_c
        else:
            t_floor = tl.maximum(tl.maximum(RTOL * s_max, tl.full([], GAP_EPS, dtype=DTYPE)), s_min_c)
        half_t = 0.5 * t_floor

        hs = tl.maximum(tl.abs(S), t_floor)
        inv_hs = 1.0 / hs
        inv_s = tl.where(n_mask & scale_ok, (S * inv_hs) * inv_hs, zero_1d)

        if HAS_DS:
            dS = tl.load(dS_ptr + base_n + n_offs, mask=n_mask, other=0.0).to(DTYPE)
            K = tl.where(diag_mask, dS[:, None], zero_2d)
        else:
            K = zero_2d

        if HAS_DU:
            C_U = tl.load(CU_ptr + nn_idx, mask=nn_mask, other=0.0).to(DTYPE)
            A_skew = C_U - tl.trans(C_U)
        else:
            A_skew = zero_2d

        if HAS_DVH:
            C_V = tl.load(CV_ptr + nn_idx, mask=nn_mask, other=0.0).to(DTYPE)
            B_skew = C_V - tl.trans(C_V)
        else:
            B_skew = zero_2d

        if HAS_DU or HAS_DVH:
            s_diff = S[None, :] - S[:, None]
            h_diff = tl.maximum(tl.abs(s_diff), t_floor)
            inv_hd = 1.0 / h_diff
            r_diff = tl.where(off_mask & scale_ok, (s_diff * inv_hd) * inv_hd, zero_2d)

            half_sum = 0.5 * S[None, :] + 0.5 * S[:, None]
            h_sum = tl.maximum(tl.abs(half_sum), half_t)
            inv_hsum = 1.0 / h_sum
            r_sum = tl.where(off_mask & scale_ok, 0.5 * ((half_sum * inv_hsum) * inv_hsum), zero_2d)

            if HAS_DU and HAS_DVH:
                K = K + 0.5 * (A_skew + B_skew) * r_diff + 0.5 * (A_skew - B_skew) * r_sum
            elif HAS_DU:
                K = K + 0.5 * A_skew * (r_diff + r_sum)
            else:
                K = K + 0.5 * B_skew * (r_diff - r_sum)

        if HAS_DU:
            M_eff = K - C_U * inv_s[None, :]
            Vt = tl.load(Vh_ptr + nn_idx, mask=nn_mask, other=0.0).to(DTYPE)
            Z = inv_s[:, None] * Vt
            tl.store(Z_ptr + nn_idx, Z, mask=nn_mask)
        else:
            M_eff = K

        tl.store(M_eff_ptr + nn_idx, M_eff, mask=nn_mask)

    @triton.jit
    def _tiled_polar_bwd_fp64_kernel(
        U_ptr,
        S_ptr,
        Vh_ptr,
        dQ_ptr,
        dA_ptr,
        M,
        N,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        RTOL: tl.constexpr,
        S_MIN: tl.constexpr,
        USE_FAST_RCP: tl.constexpr = True,
    ):
        """Single-kernel IEEE-FP64 DMMA scale-invariant Polar backward for tall (B, M, N), N in 2..32."""
        bid = tl.program_id(0).to(tl.int64)
        base_mn = bid * M * N
        base_nn = bid * N * N
        base_n = bid * N

        n_offs = tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        nn_mask = n_mask[:, None] & n_mask[None, :]

        zero_1d = tl.zeros([BLOCK_N], dtype=tl.float64)
        zero_2d = tl.zeros([BLOCK_N, BLOCK_N], dtype=tl.float64)

        S = tl.load(S_ptr + base_n + n_offs, mask=n_mask, other=0.0).to(tl.float64)
        Vt = tl.load(
            Vh_ptr + base_nn + n_offs[:, None] * N + n_offs[None, :],
            mask=nn_mask,
            other=0.0,
        ).to(tl.float64)
        V = tl.trans(Vt)

        s_max = tl.max(S, axis=0)
        s_min_c = tl.full([], S_MIN, dtype=tl.float64)
        scale_ok = s_max > s_min_c
        t_floor = tl.maximum(RTOL * s_max, s_min_c)
        half_t = 0.5 * t_floor

        P = tl.zeros([BLOCK_N, BLOCK_N], dtype=tl.float64)
        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            mn_idx = base_mn + m_offs[:, None].to(tl.int64) * N + n_offs[None, :]
            U_t = tl.load(U_ptr + mn_idx, mask=mn_mask, other=0.0).to(tl.float64)
            dQ_t = tl.load(dQ_ptr + mn_idx, mask=mn_mask, other=0.0).to(tl.float64)
            P = tl.dot(tl.trans(U_t), dQ_t, acc=P)

        B_mat = tl.dot(P, V)
        half_sum = 0.5 * S[:, None] + 0.5 * S[None, :]
        h_sum = tl.maximum(tl.abs(half_sum), half_t)
        if USE_FAST_RCP:
            inv_hsum = _rcp_fp64_fast(h_sum)
        else:
            inv_hsum = 1.0 / h_sum
        r_sum = tl.where(nn_mask & scale_ok, 0.5 * ((half_sum * inv_hsum) * inv_hsum), zero_2d)
        K_pol = (B_mat - tl.trans(B_mat)) * r_sum
        hs = tl.maximum(tl.abs(S), t_floor)
        if USE_FAST_RCP:
            inv_hs = _rcp_fp64_fast(hs)
        else:
            inv_hs = 1.0 / hs
        inv_s = tl.where(n_mask & scale_ok, (S * inv_hs) * inv_hs, zero_1d)
        M_pol = K_pol - B_mat * inv_s[None, :]
        W_pol = tl.dot(M_pol, Vt)
        Z_pol = tl.dot(V * inv_s[None, :], Vt)

        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            mn_idx = base_mn + m_offs[:, None].to(tl.int64) * N + n_offs[None, :]
            U_t = tl.load(U_ptr + mn_idx, mask=mn_mask, other=0.0).to(tl.float64)
            dQ_t = tl.load(dQ_ptr + mn_idx, mask=mn_mask, other=0.0).to(tl.float64)
            dA_t = tl.dot(U_t, W_pol)
            dA_t = tl.dot(dQ_t, Z_pol, acc=dA_t)
            tl.store(dA_ptr + mn_idx, dA_t.to(dA_ptr.dtype.element_ty), mask=mn_mask)

    @triton.jit
    def _tiled_svd_bwd_fp64_kernel(
        U_ptr,
        S_ptr,
        Vh_ptr,
        dU_ptr,
        dS_ptr,
        dVh_ptr,
        dA_ptr,
        M,
        N,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_DU: tl.constexpr,
        HAS_DS: tl.constexpr,
        HAS_DVH: tl.constexpr,
        GAP_EPS: tl.constexpr,
        RTOL: tl.constexpr,
        S_MIN: tl.constexpr,
        USE_FAST_RCP: tl.constexpr = True,
        SINGLE_PASS: tl.constexpr = False,
    ):
        """Single-kernel IEEE-FP64 DMMA factored sum-difference thin-SVD backward for tall (B, M, N), N in 2..32."""
        bid = tl.program_id(0).to(tl.int64)
        base_mn = bid * M * N
        base_nn = bid * N * N
        base_n = bid * N

        n_offs = tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        nn_mask = n_mask[:, None] & n_mask[None, :]
        diag_mask = (n_offs[:, None] == n_offs[None, :]) & n_mask[:, None]
        off_mask = nn_mask & (n_offs[:, None] != n_offs[None, :])

        zero_1d = tl.zeros([BLOCK_N], dtype=tl.float64)
        zero_2d = tl.zeros([BLOCK_N, BLOCK_N], dtype=tl.float64)

        S = tl.load(S_ptr + base_n + n_offs, mask=n_mask, other=0.0).to(tl.float64)
        Vt = tl.load(
            Vh_ptr + base_nn + n_offs[:, None] * N + n_offs[None, :],
            mask=nn_mask,
            other=0.0,
        ).to(tl.float64)
        if HAS_DS:
            dS = tl.load(dS_ptr + base_n + n_offs, mask=n_mask, other=0.0).to(tl.float64)
        if HAS_DVH:
            dVt = tl.load(
                dVh_ptr + base_nn + n_offs[:, None] * N + n_offs[None, :],
                mask=nn_mask,
                other=0.0,
            ).to(tl.float64)

        # Pass 1 runs with S/Vt/dS/dVt HBM loads overlapped, BEFORE materializing 2x (BLOCK_N x BLOCK_N) r_diff/r_sum tiles!
        if HAS_DU:
            if SINGLE_PASS:
                sp_m = tl.arange(0, BLOCK_M)
                sp_mask = (sp_m[:, None] < M) & n_mask[None, :]
                sp_idx = base_mn + sp_m[:, None].to(tl.int64) * N + n_offs[None, :]
                U_sp = tl.load(U_ptr + sp_idx, mask=sp_mask, other=0.0).to(tl.float64)
                dU_sp = tl.load(dU_ptr + sp_idx, mask=sp_mask, other=0.0).to(tl.float64)
                C_U = tl.dot(tl.trans(U_sp), dU_sp)
            else:
                C_U = tl.zeros([BLOCK_N, BLOCK_N], dtype=tl.float64)
                for m0 in range(0, M, BLOCK_M):
                    m_offs = m0 + tl.arange(0, BLOCK_M)
                    mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                    mn_idx = base_mn + m_offs[:, None].to(tl.int64) * N + n_offs[None, :]
                    U_t = tl.load(U_ptr + mn_idx, mask=mn_mask, other=0.0).to(tl.float64)
                    dU_t = tl.load(dU_ptr + mn_idx, mask=mn_mask, other=0.0).to(tl.float64)
                    C_U = tl.dot(tl.trans(U_t), dU_t, acc=C_U)
            A_skew = C_U - tl.trans(C_U)
        else:
            A_skew = zero_2d

        if HAS_DVH:
            C_V = tl.dot(Vt, tl.trans(dVt))
            B_skew = C_V - tl.trans(C_V)
        else:
            B_skew = zero_2d

        s_max = tl.max(S, axis=0)
        s_min_c = tl.full([], S_MIN, dtype=tl.float64)
        scale_ok = s_max > s_min_c
        if GAP_EPS < 0.0:
            t_floor = tl.maximum(RTOL * s_max, s_min_c)
        elif GAP_EPS == 0.0:
            t_floor = s_min_c
        else:
            t_floor = tl.maximum(tl.maximum(RTOL * s_max, tl.full([], GAP_EPS, dtype=tl.float64)), s_min_c)
        half_t = 0.5 * t_floor

        hs = tl.maximum(tl.abs(S), t_floor)
        if USE_FAST_RCP:
            inv_hs = _rcp_fp64_fast(hs)
        else:
            inv_hs = 1.0 / hs
        inv_s = tl.where(n_mask & scale_ok, (S * inv_hs) * inv_hs, zero_1d)

        if HAS_DS:
            K = tl.where(diag_mask, dS[:, None], zero_2d)
        else:
            K = zero_2d

        if HAS_DU or HAS_DVH:
            # Sequential K accumulation: r_diff dies BEFORE r_sum is computed (-1 live 2D fp64 tile!)
            s_diff = S[None, :] - S[:, None]
            h_diff = tl.maximum(tl.abs(s_diff), t_floor)
            if USE_FAST_RCP:
                inv_hd = _rcp_fp64_fast(h_diff)
            else:
                inv_hd = 1.0 / h_diff
            r_diff = tl.where(off_mask & scale_ok, (s_diff * inv_hd) * inv_hd, zero_2d)
            if HAS_DU and HAS_DVH:
                K = K + 0.5 * (A_skew + B_skew) * r_diff
            elif HAS_DU:
                K = K + 0.5 * A_skew * r_diff
            else:
                K = K + 0.5 * B_skew * r_diff

            half_sum = 0.5 * S[None, :] + 0.5 * S[:, None]
            h_sum = tl.maximum(tl.abs(half_sum), half_t)
            if USE_FAST_RCP:
                inv_hsum = _rcp_fp64_fast(h_sum)
            else:
                inv_hsum = 1.0 / h_sum
            r_sum = tl.where(off_mask & scale_ok, 0.5 * ((half_sum * inv_hsum) * inv_hsum), zero_2d)
            if HAS_DU and HAS_DVH:
                K = K + 0.5 * (A_skew - B_skew) * r_sum
            elif HAS_DU:
                K = K + 0.5 * A_skew * r_sum
            else:
                K = K - 0.5 * B_skew * r_sum

        if HAS_DU:
            # Non-chained Pass 2 (keeps dA in DMMA accumulator layout; avoids per-tile dot_op stall!)
            M_eff = K - C_U * inv_s[None, :]
            W = tl.dot(M_eff, Vt)
            Z = inv_s[:, None] * Vt
            if SINGLE_PASS:
                dA_sp = tl.dot(U_sp, W)
                dA_sp = tl.dot(dU_sp, Z, acc=dA_sp)
                tl.store(dA_ptr + sp_idx, dA_sp.to(dA_ptr.dtype.element_ty), mask=sp_mask)
            else:
                for m0 in range(0, M, BLOCK_M):
                    m_offs = m0 + tl.arange(0, BLOCK_M)
                    mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                    mn_idx = base_mn + m_offs[:, None].to(tl.int64) * N + n_offs[None, :]
                    U_t = tl.load(U_ptr + mn_idx, mask=mn_mask, other=0.0).to(tl.float64)
                    dU_t = tl.load(dU_ptr + mn_idx, mask=mn_mask, other=0.0).to(tl.float64)
                    dA_t = tl.dot(U_t, W)
                    dA_t = tl.dot(dU_t, Z, acc=dA_t)
                    tl.store(dA_ptr + mn_idx, dA_t.to(dA_ptr.dtype.element_ty), mask=mn_mask)
        else:
            W = tl.dot(K, Vt)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                mn_idx = base_mn + m_offs[:, None].to(tl.int64) * N + n_offs[None, :]
                U_t = tl.load(U_ptr + mn_idx, mask=mn_mask, other=0.0).to(tl.float64)
                dA_t = tl.dot(U_t, W)
                tl.store(dA_ptr + mn_idx, dA_t.to(dA_ptr.dtype.element_ty), mask=mn_mask)

    HAS_TRITON_MEDIUM_BWD = True
except ImportError:
    pass


# Runtime probe flag for fp64 tl.dot support (native DMMA on A100 sm_80; gracefully falls back if unsupported)
_FP64_TILED_DOT_OK: Optional[bool] = None


def triton_medium_polar_bwd(
    U: Tensor,
    S: Tensor,
    Vh: Tensor,
    dQ: Tensor,
    compute_dtype: torch.dtype = torch.float64,
    block_m: int = 64,
    num_warps: Optional[int] = None,
    block_m_override: Optional[int] = None,
    num_stages: Optional[int] = None,
    use_fast_rcp: Optional[bool] = None,
) -> Tensor:
    """Fused Triton Polar backward for tall (B, M, N), N in 2..64 (single-kernel tiled in fp32 N<=64 & fp64 N<=32)."""
    global _FP64_TILED_DOT_OK
    assert HAS_TRITON_MEDIUM_BWD and U.is_cuda, "Triton medium Polar backward requires CUDA + Triton."
    B, M, N = U.shape
    if not (2 <= N <= 64):
        raise ValueError(f"Triton medium Polar backward supports N in 2..64, got N={N}")

    _, _, default_rtol = dtype_tolerances(compute_dtype)
    s_abs_min = scale_floor_abs(compute_dtype)
    stage_kw = {"num_stages": int(num_stages)} if num_stages is not None else {}

    # Path 1A: Single-kernel 2D-tiled IEEE-FP32 Polar backward (N <= 64, 0 intermediate allocations!)
    if compute_dtype == torch.float32 and N <= 64:
        U_c = U.contiguous()
        S_c = S.contiguous()
        Vh_c = Vh.contiguous()
        dQ_c = dQ.contiguous()
        dA = torch.empty((B, M, N), dtype=U.dtype, device=U.device)
        block_n = max(16, triton.next_power_of_2(N))
        eff_block_m = (32 if block_n >= 64 else (64 if block_m >= 64 else 32)) if block_m_override is None else int(block_m_override)
        n_warps = (8 if block_n >= 64 else (4 if block_n >= 32 else 2)) if num_warps is None else int(num_warps)
        _tiled_polar_bwd_fp32_kernel[(B,)](
            U_c,
            S_c,
            Vh_c,
            dQ_c,
            dA,
            M,
            N,
            BLOCK_M=eff_block_m,
            BLOCK_N=block_n,
            RTOL=default_rtol,
            S_MIN=s_abs_min,
            num_warps=n_warps,
            **stage_kw,
        )
        return dA

    # Path 1B: Single-kernel 2D-tiled IEEE-FP64 DMMA Polar backward (N <= 32, automatic fallback)
    if compute_dtype == torch.float64 and N <= 32 and _FP64_TILED_DOT_OK is not False:
        try:
            U_c = U.contiguous()
            S_c = S.contiguous()
            Vh_c = Vh.contiguous()
            dQ_c = dQ.contiguous()
            dA = torch.empty((B, M, N), dtype=U.dtype, device=U.device)
            block_n = max(16, triton.next_power_of_2(N))
            eff_block_m = (64 if (B > 1024 and N <= 16) else 32) if block_m_override is None else int(block_m_override)
            # Wave 50-52 4-wave proof: nw=1 wins on D8 fp64; exactdiv beats fast_rcp on N>16 AND on B>1024 bm=64 (-3.4..-7.8us on Fresnel_base_D16 fp64)!
            n_warps = (1 if N <= 8 else 4) if num_warps is None else int(num_warps)
            fast_rcp = (N <= 16 and B <= 1024) if use_fast_rcp is None else bool(use_fast_rcp)
            _tiled_polar_bwd_fp64_kernel[(B,)](
                U_c,
                S_c,
                Vh_c,
                dQ_c,
                dA,
                M,
                N,
                BLOCK_M=eff_block_m,
                BLOCK_N=block_n,
                RTOL=default_rtol,
                S_MIN=s_abs_min,
                USE_FAST_RCP=fast_rcp,
                num_warps=n_warps,
                **stage_kw,
            )
            _FP64_TILED_DOT_OK = True
            return dA
        except Exception:
            _FP64_TILED_DOT_OK = False

    # Path 2: Fused N x N coupling kernel + cuBLAS GEMMs + baddbmm (fp64 N=33..64 or fallback)
    orig_dtype = U.dtype
    tl_dt = tl.float64 if compute_dtype == torch.float64 else tl.float32
    block_n = max(16, triton.next_power_of_2(N))

    with torch.amp.autocast("cuda", enabled=False), ieee_fp32_matmul(compute_dtype == torch.float32):
        U_c = U.to(compute_dtype).contiguous()
        S_c = S.to(compute_dtype).contiguous()
        Vt_c = Vh.to(compute_dtype).contiguous()
        V_c = Vt_c.transpose(-2, -1)
        dQ_c = dQ.to(compute_dtype).contiguous()

        P = torch.bmm(U_c.transpose(-2, -1), dQ_c)
        B_mat = torch.bmm(P, V_c).contiguous()
        M_pol = torch.empty_like(B_mat)
        inv_s = torch.empty((B, N), dtype=compute_dtype, device=U.device)

        n_warps = (8 if block_n >= 64 else 4) if num_warps is None else int(num_warps)
        _medium_polar_coupling_kernel[(B,)](
            B_mat,
            S_c,
            M_pol,
            inv_s,
            N=N,
            BLOCK_N=block_n,
            DTYPE=tl_dt,
            RTOL=default_rtol,
            S_MIN=s_abs_min,
            num_warps=n_warps,
        )
        W_pol = torch.bmm(M_pol, Vt_c)
        Z_pol = torch.bmm(V_c * inv_s.unsqueeze(-2), Vt_c)
        dA = torch.baddbmm(torch.bmm(U_c, W_pol), dQ_c, Z_pol)

    return dA.to(orig_dtype)


def triton_medium_svd_bwd(
    U: Tensor,
    S: Tensor,
    Vh: Tensor,
    dU: Optional[Tensor],
    dS: Optional[Tensor],
    dVh: Optional[Tensor],
    compute_dtype: torch.dtype = torch.float64,
    block_m: int = 64,
    gap_eps: Optional[float] = None,
    num_warps: Optional[int] = None,
    block_m_override: Optional[int] = None,
    num_stages: Optional[int] = None,
    use_fast_rcp: Optional[bool] = None,
    single_pass: Optional[bool] = None,
) -> Tensor:
    """Fused Triton thin-SVD backward for tall (B, M, N), N in 2..64 (factored sum-difference VJP)."""
    global _FP64_TILED_DOT_OK
    assert HAS_TRITON_MEDIUM_BWD and U.is_cuda, "Triton medium SVD backward requires CUDA + Triton."
    B, M, N = U.shape
    if not (2 <= N <= 64):
        raise ValueError(f"Triton medium SVD backward supports N in 2..64, got N={N}")

    _, _, default_rtol = dtype_tolerances(compute_dtype)
    s_abs_min = scale_floor_abs(compute_dtype)
    eff_gap = -1.0 if gap_eps is None else float(gap_eps)
    has_du = dU is not None
    has_ds = dS is not None
    has_dvh = dVh is not None
    is_sp = bool(single_pass) and has_du and (M <= 256)
    stage_kw = {"num_stages": int(num_stages)} if num_stages is not None else ({"num_stages": 1} if is_sp else {})

    # Path 1A: Single-kernel 2D-tiled IEEE-FP32 SVD backward (N <= 64, 0 intermediate allocations!)
    if compute_dtype == torch.float32 and N <= 64:
        U_c = U.contiguous()
        S_c = S.contiguous()
        Vh_c = Vh.contiguous()
        dU_c = dU.contiguous() if has_du else U_c
        dS_c = dS.contiguous() if has_ds else S_c
        dVh_c = dVh.contiguous() if has_dvh else Vh_c
        dA = torch.empty((B, M, N), dtype=U.dtype, device=U.device)
        block_n = max(16, triton.next_power_of_2(N))
        eff_block_m = (
            max(16, triton.next_power_of_2(M))
            if is_sp
            else ((32 if block_n >= 64 else (64 if block_m >= 64 else 32)) if block_m_override is None else int(block_m_override))
        )
        n_warps = (8 if block_n >= 64 else (4 if block_n >= 32 else 2)) if num_warps is None else int(num_warps)
        _tiled_svd_bwd_fp32_kernel[(B,)](
            U_c,
            S_c,
            Vh_c,
            dU_c,
            dS_c,
            dVh_c,
            dA,
            M,
            N,
            BLOCK_M=eff_block_m,
            BLOCK_N=block_n,
            HAS_DU=has_du,
            HAS_DS=has_ds,
            HAS_DVH=has_dvh,
            GAP_EPS=eff_gap,
            RTOL=default_rtol,
            S_MIN=s_abs_min,
            SINGLE_PASS=is_sp,
            num_warps=n_warps,
            **stage_kw,
        )
        return dA

    # Path 1B: Single-kernel 2D-tiled IEEE-FP64 DMMA SVD backward (N <= 32, automatic fallback)
    if compute_dtype == torch.float64 and N <= 32 and _FP64_TILED_DOT_OK is not False:
        try:
            U_c = U.contiguous()
            S_c = S.contiguous()
            Vh_c = Vh.contiguous()
            dU_c = dU.contiguous() if has_du else U_c
            dS_c = dS.contiguous() if has_ds else S_c
            dVh_c = dVh.contiguous() if has_dvh else Vh_c
            dA = torch.empty((B, M, N), dtype=U.dtype, device=U.device)
            block_n = max(16, triton.next_power_of_2(N))
            eff_block_m = (
                max(16, triton.next_power_of_2(M))
                if is_sp
                else ((64 if (B > 1024 and N <= 16) else 32) if block_m_override is None else int(block_m_override))
            )
            n_warps = (1 if N <= 8 else 4) if num_warps is None else int(num_warps)
            fast_rcp = (N <= 16 and B <= 1024) if use_fast_rcp is None else bool(use_fast_rcp)
            _tiled_svd_bwd_fp64_kernel[(B,)](
                U_c,
                S_c,
                Vh_c,
                dU_c,
                dS_c,
                dVh_c,
                dA,
                M,
                N,
                BLOCK_M=eff_block_m,
                BLOCK_N=block_n,
                HAS_DU=has_du,
                HAS_DS=has_ds,
                HAS_DVH=has_dvh,
                GAP_EPS=eff_gap,
                RTOL=default_rtol,
                S_MIN=s_abs_min,
                USE_FAST_RCP=fast_rcp,
                SINGLE_PASS=is_sp,
                num_warps=n_warps,
                **stage_kw,
            )
            _FP64_TILED_DOT_OK = True
            return dA
        except Exception:
            if is_sp:
                raise
            _FP64_TILED_DOT_OK = False

    # Path 2: Fused N x N coupling kernel + cuBLAS GEMMs + baddbmm (fp64 N=33..64 or fallback)
    orig_dtype = U.dtype
    tl_dt = tl.float64 if compute_dtype == torch.float64 else tl.float32
    block_n = max(16, triton.next_power_of_2(N))

    with torch.amp.autocast("cuda", enabled=False), ieee_fp32_matmul(compute_dtype == torch.float32):
        U_c = U.to(compute_dtype).contiguous()
        S_c = S.to(compute_dtype).contiguous()
        Vt_c = Vh.to(compute_dtype).contiguous()

        dU_c = dU.to(compute_dtype).contiguous() if has_du else None
        C_U = torch.bmm(U_c.transpose(-2, -1), dU_c).contiguous() if has_du else Vt_c
        C_V = (
            torch.bmm(Vt_c, dVh.to(compute_dtype).transpose(-2, -1)).contiguous()
            if has_dvh
            else Vt_c
        )
        dS_c = dS.to(compute_dtype).contiguous() if has_ds else S_c

        M_eff = torch.empty((B, N, N), dtype=compute_dtype, device=U.device)
        Z = torch.empty((B, N, N), dtype=compute_dtype, device=U.device) if has_du else M_eff

        n_warps = 8 if block_n >= 64 else 4
        _medium_svd_coupling_kernel[(B,)](
            S_c,
            Vt_c,
            C_U,
            C_V,
            dS_c,
            M_eff,
            Z,
            N=N,
            BLOCK_N=block_n,
            HAS_DU=has_du,
            HAS_DS=has_ds,
            HAS_DVH=has_dvh,
            DTYPE=tl_dt,
            GAP_EPS=eff_gap,
            RTOL=default_rtol,
            S_MIN=s_abs_min,
            num_warps=n_warps,
        )
        W = torch.bmm(M_eff, Vt_c)
        if has_du:
            dA = torch.baddbmm(torch.bmm(U_c, W), dU_c, Z)
        else:
            dA = torch.bmm(U_c, W)

    return dA.to(orig_dtype)
