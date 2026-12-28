"""
triton_hjacobi.py — Zero-tl.dot-solver Hypercube Gray-Code Jacobi thin-SVD & sort-free Polar
forward kernels spanning the entire SV-AE depth spectrum (`N = 2..32`, `fp32` IEEE & `fp64` DMMA)
with ZERO cuSOLVER calls!

Mathematical breakthrough (Hypercube Gray-Code 1-Swap Tournament):
  For any power-of-2 tile `TILE_N = 2*H` (`8, 16, 32`):
  - Every round pairs `(a[j], b[j])` at `(2j, 2j+1)` via low-register `2x2` Givens rotations
    (`tl.split`/`tl.join`), keeping ONLY `(c, s)` live across `G`, `G^T`, and `V`.
  - Between rounds, `a` (`H` columns) stays COMPLETELY UNTOUCHED while `b` (`H` columns) undergoes
    ONLY ONE PURE UNMASKED register pair-swap `b[j] <- b[j ^ stride]` (`ZERO tl.where` instructions!).
  - Visits ALL `N*(N-1)/2` pairs EXACTLY ONCE per sweep (`28/28` for N=8, `120/120` for N=16,
    `496/496` for N=32) across arbitrary consecutive sweeps with 6x-8x less permutation traffic than
    Circle Tournament!
  - Padded-lane invariance for arbitrary `N < TILE_N` (e.g., `N=4` in 8, `N=12` in 16, `N=24` in 32):
    Before the solver loop, padded diagonal slots (`idx >= N`) are stamped with `-1.0` while padded
    off-diagonals stay `0.0`. Because `g_pq == 0`, padded lanes never rotate with real lanes and
    carry their `-1.0` sentinel wherever permuted; Bitonic descending sort automatically places all
    `N` real PSD eigenvalues (`>= 0`) in slots `0..N-1` and all padded `-1.0` sentinels in `N..TILE_N-1`
    (and Polar masks real columns via `ev > -0.5`)!

Tile coverage:
  - `triton_hjacobi8_{svd,polar}_fwd`  (`N = 2..8`,   `8x8` register tile, `num_warps=1`, ZERO `tl.dot` anywhere!)
  - `triton_hjacobi16_{svd,polar}_fwd` (`N = 2..16`, `16x16` register tile, `num_warps=1`)
  - `triton_hjacobi32_{svd,polar}_fwd` (`N = 2..32`, `32x32` register tile, `num_warps=2/4`, ZERO cuSOLVER!)

100% CUDA-Graph capture safe, extreme-scale safe (`1e-20..1e+20` fp32, `1e-100..1e+100` fp64).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple, Union

import torch
from torch import Tensor

from .triton_small import dtype_tolerances

HAS_TRITON_HJACOBI = False

try:
    import triton
    import triton.language as tl

    # =========================================================================
    # Shared Hypercube Gray-Code Givens + Pure Unmasked b-Only 1-XOR-Swap Primitives
    # Strictly uses tl.constexpr if/elif/else so Triton never type-checks dead tile shapes!
    # =========================================================================

    @triton.jit
    def _hc_b_swap_1d(b, H: tl.constexpr, STRIDE: tl.constexpr):
        """Pure unmasked 1D b-only XOR-swap for tracked diagonal vector: b[j] <- b[j ^ STRIDE]."""
        if STRIDE == 0:
            out = b
        elif STRIDE == 1:
            b0, b1 = tl.split(tl.reshape(b, (H // 2, 2)))
            out = tl.reshape(tl.join(b1, b0), (H,))
        elif STRIDE == H // 2:
            bp = tl.permute(tl.reshape(b, (2, H // 2)), (1, 0))
            b0, b1 = tl.split(bp)
            out = tl.reshape(tl.permute(tl.join(b1, b0), (1, 0)), (H,))
        elif STRIDE == 2:
            bp = tl.permute(tl.reshape(b, (H // 4, 2, 2)), (0, 2, 1))
            b0, b1 = tl.split(bp)
            out = tl.reshape(tl.permute(tl.join(b1, b0), (0, 2, 1)), (H,))
        else:
            bp = tl.permute(tl.reshape(b, (2, 2, 4)), (0, 2, 1))
            b0, b1 = tl.split(bp)
            out = tl.reshape(tl.permute(tl.join(b1, b0), (0, 2, 1)), (H,))
        return out

    @triton.jit
    def _hc_b_swap_cols(b, TILE_N: tl.constexpr, H: tl.constexpr, STRIDE: tl.constexpr):
        """Pure unmasked b-only XOR-swap: b[:, j] <- b[:, j ^ STRIDE] with ZERO tl.where!"""
        if STRIDE == 0:
            out = b
        elif STRIDE == 1:
            b0, b1 = tl.split(tl.reshape(b, (TILE_N, H // 2, 2)))
            out = tl.reshape(tl.join(b1, b0), (TILE_N, H))
        elif STRIDE == H // 2:
            bp = tl.permute(tl.reshape(b, (TILE_N, 2, H // 2)), (0, 2, 1))
            b0, b1 = tl.split(bp)
            out = tl.reshape(tl.permute(tl.join(b1, b0), (0, 2, 1)), (TILE_N, H))
        elif STRIDE == 2:
            bp = tl.permute(tl.reshape(b, (TILE_N, H // 4, 2, 2)), (0, 1, 3, 2))
            b0, b1 = tl.split(bp)
            out = tl.reshape(tl.permute(tl.join(b1, b0), (0, 1, 3, 2)), (TILE_N, H))
        else:
            bp = tl.permute(tl.reshape(b, (TILE_N, 2, 2, 4)), (0, 1, 3, 2))
            b0, b1 = tl.split(bp)
            out = tl.reshape(tl.permute(tl.join(b1, b0), (0, 1, 3, 2)), (TILE_N, H))
        return out

    @triton.jit
    def _rsqrt_fp64_fast(x, half64):
        """Bit-exact exponent-normalized fp64 1/sqrt(x) via fp32 SFU rsqrt + 2 NR steps (<4.2e-16 across [1e-250, 1e+250])."""
        bits = x.to(tl.int64, bitcast=True)
        k = ((bits >> 52) - 1023) >> 1
        x_norm = (bits - (k << 53)).to(tl.float64, bitcast=True)
        y = tl.rsqrt(x_norm.to(tl.float32)).to(tl.float64)
        xh = half64 * x_norm
        c15 = tl.full([], 1.5, dtype=tl.float64)
        y = y * (c15 - xh * (y * y))
        y = y * (c15 - xh * (y * y))
        return (y.to(tl.int64, bitcast=True) - (k << 52)).to(tl.float64, bitcast=True)

    @triton.jit
    def _rsqrt_fp64_1nr(x, half64):
        """1-NR exponent-normalized fp64 1/sqrt(x) (~3.4e-14 accuracy): cuts 24 cycles on Jacobi r_approx when paired with exact 2-NR inv_norm(den^2 + g^2)."""
        bits = x.to(tl.int64, bitcast=True)
        k = ((bits >> 52) - 1023) >> 1
        x_norm = (bits - (k << 53)).to(tl.float64, bitcast=True)
        y = tl.rsqrt(x_norm.to(tl.float32)).to(tl.float64)
        xh = half64 * x_norm
        c15 = tl.full([], 1.5, dtype=tl.float64)
        y = y * (c15 - xh * (y * y))
        return (y.to(tl.int64, bitcast=True) - (k << 52)).to(tl.float64, bitcast=True)

    @triton.jit
    def _rsqrt_fp64_0nr(x):
        """0-NR exponent-normalized fp64 1/sqrt(x) (~1.5e-7 accuracy): pure fp32 SFU rsqrt for Jacobi r_approx paired with exact 2-NR inv_norm(den^2 + g^2)."""
        bits = x.to(tl.int64, bitcast=True)
        k = ((bits >> 52) - 1023) >> 1
        x_norm = (bits - (k << 53)).to(tl.float64, bitcast=True)
        y = tl.rsqrt(x_norm.to(tl.float32)).to(tl.float64)
        return (y.to(tl.int64, bitcast=True) - (k << 52)).to(tl.float64, bitcast=True)

    @triton.jit
    def _hc_rotate_ab(
        a,
        b,
        c,
        s,
        TILE_N: tl.constexpr,
        H: tl.constexpr,
        STRIDE: tl.constexpr,
        M1_MASK: tl.constexpr,
        FUSE_M1: tl.constexpr = False,
    ):
        """Apply H disjoint 2x2 Givens rotations on pre-split (a, b) [TILE_N, H] + optional M1_MASK + 1 b-swap."""
        if TILE_N == 4 and M1_MASK == 2 and STRIDE == 1:
            a_r = c[None, :] * a - s[None, :] * b
            b_r = s[None, :] * a + c[None, :] * b
            a0, a1 = tl.split(a_r)
            b0, b1 = tl.split(b_r)
            out = tl.reshape(tl.join(tl.join(a0, b1), tl.join(a1, b0)), (4, 4))
        elif M1_MASK == 0:
            a_p = c[None, :] * a - s[None, :] * b
            b_p = s[None, :] * a + c[None, :] * b
            b_p = _hc_b_swap_cols(b_p, TILE_N, H, STRIDE)
            out = tl.reshape(tl.join(a_p, b_p), (TILE_N, TILE_N))
        elif FUSE_M1:
            # Selective fp64 32x32 fused M1_MASK (-19.4% D24 / -3.0% D32 fp64 fwd; avoids 6x 32x16 64-bit SELP!)
            flip = ((tl.full([H], M1_MASK, dtype=tl.int32) >> tl.arange(0, H)) & 1) != 0
            c1 = tl.where(flip, s, c)
            s1 = tl.where(flip, c, -s)
            c2 = tl.where(flip, c, s)
            s2 = tl.where(flip, -s, c)
            a_p = c1[None, :] * a + s1[None, :] * b
            b_p = c2[None, :] * a + s2[None, :] * b
            b_p = _hc_b_swap_cols(b_p, TILE_N, H, STRIDE)
            out = tl.reshape(tl.join(a_p, b_p), (TILE_N, TILE_N))
        else:
            a_r = c[None, :] * a - s[None, :] * b
            b_r = s[None, :] * a + c[None, :] * b
            flip = (((tl.full([H], M1_MASK, dtype=tl.int32) >> tl.arange(0, H)) & 1) != 0)[None, :]
            a_p = tl.where(flip, b_r, a_r)
            b_p = tl.where(flip, a_r, b_r)
            b_p = _hc_b_swap_cols(b_p, TILE_N, H, STRIDE)
            out = tl.reshape(tl.join(a_p, b_p), (TILE_N, TILE_N))
        return out

    @triton.jit
    def _hc_apply_cols(
        X,
        c,
        s,
        TILE_N: tl.constexpr,
        H: tl.constexpr,
        STRIDE: tl.constexpr,
        M1_MASK: tl.constexpr,
        FUSE_M1: tl.constexpr = False,
    ):
        """Apply H disjoint 2x2 Givens rotations + optional fused M1_MASK + 1 b-swap."""
        a, b = tl.split(tl.reshape(X, (TILE_N, H, 2)))
        return _hc_rotate_ab(a, b, c, s, TILE_N, H, STRIDE, M1_MASK, FUSE_M1)

    @triton.jit
    def _hc_round_fp32(
        G,
        V,
        pair_mask,
        eps_c,
        rot_tol,
        TILE_N: tl.constexpr,
        H: tl.constexpr,
        STRIDE: tl.constexpr,
        M1_MASK: tl.constexpr,
        USE_FAST_RSQRT: tl.constexpr = False,
    ):
        """One Identity-Ending Hypercube 1-Swap Jacobi round (fp32, half-width pair_mask split-reuse + 0-div rsqrt Givens)."""
        a, b = tl.split(tl.reshape(G, (TILE_N, H, 2)))
        ag_vec = tl.sum(tl.where(pair_mask, a, 0.0), axis=1)
        bg_vec = tl.sum(tl.where(pair_mask, b, 0.0), axis=1)
        d_e, g_qp = tl.split(tl.reshape(ag_vec, (H, 2)))
        g_pq_b, d_o = tl.split(tl.reshape(bg_vec, (H, 2)))
        g_pq = 0.5 * (g_pq_b + g_qp)
        abs_g = tl.abs(g_pq)
        active = (abs_g > (rot_tol * (tl.abs(d_e) + tl.abs(d_o)))) & (abs_g > 1e-15)
        h = 0.5 * (d_o - d_e)
        if USE_FAST_RSQRT:
            r2 = tl.maximum(h * h + g_pq * g_pq, 1e-30)
            r = r2 * tl.rsqrt(r2)
        else:
            r = tl.sqrt(h * h + g_pq * g_pq)
        den = r + tl.abs(h)
        sgn_h = tl.where(h >= 0.0, 1.0, -1.0)
        inv_norm = tl.where(active, tl.rsqrt(tl.maximum(2.0 * r * den, 1e-30)), 0.0)
        c = tl.where(active, den * inv_norm, 1.0)
        s = sgn_h * g_pq * inv_norm
        # Balanced tl.trans pairs preserve zero-copy ttg.blocked loop-carried layout (avoids SMEM ConvertLayout stalls).
        G = _hc_rotate_ab(a, b, c, s, TILE_N, H, STRIDE, M1_MASK)
        G = tl.trans(_hc_apply_cols(tl.trans(G), c, s, TILE_N, H, STRIDE, M1_MASK))
        V = _hc_apply_cols(V, c, s, TILE_N, H, STRIDE, M1_MASK)
        return G, V

    @triton.jit
    def _hc_round_ruti_fp32(
        G,
        V,
        d_e,
        d_o,
        pair_mask,
        eps_c,
        rot_tol,
        TILE_N: tl.constexpr,
        H: tl.constexpr,
        STRIDE: tl.constexpr,
        M1_MASK: tl.constexpr,
        USE_FAST_RSQRT: tl.constexpr = False,
    ):
        """Multi-warp fp32 Identity-Ending Hypercube Jacobi round: single half-width reduction + Rutishauser 1D diag + 0-div rsqrt."""
        a, b = tl.split(tl.reshape(G, (TILE_N, H, 2)))
        bg_vec = tl.sum(tl.where(pair_mask, b, 0.0), axis=1)
        g_pq, _d_o_ign = tl.split(tl.reshape(bg_vec, (H, 2)))
        abs_g = tl.abs(g_pq)
        active = (abs_g > (rot_tol * (tl.abs(d_e) + tl.abs(d_o)))) & (abs_g > 1e-15)
        h = 0.5 * (d_o - d_e)
        if USE_FAST_RSQRT:
            r2 = tl.maximum(h * h + g_pq * g_pq, 1e-30)
            r = r2 * tl.rsqrt(r2)
        else:
            r = tl.sqrt(h * h + g_pq * g_pq)
        den = r + tl.abs(h)
        sgn_h = tl.where(h >= 0.0, 1.0, -1.0)
        inv_norm = tl.where(active, tl.rsqrt(tl.maximum(2.0 * r * den, 1e-30)), 0.0)
        c = tl.where(active, den * inv_norm, 1.0)
        s = sgn_h * g_pq * inv_norm
        G = _hc_rotate_ab(a, b, c, s, TILE_N, H, STRIDE, M1_MASK)
        G = tl.trans(_hc_apply_cols(tl.trans(G), c, s, TILE_N, H, STRIDE, M1_MASK))
        V = _hc_apply_cols(V, c, s, TILE_N, H, STRIDE, M1_MASK)
        delta = 2.0 * s * (c * g_pq - s * h)
        de_r = d_e - delta
        do_r = d_o + delta
        if M1_MASK == 0:
            de_p = de_r
            do_p = do_r
        else:
            flip1d = ((tl.full([H], M1_MASK, dtype=tl.int32) >> tl.arange(0, H)) & 1) != 0
            de_p = tl.where(flip1d, do_r, de_r)
            do_p = tl.where(flip1d, de_r, do_r)
        do_p = _hc_b_swap_1d(do_p, H, STRIDE)
        return G, V, de_p, do_p

    @triton.jit
    def _hc_round_fp64(
        G,
        V,
        pair_mask,
        z64,
        o64,
        m1_64,
        two64,
        half64,
        eps_c,
        rot_tol,
        TILE_N: tl.constexpr,
        H: tl.constexpr,
        STRIDE: tl.constexpr,
        M1_MASK: tl.constexpr,
        USE_FAST_RSQRT: tl.constexpr = 0,
    ):
        """One Identity-Ending Hypercube 1-Swap Jacobi round (fp64, half-width pair_mask split-reuse + 4-mode Givens rsqrt)."""
        min_g64 = tl.full([], 1e-100, dtype=tl.float64)
        min_n2_64 = tl.full([], 1e-200, dtype=tl.float64)
        a, b = tl.split(tl.reshape(G, (TILE_N, H, 2)))
        ag_vec = tl.sum(tl.where(pair_mask, a, z64), axis=1)
        bg_vec = tl.sum(tl.where(pair_mask, b, z64), axis=1)
        d_e, g_qp = tl.split(tl.reshape(ag_vec, (H, 2)))
        g_pq_b, d_o = tl.split(tl.reshape(bg_vec, (H, 2)))
        g_pq = half64 * (g_pq_b + g_qp)
        abs_g = tl.abs(g_pq)
        active = (abs_g > (rot_tol * (tl.abs(d_e) + tl.abs(d_o)))) & (abs_g > min_g64)
        h = half64 * (d_o - d_e)
        if USE_FAST_RSQRT == 3:
            r2 = tl.maximum(h * h + g_pq * g_pq, min_n2_64)
            r = r2 * _rsqrt_fp64_0nr(r2)
            den = r + tl.abs(h)
            sgn_h = tl.where(h >= z64, o64, m1_64)
            inv_norm = tl.where(active, _rsqrt_fp64_fast(tl.maximum(den * den + g_pq * g_pq, min_n2_64), half64), z64)
        elif USE_FAST_RSQRT == 2:
            r2 = tl.maximum(h * h + g_pq * g_pq, min_n2_64)
            r = r2 * _rsqrt_fp64_1nr(r2, half64)
            den = r + tl.abs(h)
            sgn_h = tl.where(h >= z64, o64, m1_64)
            inv_norm = tl.where(active, _rsqrt_fp64_fast(tl.maximum(den * den + g_pq * g_pq, min_n2_64), half64), z64)
        elif USE_FAST_RSQRT == 1:
            r2 = tl.maximum(h * h + g_pq * g_pq, min_n2_64)
            r = r2 * _rsqrt_fp64_fast(r2, half64)
            den = r + tl.abs(h)
            sgn_h = tl.where(h >= z64, o64, m1_64)
            inv_norm = tl.where(active, _rsqrt_fp64_fast(tl.maximum(two64 * r * den, min_n2_64), half64), z64)
        else:
            r = tl.sqrt(h * h + g_pq * g_pq)
            den = r + tl.abs(h)
            sgn_h = tl.where(h >= z64, o64, m1_64)
            inv_norm = tl.where(active, o64 / tl.sqrt(tl.maximum(two64 * r * den, min_n2_64)), z64)
        c = tl.where(active, den * inv_norm, o64)
        s = sgn_h * g_pq * inv_norm
        G = _hc_rotate_ab(a, b, c, s, TILE_N, H, STRIDE, M1_MASK, False)
        G = tl.trans(_hc_apply_cols(tl.trans(G), c, s, TILE_N, H, STRIDE, M1_MASK, False))
        V = _hc_apply_cols(V, c, s, TILE_N, H, STRIDE, M1_MASK, False)
        return G, V

    @triton.jit
    def _hc_round_ruti_fp64(
        G,
        V,
        d_e,
        d_o,
        pair_mask,
        z64,
        o64,
        m1_64,
        two64,
        half64,
        eps_c,
        rot_tol,
        TILE_N: tl.constexpr,
        H: tl.constexpr,
        STRIDE: tl.constexpr,
        M1_MASK: tl.constexpr,
        USE_FAST_RSQRT: tl.constexpr = 0,
    ):
        """Multi-warp fp64 Identity-Ending Hypercube Jacobi round: single half-width reduction + exact Rutishauser 1D diag + selective 32x32 fused M1_MASK."""
        min_g64 = tl.full([], 1e-100, dtype=tl.float64)
        min_n2_64 = tl.full([], 1e-200, dtype=tl.float64)
        FUSE_M1: tl.constexpr = (TILE_N == 32)
        a, b = tl.split(tl.reshape(G, (TILE_N, H, 2)))
        bg_vec = tl.sum(tl.where(pair_mask, b, z64), axis=1)
        g_pq, _d_o_ign = tl.split(tl.reshape(bg_vec, (H, 2)))
        abs_g = tl.abs(g_pq)
        active = (abs_g > (rot_tol * (tl.abs(d_e) + tl.abs(d_o)))) & (abs_g > min_g64)
        h = half64 * (d_o - d_e)
        if USE_FAST_RSQRT == 3:
            r2 = tl.maximum(h * h + g_pq * g_pq, min_n2_64)
            r = r2 * _rsqrt_fp64_0nr(r2)
            den = r + tl.abs(h)
            sgn_h = tl.where(h >= z64, o64, m1_64)
            inv_norm = tl.where(active, _rsqrt_fp64_fast(tl.maximum(den * den + g_pq * g_pq, min_n2_64), half64), z64)
        elif USE_FAST_RSQRT == 2:
            r2 = tl.maximum(h * h + g_pq * g_pq, min_n2_64)
            r = r2 * _rsqrt_fp64_1nr(r2, half64)
            den = r + tl.abs(h)
            sgn_h = tl.where(h >= z64, o64, m1_64)
            inv_norm = tl.where(active, _rsqrt_fp64_fast(tl.maximum(den * den + g_pq * g_pq, min_n2_64), half64), z64)
        elif USE_FAST_RSQRT == 1:
            r2 = tl.maximum(h * h + g_pq * g_pq, min_n2_64)
            r = r2 * _rsqrt_fp64_fast(r2, half64)
            den = r + tl.abs(h)
            sgn_h = tl.where(h >= z64, o64, m1_64)
            inv_norm = tl.where(active, _rsqrt_fp64_fast(tl.maximum(two64 * r * den, min_n2_64), half64), z64)
        else:
            r = tl.sqrt(h * h + g_pq * g_pq)
            den = r + tl.abs(h)
            sgn_h = tl.where(h >= z64, o64, m1_64)
            inv_norm = tl.where(active, o64 / tl.sqrt(tl.maximum(two64 * r * den, min_n2_64)), z64)
        c = tl.where(active, den * inv_norm, o64)
        s = sgn_h * g_pq * inv_norm
        G = _hc_rotate_ab(a, b, c, s, TILE_N, H, STRIDE, M1_MASK, FUSE_M1)
        G = tl.trans(_hc_apply_cols(tl.trans(G), c, s, TILE_N, H, STRIDE, M1_MASK, FUSE_M1))
        V = _hc_apply_cols(V, c, s, TILE_N, H, STRIDE, M1_MASK, FUSE_M1)
        delta = two64 * s * (c * g_pq - s * h)
        de_r = d_e - delta
        do_r = d_o + delta
        if M1_MASK == 0:
            de_p = de_r
            do_p = do_r
        else:
            flip1d = ((tl.full([H], M1_MASK, dtype=tl.int32) >> tl.arange(0, H)) & 1) != 0
            de_p = tl.where(flip1d, do_r, de_r)
            do_p = tl.where(flip1d, de_r, do_r)
        do_p = _hc_b_swap_1d(do_p, H, STRIDE)
        return G, V, de_p, do_p

    # =========================================================================
    # Universal Zero-Where GF(2^k) Galois-Field LFSR 1-Loop Jacobi Primitives
    # Multiplying column indices by x^(-1) in GF(2^k) acts on pre-split Givens
    # pairs (a_r, b_r) as: a_r UNTOUCHED, b_p = b_r[:, j ^ STRIDE] (ZERO
    # tl.where, ZERO masks!), out = concat([a_r, b_p], axis=1).
    #   GF(16) (x^4 + x + 1): STRIDE = 1, 15 identical rounds -> 120/120 pairs + identity end
    #   GF(32) (x^5 + x^2 + 1): STRIDE = 2, 31 identical rounds -> 496/496 pairs + identity end
    # Fits in a SINGLE uniform `for _r in range(N - 1):` loop (~4 KB L0 I-cache)
    # with zero nested scf.for layout-homogenization barriers!
    # =========================================================================

    @triton.jit
    def _gf_rotate_ab(
        a,
        b,
        c,
        s,
        TILE_N: tl.constexpr,
        H: tl.constexpr,
        STRIDE: tl.constexpr,
    ):
        """Apply H disjoint 2x2 Givens rotations on pre-split (a, b) + zero-where GF(2^k) LFSR column permute."""
        a_r = c[None, :] * a - s[None, :] * b
        b_r = s[None, :] * a + c[None, :] * b
        b_p = _hc_b_swap_cols(b_r, TILE_N, H, STRIDE)
        return tl.reshape(tl.permute(tl.join(a_r, b_p), (0, 2, 1)), (TILE_N, TILE_N))

    @triton.jit
    def _gf_apply_cols(
        X,
        c,
        s,
        TILE_N: tl.constexpr,
        H: tl.constexpr,
        STRIDE: tl.constexpr,
    ):
        """Apply H disjoint 2x2 Givens rotations + zero-where GF(2^k) LFSR column permute."""
        a, b = tl.split(tl.reshape(X, (TILE_N, H, 2)))
        return _gf_rotate_ab(a, b, c, s, TILE_N, H, STRIDE)

    @triton.jit
    def _gf_round_fp32(
        G,
        V,
        pair_mask,
        rot_tol,
        TILE_N: tl.constexpr,
        H: tl.constexpr,
        STRIDE: tl.constexpr,
    ):
        """One zero-where GF(2^k) LFSR Jacobi round (fp32, half-width split-reuse + 0-div rsqrt)."""
        a, b = tl.split(tl.reshape(G, (TILE_N, H, 2)))
        ag_vec = tl.sum(tl.where(pair_mask, a, 0.0), axis=1)
        bg_vec = tl.sum(tl.where(pair_mask, b, 0.0), axis=1)
        d_e, g_qp = tl.split(tl.reshape(ag_vec, (H, 2)))
        g_pq_b, d_o = tl.split(tl.reshape(bg_vec, (H, 2)))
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
        G = _gf_rotate_ab(a, b, c, s, TILE_N, H, STRIDE)
        G = tl.trans(_gf_apply_cols(tl.trans(G), c, s, TILE_N, H, STRIDE))
        V = _gf_apply_cols(V, c, s, TILE_N, H, STRIDE)
        return G, V

    @triton.jit
    def _gf_round_ruti_fp32(
        G,
        V,
        d_e,
        d_o,
        pair_mask,
        rot_tol,
        TILE_N: tl.constexpr,
        H: tl.constexpr,
        STRIDE: tl.constexpr,
    ):
        """One zero-where GF(2^k) LFSR Jacobi round (fp32, single reduction + Rutishauser 1D diag)."""
        a, b = tl.split(tl.reshape(G, (TILE_N, H, 2)))
        bg_vec = tl.sum(tl.where(pair_mask, b, 0.0), axis=1)
        g_pq, _d_o_ign = tl.split(tl.reshape(bg_vec, (H, 2)))
        abs_g = tl.abs(g_pq)
        active = (abs_g > (rot_tol * (tl.abs(d_e) + tl.abs(d_o)))) & (abs_g > 1e-15)
        h = 0.5 * (d_o - d_e)
        r = tl.sqrt(h * h + g_pq * g_pq)
        den = r + tl.abs(h)
        sgn_h = tl.where(h >= 0.0, 1.0, -1.0)
        inv_norm = tl.where(active, tl.rsqrt(tl.maximum(2.0 * r * den, 1e-30)), 0.0)
        c = tl.where(active, den * inv_norm, 1.0)
        s = sgn_h * g_pq * inv_norm
        G = _gf_rotate_ab(a, b, c, s, TILE_N, H, STRIDE)
        G = tl.trans(_gf_apply_cols(tl.trans(G), c, s, TILE_N, H, STRIDE))
        V = _gf_apply_cols(V, c, s, TILE_N, H, STRIDE)
        delta = 2.0 * s * (c * g_pq - s * h)
        de_r = d_e - delta
        do_r = d_o + delta
        do_p = _hc_b_swap_1d(do_r, H, STRIDE)
        de_next, do_next = tl.split(tl.reshape(tl.permute(tl.join(de_r, do_p), (1, 0)), (H, 2)))
        return G, V, de_next, do_next

    @triton.jit
    def _gf_round_fp64(
        G,
        V,
        pair_mask,
        z64,
        o64,
        m1_64,
        two64,
        half64,
        min_g64,
        min_n2_64,
        rot_tol,
        TILE_N: tl.constexpr,
        H: tl.constexpr,
        STRIDE: tl.constexpr,
    ):
        """One zero-where GF(2^k) LFSR Jacobi round (fp64, half-width split-reuse + 1-div exact Givens)."""
        a, b = tl.split(tl.reshape(G, (TILE_N, H, 2)))
        ag_vec = tl.sum(tl.where(pair_mask, a, z64), axis=1)
        bg_vec = tl.sum(tl.where(pair_mask, b, z64), axis=1)
        d_e, g_qp = tl.split(tl.reshape(ag_vec, (H, 2)))
        g_pq_b, d_o = tl.split(tl.reshape(bg_vec, (H, 2)))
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
        G = _gf_rotate_ab(a, b, c, s, TILE_N, H, STRIDE)
        G = tl.trans(_gf_apply_cols(tl.trans(G), c, s, TILE_N, H, STRIDE))
        V = _gf_apply_cols(V, c, s, TILE_N, H, STRIDE)
        return G, V

    # =========================================================================
    # Zero-tl.dot Register-Only Bitonic Sort Stage for TILE_N in {8, 16, 32}
    # Strictly uses tl.constexpr if/elif/else so dead shapes are never evaluated!
    # =========================================================================

    @triton.jit
    def _bitonic_nodot_stage(ev, V, TILE_N: tl.constexpr, K_SIZE: tl.constexpr, J_STEP: tl.constexpr, TIE_TOL: tl.constexpr = 0.0):
        """Zero-tl.dot register-only bitonic descending sort stage for (ev[TILE_N], V[TILE_N, TILE_N])."""
        H: tl.constexpr = TILE_N // 2
        if J_STEP == 1:
            ev_lo, ev_hi = tl.split(tl.reshape(ev, (H, 2)))
            lo_idx = tl.arange(0, H) * 2
            dir_desc = (lo_idx & K_SIZE) == 0
            if TIE_TOL > 0.0:
                tol = TIE_TOL * (tl.abs(ev_lo) + tl.abs(ev_hi))
                do_swap = tl.where(dir_desc, ev_lo < (ev_hi - tol), ev_lo > (ev_hi + tol))
            else:
                do_swap = tl.where(dir_desc, ev_lo < ev_hi, ev_lo > ev_hi)
            ev_out = tl.reshape(
                tl.join(tl.where(do_swap, ev_hi, ev_lo), tl.where(do_swap, ev_lo, ev_hi)),
                (TILE_N,),
            )
            va, vb = tl.split(tl.reshape(V, (TILE_N, H, 2)))
            sw = do_swap[None, :]
            V_out = tl.reshape(tl.join(tl.where(sw, vb, va), tl.where(sw, va, vb)), (TILE_N, TILE_N))
        elif J_STEP == H:
            ev_lo, ev_hi = tl.split(tl.permute(tl.reshape(ev, (2, H)), (1, 0)))
            lo_idx = tl.arange(0, H)
            dir_desc = (lo_idx & K_SIZE) == 0
            if TIE_TOL > 0.0:
                tol = TIE_TOL * (tl.abs(ev_lo) + tl.abs(ev_hi))
                do_swap = tl.where(dir_desc, ev_lo < (ev_hi - tol), ev_lo > (ev_hi + tol))
            else:
                do_swap = tl.where(dir_desc, ev_lo < ev_hi, ev_lo > ev_hi)
            ev_out = tl.reshape(
                tl.permute(tl.join(tl.where(do_swap, ev_hi, ev_lo), tl.where(do_swap, ev_lo, ev_hi)), (1, 0)),
                (TILE_N,),
            )
            va, vb = tl.split(tl.permute(tl.reshape(V, (TILE_N, 2, H)), (0, 2, 1)))
            sw = do_swap[None, :]
            V_out = tl.reshape(
                tl.permute(tl.join(tl.where(sw, vb, va), tl.where(sw, va, vb)), (0, 2, 1)),
                (TILE_N, TILE_N),
            )
        else:
            G_BLK: tl.constexpr = TILE_N // (2 * J_STEP)
            ev_lo, ev_hi = tl.split(tl.permute(tl.reshape(ev, (G_BLK, 2, J_STEP)), (0, 2, 1)))
            lo_idx = tl.arange(0, G_BLK)[:, None] * (2 * J_STEP) + tl.arange(0, J_STEP)[None, :]
            dir_desc = (lo_idx & K_SIZE) == 0
            if TIE_TOL > 0.0:
                tol = TIE_TOL * (tl.abs(ev_lo) + tl.abs(ev_hi))
                do_swap = tl.where(dir_desc, ev_lo < (ev_hi - tol), ev_lo > (ev_hi + tol))
            else:
                do_swap = tl.where(dir_desc, ev_lo < ev_hi, ev_lo > ev_hi)
            ev_out = tl.reshape(
                tl.permute(tl.join(tl.where(do_swap, ev_hi, ev_lo), tl.where(do_swap, ev_lo, ev_hi)), (0, 2, 1)),
                (TILE_N,),
            )
            va, vb = tl.split(tl.permute(tl.reshape(V, (TILE_N, G_BLK, 2, J_STEP)), (0, 1, 3, 2)))
            sw = do_swap[None, :, :]
            V_out = tl.reshape(
                tl.permute(tl.join(tl.where(sw, vb, va), tl.where(sw, va, vb)), (0, 1, 3, 2)),
                (TILE_N, TILE_N),
            )
        return ev_out, V_out

    # =========================================================================
    # Universal Identity-Ending 1-Swap Hypercube Sweep Helpers (ID_HC)
    # (N=4: 3, N=8: 7, N=16: 15, N=32: 31 rounds)
    # Visits all N*(N-1)/2 pairs EXACTLY ONCE per sweep AND lands at BIT-EXACT
    # IDENTITY [0, 1, ..., N-1] at the end of every sweep with ZERO unriffle,
    # ZERO cross-warp tl.permute SMEM ConvertLayout stalls on nw=2, and ZERO
    # extra FLOPs — cutting total Jacobi sweeps by 14%-27% across N=4..32!
    # =========================================================================

    @triton.jit
    def _hc_sweep8_fp32(G, V, pair_mask, eps_c, rot_tol):
        G, V = _hc_round_fp32(G, V, pair_mask, eps_c, rot_tol, 8, 4, 1, 0)
        G, V = _hc_round_fp32(G, V, pair_mask, eps_c, rot_tol, 8, 4, 2, 3)
        G, V = _hc_round_fp32(G, V, pair_mask, eps_c, rot_tol, 8, 4, 1, 0)
        G, V = _hc_round_fp32(G, V, pair_mask, eps_c, rot_tol, 8, 4, 2, 3)
        G, V = _hc_round_fp32(G, V, pair_mask, eps_c, rot_tol, 8, 4, 1, 10)
        G, V = _hc_round_fp32(G, V, pair_mask, eps_c, rot_tol, 8, 4, 1, 10)
        G, V = _hc_round_fp32(G, V, pair_mask, eps_c, rot_tol, 8, 4, 2, 9)
        return 0.5 * (G + tl.trans(G)), V

    @triton.jit
    def _hc_sweep8_ruti_fp32(G, V, diag_mask, pair_mask, eps_c, rot_tol):
        d_e, d_o = tl.split(tl.reshape(tl.sum(tl.where(diag_mask, G, 0.0), axis=1), (4, 2)))
        G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 8, 4, 1, 0)
        G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 8, 4, 2, 3)
        G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 8, 4, 1, 0)
        G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 8, 4, 2, 3)
        G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 8, 4, 1, 10)
        G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 8, 4, 1, 10)
        G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 8, 4, 2, 9)
        return 0.5 * (G + tl.trans(G)), V

    @triton.jit
    def _hc_sweep8_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, USE_FAST_RSQRT: tl.constexpr = False):
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 8, 4, 1, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 8, 4, 2, 3, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 8, 4, 1, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 8, 4, 2, 3, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 8, 4, 1, 10, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 8, 4, 1, 10, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 8, 4, 2, 9, USE_FAST_RSQRT)
        return half64 * (G + tl.trans(G)), V

    @triton.jit
    def _hc_sweep8_ruti_fp64(G, V, diag_mask, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol):
        d_e, d_o = tl.split(tl.reshape(tl.sum(tl.where(diag_mask, G, z64), axis=1), (4, 2)))
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 8, 4, 1, 0)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 8, 4, 2, 3)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 8, 4, 1, 0)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 8, 4, 2, 3)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 8, 4, 1, 10)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 8, 4, 1, 10)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 8, 4, 2, 9)
        return half64 * (G + tl.trans(G)), V

    @triton.jit
    def _hc_sweep16_fp32(G, V, pair_mask, eps_c, rot_tol, USE_FAST_RSQRT: tl.constexpr = False):
        G, V = _hc_round_fp32(G, V, pair_mask, eps_c, rot_tol, 16, 8, 1, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp32(G, V, pair_mask, eps_c, rot_tol, 16, 8, 2, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp32(G, V, pair_mask, eps_c, rot_tol, 16, 8, 1, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp32(G, V, pair_mask, eps_c, rot_tol, 16, 8, 4, 15, USE_FAST_RSQRT)
        G, V = _hc_round_fp32(G, V, pair_mask, eps_c, rot_tol, 16, 8, 1, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp32(G, V, pair_mask, eps_c, rot_tol, 16, 8, 2, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp32(G, V, pair_mask, eps_c, rot_tol, 16, 8, 1, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp32(G, V, pair_mask, eps_c, rot_tol, 16, 8, 4, 15, USE_FAST_RSQRT)
        G, V = _hc_round_fp32(G, V, pair_mask, eps_c, rot_tol, 16, 8, 1, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp32(G, V, pair_mask, eps_c, rot_tol, 16, 8, 2, 51, USE_FAST_RSQRT)
        G, V = _hc_round_fp32(G, V, pair_mask, eps_c, rot_tol, 16, 8, 1, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp32(G, V, pair_mask, eps_c, rot_tol, 16, 8, 2, 51, USE_FAST_RSQRT)
        G, V = _hc_round_fp32(G, V, pair_mask, eps_c, rot_tol, 16, 8, 1, 170, USE_FAST_RSQRT)
        G, V = _hc_round_fp32(G, V, pair_mask, eps_c, rot_tol, 16, 8, 1, 170, USE_FAST_RSQRT)
        G, V = _hc_round_fp32(G, V, pair_mask, eps_c, rot_tol, 16, 8, 4, 150, USE_FAST_RSQRT)
        return 0.5 * (G + tl.trans(G)), V

    @triton.jit
    def _hc_sweep16_ruti_fp32(G, V, diag_mask, pair_mask, eps_c, rot_tol, USE_FAST_RSQRT: tl.constexpr = False):
        d_e, d_o = tl.split(tl.reshape(tl.sum(tl.where(diag_mask, G, 0.0), axis=1), (8, 2)))
        G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 16, 8, 1, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 16, 8, 2, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 16, 8, 1, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 16, 8, 4, 15, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 16, 8, 1, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 16, 8, 2, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 16, 8, 1, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 16, 8, 4, 15, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 16, 8, 1, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 16, 8, 2, 51, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 16, 8, 1, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 16, 8, 2, 51, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 16, 8, 1, 170, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 16, 8, 1, 170, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 16, 8, 4, 150, USE_FAST_RSQRT)
        return 0.5 * (G + tl.trans(G)), V

    @triton.jit
    def _hc_sweep16_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, USE_FAST_RSQRT: tl.constexpr = False):
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 16, 8, 1, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 16, 8, 2, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 16, 8, 1, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 16, 8, 4, 15, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 16, 8, 1, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 16, 8, 2, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 16, 8, 1, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 16, 8, 4, 15, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 16, 8, 1, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 16, 8, 2, 51, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 16, 8, 1, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 16, 8, 2, 51, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 16, 8, 1, 170, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 16, 8, 1, 170, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 16, 8, 4, 150, USE_FAST_RSQRT)
        return half64 * (G + tl.trans(G)), V

    @triton.jit
    def _hc_sweep16_ruti_fp64(G, V, diag_mask, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, USE_FAST_RSQRT: tl.constexpr = False):
        d_e, d_o = tl.split(tl.reshape(tl.sum(tl.where(diag_mask, G, z64), axis=1), (8, 2)))
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 16, 8, 1, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 16, 8, 2, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 16, 8, 1, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 16, 8, 4, 15, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 16, 8, 1, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 16, 8, 2, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 16, 8, 1, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 16, 8, 4, 15, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 16, 8, 1, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 16, 8, 2, 51, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 16, 8, 1, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 16, 8, 2, 51, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 16, 8, 1, 170, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 16, 8, 1, 170, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 16, 8, 4, 150, USE_FAST_RSQRT)
        return half64 * (G + tl.trans(G)), V

    @triton.jit
    def _hc_sweep32_fp32(G, V, diag_mask, pair_mask, eps_c, rot_tol, USE_FAST_RSQRT: tl.constexpr = False):
        d_e, d_o = tl.split(tl.reshape(tl.sum(tl.where(diag_mask, G, 0.0), axis=1), (16, 2)))
        for _r in range(2):
            G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
            G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 32, 16, 2, 0, USE_FAST_RSQRT)
            G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
            G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 32, 16, 4, 0, USE_FAST_RSQRT)
            G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
            G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 32, 16, 2, 0, USE_FAST_RSQRT)
            G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
            G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 32, 16, 8, 255, USE_FAST_RSQRT)
        for _r in range(2):
            G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
            G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 32, 16, 2, 0, USE_FAST_RSQRT)
            G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
            G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 32, 16, 4, 3855, USE_FAST_RSQRT)
        for _r in range(2):
            G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
            G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 32, 16, 2, 13107, USE_FAST_RSQRT)
        for _r in range(2):
            G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 32, 16, 1, 43690, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp32(G, V, d_e, d_o, pair_mask, eps_c, rot_tol, 32, 16, 8, 38505, USE_FAST_RSQRT)
        return 0.5 * (G + tl.trans(G)), V

    @triton.jit
    def _hc_sweep32_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, USE_FAST_RSQRT: tl.constexpr = 0):
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 2, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 4, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 2, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 8, 255, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 2, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 4, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 2, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 8, 255, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 2, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 4, 3855, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 2, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 4, 3855, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 2, 13107, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 2, 13107, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 43690, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 43690, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 8, 38505, USE_FAST_RSQRT)
        return half64 * (G + tl.trans(G)), V

    @triton.jit
    def _hc_sweep32_ruti_fp64(G, V, diag_mask, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, USE_FAST_RSQRT: tl.constexpr = 0):
        d_e, d_o = tl.split(tl.reshape(tl.sum(tl.where(diag_mask, G, z64), axis=1), (16, 2)))
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 2, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 4, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 2, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 8, 255, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 2, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 4, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 2, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 8, 255, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 2, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 4, 3855, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 2, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 4, 3855, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 2, 13107, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 0, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 2, 13107, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 43690, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 1, 43690, USE_FAST_RSQRT)
        G, V, d_e, d_o = _hc_round_ruti_fp64(G, V, d_e, d_o, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 32, 16, 8, 38505, USE_FAST_RSQRT)
        return half64 * (G + tl.trans(G)), V

    @triton.jit
    def _hc_sweep4_fp32(G, V, pair_mask, eps_c, rot_tol):
        G, V = _hc_round_fp32(G, V, pair_mask, eps_c, rot_tol, 4, 2, 1, 2)
        G, V = _hc_round_fp32(G, V, pair_mask, eps_c, rot_tol, 4, 2, 1, 2)
        G, V = _hc_round_fp32(G, V, pair_mask, eps_c, rot_tol, 4, 2, 1, 2)
        return 0.5 * (G + tl.trans(G)), V

    @triton.jit
    def _hc_sweep4_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, USE_FAST_RSQRT: tl.constexpr = False):
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 4, 2, 1, 2, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 4, 2, 1, 2, USE_FAST_RSQRT)
        G, V = _hc_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, 4, 2, 1, 2, USE_FAST_RSQRT)
        return half64 * (G + tl.trans(G)), V

    @triton.jit
    def _gf_sweep16_fp32(G, V, pair_mask, rot_tol):
        for _r in range(15):
            G, V = _gf_round_fp32(G, V, pair_mask, rot_tol, 16, 8, 1)
        return 0.5 * (G + tl.trans(G)), V

    @triton.jit
    def _gf_sweep16_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, rot_tol):
        min_g64 = tl.full([], 1e-100, dtype=tl.float64)
        min_n2_64 = tl.full([], 1e-200, dtype=tl.float64)
        for _r in range(15):
            G, V = _gf_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, min_g64, min_n2_64, rot_tol, 16, 8, 1)
        return half64 * (G + tl.trans(G)), V

    @triton.jit
    def _gf_sweep32_fp32(G, V, diag_mask, pair_mask, rot_tol):
        d_e, d_o = tl.split(tl.reshape(tl.sum(tl.where(diag_mask, G, 0.0), axis=1), (16, 2)))
        for _r in range(31):
            G, V, d_e, d_o = _gf_round_ruti_fp32(G, V, d_e, d_o, pair_mask, rot_tol, 32, 16, 2)
        return 0.5 * (G + tl.trans(G)), V

    @triton.jit
    def _gf_sweep32_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, rot_tol):
        min_g64 = tl.full([], 1e-100, dtype=tl.float64)
        min_n2_64 = tl.full([], 1e-200, dtype=tl.float64)
        for _r in range(31):
            G, V = _gf_round_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, min_g64, min_n2_64, rot_tol, 32, 16, 2)
        return half64 * (G + tl.trans(G)), V

    # =========================================================================
    # 0. Native Hypercube Gray-Code Jacobi-4 Kernels (N = 2..4, 3 rounds/sweep!)
    # =========================================================================

    @triton.jit
    def _bcast_lane0_fp64(x, lane0_mask, neg_inf):
        """Canonicalize a reduced fp64 scalar from lane 0 across all warp lanes via strictly associative max."""
        return tl.max(tl.where(lane0_mask, x, neg_inf), axis=0)

    @triton.jit
    def _gram4_pack_sym(g00, g01, g02, g03, g11, g12, g13, g22, g23, g33, idx, row):
        """Pack 10 unique upper-triangular Gram entries into a symmetric 4x4 register tile."""
        r0 = tl.where(idx == 0, g00, tl.where(idx == 1, g01, tl.where(idx == 2, g02, g03)))
        r1 = tl.where(idx == 0, g01, tl.where(idx == 1, g11, tl.where(idx == 2, g12, g13)))
        r2 = tl.where(idx == 0, g02, tl.where(idx == 1, g12, tl.where(idx == 2, g22, g23)))
        r3 = tl.where(idx == 0, g03, tl.where(idx == 1, g13, tl.where(idx == 2, g23, g33)))
        return tl.where(
            row == 0, r0[None, :],
            tl.where(row == 1, r1[None, :], tl.where(row == 2, r2[None, :], r3[None, :])),
        )

    @triton.jit
    def _gram4_sym_from_cols(a0, a1, a2, a3, idx, row):
        """Zero-3D symmetric 4x4 Gram matrix using only 10 unique dot products (no [BLOCK_M, 4, 4] tensor!)."""
        g00 = tl.sum(a0 * a0, axis=0)
        g01 = tl.sum(a0 * a1, axis=0)
        g02 = tl.sum(a0 * a2, axis=0)
        g03 = tl.sum(a0 * a3, axis=0)
        g11 = tl.sum(a1 * a1, axis=0)
        g12 = tl.sum(a1 * a2, axis=0)
        g13 = tl.sum(a1 * a3, axis=0)
        g22 = tl.sum(a2 * a2, axis=0)
        g23 = tl.sum(a2 * a3, axis=0)
        g33 = tl.sum(a3 * a3, axis=0)
        return _gram4_pack_sym(g00, g01, g02, g03, g11, g12, g13, g22, g23, g33, idx, row)

    @triton.jit
    def _gram4_sym_from_cols_fp64_canon(a0, a1, a2, a3, idx, row, lane0_mask, neg_inf):
        """Lane-canonicalized zero-3D symmetric 4x4 fp64 Gram matrix (bit-identical across all 32 warp lanes!)."""
        g00 = _bcast_lane0_fp64(tl.sum(a0 * a0, axis=0), lane0_mask, neg_inf)
        g01 = _bcast_lane0_fp64(tl.sum(a0 * a1, axis=0), lane0_mask, neg_inf)
        g02 = _bcast_lane0_fp64(tl.sum(a0 * a2, axis=0), lane0_mask, neg_inf)
        g03 = _bcast_lane0_fp64(tl.sum(a0 * a3, axis=0), lane0_mask, neg_inf)
        g11 = _bcast_lane0_fp64(tl.sum(a1 * a1, axis=0), lane0_mask, neg_inf)
        g12 = _bcast_lane0_fp64(tl.sum(a1 * a2, axis=0), lane0_mask, neg_inf)
        g13 = _bcast_lane0_fp64(tl.sum(a1 * a3, axis=0), lane0_mask, neg_inf)
        g22 = _bcast_lane0_fp64(tl.sum(a2 * a2, axis=0), lane0_mask, neg_inf)
        g23 = _bcast_lane0_fp64(tl.sum(a2 * a3, axis=0), lane0_mask, neg_inf)
        g33 = _bcast_lane0_fp64(tl.sum(a3 * a3, axis=0), lane0_mask, neg_inf)
        return _gram4_pack_sym(g00, g01, g02, g03, g11, g12, g13, g22, g23, g33, idx, row)

    @triton.jit
    def _matmul4_from_cols(a0, a1, a2, a3, W):
        """Zero-3D [BLOCK_M, 4] = [a0, a1, a2, a3] @ W[4, 4] via pure 2D register FMAs (0 reductions!)."""
        we, wo = tl.split(tl.reshape(tl.trans(W), (4, 2, 2)))
        w0, w2 = tl.split(we)
        w1, w3 = tl.split(wo)
        return (
            a0[:, None] * w0[None, :]
            + a1[:, None] * w1[None, :]
            + a2[:, None] * w2[None, :]
            + a3[:, None] * w3[None, :]
        )

    @triton.jit
    def _hjacobi4_svd_fp32_kernel(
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
        SINGLE_PASS: tl.constexpr = False,
    ):
        bid = tl.program_id(0).to(tl.int64)
        base_a = bid * stride_ab
        base_mn = bid * M * N
        base_nn = bid * N * N
        base_n = bid * N

        idx = tl.arange(0, 4)
        n_mask = idx < N
        nn_mask = n_mask[:, None] & n_mask[None, :]
        row = idx[:, None]
        col = idx[None, :]
        n64 = idx[None, :].to(tl.int64)

        if SINGLE_PASS:
            sp_m = tl.arange(0, BLOCK_M)
            sp_mask = (sp_m[:, None] < M) & n_mask[None, :]
            sp_m64 = sp_m[:, None].to(tl.int64)
            a_sp = tl.load(A_ptr + base_a + sp_m64 * stride_am + n64 * stride_an, mask=sp_mask, other=0.0).to(tl.float32)
            scale = tl.max(tl.max(tl.abs(a_sp), axis=0), axis=0)
            nonzero = scale > 0.0
            safe_scale = tl.where(nonzero, scale, 1.0)
            inv_scale = tl.where(nonzero, 1.0 / safe_scale, 0.0)
            ae, ao = tl.split(tl.reshape(a_sp, (BLOCK_M, 2, 2)))
            a0, a2 = tl.split(ae)
            a1, a3 = tl.split(ao)
            a0 = a0 * inv_scale
            a1 = a1 * inv_scale
            a2 = a2 * inv_scale
            a3 = a3 * inv_scale
            G = _gram4_sym_from_cols(a0, a1, a2, a3, idx, row)
        else:
            scale = tl.full([], 0.0, dtype=tl.float32)
            p00 = tl.zeros([BLOCK_M], dtype=tl.float32)
            p01 = tl.zeros([BLOCK_M], dtype=tl.float32)
            p02 = tl.zeros([BLOCK_M], dtype=tl.float32)
            p03 = tl.zeros([BLOCK_M], dtype=tl.float32)
            p11 = tl.zeros([BLOCK_M], dtype=tl.float32)
            p12 = tl.zeros([BLOCK_M], dtype=tl.float32)
            p13 = tl.zeros([BLOCK_M], dtype=tl.float32)
            p22 = tl.zeros([BLOCK_M], dtype=tl.float32)
            p23 = tl.zeros([BLOCK_M], dtype=tl.float32)
            p33 = tl.zeros([BLOCK_M], dtype=tl.float32)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
                scale = tl.maximum(scale, tl.max(tl.max(tl.abs(a_t), axis=0), axis=0))
                ae, ao = tl.split(tl.reshape(a_t, (BLOCK_M, 2, 2)))
                a0_t, a2_t = tl.split(ae)
                a1_t, a3_t = tl.split(ao)
                p00 = p00 + a0_t * a0_t
                p01 = p01 + a0_t * a1_t
                p02 = p02 + a0_t * a2_t
                p03 = p03 + a0_t * a3_t
                p11 = p11 + a1_t * a1_t
                p12 = p12 + a1_t * a2_t
                p13 = p13 + a1_t * a3_t
                p22 = p22 + a2_t * a2_t
                p23 = p23 + a2_t * a3_t
                p33 = p33 + a3_t * a3_t
            nonzero = scale > 0.0
            safe_scale = tl.where(nonzero, scale, 1.0)
            inv_scale = tl.where(nonzero, 1.0 / safe_scale, 0.0)
            need_rescale = tl.where(nonzero & ((scale > 1e14) | (scale < 1e-12)), tl.full([], 1, dtype=tl.int32), tl.full([], 0, dtype=tl.int32))
            if need_rescale != 0:
                G = tl.zeros([4, 4], dtype=tl.float32)
                for m0 in range(0, M, BLOCK_M):
                    m_offs = m0 + tl.arange(0, BLOCK_M)
                    mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                    a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                    a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32) * inv_scale
                    ae, ao = tl.split(tl.reshape(a_t, (BLOCK_M, 2, 2)))
                    a0_t, a2_t = tl.split(ae)
                    a1_t, a3_t = tl.split(ao)
                    G = G + _gram4_sym_from_cols(a0_t, a1_t, a2_t, a3_t, idx, row)
            else:
                inv_s2 = inv_scale * inv_scale
                G = _gram4_pack_sym(
                    tl.sum(p00, axis=0) * inv_s2,
                    tl.sum(p01, axis=0) * inv_s2,
                    tl.sum(p02, axis=0) * inv_s2,
                    tl.sum(p03, axis=0) * inv_s2,
                    tl.sum(p11, axis=0) * inv_s2,
                    tl.sum(p12, axis=0) * inv_s2,
                    tl.sum(p13, axis=0) * inv_s2,
                    tl.sum(p22, axis=0) * inv_s2,
                    tl.sum(p23, axis=0) * inv_s2,
                    tl.sum(p33, axis=0) * inv_s2,
                    idx,
                    row,
                )

        diag_mask = row == col
        off_mask = row != col
        pair_mask = (row >> 1) == tl.arange(0, 2)[None, :]
        eps_c = tl.full([], 1e-14, dtype=tl.float32)
        rot_tol = tl.full([], 1e-7, dtype=tl.float32)
        stop_tol = tl.full([], 2e-6, dtype=tl.float32)
        # Compute monotonic pre-loop g_stop BEFORE stamping -1.0 padded sentinels!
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
                    G, V = _hc_sweep4_fp32(G, V, pair_mask, eps_c, rot_tol)

        ev_s = tl.sum(tl.where(diag_mask, G, 0.0), axis=1)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 4, 2, 1)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 4, 4, 2)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 4, 4, 1)

        s_n = tl.sqrt(tl.maximum(tl.where(n_mask, ev_s, 0.0), 0.0))
        s_n_max = tl.max(s_n, axis=0)
        s_min_c = tl.full([], S_MIN, dtype=tl.float32)
        s_floor = tl.maximum(s_min_c * s_n_max, s_min_c)
        inv_sn = tl.where(n_mask & nonzero & (s_n > s_floor), 1.0 / tl.maximum(s_n, s_min_c), 0.0)

        s_out = s_n * scale
        tl.store(S_ptr + base_n + idx, s_out.to(S_ptr.dtype.element_ty), mask=n_mask)
        vh_out = tl.trans(V)
        tl.store(Vh_ptr + base_nn + row.to(tl.int64) * N + col, vh_out.to(Vh_ptr.dtype.element_ty), mask=nn_mask)

        if SINGLE_PASS:
            v_scaled = tl.where(nn_mask, V * inv_sn[None, :], 0.0)
            u_sp = _matmul4_from_cols(a0, a1, a2, a3, v_scaled)
            tl.store(U_ptr + base_mn + sp_m64 * N + col, u_sp.to(U_ptr.dtype.element_ty), mask=sp_mask)
        else:
            vh_sc = tl.where(nn_mask, vh_out * (inv_sn * inv_scale)[:, None], 0.0)
            we, wo = tl.split(tl.reshape(vh_sc, (4, 2, 2)))
            w0, w2 = tl.split(we)
            w1, w3 = tl.split(wo)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                m64 = m_offs[:, None].to(tl.int64)
                a_idx = base_a + m64 * stride_am + n64 * stride_an
                u_idx = base_mn + m64 * N + col
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
                ae, ao = tl.split(tl.reshape(a_t, (BLOCK_M, 2, 2)))
                a0_t, a2_t = tl.split(ae)
                a1_t, a3_t = tl.split(ao)
                u_t = (
                    a0_t[:, None] * w0[None, :]
                    + a1_t[:, None] * w1[None, :]
                    + a2_t[:, None] * w2[None, :]
                    + a3_t[:, None] * w3[None, :]
                )
                tl.store(U_ptr + u_idx, u_t.to(U_ptr.dtype.element_ty), mask=mn_mask)

    @triton.jit
    def _hjacobi4_svd_fp64_kernel(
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
        SINGLE_PASS: tl.constexpr = False,
        USE_FAST_RSQRT: tl.constexpr = False,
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
        neg_inf64 = tl.full([], -1e308, dtype=tl.float64)
        lane0_mask = tl.arange(0, BLOCK_M) == 0

        idx = tl.arange(0, 4)
        n_mask = idx < N
        nn_mask = n_mask[:, None] & n_mask[None, :]
        row = idx[:, None]
        col = idx[None, :]
        n64 = idx[None, :].to(tl.int64)

        if SINGLE_PASS:
            sp_m = tl.arange(0, BLOCK_M)
            sp_mask = (sp_m[:, None] < M) & n_mask[None, :]
            sp_m64 = sp_m[:, None].to(tl.int64)
            a_sp = tl.load(A_ptr + base_a + sp_m64 * stride_am + n64 * stride_an, mask=sp_mask, other=0.0).to(tl.float64)
            scale = tl.max(tl.max(tl.abs(a_sp), axis=0), axis=0)
            nonzero = scale > z64
            safe_scale = tl.where(nonzero, scale, o64)
            inv_scale = tl.where(nonzero, o64 / safe_scale, z64)
            ae, ao = tl.split(tl.reshape(a_sp, (BLOCK_M, 2, 2)))
            a0, a2 = tl.split(ae)
            a1, a3 = tl.split(ao)
            a0 = a0 * inv_scale
            a1 = a1 * inv_scale
            a2 = a2 * inv_scale
            a3 = a3 * inv_scale
            G = _gram4_sym_from_cols_fp64_canon(a0, a1, a2, a3, idx, row, lane0_mask, neg_inf64)
        else:
            scale = z64
            p00 = tl.zeros([BLOCK_M], dtype=tl.float64)
            p01 = tl.zeros([BLOCK_M], dtype=tl.float64)
            p02 = tl.zeros([BLOCK_M], dtype=tl.float64)
            p03 = tl.zeros([BLOCK_M], dtype=tl.float64)
            p11 = tl.zeros([BLOCK_M], dtype=tl.float64)
            p12 = tl.zeros([BLOCK_M], dtype=tl.float64)
            p13 = tl.zeros([BLOCK_M], dtype=tl.float64)
            p22 = tl.zeros([BLOCK_M], dtype=tl.float64)
            p23 = tl.zeros([BLOCK_M], dtype=tl.float64)
            p33 = tl.zeros([BLOCK_M], dtype=tl.float64)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
                scale = tl.maximum(scale, tl.max(tl.max(tl.abs(a_t), axis=0), axis=0))
                ae, ao = tl.split(tl.reshape(a_t, (BLOCK_M, 2, 2)))
                a0_t, a2_t = tl.split(ae)
                a1_t, a3_t = tl.split(ao)
                p00 = p00 + a0_t * a0_t
                p01 = p01 + a0_t * a1_t
                p02 = p02 + a0_t * a2_t
                p03 = p03 + a0_t * a3_t
                p11 = p11 + a1_t * a1_t
                p12 = p12 + a1_t * a2_t
                p13 = p13 + a1_t * a3_t
                p22 = p22 + a2_t * a2_t
                p23 = p23 + a2_t * a3_t
                p33 = p33 + a3_t * a3_t
            nonzero = scale > z64
            safe_scale = tl.where(nonzero, scale, o64)
            inv_scale = tl.where(nonzero, o64 / safe_scale, z64)
            hi_safe64 = tl.full([], 1e120, dtype=tl.float64)
            lo_safe64 = tl.full([], 1e-110, dtype=tl.float64)
            need_rescale = tl.where(nonzero & ((scale > hi_safe64) | (scale < lo_safe64)), tl.full([], 1, dtype=tl.int32), tl.full([], 0, dtype=tl.int32))
            if need_rescale != 0:
                G = tl.zeros([4, 4], dtype=tl.float64)
                for m0 in range(0, M, BLOCK_M):
                    m_offs = m0 + tl.arange(0, BLOCK_M)
                    mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                    a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                    a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64) * inv_scale
                    ae, ao = tl.split(tl.reshape(a_t, (BLOCK_M, 2, 2)))
                    a0_t, a2_t = tl.split(ae)
                    a1_t, a3_t = tl.split(ao)
                    G = G + _gram4_sym_from_cols_fp64_canon(a0_t, a1_t, a2_t, a3_t, idx, row, lane0_mask, neg_inf64)
            else:
                inv_s2 = inv_scale * inv_scale
                G = _gram4_pack_sym(
                    _bcast_lane0_fp64(tl.sum(p00, axis=0) * inv_s2, lane0_mask, neg_inf64),
                    _bcast_lane0_fp64(tl.sum(p01, axis=0) * inv_s2, lane0_mask, neg_inf64),
                    _bcast_lane0_fp64(tl.sum(p02, axis=0) * inv_s2, lane0_mask, neg_inf64),
                    _bcast_lane0_fp64(tl.sum(p03, axis=0) * inv_s2, lane0_mask, neg_inf64),
                    _bcast_lane0_fp64(tl.sum(p11, axis=0) * inv_s2, lane0_mask, neg_inf64),
                    _bcast_lane0_fp64(tl.sum(p12, axis=0) * inv_s2, lane0_mask, neg_inf64),
                    _bcast_lane0_fp64(tl.sum(p13, axis=0) * inv_s2, lane0_mask, neg_inf64),
                    _bcast_lane0_fp64(tl.sum(p22, axis=0) * inv_s2, lane0_mask, neg_inf64),
                    _bcast_lane0_fp64(tl.sum(p23, axis=0) * inv_s2, lane0_mask, neg_inf64),
                    _bcast_lane0_fp64(tl.sum(p33, axis=0) * inv_s2, lane0_mask, neg_inf64),
                    idx,
                    row,
                )

        diag_mask = row == col
        off_mask = row != col
        pair_mask = (row >> 1) == tl.arange(0, 2)[None, :]
        eps_c = tl.full([], 1e-30, dtype=tl.float64)
        rot_tol = tl.full([], 1e-15, dtype=tl.float64)
        stop_tol = tl.full([], 2e-14, dtype=tl.float64)
        # Compute monotonic pre-loop g_stop BEFORE stamping -1.0 padded sentinels!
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
                    G, V = _hc_sweep4_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, USE_FAST_RSQRT)

        ev_s = tl.sum(tl.where(diag_mask, G, z64), axis=1)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 4, 2, 1, 1e-12)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 4, 4, 2, 1e-12)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 4, 4, 1, 1e-12)

        s_n = tl.sqrt(tl.maximum(tl.where(n_mask, ev_s, z64), z64))
        s_n_max = tl.max(s_n, axis=0)
        s_min_c = tl.full([], S_MIN, dtype=tl.float64)
        s_floor = tl.maximum(s_min_c * s_n_max, s_min_c)
        inv_sn = tl.where(n_mask & nonzero & (s_n > s_floor), o64 / tl.maximum(s_n, s_min_c), z64)

        s_out = s_n * scale
        tl.store(S_ptr + base_n + idx, s_out.to(S_ptr.dtype.element_ty), mask=n_mask)
        vh_out = tl.trans(V)
        tl.store(Vh_ptr + base_nn + row.to(tl.int64) * N + col, vh_out.to(Vh_ptr.dtype.element_ty), mask=nn_mask)

        if SINGLE_PASS:
            v_scaled = tl.where(nn_mask, V * inv_sn[None, :], z64)
            u_sp = _matmul4_from_cols(a0, a1, a2, a3, v_scaled)
            tl.store(U_ptr + base_mn + sp_m64 * N + col, u_sp.to(U_ptr.dtype.element_ty), mask=sp_mask)
        else:
            vh_sc = tl.where(nn_mask, vh_out * (inv_sn * inv_scale)[:, None], z64)
            w0 = tl.sum(tl.where(col == 0, vh_sc, z64), axis=1)
            w1 = tl.sum(tl.where(col == 1, vh_sc, z64), axis=1)
            w2 = tl.sum(tl.where(col == 2, vh_sc, z64), axis=1)
            w3 = tl.sum(tl.where(col == 3, vh_sc, z64), axis=1)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                m64 = m_offs[:, None].to(tl.int64)
                a_idx = base_a + m64 * stride_am + n64 * stride_an
                u_idx = base_mn + m64 * N + col
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
                ae, ao = tl.split(tl.reshape(a_t, (BLOCK_M, 2, 2)))
                a0_t, a2_t = tl.split(ae)
                a1_t, a3_t = tl.split(ao)
                u_t = (
                    a0_t[:, None] * w0[None, :]
                    + a1_t[:, None] * w1[None, :]
                    + a2_t[:, None] * w2[None, :]
                    + a3_t[:, None] * w3[None, :]
                )
                tl.store(U_ptr + u_idx, u_t.to(U_ptr.dtype.element_ty), mask=mn_mask)

    @triton.jit
    def _hjacobi4_polar_fp32_kernel(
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
        SINGLE_PASS: tl.constexpr = False,
    ):
        bid = tl.program_id(0).to(tl.int64)
        base_a = bid * stride_ab
        base_mn = bid * M * N

        idx = tl.arange(0, 4)
        n_mask = idx < N
        row = idx[:, None]
        col = idx[None, :]
        n64 = idx[None, :].to(tl.int64)

        if SINGLE_PASS:
            sp_m = tl.arange(0, BLOCK_M)
            sp_mask = (sp_m[:, None] < M) & n_mask[None, :]
            sp_m64 = sp_m[:, None].to(tl.int64)
            a_sp = tl.load(A_ptr + base_a + sp_m64 * stride_am + n64 * stride_an, mask=sp_mask, other=0.0).to(tl.float32)
            scale = tl.max(tl.max(tl.abs(a_sp), axis=0), axis=0)
            nonzero = scale > 0.0
            safe_scale = tl.where(nonzero, scale, 1.0)
            inv_scale = tl.where(nonzero, 1.0 / safe_scale, 0.0)
            ae, ao = tl.split(tl.reshape(a_sp, (BLOCK_M, 2, 2)))
            a0, a2 = tl.split(ae)
            a1, a3 = tl.split(ao)
            a0 = a0 * inv_scale
            a1 = a1 * inv_scale
            a2 = a2 * inv_scale
            a3 = a3 * inv_scale
            G = _gram4_sym_from_cols(a0, a1, a2, a3, idx, row)
        else:
            scale = tl.full([], 0.0, dtype=tl.float32)
            G = tl.zeros([4, 4], dtype=tl.float32)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
                scale = tl.maximum(scale, tl.max(tl.max(tl.abs(a_t), axis=0), axis=0))
                ae, ao = tl.split(tl.reshape(a_t, (BLOCK_M, 2, 2)))
                a0_t, a2_t = tl.split(ae)
                a1_t, a3_t = tl.split(ao)
                G = G + _gram4_sym_from_cols(a0_t, a1_t, a2_t, a3_t, idx, row)
            nonzero = scale > 0.0
            safe_scale = tl.where(nonzero, scale, 1.0)
            inv_scale = tl.where(nonzero, 1.0 / safe_scale, 0.0)
            need_rescale = tl.where(nonzero & ((scale > 1e14) | (scale < 1e-12)), tl.full([], 1, dtype=tl.int32), tl.full([], 0, dtype=tl.int32))
            if need_rescale != 0:
                G = tl.zeros([4, 4], dtype=tl.float32)
                for m0 in range(0, M, BLOCK_M):
                    m_offs = m0 + tl.arange(0, BLOCK_M)
                    mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                    a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                    a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32) * inv_scale
                    ae, ao = tl.split(tl.reshape(a_t, (BLOCK_M, 2, 2)))
                    a0_t, a2_t = tl.split(ae)
                    a1_t, a3_t = tl.split(ao)
                    G = G + _gram4_sym_from_cols(a0_t, a1_t, a2_t, a3_t, idx, row)
            else:
                G = G * (inv_scale * inv_scale)

        diag_mask = row == col
        off_mask = row != col
        pair_mask = (row >> 1) == tl.arange(0, 2)[None, :]
        eps_c = tl.full([], 1e-14, dtype=tl.float32)
        rot_tol = tl.full([], 1e-7, dtype=tl.float32)
        stop_tol = tl.full([], 2e-6, dtype=tl.float32)
        # Compute monotonic pre-loop g_stop BEFORE stamping -1.0 padded sentinels!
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
                    G, V = _hc_sweep4_fp32(G, V, pair_mask, eps_c, rot_tol)

        ev = tl.sum(tl.where(diag_mask, G, 0.0), axis=1)
        is_real = ev > -0.5
        s_n = tl.sqrt(tl.maximum(tl.where(is_real, ev, 0.0), 0.0))
        s_n_max = tl.max(s_n, axis=0)
        s_min_c = tl.full([], S_MIN, dtype=tl.float32)
        s_floor = tl.maximum(s_min_c * s_n_max, s_min_c)
        inv_sn = tl.where(is_real & nonzero & (s_n > s_floor), 1.0 / tl.maximum(s_n, s_min_c), 0.0)
        V_act = tl.where(n_mask[:, None] & is_real[None, :], V, 0.0)

        if SINGLE_PASS:
            V_sc = V_act * inv_sn[None, :]
            p_mat = tl.sum(V_sc[:, None, :] * V_act[None, :, :], axis=2)
            q_sp = _matmul4_from_cols(a0, a1, a2, a3, p_mat)
            tl.store(Q_ptr + base_mn + sp_m64 * N + col, q_sp.to(Q_ptr.dtype.element_ty), mask=sp_mask)
        else:
            V_sc = V_act * (inv_sn * inv_scale)[None, :]
            p_mat = tl.sum(V_sc[:, None, :] * V_act[None, :, :], axis=2)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                m64 = m_offs[:, None].to(tl.int64)
                a_idx = base_a + m64 * stride_am + n64 * stride_an
                q_idx = base_mn + m64 * N + col
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
                ae, ao = tl.split(tl.reshape(a_t, (BLOCK_M, 2, 2)))
                a0_t, a2_t = tl.split(ae)
                a1_t, a3_t = tl.split(ao)
                q_t = _matmul4_from_cols(a0_t, a1_t, a2_t, a3_t, p_mat)
                tl.store(Q_ptr + q_idx, q_t.to(Q_ptr.dtype.element_ty), mask=mn_mask)

    @triton.jit
    def _hjacobi4_polar_fp64_kernel(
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
        SINGLE_PASS: tl.constexpr = False,
        USE_FAST_RSQRT: tl.constexpr = False,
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

        idx = tl.arange(0, 4)
        n_mask = idx < N
        row = idx[:, None]
        col = idx[None, :]
        n64 = idx[None, :].to(tl.int64)

        if SINGLE_PASS:
            sp_m = tl.arange(0, BLOCK_M)
            sp_mask = (sp_m[:, None] < M) & n_mask[None, :]
            sp_m64 = sp_m[:, None].to(tl.int64)
            a_sp = tl.load(A_ptr + base_a + sp_m64 * stride_am + n64 * stride_an, mask=sp_mask, other=0.0).to(tl.float64)
            scale = tl.max(tl.max(tl.abs(a_sp), axis=0), axis=0)
            nonzero = scale > z64
            safe_scale = tl.where(nonzero, scale, o64)
            inv_scale = tl.where(nonzero, o64 / safe_scale, z64)
            ae, ao = tl.split(tl.reshape(a_sp, (BLOCK_M, 2, 2)))
            a0, a2 = tl.split(ae)
            a1, a3 = tl.split(ao)
            a0 = a0 * inv_scale
            a1 = a1 * inv_scale
            a2 = a2 * inv_scale
            a3 = a3 * inv_scale
            G = _gram4_sym_from_cols(a0, a1, a2, a3, idx, row)
        else:
            scale = z64
            G = tl.zeros([4, 4], dtype=tl.float64)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
                scale = tl.maximum(scale, tl.max(tl.max(tl.abs(a_t), axis=0), axis=0))
                ae, ao = tl.split(tl.reshape(a_t, (BLOCK_M, 2, 2)))
                a0_t, a2_t = tl.split(ae)
                a1_t, a3_t = tl.split(ao)
                G = G + _gram4_sym_from_cols(a0_t, a1_t, a2_t, a3_t, idx, row)
            nonzero = scale > z64
            safe_scale = tl.where(nonzero, scale, o64)
            inv_scale = tl.where(nonzero, o64 / safe_scale, z64)
            hi_safe64 = tl.full([], 1e120, dtype=tl.float64)
            lo_safe64 = tl.full([], 1e-110, dtype=tl.float64)
            need_rescale = tl.where(nonzero & ((scale > hi_safe64) | (scale < lo_safe64)), tl.full([], 1, dtype=tl.int32), tl.full([], 0, dtype=tl.int32))
            if need_rescale != 0:
                G = tl.zeros([4, 4], dtype=tl.float64)
                for m0 in range(0, M, BLOCK_M):
                    m_offs = m0 + tl.arange(0, BLOCK_M)
                    mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                    a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                    a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64) * inv_scale
                    ae, ao = tl.split(tl.reshape(a_t, (BLOCK_M, 2, 2)))
                    a0_t, a2_t = tl.split(ae)
                    a1_t, a3_t = tl.split(ao)
                    G = G + _gram4_sym_from_cols(a0_t, a1_t, a2_t, a3_t, idx, row)
            else:
                G = G * (inv_scale * inv_scale)

        diag_mask = row == col
        off_mask = row != col
        pair_mask = (row >> 1) == tl.arange(0, 2)[None, :]
        eps_c = tl.full([], 1e-30, dtype=tl.float64)
        rot_tol = tl.full([], 1e-15, dtype=tl.float64)
        stop_tol = tl.full([], 2e-14, dtype=tl.float64)
        # Compute monotonic pre-loop g_stop BEFORE stamping -1.0 padded sentinels!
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
                    G, V = _hc_sweep4_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, USE_FAST_RSQRT)

        ev = tl.sum(tl.where(diag_mask, G, z64), axis=1)
        is_real = ev > mhalf64
        s_n = tl.sqrt(tl.maximum(tl.where(is_real, ev, z64), z64))
        s_n_max = tl.max(s_n, axis=0)
        s_min_c = tl.full([], S_MIN, dtype=tl.float64)
        s_floor = tl.maximum(s_min_c * s_n_max, s_min_c)
        inv_sn = tl.where(is_real & nonzero & (s_n > s_floor), o64 / tl.maximum(s_n, s_min_c), z64)
        V_act = tl.where(n_mask[:, None] & is_real[None, :], V, z64)

        if SINGLE_PASS:
            V_sc = V_act * inv_sn[None, :]
            p_mat = tl.sum(V_sc[:, None, :] * V_act[None, :, :], axis=2)
            q_sp = _matmul4_from_cols(a0, a1, a2, a3, p_mat)
            tl.store(Q_ptr + base_mn + sp_m64 * N + col, q_sp.to(Q_ptr.dtype.element_ty), mask=sp_mask)
        else:
            V_sc = V_act * (inv_sn * inv_scale)[None, :]
            p_mat = tl.sum(V_sc[:, None, :] * V_act[None, :, :], axis=2)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                m64 = m_offs[:, None].to(tl.int64)
                a_idx = base_a + m64 * stride_am + n64 * stride_an
                q_idx = base_mn + m64 * N + col
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
                ae, ao = tl.split(tl.reshape(a_t, (BLOCK_M, 2, 2)))
                a0_t, a2_t = tl.split(ae)
                a1_t, a3_t = tl.split(ao)
                q_t = _matmul4_from_cols(a0_t, a1_t, a2_t, a3_t, p_mat)
                tl.store(Q_ptr + q_idx, q_t.to(Q_ptr.dtype.element_ty), mask=mn_mask)

    # =========================================================================
    # 1. Hypercube Gray-Code Jacobi-8 Kernels (N = 2..8, ZERO tl.dot ANYWHERE!)
    # =========================================================================

    @triton.jit
    def _hjacobi8_svd_fp32_kernel(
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
        USE_RUTI: tl.constexpr = False,
    ):
        bid = tl.program_id(0).to(tl.int64)
        base_a = bid * stride_ab
        base_mn = bid * M * N
        base_nn = bid * N * N
        base_n = bid * N

        idx = tl.arange(0, 8)
        n_mask = idx < N
        nn_mask = n_mask[:, None] & n_mask[None, :]
        row = idx[:, None]
        col = idx[None, :]
        n64 = idx[None, :].to(tl.int64)

        if SPEC_1PASS:
            scale = tl.full([], 0.0, dtype=tl.float32)
            G = tl.zeros([8, 8], dtype=tl.float32)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
                scale = tl.maximum(scale, tl.max(tl.max(tl.abs(a_t), axis=0), axis=0))
                G = G + tl.sum(a_t[:, :, None] * a_t[:, None, :], axis=0)
            nonzero = scale > 0.0
            safe_scale = tl.where(nonzero, scale, 1.0)
            inv_scale = tl.where(nonzero, 1.0 / safe_scale, 0.0)
            need_rescale = tl.where(nonzero & ((scale > 1e14) | (scale < 1e-12)), tl.full([], 1, dtype=tl.int32), tl.full([], 0, dtype=tl.int32))
            if need_rescale != 0:
                G = tl.zeros([8, 8], dtype=tl.float32)
                for m0 in range(0, M, BLOCK_M):
                    m_offs = m0 + tl.arange(0, BLOCK_M)
                    mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                    a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                    a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
                    a_n = a_t * inv_scale
                    G = G + tl.sum(a_n[:, :, None] * a_n[:, None, :], axis=0)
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
            G = tl.zeros([8, 8], dtype=tl.float32)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
                a_n = a_t * inv_scale
                G = G + tl.sum(a_n[:, :, None] * a_n[:, None, :], axis=0)

        diag_mask = row == col
        off_mask = row != col
        pair_mask = (row >> 1) == tl.arange(0, 4)[None, :]
        eps_c = tl.full([], 1e-14, dtype=tl.float32)
        rot_tol = tl.full([], 1e-7, dtype=tl.float32)
        stop_tol = tl.full([], 2e-6, dtype=tl.float32)
        # Compute monotonic pre-loop g_stop BEFORE stamping -1.0 padded sentinels!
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
                    if USE_RUTI:
                        G, V = _hc_sweep8_ruti_fp32(G, V, diag_mask, pair_mask, eps_c, rot_tol)
                    else:
                        G, V = _hc_sweep8_fp32(G, V, pair_mask, eps_c, rot_tol)

        # 6-stage zero-dot Bitonic sort: real PSD eigenvalues (>=0) automatically sort above -1.0 sentinels!
        ev_s = tl.sum(tl.where(diag_mask, G, 0.0), axis=1)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 8, 2, 1)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 8, 4, 2)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 8, 4, 1)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 8, 8, 4)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 8, 8, 2)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 8, 8, 1)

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
            u_t = tl.sum(a_t[:, :, None] * v_scaled[None, :, :], axis=1)
            tl.store(U_ptr + u_idx, u_t.to(U_ptr.dtype.element_ty), mask=mn_mask)

    @triton.jit
    def _hjacobi8_svd_fp64_kernel(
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
        USE_RUTI: tl.constexpr = False,
        USE_FAST_RSQRT: tl.constexpr = False,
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

        idx = tl.arange(0, 8)
        n_mask = idx < N
        nn_mask = n_mask[:, None] & n_mask[None, :]
        row = idx[:, None]
        col = idx[None, :]
        n64 = idx[None, :].to(tl.int64)

        if SPEC_1PASS:
            scale = z64
            G = tl.zeros([8, 8], dtype=tl.float64)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
                scale = tl.maximum(scale, tl.max(tl.max(tl.abs(a_t), axis=0), axis=0))
                G = G + tl.sum(a_t[:, :, None] * a_t[:, None, :], axis=0)
            nonzero = scale > z64
            safe_scale = tl.where(nonzero, scale, o64)
            inv_scale = tl.where(nonzero, o64 / safe_scale, z64)
            hi_safe64 = tl.full([], 1e120, dtype=tl.float64)
            lo_safe64 = tl.full([], 1e-110, dtype=tl.float64)
            need_rescale = tl.where(nonzero & ((scale > hi_safe64) | (scale < lo_safe64)), tl.full([], 1, dtype=tl.int32), tl.full([], 0, dtype=tl.int32))
            if need_rescale != 0:
                G = tl.zeros([8, 8], dtype=tl.float64)
                for m0 in range(0, M, BLOCK_M):
                    m_offs = m0 + tl.arange(0, BLOCK_M)
                    mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                    a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                    a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
                    a_n = a_t * inv_scale
                    G = G + tl.sum(a_n[:, :, None] * a_n[:, None, :], axis=0)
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
            G = tl.zeros([8, 8], dtype=tl.float64)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
                a_n = a_t * inv_scale
                G = G + tl.sum(a_n[:, :, None] * a_n[:, None, :], axis=0)

        diag_mask = row == col
        off_mask = row != col
        pair_mask = (row >> 1) == tl.arange(0, 4)[None, :]
        eps_c = tl.full([], 1e-30, dtype=tl.float64)
        rot_tol = tl.full([], 1e-15, dtype=tl.float64)
        stop_tol = tl.full([], 1e-13, dtype=tl.float64)
        # Compute monotonic pre-loop g_stop BEFORE stamping -1.0 padded sentinels!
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
                    if USE_RUTI:
                        G, V = _hc_sweep8_ruti_fp64(G, V, diag_mask, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol)
                    else:
                        G, V = _hc_sweep8_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, USE_FAST_RSQRT)

        ev_s = tl.sum(tl.where(diag_mask, G, z64), axis=1)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 8, 2, 1)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 8, 4, 2)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 8, 4, 1)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 8, 8, 4)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 8, 8, 2)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 8, 8, 1)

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
            u_t = tl.sum(a_t[:, :, None] * v_scaled[None, :, :], axis=1)
            tl.store(U_ptr + u_idx, u_t.to(U_ptr.dtype.element_ty), mask=mn_mask)

    @triton.jit
    def _hjacobi8_polar_fp32_kernel(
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
        USE_RUTI: tl.constexpr = False,
    ):
        bid = tl.program_id(0).to(tl.int64)
        base_a = bid * stride_ab
        base_mn = bid * M * N

        idx = tl.arange(0, 8)
        n_mask = idx < N
        row = idx[:, None]
        col = idx[None, :]
        n64 = idx[None, :].to(tl.int64)

        if SPEC_1PASS:
            scale = tl.full([], 0.0, dtype=tl.float32)
            G = tl.zeros([8, 8], dtype=tl.float32)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
                scale = tl.maximum(scale, tl.max(tl.max(tl.abs(a_t), axis=0), axis=0))
                G = G + tl.sum(a_t[:, :, None] * a_t[:, None, :], axis=0)
            nonzero = scale > 0.0
            safe_scale = tl.where(nonzero, scale, 1.0)
            inv_scale = tl.where(nonzero, 1.0 / safe_scale, 0.0)
            need_rescale = tl.where(nonzero & ((scale > 1e14) | (scale < 1e-12)), tl.full([], 1, dtype=tl.int32), tl.full([], 0, dtype=tl.int32))
            if need_rescale != 0:
                G = tl.zeros([8, 8], dtype=tl.float32)
                for m0 in range(0, M, BLOCK_M):
                    m_offs = m0 + tl.arange(0, BLOCK_M)
                    mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                    a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                    a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
                    a_n = a_t * inv_scale
                    G = G + tl.sum(a_n[:, :, None] * a_n[:, None, :], axis=0)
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
            G = tl.zeros([8, 8], dtype=tl.float32)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
                a_n = a_t * inv_scale
                G = G + tl.sum(a_n[:, :, None] * a_n[:, None, :], axis=0)

        diag_mask = row == col
        off_mask = row != col
        pair_mask = (row >> 1) == tl.arange(0, 4)[None, :]
        eps_c = tl.full([], 1e-14, dtype=tl.float32)
        rot_tol = tl.full([], 1e-7, dtype=tl.float32)
        stop_tol = tl.full([], 2e-6, dtype=tl.float32)
        # Compute monotonic pre-loop g_stop BEFORE stamping -1.0 padded sentinels!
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
                    if USE_RUTI:
                        G, V = _hc_sweep8_ruti_fp32(G, V, diag_mask, pair_mask, eps_c, rot_tol)
                    else:
                        G, V = _hc_sweep8_fp32(G, V, pair_mask, eps_c, rot_tol)

        ev = tl.sum(tl.where(diag_mask, G, 0.0), axis=1)
        is_real = ev > -0.5
        s_n = tl.sqrt(tl.maximum(tl.where(is_real, ev, 0.0), 0.0))
        s_n_max = tl.max(s_n, axis=0)
        s_min_c = tl.full([], S_MIN, dtype=tl.float32)
        s_floor = tl.maximum(s_min_c * s_n_max, s_min_c)
        inv_sn = tl.where(is_real & nonzero & (s_n > s_floor), 1.0 / tl.maximum(s_n, s_min_c), 0.0)
        V_act = tl.where(n_mask[:, None] & is_real[None, :], V, 0.0)
        V_sc = V_act * (inv_sn * inv_scale)[None, :]
        p_mat = tl.sum(V_sc[:, None, :] * V_act[None, :, :], axis=2)

        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            m64 = m_offs[:, None].to(tl.int64)
            a_idx = base_a + m64 * stride_am + n64 * stride_an
            q_idx = base_mn + m64 * N + col
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float32)
            q_t = tl.sum(a_t[:, :, None] * p_mat[None, :, :], axis=1)
            tl.store(Q_ptr + q_idx, q_t.to(Q_ptr.dtype.element_ty), mask=mn_mask)

    @triton.jit
    def _hjacobi8_polar_fp64_kernel(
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
        USE_RUTI: tl.constexpr = False,
        USE_FAST_RSQRT: tl.constexpr = False,
    ):
        bid = tl.program_id(0).to(tl.int64)
        base_a = bid * stride_ab
        base_mn = bid * M * N

        z64 = tl.full([], 0.0, dtype=tl.float64)
        o64 = tl.full([], 1.0, dtype=tl.float64)
        m1_64 = tl.full([], -1.0, dtype=tl.float64)
        mhalf64 = tl.full([], -0.5, dtype=tl.float64)
        two64 = tl.full([], 2.0, dtype=tl.float64)
        half64 = tl.full([], 0.5, dtype=tl.float64)

        idx = tl.arange(0, 8)
        n_mask = idx < N
        row = idx[:, None]
        col = idx[None, :]
        n64 = idx[None, :].to(tl.int64)

        if SPEC_1PASS:
            scale = z64
            G = tl.zeros([8, 8], dtype=tl.float64)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
                scale = tl.maximum(scale, tl.max(tl.max(tl.abs(a_t), axis=0), axis=0))
                G = G + tl.sum(a_t[:, :, None] * a_t[:, None, :], axis=0)
            nonzero = scale > z64
            safe_scale = tl.where(nonzero, scale, o64)
            inv_scale = tl.where(nonzero, o64 / safe_scale, z64)
            hi_safe64 = tl.full([], 1e120, dtype=tl.float64)
            lo_safe64 = tl.full([], 1e-110, dtype=tl.float64)
            need_rescale = tl.where(nonzero & ((scale > hi_safe64) | (scale < lo_safe64)), tl.full([], 1, dtype=tl.int32), tl.full([], 0, dtype=tl.int32))
            if need_rescale != 0:
                G = tl.zeros([8, 8], dtype=tl.float64)
                for m0 in range(0, M, BLOCK_M):
                    m_offs = m0 + tl.arange(0, BLOCK_M)
                    mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                    a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                    a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
                    a_n = a_t * inv_scale
                    G = G + tl.sum(a_n[:, :, None] * a_n[:, None, :], axis=0)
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
            G = tl.zeros([8, 8], dtype=tl.float64)
            for m0 in range(0, M, BLOCK_M):
                m_offs = m0 + tl.arange(0, BLOCK_M)
                mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
                a_idx = base_a + m_offs[:, None].to(tl.int64) * stride_am + n64 * stride_an
                a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
                a_n = a_t * inv_scale
                G = G + tl.sum(a_n[:, :, None] * a_n[:, None, :], axis=0)

        diag_mask = row == col
        off_mask = row != col
        pair_mask = (row >> 1) == tl.arange(0, 4)[None, :]
        eps_c = tl.full([], 1e-30, dtype=tl.float64)
        rot_tol = tl.full([], 1e-15, dtype=tl.float64)
        stop_tol = tl.full([], 1e-13, dtype=tl.float64)
        # Compute monotonic pre-loop g_stop BEFORE stamping -1.0 padded sentinels!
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
                    if USE_RUTI:
                        G, V = _hc_sweep8_ruti_fp64(G, V, diag_mask, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol)
                    else:
                        G, V = _hc_sweep8_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, USE_FAST_RSQRT)

        ev = tl.sum(tl.where(diag_mask, G, z64), axis=1)
        is_real = ev > mhalf64
        s_n = tl.sqrt(tl.maximum(tl.where(is_real, ev, z64), z64))
        s_n_max = tl.max(s_n, axis=0)
        s_min_c = tl.full([], S_MIN, dtype=tl.float64)
        s_floor = tl.maximum(s_min_c * s_n_max, s_min_c)
        inv_sn = tl.where(is_real & nonzero & (s_n > s_floor), o64 / tl.maximum(s_n, s_min_c), z64)
        V_act = tl.where(n_mask[:, None] & is_real[None, :], V, z64)
        V_sc = V_act * (inv_sn * inv_scale)[None, :]
        p_mat = tl.sum(V_sc[:, None, :] * V_act[None, :, :], axis=2)

        for m0 in range(0, M, BLOCK_M):
            m_offs = m0 + tl.arange(0, BLOCK_M)
            mn_mask = (m_offs[:, None] < M) & n_mask[None, :]
            m64 = m_offs[:, None].to(tl.int64)
            a_idx = base_a + m64 * stride_am + n64 * stride_an
            q_idx = base_mn + m64 * N + col
            a_t = tl.load(A_ptr + a_idx, mask=mn_mask, other=0.0).to(tl.float64)
            q_t = tl.sum(a_t[:, :, None] * p_mat[None, :, :], axis=1)
            tl.store(Q_ptr + q_idx, q_t.to(Q_ptr.dtype.element_ty), mask=mn_mask)

    # =========================================================================
    # 2. Hypercube Gray-Code Jacobi-16 Kernels (N = 2..16, 1 half-width swap/round!)
    # =========================================================================

    @triton.jit
    def _hjacobi16_svd_fp32_kernel(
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
        USE_GF: tl.constexpr = False,
        SPEC_1PASS: tl.constexpr = True,
        USE_RUTI: tl.constexpr = False,
        USE_FAST_RSQRT: tl.constexpr = False,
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

        if SPEC_1PASS:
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
        pair_mask = (row >> 1) == tl.arange(0, 8)[None, :]
        eps_c = tl.full([], 1e-14, dtype=tl.float32)
        rot_tol = tl.full([], 1e-7, dtype=tl.float32)
        stop_tol = tl.full([], 2e-6, dtype=tl.float32)
        # Compute monotonic pre-loop g_stop BEFORE stamping -1.0 padded sentinels!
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
                    if USE_GF:
                        G, V = _gf_sweep16_fp32(G, V, pair_mask, rot_tol)
                    elif USE_RUTI:
                        G, V = _hc_sweep16_ruti_fp32(G, V, diag_mask, pair_mask, eps_c, rot_tol, USE_FAST_RSQRT)
                    else:
                        G, V = _hc_sweep16_fp32(G, V, pair_mask, eps_c, rot_tol, USE_FAST_RSQRT)

        ev_s = tl.sum(tl.where(diag_mask, G, 0.0), axis=1)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 16, 2, 1)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 16, 4, 2)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 16, 4, 1)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 16, 8, 4)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 16, 8, 2)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 16, 8, 1)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 16, 16, 8)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 16, 16, 4)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 16, 16, 2)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 16, 16, 1)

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
    def _hjacobi16_svd_fp64_kernel(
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
        USE_GF: tl.constexpr = False,
        SPEC_1PASS: tl.constexpr = True,
        USE_RUTI: tl.constexpr = False,
        USE_FAST_RSQRT: tl.constexpr = False,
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
        pair_mask = (row >> 1) == tl.arange(0, 8)[None, :]
        eps_c = tl.full([], 1e-30, dtype=tl.float64)
        rot_tol = tl.full([], 1e-15, dtype=tl.float64)
        stop_tol = tl.full([], 1e-13, dtype=tl.float64)
        # Compute monotonic pre-loop g_stop BEFORE stamping -1.0 padded sentinels!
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
                    if USE_GF:
                        G, V = _gf_sweep16_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, rot_tol)
                    elif USE_RUTI:
                        G, V = _hc_sweep16_ruti_fp64(G, V, diag_mask, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, USE_FAST_RSQRT)
                    else:
                        G, V = _hc_sweep16_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, USE_FAST_RSQRT)

        ev_s = tl.sum(tl.where(diag_mask, G, z64), axis=1)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 16, 2, 1)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 16, 4, 2)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 16, 4, 1)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 16, 8, 4)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 16, 8, 2)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 16, 8, 1)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 16, 16, 8)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 16, 16, 4)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 16, 16, 2)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 16, 16, 1)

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
    def _hjacobi16_polar_fp32_kernel(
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
        USE_GF: tl.constexpr = False,
        SPEC_1PASS: tl.constexpr = True,
        USE_RUTI: tl.constexpr = False,
    ):
        bid = tl.program_id(0).to(tl.int64)
        base_a = bid * stride_ab
        base_mn = bid * M * N

        idx = tl.arange(0, 16)
        n_mask = idx < N
        row = idx[:, None]
        col = idx[None, :]
        n64 = idx[None, :].to(tl.int64)

        if SPEC_1PASS:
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
        pair_mask = (row >> 1) == tl.arange(0, 8)[None, :]
        eps_c = tl.full([], 1e-14, dtype=tl.float32)
        rot_tol = tl.full([], 1e-7, dtype=tl.float32)
        stop_tol = tl.full([], 2e-6, dtype=tl.float32)
        # Compute monotonic pre-loop g_stop BEFORE stamping -1.0 padded sentinels!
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
                    if USE_GF:
                        G, V = _gf_sweep16_fp32(G, V, pair_mask, rot_tol)
                    elif USE_RUTI:
                        G, V = _hc_sweep16_ruti_fp32(G, V, diag_mask, pair_mask, eps_c, rot_tol)
                    else:
                        G, V = _hc_sweep16_fp32(G, V, pair_mask, eps_c, rot_tol)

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
    def _hjacobi16_polar_fp64_kernel(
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
        USE_GF: tl.constexpr = False,
        SPEC_1PASS: tl.constexpr = True,
        USE_RUTI: tl.constexpr = False,
        USE_FAST_RSQRT: tl.constexpr = False,
    ):
        bid = tl.program_id(0).to(tl.int64)
        base_a = bid * stride_ab
        base_mn = bid * M * N

        z64 = tl.full([], 0.0, dtype=tl.float64)
        o64 = tl.full([], 1.0, dtype=tl.float64)
        m1_64 = tl.full([], -1.0, dtype=tl.float64)
        mhalf64 = tl.full([], -0.5, dtype=tl.float64)
        two64 = tl.full([], 2.0, dtype=tl.float64)
        half64 = tl.full([], 0.5, dtype=tl.float64)

        idx = tl.arange(0, 16)
        n_mask = idx < N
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
        pair_mask = (row >> 1) == tl.arange(0, 8)[None, :]
        eps_c = tl.full([], 1e-30, dtype=tl.float64)
        rot_tol = tl.full([], 1e-15, dtype=tl.float64)
        stop_tol = tl.full([], 1e-13, dtype=tl.float64)
        # Compute monotonic pre-loop g_stop BEFORE stamping -1.0 padded sentinels!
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
                    if USE_GF:
                        G, V = _gf_sweep16_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, rot_tol)
                    elif USE_RUTI:
                        G, V = _hc_sweep16_ruti_fp64(G, V, diag_mask, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, USE_FAST_RSQRT)
                    else:
                        G, V = _hc_sweep16_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, USE_FAST_RSQRT)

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

    # =========================================================================
    # 3. Hypercube Gray-Code Jacobi-32 Kernels (N = 2..32, ZERO cuSOLVER!)
    # =========================================================================

    @triton.jit
    def _hjacobi32_svd_fp32_kernel(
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
        USE_GF: tl.constexpr = False,
        SPEC_1PASS: tl.constexpr = True,
        USE_FAST_RSQRT: tl.constexpr = False,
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
        pair_mask = (row >> 1) == tl.arange(0, 16)[None, :]
        eps_c = tl.full([], 1e-14, dtype=tl.float32)
        rot_tol = tl.full([], 1e-7, dtype=tl.float32)
        stop_tol = tl.full([], 2e-6, dtype=tl.float32)
        # Compute monotonic pre-loop g_stop BEFORE stamping -1.0 padded sentinels!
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
                    if USE_GF:
                        G, V = _gf_sweep32_fp32(G, V, diag_mask, pair_mask, rot_tol)
                    else:
                        G, V = _hc_sweep32_fp32(G, V, diag_mask, pair_mask, eps_c, rot_tol, USE_FAST_RSQRT)

        ev_s = tl.sum(tl.where(diag_mask, G, 0.0), axis=1)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 32, 2, 1)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 32, 4, 2)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 32, 4, 1)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 32, 8, 4)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 32, 8, 2)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 32, 8, 1)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 32, 16, 8)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 32, 16, 4)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 32, 16, 2)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 32, 16, 1)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 32, 32, 16)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 32, 32, 8)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 32, 32, 4)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 32, 32, 2)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 32, 32, 1)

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
    def _hjacobi32_svd_fp64_kernel(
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
        USE_GF: tl.constexpr = False,
        SPEC_1PASS: tl.constexpr = True,
        USE_RUTI: tl.constexpr = False,
        USE_FAST_RSQRT: tl.constexpr = False,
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
        pair_mask = (row >> 1) == tl.arange(0, 16)[None, :]
        eps_c = tl.full([], 1e-30, dtype=tl.float64)
        rot_tol = tl.full([], 1e-15, dtype=tl.float64)
        stop_tol = tl.full([], 1e-13, dtype=tl.float64)
        # Compute monotonic pre-loop g_stop BEFORE stamping -1.0 padded sentinels!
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
                    if USE_GF:
                        G, V = _gf_sweep32_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, rot_tol)
                    elif USE_RUTI:
                        G, V = _hc_sweep32_ruti_fp64(G, V, diag_mask, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, USE_FAST_RSQRT)
                    else:
                        G, V = _hc_sweep32_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, USE_FAST_RSQRT)

        ev_s = tl.sum(tl.where(diag_mask, G, z64), axis=1)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 32, 2, 1)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 32, 4, 2)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 32, 4, 1)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 32, 8, 4)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 32, 8, 2)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 32, 8, 1)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 32, 16, 8)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 32, 16, 4)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 32, 16, 2)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 32, 16, 1)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 32, 32, 16)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 32, 32, 8)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 32, 32, 4)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 32, 32, 2)
        ev_s, V = _bitonic_nodot_stage(ev_s, V, 32, 32, 1)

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
    def _hjacobi32_polar_fp32_kernel(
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
        USE_GF: tl.constexpr = False,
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
        pair_mask = (row >> 1) == tl.arange(0, 16)[None, :]
        eps_c = tl.full([], 1e-14, dtype=tl.float32)
        rot_tol = tl.full([], 1e-7, dtype=tl.float32)
        stop_tol = tl.full([], 2e-6, dtype=tl.float32)
        # Compute monotonic pre-loop g_stop BEFORE stamping -1.0 padded sentinels!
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
                    if USE_GF:
                        G, V = _gf_sweep32_fp32(G, V, diag_mask, pair_mask, rot_tol)
                    else:
                        G, V = _hc_sweep32_fp32(G, V, diag_mask, pair_mask, eps_c, rot_tol)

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
    def _hjacobi32_polar_fp64_kernel(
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
        USE_GF: tl.constexpr = False,
        SPEC_1PASS: tl.constexpr = True,
        USE_RUTI: tl.constexpr = False,
        USE_FAST_RSQRT: tl.constexpr = 0,
    ):
        bid = tl.program_id(0).to(tl.int64)
        base_a = bid * stride_ab
        base_mn = bid * M * N

        z64 = tl.full([], 0.0, dtype=tl.float64)
        o64 = tl.full([], 1.0, dtype=tl.float64)
        m1_64 = tl.full([], -1.0, dtype=tl.float64)
        mhalf64 = tl.full([], -0.5, dtype=tl.float64)
        two64 = tl.full([], 2.0, dtype=tl.float64)
        half64 = tl.full([], 0.5, dtype=tl.float64)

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
        pair_mask = (row >> 1) == tl.arange(0, 16)[None, :]
        eps_c = tl.full([], 1e-30, dtype=tl.float64)
        rot_tol = tl.full([], 1e-15, dtype=tl.float64)
        stop_tol = tl.full([], 1e-13, dtype=tl.float64)
        # Compute monotonic pre-loop g_stop BEFORE stamping -1.0 padded sentinels!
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
                    if USE_GF:
                        G, V = _gf_sweep32_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, rot_tol)
                    elif USE_RUTI:
                        G, V = _hc_sweep32_ruti_fp64(G, V, diag_mask, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, USE_FAST_RSQRT)
                    else:
                        G, V = _hc_sweep32_fp64(G, V, pair_mask, z64, o64, m1_64, two64, half64, eps_c, rot_tol, USE_FAST_RSQRT)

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

    HAS_TRITON_HJACOBI = True
except ImportError:
    pass


# =========================================================================
# Python Launchers (Safe Fallback + Diagnostic Recording)
# =========================================================================

_HJ4_OK: Dict[torch.dtype, Optional[bool]] = {torch.float32: None, torch.float64: None}
_HJ8_OK: Dict[torch.dtype, Optional[bool]] = {torch.float32: None, torch.float64: None}
_HJ16_OK: Dict[torch.dtype, Optional[bool]] = {torch.float32: None, torch.float64: None}
_HJ32_OK: Dict[torch.dtype, Optional[bool]] = {torch.float32: None, torch.float64: None}
_HJ_LAST_ERR: Dict[str, str] = {}


def triton_hjacobi4_svd_fwd(
    A: Tensor,
    compute_dtype: torch.dtype = torch.float64,
    max_sweeps: Optional[int] = None,
    num_warps: Optional[int] = None,
    block_m_override: Optional[int] = None,
    use_fast_rsqrt: Optional[Union[bool, int]] = None,
) -> Optional[Tuple[Tensor, Tensor, Tensor]]:
    """Zero-tl.dot native 3-round Hypercube Gray-Code Jacobi-4 thin-SVD for tall (B, M, N), N in 2..4."""
    if not (HAS_TRITON_HJACOBI and A.is_cuda):
        return None
    B, M, N = A.shape
    if not (2 <= N <= 4):
        return None
    is_default = (num_warps is None and block_m_override is None and use_fast_rsqrt is None)
    if _HJ4_OK.get(compute_dtype) is False and is_default:
        return None

    _, s_min, _ = dtype_tolerances(compute_dtype)
    U = torch.empty((B, M, N), device=A.device, dtype=A.dtype)
    S = torch.empty((B, N), device=A.device, dtype=A.dtype)
    Vh = torch.empty((B, N, N), device=A.device, dtype=A.dtype)
    sab, sam, san = A.stride(0), A.stride(1), A.stride(2)

    nw = 1 if num_warps is None else int(num_warps)
    # Wave 48/49 2-for-2 proof: bm=64 (SINGLE_PASS=True for M=48<=64) wins -4.7..-6.1us on Freckles_D4 fp32!
    default_bm = 16 if M <= 16 else (64 if (compute_dtype == torch.float32 and M <= 64) else 32)
    bm = default_bm if block_m_override is None else int(block_m_override)
    sp = bool(M <= bm)
    if compute_dtype == torch.float32:
        sw = 7 if max_sweeps is None else int(max_sweeps)
        try:
            _hjacobi4_svd_fp32_kernel[(B,)](
                A, U, S, Vh, M, N, sab, sam, san,
                BLOCK_M=bm, MAX_SWEEPS=sw, S_MIN=s_min, SINGLE_PASS=sp, num_warps=nw,
            )
            if is_default:
                _HJ4_OK[torch.float32] = True
            return U, S, Vh
        except Exception as exc:
            _HJ_LAST_ERR["hjacobi4_fp32"] = repr(exc)
            if is_default:
                _HJ4_OK[torch.float32] = False
            return None

    sw = 9 if max_sweeps is None else int(max_sweeps)
    try:
        # Wave 45 same-clock proof: 1-NR r_approx + exact 2-NR inv_norm(den^2+g^2) (mode 2) hits 91.5us Freckles_D4 fp64!
        ufast = 2 if use_fast_rsqrt is None else int(use_fast_rsqrt)
        _hjacobi4_svd_fp64_kernel[(B,)](
            A, U, S, Vh, M, N, sab, sam, san,
            BLOCK_M=bm, MAX_SWEEPS=sw, S_MIN=s_min, SINGLE_PASS=sp, USE_FAST_RSQRT=ufast, num_warps=nw,
        )
        if is_default:
            _HJ4_OK[torch.float64] = True
        return U, S, Vh
    except Exception as exc:
        _HJ_LAST_ERR["hjacobi4_fp64"] = repr(exc)
        if is_default:
            _HJ4_OK[torch.float64] = False
        return None


def triton_hjacobi4_polar_fwd(
    A: Tensor,
    compute_dtype: torch.dtype = torch.float64,
    max_sweeps: Optional[int] = None,
    num_warps: Optional[int] = None,
    block_m_override: Optional[int] = None,
    use_fast_rsqrt: Optional[Union[bool, int]] = None,
) -> Optional[Tensor]:
    """Zero-tl.dot sort-free native 3-round Hypercube Gray-Code Jacobi-4 Polar forward for tall (B, M, N), N in 2..4."""
    if not (HAS_TRITON_HJACOBI and A.is_cuda):
        return None
    B, M, N = A.shape
    if not (2 <= N <= 4):
        return None
    is_default = (num_warps is None and block_m_override is None and use_fast_rsqrt is None)
    if _HJ4_OK.get(compute_dtype) is False and is_default:
        return None

    _, s_min, _ = dtype_tolerances(compute_dtype)
    Q = torch.empty((B, M, N), device=A.device, dtype=A.dtype)
    sab, sam, san = A.stride(0), A.stride(1), A.stride(2)
    nw = 1 if num_warps is None else int(num_warps)
    default_bm = 16 if M <= 16 else (64 if (compute_dtype == torch.float32 and M <= 64) else 32)
    bm = default_bm if block_m_override is None else int(block_m_override)
    sp = bool(M <= bm)

    if compute_dtype == torch.float32:
        sw = 7 if max_sweeps is None else int(max_sweeps)
        try:
            _hjacobi4_polar_fp32_kernel[(B,)](
                A, Q, M, N, sab, sam, san,
                BLOCK_M=bm, MAX_SWEEPS=sw, S_MIN=s_min, SINGLE_PASS=sp, num_warps=nw,
            )
            if is_default:
                _HJ4_OK[torch.float32] = True
            return Q
        except Exception as exc:
            _HJ_LAST_ERR["hjacobi4_polar_fp32"] = repr(exc)
            if is_default:
                _HJ4_OK[torch.float32] = False
            return None

    sw = 9 if max_sweeps is None else int(max_sweeps)
    try:
        ufast = 2 if use_fast_rsqrt is None else int(use_fast_rsqrt)
        _hjacobi4_polar_fp64_kernel[(B,)](
            A, Q, M, N, sab, sam, san,
            BLOCK_M=bm, MAX_SWEEPS=sw, S_MIN=s_min, SINGLE_PASS=sp, USE_FAST_RSQRT=ufast, num_warps=nw,
        )
        if is_default:
            _HJ4_OK[torch.float64] = True
        return Q
    except Exception as exc:
        _HJ_LAST_ERR["hjacobi4_polar_fp64"] = repr(exc)
        if is_default:
            _HJ4_OK[torch.float64] = False
        return None


def triton_hjacobi8_svd_fwd(
    A: Tensor,
    compute_dtype: torch.dtype = torch.float64,
    max_sweeps: Optional[int] = None,
    num_warps: Optional[int] = None,
    num_stages: Optional[int] = None,
    spec_1pass: Optional[bool] = None,
    use_ruti: Optional[bool] = None,
    use_fast_rsqrt: Optional[Union[bool, int]] = None,
) -> Optional[Tuple[Tensor, Tensor, Tensor]]:
    """Zero-tl.dot Hypercube Gray-Code Jacobi-8 thin-SVD with Speculative 1-Pass Gram (N in 2..8)."""
    if not (HAS_TRITON_HJACOBI and A.is_cuda):
        return None
    B, M, N = A.shape
    if not (2 <= N <= 8):
        return None
    is_default = (num_warps is None and num_stages is None and spec_1pass is None and use_ruti is None and use_fast_rsqrt is None)
    if _HJ8_OK.get(compute_dtype) is False and is_default:
        return None

    _, s_min, _ = dtype_tolerances(compute_dtype)
    U = torch.empty((B, M, N), device=A.device, dtype=A.dtype)
    S = torch.empty((B, N), device=A.device, dtype=A.dtype)
    Vh = torch.empty((B, N, N), device=A.device, dtype=A.dtype)
    sab, sam, san = A.stride(0), A.stride(1), A.stride(2)

    nw = 1 if num_warps is None else int(num_warps)
    sp1 = True if spec_1pass is None else bool(spec_1pass)
    uruti = False if use_ruti is None else bool(use_ruti)
    extra_kw = {"num_stages": int(num_stages)} if num_stages is not None else {}
    if compute_dtype == torch.float32:
        sw = 9 if max_sweeps is None else int(max_sweeps)
        bm = 32 if M >= 32 else 16
        # Wave 48 boost-locked CUDAGraph proof: num_stages=2 (96.5us) beats num_stages=3 (98.6us) by -2.1us on Depth8_D8 fp32!
        st32 = 2 if num_stages is None else int(num_stages)
        try:
            _hjacobi8_svd_fp32_kernel[(B,)](
                A, U, S, Vh, M, N, sab, sam, san,
                BLOCK_M=bm, MAX_SWEEPS=sw, S_MIN=s_min, SPEC_1PASS=sp1, USE_RUTI=uruti, num_warps=nw, num_stages=st32,
            )
            if is_default:
                _HJ8_OK[torch.float32] = True
            return U, S, Vh
        except Exception as exc:
            _HJ_LAST_ERR["hjacobi8_fp32"] = repr(exc)
            if is_default:
                _HJ8_OK[torch.float32] = False
            return None

    sw = 11 if max_sweeps is None else int(max_sweeps)
    bm = 16
    try:
        # Wave 47 same-clock proof: 0-NR (mode 3) wins -2.1us (0.1425 vs 0.1446ms) on Depth8_D8 fp64 at 3.44e-15!
        ufast = 3 if use_fast_rsqrt is None else int(use_fast_rsqrt)
        _hjacobi8_svd_fp64_kernel[(B,)](
            A, U, S, Vh, M, N, sab, sam, san,
            BLOCK_M=bm, MAX_SWEEPS=sw, S_MIN=s_min, SPEC_1PASS=sp1, USE_RUTI=uruti, USE_FAST_RSQRT=ufast, num_warps=nw, **extra_kw,
        )
        if is_default:
            _HJ8_OK[torch.float64] = True
        return U, S, Vh
    except Exception as exc:
        _HJ_LAST_ERR["hjacobi8_fp64"] = repr(exc)
        if is_default:
            _HJ8_OK[torch.float64] = False
        return None


def triton_hjacobi8_polar_fwd(
    A: Tensor,
    compute_dtype: torch.dtype = torch.float64,
    max_sweeps: Optional[int] = None,
    num_warps: Optional[int] = None,
    num_stages: Optional[int] = None,
    spec_1pass: Optional[bool] = None,
    use_ruti: Optional[bool] = None,
    use_fast_rsqrt: Optional[Union[bool, int]] = None,
) -> Optional[Tensor]:
    """Zero-tl.dot sort-free Hypercube Gray-Code Jacobi-8 Polar forward with Speculative 1-Pass Gram (N in 2..8)."""
    if not (HAS_TRITON_HJACOBI and A.is_cuda):
        return None
    B, M, N = A.shape
    if not (2 <= N <= 8):
        return None
    is_default = (num_warps is None and num_stages is None and spec_1pass is None and use_ruti is None and use_fast_rsqrt is None)
    if _HJ8_OK.get(compute_dtype) is False and is_default:
        return None

    _, s_min, _ = dtype_tolerances(compute_dtype)
    Q = torch.empty((B, M, N), device=A.device, dtype=A.dtype)
    sab, sam, san = A.stride(0), A.stride(1), A.stride(2)
    nw = 1 if num_warps is None else int(num_warps)
    sp1 = True if spec_1pass is None else bool(spec_1pass)
    uruti = False if use_ruti is None else bool(use_ruti)
    extra_kw = {"num_stages": int(num_stages)} if num_stages is not None else {}

    if compute_dtype == torch.float32:
        sw = 9 if max_sweeps is None else int(max_sweeps)
        bm = 32 if M >= 32 else 16
        st32 = 2 if num_stages is None else int(num_stages)
        try:
            _hjacobi8_polar_fp32_kernel[(B,)](
                A, Q, M, N, sab, sam, san,
                BLOCK_M=bm, MAX_SWEEPS=sw, S_MIN=s_min, SPEC_1PASS=sp1, USE_RUTI=uruti, num_warps=nw, num_stages=st32,
            )
            if is_default:
                _HJ8_OK[torch.float32] = True
            return Q
        except Exception as exc:
            _HJ_LAST_ERR["hjacobi8_polar_fp32"] = repr(exc)
            if is_default:
                _HJ8_OK[torch.float32] = False
            return None

    sw = 11 if max_sweeps is None else int(max_sweeps)
    bm = 16
    try:
        ufast = 3 if use_fast_rsqrt is None else int(use_fast_rsqrt)
        _hjacobi8_polar_fp64_kernel[(B,)](
            A, Q, M, N, sab, sam, san,
            BLOCK_M=bm, MAX_SWEEPS=sw, S_MIN=s_min, SPEC_1PASS=sp1, USE_RUTI=uruti, USE_FAST_RSQRT=ufast, num_warps=nw, **extra_kw,
        )
        if is_default:
            _HJ8_OK[torch.float64] = True
        return Q
    except Exception as exc:
        _HJ_LAST_ERR["hjacobi8_polar_fp64"] = repr(exc)
        if is_default:
            _HJ8_OK[torch.float64] = False
        return None


def triton_hjacobi16_svd_fwd(
    A: Tensor,
    compute_dtype: torch.dtype = torch.float64,
    max_sweeps: Optional[int] = None,
    num_warps: Optional[int] = None,
    block_m_override: Optional[int] = None,
    num_stages: Optional[int] = None,
    use_gf: Optional[bool] = None,
    spec_1pass: Optional[bool] = None,
    use_ruti: Optional[bool] = None,
    use_fast_rsqrt: Optional[Union[bool, int]] = None,
) -> Optional[Tuple[Tensor, Tensor, Tensor]]:
    """Hypercube ID_HC Jacobi-16 thin-SVD with Speculative 1-Pass Gram (N in 2..16)."""
    if not (HAS_TRITON_HJACOBI and A.is_cuda):
        return None
    B, M, N = A.shape
    if not (2 <= N <= 16):
        return None
    is_default = (
        num_warps is None
        and block_m_override is None
        and num_stages is None
        and use_gf is None
        and spec_1pass is None
        and use_ruti is None
        and use_fast_rsqrt is None
    )
    if _HJ16_OK.get(compute_dtype) is False and is_default:
        return None

    _, s_min, _ = dtype_tolerances(compute_dtype)
    U = torch.empty((B, M, N), device=A.device, dtype=A.dtype)
    S = torch.empty((B, N), device=A.device, dtype=A.dtype)
    Vh = torch.empty((B, N, N), device=A.device, dtype=A.dtype)
    sab, sam, san = A.stride(0), A.stride(1), A.stride(2)
    ugf = False if use_gf is None else bool(use_gf)
    sp1 = True if spec_1pass is None else bool(spec_1pass)

    if compute_dtype == torch.float32:
        # Wave 41 proof: fp32 B>1024 wins with nw=1 + RUTI=True + bm=32 (0.2996ms -> sub-500us Fresnel_base!);
        # B<=1024 wins with nw=2 + RUTI=False (0.1589ms).
        nw = (2 if B <= 1024 else 1) if num_warps is None else int(num_warps)
        uruti = (nw == 1) if use_ruti is None else bool(use_ruti)
        sw = 10 if max_sweeps is None else int(max_sweeps)
        bm = (32 if B > 1024 else 64) if block_m_override is None else int(block_m_override)
        st = 2 if num_stages is None else int(num_stages)
        ufast32 = False if use_fast_rsqrt is None else bool(use_fast_rsqrt)
        try:
            _hjacobi16_svd_fp32_kernel[(B,)](
                A, U, S, Vh, M, N, sab, sam, san,
                BLOCK_M=bm, MAX_SWEEPS=sw, S_MIN=s_min, USE_GF=ugf, SPEC_1PASS=sp1, USE_RUTI=uruti, USE_FAST_RSQRT=ufast32, num_warps=nw, num_stages=st,
            )
            if is_default:
                _HJ16_OK[torch.float32] = True
            return U, S, Vh
        except Exception as exc:
            _HJ_LAST_ERR["hjacobi16_fp32"] = repr(exc)
            if is_default:
                _HJ16_OK[torch.float32] = False
            return None

    # Wave 46/47 proof: 0-NR (mode 3) wins across D=16 nw=1 & nw=2; fp32-IO B>1024 wins -5.8us with num_stages=2 (0.6427ms)!
    nw = (2 if B <= 1024 else 1) if num_warps is None else int(num_warps)
    ufast = 3 if use_fast_rsqrt is None else int(use_fast_rsqrt)
    uruti = False if use_ruti is None else bool(use_ruti)
    sw = 12 if max_sweeps is None else int(max_sweeps)
    bm = (64 if A.dtype != torch.float64 else 32) if block_m_override is None else int(block_m_override)
    extra_kw = {"num_stages": int(num_stages)} if num_stages is not None else ({"num_stages": 2} if (A.dtype != torch.float64 and B > 1024) else {})
    try:
        _hjacobi16_svd_fp64_kernel[(B,)](
            A, U, S, Vh, M, N, sab, sam, san,
            BLOCK_M=bm, MAX_SWEEPS=sw, S_MIN=s_min, USE_GF=ugf, SPEC_1PASS=sp1, USE_RUTI=uruti, USE_FAST_RSQRT=ufast, num_warps=nw, **extra_kw,
        )
        if is_default:
            _HJ16_OK[torch.float64] = True
        return U, S, Vh
    except Exception as exc:
        _HJ_LAST_ERR["hjacobi16_fp64"] = repr(exc)
        if is_default:
            _HJ16_OK[torch.float64] = False
        return None


def triton_hjacobi16_polar_fwd(
    A: Tensor,
    compute_dtype: torch.dtype = torch.float64,
    max_sweeps: Optional[int] = None,
    num_warps: Optional[int] = None,
    block_m_override: Optional[int] = None,
    num_stages: Optional[int] = None,
    use_gf: Optional[bool] = None,
    spec_1pass: Optional[bool] = None,
    use_ruti: Optional[bool] = None,
    use_fast_rsqrt: Optional[Union[bool, int]] = None,
) -> Optional[Tensor]:
    """Sort-free Hypercube ID_HC Jacobi-16 Polar forward with Speculative 1-Pass Gram (N in 2..16)."""
    if not (HAS_TRITON_HJACOBI and A.is_cuda):
        return None
    B, M, N = A.shape
    if not (2 <= N <= 16):
        return None
    is_default = (
        num_warps is None
        and block_m_override is None
        and num_stages is None
        and use_gf is None
        and spec_1pass is None
        and use_ruti is None
        and use_fast_rsqrt is None
    )
    if _HJ16_OK.get(compute_dtype) is False and is_default:
        return None

    _, s_min, _ = dtype_tolerances(compute_dtype)
    Q = torch.empty((B, M, N), device=A.device, dtype=A.dtype)
    sab, sam, san = A.stride(0), A.stride(1), A.stride(2)
    ugf = False if use_gf is None else bool(use_gf)
    sp1 = True if spec_1pass is None else bool(spec_1pass)

    if compute_dtype == torch.float32:
        nw = (2 if B <= 1024 else 1) if num_warps is None else int(num_warps)
        uruti = (nw == 1) if use_ruti is None else bool(use_ruti)
        sw = 10 if max_sweeps is None else int(max_sweeps)
        bm = (32 if B > 1024 else 64) if block_m_override is None else int(block_m_override)
        st = 2 if num_stages is None else int(num_stages)
        try:
            _hjacobi16_polar_fp32_kernel[(B,)](
                A, Q, M, N, sab, sam, san,
                BLOCK_M=bm, MAX_SWEEPS=sw, S_MIN=s_min, USE_GF=ugf, SPEC_1PASS=sp1, USE_RUTI=uruti, num_warps=nw, num_stages=st,
            )
            if is_default:
                _HJ16_OK[torch.float32] = True
            return Q
        except Exception as exc:
            _HJ_LAST_ERR["hjacobi16_polar_fp32"] = repr(exc)
            if is_default:
                _HJ16_OK[torch.float32] = False
            return None

    nw = (2 if B <= 1024 else 1) if num_warps is None else int(num_warps)
    ufast = 3 if use_fast_rsqrt is None else int(use_fast_rsqrt)
    uruti = False if use_ruti is None else bool(use_ruti)
    sw = 12 if max_sweeps is None else int(max_sweeps)
    bm = (64 if A.dtype != torch.float64 else 32) if block_m_override is None else int(block_m_override)
    extra_kw = {"num_stages": int(num_stages)} if num_stages is not None else ({"num_stages": 2} if (A.dtype != torch.float64 and B > 1024) else {})
    try:
        _hjacobi16_polar_fp64_kernel[(B,)](
            A, Q, M, N, sab, sam, san,
            BLOCK_M=bm, MAX_SWEEPS=sw, S_MIN=s_min, USE_GF=ugf, SPEC_1PASS=sp1, USE_RUTI=uruti, USE_FAST_RSQRT=ufast, num_warps=nw, **extra_kw,
        )
        if is_default:
            _HJ16_OK[torch.float64] = True
        return Q
    except Exception as exc:
        _HJ_LAST_ERR["hjacobi16_polar_fp64"] = repr(exc)
        if is_default:
            _HJ16_OK[torch.float64] = False
        return None


def triton_hjacobi32_svd_fwd(
    A: Tensor,
    compute_dtype: torch.dtype = torch.float64,
    max_sweeps: Optional[int] = None,
    num_warps: Optional[int] = None,
    block_m_override: Optional[int] = None,
    num_stages: Optional[int] = None,
    use_gf: Optional[bool] = None,
    spec_1pass: Optional[bool] = None,
    use_ruti: Optional[bool] = None,
    use_fast_rsqrt: Optional[Union[bool, int]] = None,
) -> Optional[Tuple[Tensor, Tensor, Tensor]]:
    """Hypercube ID_HC Jacobi-32 thin-SVD with Speculative 1-Pass Gram (ZERO cuSOLVER up to N=32)."""
    if not (HAS_TRITON_HJACOBI and A.is_cuda):
        return None
    B, M, N = A.shape
    if not (2 <= N <= 32):
        return None
    is_default = (num_warps is None and block_m_override is None and num_stages is None and use_gf is None and spec_1pass is None and use_ruti is None and use_fast_rsqrt is None)
    if _HJ32_OK.get(compute_dtype) is False and is_default:
        return None

    _, s_min, _ = dtype_tolerances(compute_dtype)
    U = torch.empty((B, M, N), device=A.device, dtype=A.dtype)
    S = torch.empty((B, N), device=A.device, dtype=A.dtype)
    Vh = torch.empty((B, N, N), device=A.device, dtype=A.dtype)
    sab, sam, san = A.stride(0), A.stride(1), A.stride(2)
    ugf = False if use_gf is None else bool(use_gf)
    sp1 = True if spec_1pass is None else bool(spec_1pass)
    extra_kw = {"num_stages": int(num_stages)} if num_stages is not None else {}

    if compute_dtype == torch.float32:
        nw = 2 if num_warps is None else int(num_warps)
        sw = 12 if max_sweeps is None else int(max_sweeps)
        bm32 = 32 if block_m_override is None else int(block_m_override)
        # Wave 47 same-clock proof: num_stages=1 wins -15.0us (-2.6%, 0.5623 vs 0.5773ms) on Depth32_D32 fp32 while N<=24 prefers s=2!
        st32 = (1 if N > 24 else 2) if num_stages is None else int(num_stages)
        ufast32 = False if use_fast_rsqrt is None else bool(use_fast_rsqrt)
        try:
            _hjacobi32_svd_fp32_kernel[(B,)](
                A, U, S, Vh, M, N, sab, sam, san,
                BLOCK_M=bm32, MAX_SWEEPS=sw, S_MIN=s_min, USE_GF=ugf, SPEC_1PASS=sp1, USE_FAST_RSQRT=ufast32, num_warps=nw, num_stages=st32,
            )
            if is_default:
                _HJ32_OK[torch.float32] = True
            return U, S, Vh
        except Exception as exc:
            _HJ_LAST_ERR["hjacobi32_fp32"] = repr(exc)
            if is_default:
                _HJ32_OK[torch.float32] = False
            return None

    nw = 2 if num_warps is None else int(num_warps)
    sw = 14 if max_sweeps is None else int(max_sweeps)
    # Wave 47 same-clock proof: bm=64 wins -11.5us (1.2340 vs 1.2455ms) on Depth32_D32 fp64 while N<=24 prefers bm=32!
    bm64 = (64 if N > 24 else 32) if block_m_override is None else int(block_m_override)
    uruti = (nw >= 2) if use_ruti is None else bool(use_ruti)
    # Wave 46/47 proof: 0-NR (mode 3) wins -108.0us on D24 (1.0922ms!) & -41.8us on D32 (1.2328ms!) at 4.11e-15..5.00e-15!
    ufast = 3 if use_fast_rsqrt is None else int(use_fast_rsqrt)
    # Wave 49 same-clock proof: with bm=64 (16KB/stage), num_stages=1 restores CTA occupancy and wins -25.8us on Depth32_D32 fp64 (1.0281 -> 1.0023ms)!
    st64_kw = {"num_stages": int(num_stages)} if num_stages is not None else ({"num_stages": 1} if N > 24 else {})
    try:
        _hjacobi32_svd_fp64_kernel[(B,)](
            A, U, S, Vh, M, N, sab, sam, san,
            BLOCK_M=bm64, MAX_SWEEPS=sw, S_MIN=s_min, USE_GF=ugf, SPEC_1PASS=sp1, USE_RUTI=uruti, USE_FAST_RSQRT=ufast, num_warps=nw, **st64_kw,
        )
        if is_default:
            _HJ32_OK[torch.float64] = True
        return U, S, Vh
    except Exception as exc:
        _HJ_LAST_ERR["hjacobi32_fp64"] = repr(exc)
        if is_default:
            _HJ32_OK[torch.float64] = False
        return None


def triton_hjacobi32_polar_fwd(
    A: Tensor,
    compute_dtype: torch.dtype = torch.float64,
    max_sweeps: Optional[int] = None,
    num_warps: Optional[int] = None,
    num_stages: Optional[int] = None,
    use_gf: Optional[bool] = None,
    spec_1pass: Optional[bool] = None,
    use_ruti: Optional[bool] = None,
    use_fast_rsqrt: Optional[Union[bool, int]] = None,
) -> Optional[Tensor]:
    """Sort-free Hypercube ID_HC Jacobi-32 Polar forward with Speculative 1-Pass Gram (ZERO cuSOLVER up to N=32)."""
    if not (HAS_TRITON_HJACOBI and A.is_cuda):
        return None
    B, M, N = A.shape
    if not (2 <= N <= 32):
        return None
    is_default = (num_warps is None and num_stages is None and use_gf is None and spec_1pass is None and use_ruti is None and use_fast_rsqrt is None)
    if _HJ32_OK.get(compute_dtype) is False and is_default:
        return None

    _, s_min, _ = dtype_tolerances(compute_dtype)
    Q = torch.empty((B, M, N), device=A.device, dtype=A.dtype)
    sab, sam, san = A.stride(0), A.stride(1), A.stride(2)
    ugf = False if use_gf is None else bool(use_gf)
    sp1 = True if spec_1pass is None else bool(spec_1pass)

    if compute_dtype == torch.float32:
        nw = 2 if num_warps is None else int(num_warps)
        sw = 12 if max_sweeps is None else int(max_sweeps)
        st32 = (1 if N > 24 else 2) if num_stages is None else int(num_stages)
        try:
            _hjacobi32_polar_fp32_kernel[(B,)](
                A, Q, M, N, sab, sam, san,
                BLOCK_M=32, MAX_SWEEPS=sw, S_MIN=s_min, USE_GF=ugf, SPEC_1PASS=sp1, num_warps=nw, num_stages=st32,
            )
            if is_default:
                _HJ32_OK[torch.float32] = True
            return Q
        except Exception as exc:
            _HJ_LAST_ERR["hjacobi32_polar_fp32"] = repr(exc)
            if is_default:
                _HJ32_OK[torch.float32] = False
            return None

    nw = 2 if num_warps is None else int(num_warps)
    sw = 14 if max_sweeps is None else int(max_sweeps)
    bm64 = 64 if N > 24 else 32
    uruti = (nw >= 2) if use_ruti is None else bool(use_ruti)
    ufast = 3 if use_fast_rsqrt is None else int(use_fast_rsqrt)
    st64_kw = {"num_stages": int(num_stages)} if num_stages is not None else ({"num_stages": 1} if N > 24 else {})
    try:
        _hjacobi32_polar_fp64_kernel[(B,)](
            A, Q, M, N, sab, sam, san,
            BLOCK_M=bm64, MAX_SWEEPS=sw, S_MIN=s_min, USE_GF=ugf, SPEC_1PASS=sp1, USE_RUTI=uruti, USE_FAST_RSQRT=ufast, num_warps=nw, **st64_kw,
        )
        if is_default:
            _HJ32_OK[torch.float64] = True
        return Q
    except Exception as exc:
        _HJ_LAST_ERR["hjacobi32_polar_fp64"] = repr(exc)
        if is_default:
            _HJ32_OK[torch.float64] = False
        return None
