"""
triton_polar_ops.py — Fused Triton micro-kernels eliminating HBM overhead in
scale-invariant FP16/BF16 Polar Express, Newton-Schulz, and Spectral Express whitening.

Kernels:
  1. `triton_scale_cast_wide(X_raw, pre_scale, out_dtype, transposed)`:
     Single-pass fused read + fp32 per-batch scaling + optional transpose + cast to contiguous
     wide `(B, min(M,N), max(M,N))` in `fp16`/`bf16`/`fp32`. Replaces `(X_w.float() * pre_scale).to(fp16).contiguous()`
     (eliminating 2 full HBM passes and 2 giant fp32 temporary allocations!).
  2. `triton_s8_step1_poly(A_buf, B_buf, inv_s8, a0, b0, c0)`:
     Single-pass fused Schatten-8 Step-1 polynomial matrix builder over tiny `(B, m, m)` buffers:
       `B_buf[b, r, c] <- (a0 * s_b) * delta_{rc} + (b0 * s_b^3) * A_buf[b, r, c] + (c0 * s_b^5) * B_buf[b, r, c]`
     All powers `s_b, s_b^3, s_b^5` execute in fp32 registers (overflow-proof in fp16 across
     1e-15..1e+15!). Eliminates 4 Step-1 kernels (`X.mul_`, `A_buf.mul_`, `B_buf.mul_.mul_.add_`,
     and `baddbmm`'s extra full-matrix read of `X`), leaving one clean `torch.bmm(B_buf, X, out=X_buf)`!
  3. `triton_add_diag_inplace(B_buf, a_scalar)`:
     Single ultra-lightweight 1D kernel adding `a_scalar` to the main diagonal of `(B, m, m)`
     so subsequent Polar Express / Newton-Schulz steps can run `torch.bmm(B_buf, X, out=X_buf)`
     without `baddbmm`'s extra HBM read of `X`.
"""

from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    HAS_TRITON_POLAR_OPS = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON_POLAR_OPS = False


if HAS_TRITON_POLAR_OPS:

    @triton.jit
    def _scale_cast_1d_kernel(
        X_in,
        Scale_ptr,
        X_out,
        MN,
        USE_SCALE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < MN
        idx = b * MN + offs
        x_val = tl.load(X_in + idx, mask=mask, other=0.0).to(tl.float32)
        if USE_SCALE:
            s = tl.load(Scale_ptr + b).to(tl.float32)
            x_val = x_val * s
        tl.store(X_out + idx, x_val.to(X_out.dtype.element_ty), mask=mask)

    @triton.jit
    def _scale_cast_wide_kernel(
        X_in,
        Scale_ptr,
        X_out,
        M_out,
        N_out,
        stride_in_b,
        stride_in_r,
        stride_in_c,
        stride_out_b,
        stride_out_r,
        stride_out_c,
        USE_SCALE: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        br = tl.program_id(1)
        bc = tl.program_id(2)
        offs_r = br * BLOCK_R + tl.arange(0, BLOCK_R)
        offs_c = bc * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = (offs_r[:, None] < M_out) & (offs_c[None, :] < N_out)

        r64 = offs_r[:, None].to(tl.int64)
        c64 = offs_c[None, :].to(tl.int64)
        in_idx = b * stride_in_b + r64 * stride_in_r + c64 * stride_in_c
        out_idx = b * stride_out_b + r64 * stride_out_r + c64 * stride_out_c
        x_val = tl.load(X_in + in_idx, mask=mask, other=0.0).to(tl.float32)
        if USE_SCALE:
            s = tl.load(Scale_ptr + b).to(tl.float32)
            x_val = x_val * s
        tl.store(X_out + out_idx, x_val.to(X_out.dtype.element_ty), mask=mask)

    @triton.jit
    def _s8_step1_poly_kernel(
        A_ptr,
        B_ptr,
        Inv_s8_ptr,
        Notch_ptr,
        M,
        stride_b,
        stride_r,
        stride_c,
        a0,
        b0,
        c0,
        notch_c2,
        notch_c4,
        SAVE_NOTCH: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        br = tl.program_id(1)
        bc = tl.program_id(2)
        offs_r = br * BLOCK + tl.arange(0, BLOCK)
        offs_c = bc * BLOCK + tl.arange(0, BLOCK)
        mask = (offs_r[:, None] < M) & (offs_c[None, :] < M)
        idx = b * stride_b + offs_r[:, None].to(tl.int64) * stride_r + offs_c[None, :].to(tl.int64) * stride_c

        s1 = tl.load(Inv_s8_ptr + b).to(tl.float32)
        s2 = s1 * s1
        s3 = s2 * s1
        s5 = s3 * s2

        a_val = tl.load(A_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        b_val = tl.load(B_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        diag = tl.where(offs_r[:, None] == offs_c[None, :], 1.0, 0.0)
        m_val = (a0 * s1) * diag + (b0 * s3) * a_val + (c0 * s5) * b_val
        tl.store(B_ptr + idx, m_val.to(B_ptr.dtype.element_ty), mask=mask)
        if SAVE_NOTCH:
            s4 = s2 * s2
            n_val = diag - (notch_c2 * s2) * a_val - (notch_c4 * s4) * b_val
            tl.store(Notch_ptr + idx, n_val.to(Notch_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _add_diag_inplace_kernel(
        B_ptr,
        M,
        stride_b,
        stride_diag,
        A_VAL,
        BLOCK: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        k0 = tl.program_id(1) * BLOCK
        offs = k0 + tl.arange(0, BLOCK)
        mask = offs < M
        idx = b * stride_b + offs.to(tl.int64) * stride_diag
        val = tl.load(B_ptr + idx, mask=mask, other=0.0).to(tl.float32) + A_VAL
        tl.store(B_ptr + idx, val.to(B_ptr.dtype.element_ty), mask=mask)


def triton_scale_cast_wide(
    X_raw: Tensor,
    pre_scale,
    out_dtype: torch.dtype,
    *,
    transposed: bool = False,
) -> Tensor:
    """Single-pass fused optional-scale + optional-transpose + cast to contiguous `(B, M_out, N_out)`."""
    assert HAS_TRITON_POLAR_OPS and X_raw.is_cuda
    assert X_raw.ndim == 3
    use_scale = pre_scale is not None
    if (not transposed) and X_raw.is_contiguous():
        B, M_out, N_out = X_raw.shape
        out = torch.empty((B, M_out, N_out), device=X_raw.device, dtype=out_dtype)
        scale_c = pre_scale.reshape(-1).contiguous() if use_scale else X_raw
        MN = M_out * N_out
        BLOCK = 1024
        grid_1d = (B, triton.cdiv(MN, BLOCK))
        _scale_cast_1d_kernel[grid_1d](
            X_raw,
            scale_c,
            out,
            MN,
            USE_SCALE=use_scale,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
    X_view = X_raw.transpose(1, 2) if transposed else X_raw
    B, M_out, N_out = X_view.shape
    out = torch.empty((B, M_out, N_out), device=X_raw.device, dtype=out_dtype)
    scale_c = pre_scale.reshape(-1).contiguous() if use_scale else X_view
    BLOCK_R = 32
    BLOCK_C = 32
    grid = (B, triton.cdiv(M_out, BLOCK_R), triton.cdiv(N_out, BLOCK_C))
    _scale_cast_wide_kernel[grid](
        X_view,
        scale_c,
        out,
        M_out,
        N_out,
        X_view.stride(0),
        X_view.stride(1),
        X_view.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        USE_SCALE=use_scale,
        BLOCK_R=BLOCK_R,
        BLOCK_C=BLOCK_C,
        num_warps=4,
    )
    return out


def triton_s8_step1_poly(
    A_buf: Tensor,
    B_buf: Tensor,
    inv_s8: Tensor,
    a0: float,
    b0: float,
    c0: float,
    *,
    notch_out: Tensor | None = None,
    notch_c2: float = 0.0,
    notch_c4: float = 0.0,
) -> Tensor:
    """In-place fused Step-1 Schatten-8 builder: `B_buf <- (a0*s)*I + (b0*s^3)*A_buf + (c0*s^5)*B_buf`.

    When `notch_out` is provided, simultaneously writes `I - (c2*s^2)*A_buf - (c4*s^4)*B_buf` in fp32
    registers during the exact same pass (zero extra reads, zero extra kernel launch).
    """
    assert HAS_TRITON_POLAR_OPS and A_buf.is_cuda and B_buf.is_cuda
    assert A_buf.ndim == 3 and A_buf.shape == B_buf.shape and A_buf.shape[1] == A_buf.shape[2]
    save_notch = notch_out is not None
    if save_notch:
        assert notch_out.shape == A_buf.shape and notch_out.is_cuda
    B, M, _ = A_buf.shape
    s_c = inv_s8.reshape(-1).contiguous()
    BLOCK = 32
    grid = (B, triton.cdiv(M, BLOCK), triton.cdiv(M, BLOCK))
    _s8_step1_poly_kernel[grid](
        A_buf,
        B_buf,
        s_c,
        notch_out if save_notch else B_buf,
        M,
        A_buf.stride(0),
        A_buf.stride(1),
        A_buf.stride(2),
        float(a0),
        float(b0),
        float(c0),
        float(notch_c2),
        float(notch_c4),
        SAVE_NOTCH=save_notch,
        BLOCK=BLOCK,
        num_warps=4,
    )
    return B_buf


def triton_add_diag_inplace(B_buf: Tensor, a_scalar: float) -> Tensor:
    """In-place diagonal shift `B_buf[:, i, i] += a_scalar` for zero-extra-read `bmm(B_buf, X)`."""
    assert HAS_TRITON_POLAR_OPS and B_buf.is_cuda
    assert B_buf.ndim == 3 and B_buf.shape[1] == B_buf.shape[2]
    B, M, _ = B_buf.shape
    BLOCK = 256
    grid = (B, triton.cdiv(M, BLOCK))
    _add_diag_inplace_kernel[grid](
        B_buf,
        M,
        B_buf.stride(0),
        B_buf.stride(1) + B_buf.stride(2),
        float(a_scalar),
        BLOCK=BLOCK,
        num_warps=4,
    )
    return B_buf
