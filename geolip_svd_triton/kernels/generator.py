"""
generator.py — Triton kernel source generator for register-resident thin-SVD forward,
fused thin-SVD backward, and singularity-free Polar backward (N = 2..8).

Upgrades over geolip-core v0.3.1:
  1. Separate dtype-aware tolerances (`EPS` for rotation threshold, `S_MIN` for
     reciprocal floor) so fp64 runs at true ~1e-15 parity instead of being floored at 1e-6.
  2. Fused mixed-precision I/O: loads fp16/bf16/fp32/fp64 directly into DTYPE
     (tl.float32 or tl.float64) and stores directly to output dtype.
  3. Fused analytic thin-SVD backward (`_svd{N}_bwd_kernel`) using proper constexpr
     `if HAS_*:` blocks (Triton 3.x safe) and skew-symmetric C_V reduction.
  4. Fused singularity-free Polar backward (`_polar{N}_bwd_kernel`) for Q = U V^T
     with denominator (s_i + s_j) — exact even when s_i == s_j.

Usage:
    python -m geolip_svd_triton.kernels.generator --write-all
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List

I1 = "    "
I2 = "        "
I3 = "            "
I4 = "                "


def _g(i: int, j: int) -> str:
    a, b = (i, j) if i <= j else (j, i)
    return f"g{a}_{b}"


def _ng(i: int, j: int) -> str:
    a, b = (i, j) if i <= j else (j, i)
    return f"ng{a}_{b}"


def _v(r: int, c: int) -> str:
    return f"v{r}_{c}"


def _nv(r: int, c: int) -> str:
    return f"nv{r}_{c}"


def _mat(prefix: str, r: int, c: int) -> str:
    return f"{prefix}{r}_{c}"


def _emit_load_cols(
    indent: str,
    ptr: str,
    base: str,
    row_var: str,
    mask_var: str,
    n: int,
    prefix: str,
    suffix: str = "",
    scale_expr: str = "",
) -> List[str]:
    """Emit coalesced 2D LDG.128 load + zero-permute binary tl.split for N in {2,4,8}, else strided 1D loads."""
    sc = f" * {scale_expr}" if scale_expr else ""
    if n == 2:
        return [
            f"{indent}_c2 = tl.arange(0, 2); _m2 = ({row_var}[:, None] < M) & (_c2[None, :] < 2)",
            f"{indent}_t2 = tl.load({ptr} + {base} + {row_var}[:, None].to(tl.int64) * 2 + _c2[None, :], mask=_m2, other=0.0).to(DTYPE){sc}",
            f"{indent}{prefix}0{suffix}, {prefix}1{suffix} = tl.split(_t2)",
        ]
    if n == 4:
        return [
            f"{indent}_c4 = tl.arange(0, 4); _m4 = ({row_var}[:, None] < M) & (_c4[None, :] < 4)",
            f"{indent}_t4 = tl.load({ptr} + {base} + {row_var}[:, None].to(tl.int64) * 4 + _c4[None, :], mask=_m4, other=0.0).to(DTYPE){sc}",
            f"{indent}_e4, _o4 = tl.split(tl.reshape(_t4, (BLOCK_M, 2, 2)))",
            f"{indent}{prefix}0{suffix}, {prefix}2{suffix} = tl.split(_e4); {prefix}1{suffix}, {prefix}3{suffix} = tl.split(_o4)",
        ]
    if n == 8:
        lines_f32 = [
            f"{indent}    _c8 = tl.arange(0, 8); _m8 = ({row_var}[:, None] < M) & (_c8[None, :] < 8)",
            f"{indent}    _t8 = tl.load({ptr} + {base} + {row_var}[:, None].to(tl.int64) * 8 + _c8[None, :], mask=_m8, other=0.0).to(DTYPE){sc}",
            f"{indent}    _e8, _o8 = tl.split(tl.reshape(_t8, (BLOCK_M, 4, 2)))",
            f"{indent}    _ee8, _eo8 = tl.split(tl.reshape(_e8, (BLOCK_M, 2, 2))); _oe8, _oo8 = tl.split(tl.reshape(_o8, (BLOCK_M, 2, 2)))",
            f"{indent}    {prefix}0{suffix}, {prefix}4{suffix} = tl.split(_ee8); {prefix}2{suffix}, {prefix}6{suffix} = tl.split(_eo8)",
            f"{indent}    {prefix}1{suffix}, {prefix}5{suffix} = tl.split(_oe8); {prefix}3{suffix}, {prefix}7{suffix} = tl.split(_oo8)",
        ]
        lines_f64 = [
            f"{indent}    {prefix}{k}{suffix} = tl.load({ptr} + {base} + {row_var}.to(tl.int64) * 8 + {k}, mask={mask_var}, other=0.0).to(DTYPE){sc}"
            for k in range(8)
        ]
        return [f"{indent}if DTYPE == tl.float32:"] + lines_f32 + [f"{indent}else:"] + lines_f64
    return [
        f"{indent}{prefix}{k}{suffix} = tl.load({ptr} + {base} + {row_var}.to(tl.int64) * {n} + {k}, mask={mask_var}, other=0.0).to(DTYPE){sc}"
        for k in range(n)
    ]


def _emit_store_cols(
    indent: str,
    ptr: str,
    base: str,
    row_var: str,
    mask_var: str,
    n: int,
    prefix: str,
) -> List[str]:
    """Emit zero-permute binary tl.join + coalesced 2D STG.128 store for N in {2,4} (all dtypes) and N=8 (fp32 only)."""
    if n == 2:
        return [
            f"{indent}_sc2 = tl.arange(0, 2); _sm2 = ({row_var}[:, None] < M) & (_sc2[None, :] < 2)",
            f"{indent}tl.store({ptr} + {base} + {row_var}[:, None].to(tl.int64) * 2 + _sc2[None, :], tl.join({prefix}0, {prefix}1).to({ptr}.dtype.element_ty), mask=_sm2)",
        ]
    if n == 4:
        return [
            f"{indent}_sc4 = tl.arange(0, 4); _sm4 = ({row_var}[:, None] < M) & (_sc4[None, :] < 4)",
            f"{indent}_st4 = tl.reshape(tl.join(tl.join({prefix}0, {prefix}2), tl.join({prefix}1, {prefix}3)), (BLOCK_M, 4))",
            f"{indent}tl.store({ptr} + {base} + {row_var}[:, None].to(tl.int64) * 4 + _sc4[None, :], _st4.to({ptr}.dtype.element_ty), mask=_sm4)",
        ]
    if n == 8:
        lines_f32 = [
            f"{indent}    _sc8 = tl.arange(0, 8); _sm8 = ({row_var}[:, None] < M) & (_sc8[None, :] < 8)",
            f"{indent}    _st8 = tl.reshape(tl.join(tl.reshape(tl.join(tl.join({prefix}0, {prefix}4), tl.join({prefix}2, {prefix}6)), (BLOCK_M, 4)), tl.reshape(tl.join(tl.join({prefix}1, {prefix}5), tl.join({prefix}3, {prefix}7)), (BLOCK_M, 4))), (BLOCK_M, 8))",
            f"{indent}    tl.store({ptr} + {base} + {row_var}[:, None].to(tl.int64) * 8 + _sc8[None, :], _st8.to({ptr}.dtype.element_ty), mask=_sm8)",
        ]
        lines_f64 = [
            f"{indent}    tl.store({ptr} + {base} + {row_var}.to(tl.int64) * 8 + {r}, {prefix}{r}.to({ptr}.dtype.element_ty), mask={mask_var})"
            for r in range(8)
        ]
        return [f"{indent}if DTYPE == tl.float32:"] + lines_f32 + [f"{indent}else:"] + lines_f64
    return [
        f"{indent}tl.store({ptr} + {base} + {row_var}.to(tl.int64) * {n} + {r}, {prefix}{r}.to({ptr}.dtype.element_ty), mask={mask_var})"
        for r in range(n)
    ]


# ─────────────────────────────────────────────────────────────────────────────
# 1. Forward Thin-SVD Kernels (N = 2..8)
# ─────────────────────────────────────────────────────────────────────────────

def _scalar_max_chain(prefix: str, n: int) -> str:
    expr = f"{prefix}0"
    for i in range(1, n):
        expr = f"tl.maximum({expr}, {prefix}{i})"
    return expr


def emit_fwd_kernel(n: int) -> str:
    lines: List[str] = [
        f"{I1}@triton.jit",
        f"{I1}def _svd{n}_fwd_kernel(",
        f"{I2}A_ptr, U_ptr, S_ptr, Vh_ptr, Q_ptr,",
        f"{I2}M, JACOBI_ITERS,",
        f"{I2}BLOCK_M: tl.constexpr,",
        f"{I2}WRITE_USV: tl.constexpr, WRITE_Q: tl.constexpr,",
        f"{I2}DTYPE: tl.constexpr, EPS: tl.constexpr, S_MIN: tl.constexpr,",
        f"{I1}):",
        f"{I2}bid = tl.program_id(0).to(tl.int64)",
        f"{I2}base = bid * M * {n}",
        f"{I2}# Pass 0: Per-matrix max(|A|) pre-scaling (eliminates Gram overflow/underflow across 10^(+-20)).",
        f"{I2}a_max = tl.zeros([], dtype=DTYPE)",
        f"{I2}for block_start in range(0, M, BLOCK_M):",
        f"{I3}offs = tl.arange(0, BLOCK_M); row_idx = block_start + offs; mask = row_idx < M",
    ]
    for k in range(n):
        lines.append(
            f"{I3}a{k} = tl.load(A_ptr + base + row_idx * {n} + {k}, mask=mask, other=0.0).to(DTYPE)"
        )
        lines.append(f"{I3}a_max = tl.maximum(a_max, tl.max(tl.abs(a{k}), axis=0))")
    lines += [
        f"{I2}has_scale = a_max > 0.0",
        f"{I2}safe_scale = tl.where(has_scale, a_max, tl.full([], 1.0, dtype=DTYPE))",
        f"{I2}inv_scale = tl.where(has_scale, 1.0 / safe_scale, tl.zeros([], dtype=DTYPE))",
        f"{I2}# Pass 1: Accumulate pre-scaled symmetric Gram matrix G = A_n^T A_n (upper triangle).",
    ]
    for i in range(n):
        lines.append(I2 + "; ".join(f"{_g(i, j)} = tl.zeros([], dtype=DTYPE)" for j in range(i, n)))

    lines += [
        f"{I2}for block_start in range(0, M, BLOCK_M):",
        f"{I3}offs = tl.arange(0, BLOCK_M); row_idx = block_start + offs; mask = row_idx < M",
    ]
    for k in range(n):
        lines.append(
            f"{I3}a{k} = tl.load(A_ptr + base + row_idx * {n} + {k}, mask=mask, other=0.0).to(DTYPE) * inv_scale"
        )
    for i in range(n):
        lines.append(I3 + "; ".join(f"{_g(i, j)} += tl.sum(a{i} * a{j})" for j in range(i, n)))

    lines.append(f"{I2}# Initialize V = I_{n} (column-major: v_r_c = V[r, c]).")
    for r in range(n):
        row_decls = [
            f"{_v(r, c)} = tl.full([], 1.0, dtype=DTYPE)" if r == c else f"{_v(r, c)} = tl.zeros([], dtype=DTYPE)"
            for c in range(n)
        ]
        lines.append(I2 + "; ".join(row_decls))

    if n == 2:
        lines += [
            f"{I2}# Closed-form 2x2 Jacobi rotation (exact in 1 step).",
            f"{I2}off_diag = {_g(0, 1)}; diag_diff = {_g(1, 1)} - {_g(0, 0)}; abs_off = tl.abs(off_diag)",
            f"{I2}tau = tl.where(abs_off > EPS, diag_diff / (2.0 * off_diag), 0.0)",
            f"{I2}t = tl.where(abs_off > EPS, tl.where(tau >= 0, 1.0, -1.0) / (tl.abs(tau) + tl.sqrt(1.0 + tau * tau)), 0.0)",
            f"{I2}c = 1.0 / tl.sqrt(1.0 + t * t); s = t * c",
            f"{I2}ng0 = c*c*{_g(0, 0)} - 2.0*s*c*{_g(0, 1)} + s*s*{_g(1, 1)}",
            f"{I2}ng1 = s*s*{_g(0, 0)} + 2.0*s*c*{_g(0, 1)} + c*c*{_g(1, 1)}",
            f"{I2}{_g(0, 0)} = ng0; {_g(1, 1)} = ng1",
            f"{I2}{_v(0, 0)} = c; {_v(0, 1)} = s; {_v(1, 0)} = -s; {_v(1, 1)} = c",
        ]
    else:
        lines.append(f"{I2}for _ in range(0, JACOBI_ITERS):")
        for p in range(n):
            for q in range(p + 1, n):
                others = [k for k in range(n) if k not in (p, q)]
                gpp, gqq, gpq = _g(p, p), _g(q, q), _g(p, q)
                ngpp, ngqq = _ng(p, p), _ng(q, q)
                lines += [
                    f"{I3}# pair ({p},{q})",
                    f"{I3}off_diag = {gpq}; diag_diff = {gqq} - {gpp}; abs_off = tl.abs(off_diag)",
                    f"{I3}tau = tl.where(abs_off > EPS, diag_diff / (2.0 * off_diag), 0.0)",
                    f"{I3}t = tl.where(abs_off > EPS, tl.where(tau >= 0, 1.0, -1.0) / (tl.abs(tau) + tl.sqrt(1.0 + tau * tau)), 0.0)",
                    f"{I3}c = 1.0 / tl.sqrt(1.0 + t * t); s = t * c",
                    f"{I3}{ngpp} = c*c*{gpp} - 2.0*s*c*{gpq} + s*s*{gqq}; {ngqq} = s*s*{gpp} + 2.0*s*c*{gpq} + c*c*{gqq}",
                ]
                for k in others:
                    lines.append(
                        f"{I3}{_ng(p, k)} = c*{_g(p, k)} - s*{_g(q, k)}; {_ng(q, k)} = s*{_g(p, k)} + c*{_g(q, k)}"
                    )
                lines.append(f"{I3}{gpp} = {ngpp}; {gqq} = {ngqq}; {gpq} = tl.zeros([], dtype=DTYPE)")
                if others:
                    lines.append(
                        I3 + "; ".join(f"{_g(p, k)} = {_ng(p, k)}; {_g(q, k)} = {_ng(q, k)}" for k in others)
                    )
                for r in range(n):
                    lines.append(
                        f"{I3}{_nv(r, p)} = c*{_v(r, p)} - s*{_v(r, q)}; {_nv(r, q)} = s*{_v(r, p)} + c*{_v(r, q)}"
                    )
                for r in range(0, n, 2):
                    chunk = [f"{_v(r, p)} = {_nv(r, p)}; {_v(r, q)} = {_nv(r, q)}"]
                    if r + 1 < n:
                        chunk.append(f"{_v(r + 1, p)} = {_nv(r + 1, p)}; {_v(r + 1, q)} = {_nv(r + 1, q)}")
                    lines.append(I3 + "; ".join(chunk))

    lines.append(f"{I2}# Normalized singular values (O(1) scale).")
    for i in range(n):
        lines.append(f"{I2}s{i} = tl.sqrt(tl.maximum({_g(i, i)}, 0.0))")

    # Sorting & storing S = s * a_max, Vh is only required when WRITE_USV is True (Polar P = V S^{-1} V^T is permutation-invariant!)
    lines.append(f"{I2}if WRITE_USV:")
    for i in range(n):
        for j in range(i + 1, n):
            lines.append(f"{I3}do_swap = s{i} < s{j}")
            lines.append(f"{I3}s{i}, s{j} = tl.where(do_swap, s{j}, s{i}), tl.where(do_swap, s{i}, s{j})")
            for r in range(n):
                vri, vrj = _v(r, i), _v(r, j)
                lines.append(
                    f"{I3}tv = {vri}; {vri} = tl.where(do_swap, {vrj}, {vri}); {vrj} = tl.where(do_swap, tv, {vrj})"
                )
    lines.append(f"{I3}s_base = bid * {n}; vh_base = bid * {n * n}")
    for i in range(n):
        lines.append(f"{I3}tl.store(S_ptr + s_base + {i}, s{i} * a_max)")
    for r in range(n):
        for k in range(n):
            lines.append(f"{I3}tl.store(Vh_ptr + vh_base + {r * n + k}, {_v(k, r)})")

    lines.append(f"{I2}sn_max = {_scalar_max_chain('s', n)}")
    lines.append(f"{I2}s_floor = tl.maximum(S_MIN * sn_max, tl.full([], S_MIN, dtype=DTYPE))")
    for i in range(n):
        lines.append(f"{I2}inv_s{i} = tl.where(has_scale & (s{i} > s_floor), 1.0 / tl.maximum(s{i}, s_floor), 0.0)")

    # Pass 2: Recover scale-invariant U = A_n V S_n^{-1} (and/or fused exact Polar factor Q = A_n (V S_n^{-1} V^T))
    lines.append(f"{I2}if WRITE_USV:")
    lines += [
        f"{I3}for block_start in range(0, M, BLOCK_M):",
        f"{I4}offs = tl.arange(0, BLOCK_M); row_idx = block_start + offs; mask = row_idx < M",
    ]
    for k in range(n):
        lines.append(
            f"{I4}a{k} = tl.load(A_ptr + base + row_idx * {n} + {k}, mask=mask, other=0.0).to(DTYPE) * inv_scale"
        )
    for c in range(n):
        terms = " + ".join(f"a{k} * {_v(k, c)}" for k in range(n))
        lines.append(f"{I4}u{c} = ({terms}) * inv_s{c}")
    for c in range(n):
        lines.append(f"{I4}tl.store(U_ptr + base + row_idx * {n} + {c}, u{c}, mask=mask)")
    lines.append(f"{I4}if WRITE_Q:")
    for c in range(n):
        qterms = " + ".join(f"u{j} * {_v(c, j)}" for j in range(n))
        lines.append(f"{I4}    tl.store(Q_ptr + base + row_idx * {n} + {c}, {qterms}, mask=mask)")

    # Fast Polar-only path (WRITE_Q=True, WRITE_USV=False): form symmetric P = V diag(S_n^{-1}) V^T ONCE in registers!
    lines.append(f"{I2}if WRITE_Q and (not WRITE_USV):")
    for r in range(n):
        for c in range(r, n):
            pterms = " + ".join(f"{_v(r, j)} * inv_s{j} * {_v(c, j)}" for j in range(n))
            lines.append(f"{I3}p{r}_{c} = {pterms}")
    lines += [
        f"{I3}for block_start in range(0, M, BLOCK_M):",
        f"{I4}offs = tl.arange(0, BLOCK_M); row_idx = block_start + offs; mask = row_idx < M",
    ]
    for k in range(n):
        lines.append(
            f"{I4}a{k} = tl.load(A_ptr + base + row_idx * {n} + {k}, mask=mask, other=0.0).to(DTYPE) * inv_scale"
        )
    for c in range(n):
        qterms = " + ".join(f"a{k} * p{min(k, c)}_{max(k, c)}" for k in range(n))
        lines.append(f"{I4}tl.store(Q_ptr + base + row_idx * {n} + {c}, {qterms}, mask=mask)")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Fused Analytic Thin-SVD Backward Kernels (N = 2..8, Factored Sum-Diff VJP)
# ─────────────────────────────────────────────────────────────────────────────

def emit_svd_bwd_kernel(n: int) -> str:
    lines: List[str] = [
        f"{I1}@triton.jit",
        f"{I1}def _svd{n}_bwd_kernel(",
        f"{I2}U_ptr, S_ptr, Vh_ptr,",
        f"{I2}dU_ptr, dS_ptr, dVh_ptr, dA_ptr,",
        f"{I2}M, BLOCK_M: tl.constexpr,",
        f"{I2}HAS_DU: tl.constexpr, HAS_DS: tl.constexpr, HAS_DVH: tl.constexpr,",
        f"{I2}DTYPE: tl.constexpr, GAP_EPS: tl.constexpr, RTOL: tl.constexpr, S_MIN: tl.constexpr,",
        f"{I2}SINGLE_PASS: tl.constexpr = False,",
        f"{I1}):",
        f"{I2}bid = tl.program_id(0).to(tl.int64)",
        f"{I2}base = bid * M * {n}; s_base = bid * {n}; vh_base = bid * {n * n}",
        f"{I2}# Load S and V = Vh^T into scalar registers; compute scale-relative floor t_floor.",
    ]
    for i in range(n):
        lines.append(f"{I2}s{i} = tl.load(S_ptr + s_base + {i}).to(DTYPE)")
        lines.append(f"{I2}ds{i} = tl.zeros([], dtype=DTYPE)")
    lines += [
        f"{I2}s_max = {_scalar_max_chain('s', n)}",
        f"{I2}s_min_c = tl.full([], S_MIN, dtype=DTYPE)",
        f"{I2}scale_ok = s_max > s_min_c",
        f"{I2}if GAP_EPS < 0.0:",
        f"{I3}t_floor = tl.maximum(RTOL * s_max, s_min_c)",
        f"{I2}elif GAP_EPS == 0.0:",
        f"{I3}t_floor = s_min_c",
        f"{I2}else:",
        f"{I3}t_floor = tl.maximum(tl.maximum(RTOL * s_max, tl.full([], GAP_EPS, dtype=DTYPE)), s_min_c)",
        f"{I2}half_t = 0.5 * t_floor",
    ]
    for i in range(n):
        lines.append(
            f"{I2}inv_hs{i} = 1.0 / tl.maximum(tl.abs(s{i}), t_floor); inv_s{i} = tl.where(scale_ok, (s{i} * inv_hs{i}) * inv_hs{i}, 0.0)"
        )
    lines.append(f"{I2}if HAS_DS:")
    for i in range(n):
        lines.append(f"{I3}ds{i} = tl.load(dS_ptr + s_base + {i}).to(DTYPE)")

    for r in range(n):
        for c in range(n):
            lines.append(f"{I2}{_v(r, c)} = tl.load(Vh_ptr + vh_base + {c * n + r}).to(DTYPE)")

    # Skew-symmetric part of C_V = V^T dV: only N(N-1)/2 strict-upper entries av_{i}_{j} = cv_{ij} - cv_{ji}
    lines.append(f"{I2}# Skew-symmetric part of C_V = V^T @ dV (only upper triangle needed).")
    for i in range(n):
        for j in range(i + 1, n):
            lines.append(f"{I2}{_mat('av', i, j)} = tl.zeros([], dtype=DTYPE)")
    lines.append(f"{I2}if HAS_DVH:")
    for r in range(n):
        for c in range(n):
            lines.append(f"{I3}{_mat('dv', r, c)} = tl.load(dVh_ptr + vh_base + {c * n + r}).to(DTYPE)")
    for i in range(n):
        for j in range(i + 1, n):
            t_ij = " + ".join(f"{_v(r, i)} * {_mat('dv', r, j)}" for r in range(n))
            t_ji = " + ".join(f"{_v(r, j)} * {_mat('dv', r, i)}" for r in range(n))
            lines.append(f"{I3}{_mat('av', i, j)} = ({t_ij}) - ({t_ji})")

    lines.append(f"{I2}# Pass 1: Accumulate C_U = U^T @ dU (single-pass resident when M <= BLOCK_M!).")
    for i in range(n):
        lines.append(I2 + "; ".join(f"{_mat('cu', i, j)} = tl.zeros([], dtype=DTYPE)" for j in range(n)))
    lines.append(f"{I2}if SINGLE_PASS:")
    lines.append(f"{I3}sp_offs = tl.arange(0, BLOCK_M); sp_mask = sp_offs < M")
    lines += _emit_load_cols(I3, "U_ptr", "base", "sp_offs", "sp_mask", n, "u", "_sp")
    lines.append(f"{I3}if HAS_DU:")
    lines += _emit_load_cols(I4, "dU_ptr", "base", "sp_offs", "sp_mask", n, "du", "_sp")
    for i in range(n):
        lines.append(
            I4 + "; ".join(f"{_mat('cu', i, j)} = tl.sum(u{i}_sp * du{j}_sp)" for j in range(n))
        )
    lines += [
        f"{I2}else:",
        f"{I3}if HAS_DU:",
        f"{I4}for block_start in range(0, M, BLOCK_M):",
        f"{I4}    offs = tl.arange(0, BLOCK_M); row_idx = block_start + offs; mask = row_idx < M",
    ]
    lines += _emit_load_cols(I4 + "    ", "U_ptr", "base", "row_idx", "mask", n, "u")
    lines += _emit_load_cols(I4 + "    ", "dU_ptr", "base", "row_idx", "mask", n, "du")
    for i in range(n):
        lines.append(
            f"{I4}    " + "; ".join(f"{_mat('cu', i, j)} += tl.sum(u{i} * du{j})" for j in range(n))
        )

    lines.append(
        f"{I2}# Upper-triangle factored sum-difference VJP (4x fewer divisions; exact 1/(s_j+s_i) at ties)."
    )
    for i in range(n):
        lines.append(f"{I2}{_mat('me', i, i)} = ds{i} - {_mat('cu', i, i)} * inv_s{i}")
    for i in range(n):
        for j in range(i + 1, n):
            lines.append(
                f"{I2}a_ij = {_mat('cu', i, j)} - {_mat('cu', j, i)}; b_ij = {_mat('av', i, j)}"
            )
            lines.append(
                f"{I2}sd = s{j} - s{i}; inv_hd = 1.0 / tl.maximum(tl.abs(sd), t_floor); r_d = tl.where(scale_ok, (sd * inv_hd) * inv_hd, 0.0)"
            )
            lines.append(
                f"{I2}sh = 0.5 * s{j} + 0.5 * s{i}; inv_hh = 1.0 / tl.maximum(tl.abs(sh), half_t); r_s = tl.where(scale_ok, 0.5 * ((sh * inv_hh) * inv_hh), 0.0)"
            )
            lines.append(
                f"{I2}p_d = 0.5 * (a_ij + b_ij) * r_d; p_s = 0.5 * (a_ij - b_ij) * r_s"
            )
            lines.append(f"{I2}{_mat('me', i, j)} = (p_d + p_s) - {_mat('cu', i, j)} * inv_s{j}")
            lines.append(f"{I2}{_mat('me', j, i)} = (p_d - p_s) - {_mat('cu', j, i)} * inv_s{i}")

    lines.append(f"{I2}# Fuse right factors: W = M_eff @ V^T, Z = S^{{-1}} @ V^T.")
    for i in range(n):
        for r in range(n):
            terms = " + ".join(f"{_mat('me', i, j)} * {_v(r, j)}" for j in range(n))
            lines.append(f"{I2}{_mat('w', i, r)} = {terms}")
    for j in range(n):
        for r in range(n):
            lines.append(f"{I2}{_mat('z', j, r)} = inv_s{j} * {_v(r, j)}")

    lines += [
        f"{I2}# Pass 2: Store dA = U @ W + dU @ Z (ZERO HBM reads when SINGLE_PASS=True!).",
        f"{I2}if SINGLE_PASS:",
        f"{I3}if HAS_DU:",
    ]
    for r in range(n):
        u_part = " + ".join(f"u{i}_sp * {_mat('w', i, r)}" for i in range(n))
        du_part = " + ".join(f"du{j}_sp * {_mat('z', j, r)}" for j in range(n))
        lines.append(f"{I4}da{r} = ({u_part}) + ({du_part})")
    lines += _emit_store_cols(I4, "dA_ptr", "base", "sp_offs", "sp_mask", n, "da")
    lines.append(f"{I3}else:")
    for r in range(n):
        u_part = " + ".join(f"u{i}_sp * {_mat('w', i, r)}" for i in range(n))
        lines.append(f"{I4}da{r} = {u_part}")
    lines += _emit_store_cols(I4, "dA_ptr", "base", "sp_offs", "sp_mask", n, "da")
    lines += [
        f"{I2}else:",
        f"{I3}for block_start in range(0, M, BLOCK_M):",
        f"{I4}offs = tl.arange(0, BLOCK_M); row_idx = block_start + offs; mask = row_idx < M",
    ]
    lines += _emit_load_cols(I4, "U_ptr", "base", "row_idx", "mask", n, "u")
    lines.append(f"{I4}if HAS_DU:")
    lines += _emit_load_cols(I4 + "    ", "dU_ptr", "base", "row_idx", "mask", n, "du")
    for r in range(n):
        u_part = " + ".join(f"u{i} * {_mat('w', i, r)}" for i in range(n))
        du_part = " + ".join(f"du{j} * {_mat('z', j, r)}" for j in range(n))
        lines.append(f"{I4}    da{r} = ({u_part}) + ({du_part})")
    lines += _emit_store_cols(I4 + "    ", "dA_ptr", "base", "row_idx", "mask", n, "da")
    lines.append(f"{I4}else:")
    for r in range(n):
        u_part = " + ".join(f"u{i} * {_mat('w', i, r)}" for i in range(n))
        lines.append(f"{I4}    da{r} = {u_part}")
    lines += _emit_store_cols(I4 + "    ", "dA_ptr", "base", "row_idx", "mask", n, "da")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Fused Singularity-Free Polar Backward Kernels (Q = U V^T, N = 2..8)
# ─────────────────────────────────────────────────────────────────────────────

def emit_polar_bwd_kernel(n: int) -> str:
    lines: List[str] = [
        f"{I1}@triton.jit",
        f"{I1}def _polar{n}_bwd_kernel(",
        f"{I2}U_ptr, S_ptr, Vh_ptr, dQ_ptr, dA_ptr,",
        f"{I2}M, BLOCK_M: tl.constexpr,",
        f"{I2}DTYPE: tl.constexpr, RTOL: tl.constexpr, S_MIN: tl.constexpr,",
        f"{I2}SINGLE_PASS: tl.constexpr = False,",
        f"{I1}):",
        f"{I2}bid = tl.program_id(0).to(tl.int64)",
        f"{I2}base = bid * M * {n}; s_base = bid * {n}; vh_base = bid * {n * n}",
        f"{I2}# Load S and V = Vh^T into scalar registers; scale-invariant half-sum floor.",
    ]
    for i in range(n):
        lines.append(f"{I2}s{i} = tl.load(S_ptr + s_base + {i}).to(DTYPE)")
    lines += [
        f"{I2}s_max = {_scalar_max_chain('s', n)}",
        f"{I2}s_min_c = tl.full([], S_MIN, dtype=DTYPE)",
        f"{I2}scale_ok = s_max > s_min_c",
        f"{I2}t_floor = tl.maximum(RTOL * s_max, s_min_c)",
        f"{I2}half_t = 0.5 * t_floor",
    ]
    for i in range(n):
        lines.append(
            f"{I2}inv_hs{i} = 1.0 / tl.maximum(tl.abs(s{i}), t_floor); inv_s{i} = tl.where(scale_ok, (s{i} * inv_hs{i}) * inv_hs{i}, 0.0)"
        )
    for r in range(n):
        for c in range(n):
            lines.append(f"{I2}{_v(r, c)} = tl.load(Vh_ptr + vh_base + {c * n + r}).to(DTYPE)")

    lines.append(f"{I2}# Pass 1: Accumulate P = U^T @ dQ (single-pass resident when M <= BLOCK_M!).")
    for i in range(n):
        lines.append(I2 + "; ".join(f"{_mat('p', i, j)} = tl.zeros([], dtype=DTYPE)" for j in range(n)))
    lines.append(f"{I2}if SINGLE_PASS:")
    lines.append(f"{I3}sp_offs = tl.arange(0, BLOCK_M); sp_mask = sp_offs < M")
    lines += _emit_load_cols(I3, "U_ptr", "base", "sp_offs", "sp_mask", n, "u", "_sp")
    lines += _emit_load_cols(I3, "dQ_ptr", "base", "sp_offs", "sp_mask", n, "dq", "_sp")
    for i in range(n):
        lines.append(I3 + "; ".join(f"{_mat('p', i, j)} = tl.sum(u{i}_sp * dq{j}_sp)" for j in range(n)))
    lines += [
        f"{I2}else:",
        f"{I3}for block_start in range(0, M, BLOCK_M):",
        f"{I4}offs = tl.arange(0, BLOCK_M); row_idx = block_start + offs; mask = row_idx < M",
    ]
    lines += _emit_load_cols(I4, "U_ptr", "base", "row_idx", "mask", n, "u")
    lines += _emit_load_cols(I4, "dQ_ptr", "base", "row_idx", "mask", n, "dq")
    for i in range(n):
        lines.append(I4 + "; ".join(f"{_mat('p', i, j)} += tl.sum(u{i} * dq{j})" for j in range(n)))

    lines.append(f"{I2}# B = P @ V = U^T @ dQ @ V.")
    for i in range(n):
        for j in range(n):
            terms = " + ".join(f"{_mat('p', i, k)} * {_v(k, j)}" for k in range(n))
            lines.append(f"{I2}{_mat('b', i, j)} = {terms}")

    lines.append(f"{I2}# Upper-triangle Polar coupling (4x fewer divisions; symmetric r_sum).")
    for i in range(n):
        lines.append(f"{I2}{_mat('mp', i, i)} = -{_mat('b', i, i)} * inv_s{i}")
    for i in range(n):
        for j in range(i + 1, n):
            lines.append(
                f"{I2}sh = 0.5 * s{i} + 0.5 * s{j}; inv_hh = 1.0 / tl.maximum(tl.abs(sh), half_t); r_s = tl.where(scale_ok, 0.5 * ((sh * inv_hh) * inv_hh), 0.0)"
            )
            lines.append(
                f"{I2}k_pol = ({_mat('b', i, j)} - {_mat('b', j, i)}) * r_s"
            )
            lines.append(f"{I2}{_mat('mp', i, j)} = k_pol - {_mat('b', i, j)} * inv_s{j}")
            lines.append(f"{I2}{_mat('mp', j, i)} = -k_pol - {_mat('b', j, i)} * inv_s{i}")

    lines.append(f"{I2}# W_pol = M_pol @ V^T, Z_pol = V @ S^{{-1}} @ V^T.")
    for i in range(n):
        for r in range(n):
            terms = " + ".join(f"{_mat('mp', i, j)} * {_v(r, j)}" for j in range(n))
            lines.append(f"{I2}{_mat('w', i, r)} = {terms}")
    for c in range(n):
        for r in range(n):
            terms = " + ".join(f"{_v(c, j)} * inv_s{j} * {_v(r, j)}" for j in range(n))
            lines.append(f"{I2}{_mat('z', c, r)} = {terms}")

    lines += [
        f"{I2}# Pass 2: Store dA = U @ W_pol + dQ @ Z_pol (ZERO HBM reads when SINGLE_PASS=True!).",
        f"{I2}if SINGLE_PASS:",
    ]
    for r in range(n):
        u_part = " + ".join(f"u{i}_sp * {_mat('w', i, r)}" for i in range(n))
        dq_part = " + ".join(f"dq{c}_sp * {_mat('z', c, r)}" for c in range(n))
        lines.append(f"{I3}da{r} = ({u_part}) + ({dq_part})")
    lines += _emit_store_cols(I3, "dA_ptr", "base", "sp_offs", "sp_mask", n, "da")
    lines += [
        f"{I2}else:",
        f"{I3}for block_start in range(0, M, BLOCK_M):",
        f"{I4}offs = tl.arange(0, BLOCK_M); row_idx = block_start + offs; mask = row_idx < M",
    ]
    lines += _emit_load_cols(I4, "U_ptr", "base", "row_idx", "mask", n, "u")
    lines += _emit_load_cols(I4, "dQ_ptr", "base", "row_idx", "mask", n, "dq")
    for r in range(n):
        u_part = " + ".join(f"u{i} * {_mat('w', i, r)}" for i in range(n))
        dq_part = " + ".join(f"dq{c} * {_mat('z', c, r)}" for c in range(n))
        lines.append(f"{I4}da{r} = ({u_part}) + ({dq_part})")
    lines += _emit_store_cols(I4, "dA_ptr", "base", "row_idx", "mask", n, "da")

    return "\n".join(lines)


def emit_fwd_module(ns: Iterable[int]) -> str:
    ns_list = list(ns)
    n_desc = ", ".join(f"N={n}" for n in ns_list)
    stubs = "\n".join(f"_svd{n}_fwd_kernel = None" for n in ns_list)
    bodies = "\n\n".join(emit_fwd_kernel(n) for n in ns_list)
    table = "\n".join(f"    {n}: _svd{n}_fwd_kernel," for n in ns_list)
    return f'''"""
AUTO-GENERATED by geolip_svd_triton/kernels/generator.py — DO NOT HAND-EDIT.

Register-resident fused Triton thin-SVD forward kernels for {n_desc}.
Supports fp16/bf16/fp32/fp64 I/O with fp32 or fp64 internal compute precision.
"""

HAS_TRITON_FWD = False
{stubs}

try:
    import triton
    import triton.language as tl

{bodies}

    HAS_TRITON_FWD = True
except ImportError:
    pass

FWD_KERNELS = {{
{table}
}}
'''


def emit_bwd_module(ns: Iterable[int]) -> str:
    ns_list = list(ns)
    n_desc = ", ".join(f"N={n}" for n in ns_list)
    stubs = "\n".join(
        f"_svd{n}_bwd_kernel = None\n_polar{n}_bwd_kernel = None" for n in ns_list
    )
    bodies = "\n\n".join(
        emit_svd_bwd_kernel(n) + "\n\n" + emit_polar_bwd_kernel(n) for n in ns_list
    )
    svd_table = "\n".join(f"    {n}: _svd{n}_bwd_kernel," for n in ns_list)
    pol_table = "\n".join(f"    {n}: _polar{n}_bwd_kernel," for n in ns_list)
    return f'''"""
AUTO-GENERATED by geolip_svd_triton/kernels/generator.py — DO NOT HAND-EDIT.

Register-resident fused Triton thin-SVD backward & singularity-free Polar backward
kernels for {n_desc}.
"""

HAS_TRITON_BWD = False
{stubs}

try:
    import triton
    import triton.language as tl

{bodies}

    HAS_TRITON_BWD = True
except ImportError:
    pass

SVD_BWD_KERNELS = {{
{svd_table}
}}

POLAR_BWD_KERNELS = {{
{pol_table}
}}
'''


def write_all_generated(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "_gen_fwd_n2_6.py").write_text(emit_fwd_module(range(2, 7)), encoding="utf-8")
    (out_dir / "_gen_fwd_n7_8.py").write_text(emit_fwd_module(range(7, 9)), encoding="utf-8")
    (out_dir / "_gen_bwd_n2_6.py").write_text(emit_bwd_module(range(2, 7)), encoding="utf-8")
    (out_dir / "_gen_bwd_n7_8.py").write_text(emit_bwd_module(range(7, 9)), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Triton small-N SVD forward & backward kernels.")
    parser.add_argument("--write-all", action="store_true", help="Write generated modules into kernels/")
    args = parser.parse_args()
    if args.write_all:
        write_all_generated(Path(__file__).resolve().parent)
        print("Generated _gen_fwd_n2_6.py, _gen_fwd_n7_8.py, _gen_bwd_n2_6.py, _gen_bwd_n7_8.py")


if __name__ == "__main__":
    main()
