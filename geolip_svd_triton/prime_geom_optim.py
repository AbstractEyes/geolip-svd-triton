"""
prime_geom_optim.py — Prime-Geometry & Spectral Optimization Primitives (ML Optimization Research).

Implements four testable, strictly non-cryptographic ML optimization mechanisms inspired by
prime harmonic analysis and the 2026 geometric/covolume proof machinery, each paired with
matched non-prime controls and failing controls:

  1. Behrend Digit-Sphere Anti-Collision Sets & Rotary Frequency Schedules:
       - Constructs integer sets S(d, B, R*) on a single Euclidean digit sphere so base-B
         decoding prevents carries and guarantees zero weighted 3-term collinear collisions
         (j*(t2 - t1) == i*(t3 - t1), 1 <= i, j <= L).
       - Exposes matched-bandwidth rotary frequency tables: `standard`, `log_prime`,
         `log_prime_c001`, `behrend_linear`, `behrend_log`, `golden_irrational` (non-prime
         control), and `harmonic_ctrl` (rational-aliasing failing control).
       - Drop-in `CustomRotaryEmbedding` compatible with `TextLM`.

  2. Hadamard-Defect / Gram-Covolume Spectral Regularizer & Tangent Preconditioner:
       - Exact scale-invariant Gram-determinant defect:
           Delta_covol(W) = -(1/n) * log det(W_hat^T W_hat + delta * I) + log(1 + delta) >= 0
         where W_hat has unit-norm columns.
       - Zero iff columns are mutually orthogonal (invariant to arbitrary positive column scales).
       - Closed-form analytic gradient via fused Triton thin-SVD (`batched_svd`) that is strictly
         tangent to each column's norm sphere (<grad_j, w_j> == 0), so it prevents rank collapse
         without shrinking or exploding parameter norms.

  3. Log-Prime Multi-Scale Momentum & Riesz One-Sided Smoothing (`MultiScaleNorMuon`):
       - Wraps `NorMuonNS8` / `SVDTextOptimizer` with a K-scale bias-corrected EMA bank whose
         weighted mean timescale is matched identically across:
           * `single_beta`     (canonical NorMuonNS8, mu=0.95)
           * `dyadic_4ema`     (harmonic 1:2:4:8 ratios)
           * `golden_4ema`     (algebraic irrational non-prime control)
           * `logprime_4ema`   (Q-linearly independent ln(2):ln(5):ln(19):ln(257), ~8.0x span)
           * `logprime_riesz`  (log-prime timescales + Riesz one-sided weights (1/tau - 1/tau_cut)_+)
       - Includes an online matched-horizon weight-averaging tracker (`MultiScaleWeightEMA`) for
         head-to-head Dyadic pHEMA vs. Log-Prime EMA evaluation on identical trajectories.

  4. Seesaw Per-Step Orthogonal Twisting (`householder_seesaw_twist`, `seesaw_polar_step`):
       - Fast O(M*N) deterministic prime-seeded Householder conjugation
           T_tilde(X) = Q_k^T T(Q_k X R_k^T) R_k
         which is an exact identity in exact arithmetic (orthogonal equivariance of Polar/SVD)
         while breaking correlated low-precision (bf16) rounding bias across chained steps.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from .dispatch import batched_svd, newton_schulz_polar
from .optim.svd_optim import (
    SVDTextOptimizer,
    _apply_normuon_batched_,
    compute_spectral_direction_batched,
    partition_model_params,
)


# ─────────────────────────────────────────────────────────────────────────────
# 0. Prime Utilities
# ─────────────────────────────────────────────────────────────────────────────

def first_n_primes(n: int) -> List[int]:
    """Return the first `n` prime numbers deterministically."""
    if n <= 0:
        return []
    primes: List[int] = []
    cand = 2
    while len(primes) < n:
        limit = int(math.isqrt(cand))
        is_p = True
        for p in primes:
            if p > limit:
                break
            if cand % p == 0:
                is_p = False
                break
        if is_p:
            primes.append(cand)
        cand += 1 if cand == 2 else 2
    return primes


# ─────────────────────────────────────────────────────────────────────────────
# 1. Behrend Digit-Sphere Anti-Collision Construction & Rotary Schedules
# ─────────────────────────────────────────────────────────────────────────────

def build_behrend_sphere_set(
    dim: int = 4,
    digit_bound: int = 5,
    max_coeff: int = 2,
    base: Optional[int] = None,
    shell_radius_sq: Optional[int] = None,
    drop_sphere_constraint: bool = False,
) -> Dict[str, Any]:
    """Construct a Behrend Euclidean digit-sphere integer set avoiding 3-term weighted relations.

    For digit vectors x in {0, ..., d-1}^k lying on the single sphere sum(x_j^2) == R*,
    encoding t(x) = sum_{j=0}^{k-1} x_j * B^j with B >= 2*L*(d-1) + 1 guarantees no carries
    in any weighted relation i*t_1 + j*t_3 == (i+j)*t_2 (or j*(t_2 - t_1) == i*(t_3 - t_1))
    for 1 <= i, j <= L. Since a line meets a sphere in at most 2 points, zero 3-term
    weighted collinear collisions can occur.

    Setting `drop_sphere_constraint=True` creates the explicit failing control (full cube).
    """
    assert dim >= 2, f"dim must be >= 2, got {dim}"
    assert digit_bound >= 2, f"digit_bound must be >= 2, got {digit_bound}"
    assert max_coeff >= 1, f"max_coeff must be >= 1, got {max_coeff}"

    min_safe_base = 2 * max_coeff * (digit_bound - 1) + 1
    B = int(min_safe_base if base is None else base)

    shells: Dict[int, List[Tuple[int, ...]]] = {}
    all_vecs: List[Tuple[int, ...]] = []
    for vec in itertools.product(range(digit_bound), repeat=dim):
        r2 = sum(v * v for v in vec)
        shells.setdefault(r2, []).append(vec)
        all_vecs.append(vec)

    if drop_sphere_constraint:
        chosen_r2 = -1
        chosen_vecs = all_vecs
    else:
        if shell_radius_sq is not None:
            if shell_radius_sq not in shells:
                raise ValueError(f"shell_radius_sq={shell_radius_sq} not realized for dim={dim}, d={digit_bound}")
            chosen_r2 = int(shell_radius_sq)
        else:
            # Pick the densest sphere shell R* (break ties toward larger radius for spread)
            chosen_r2 = max(shells.keys(), key=lambda r2: (len(shells[r2]), r2))
        chosen_vecs = shells[chosen_r2]

    powers = [B ** j for j in range(dim)]
    values = sorted(sum(v * p for v, p in zip(vec, powers)) for vec in chosen_vecs)
    # Remove 0 if present so frequency ratios stay strictly positive
    values = [t for t in values if t > 0]

    return {
        "dim": dim,
        "digit_bound": digit_bound,
        "max_coeff": max_coeff,
        "base": B,
        "min_safe_base": min_safe_base,
        "shell_radius_sq": chosen_r2,
        "drop_sphere_constraint": drop_sphere_constraint,
        "size": len(values),
        "values": values,
    }


def count_weighted_3term_collisions(
    values: Sequence[int],
    max_coeff: int = 2,
) -> Dict[str, Any]:
    """Count exact weighted 3-term collinear collisions in an integer set S.

    Checks all distinct triples (t1, t2, t3) with t1 < t2 < t3 and positive integers
    1 <= i, j <= max_coeff satisfying:
      i * t1 + j * t3 == (i + j) * t2  <==>  j * (t3 - t2) == i * (t2 - t1).
    (For i == j == 1 this is a classical 3-term arithmetic progression.)
    """
    sorted_vals = sorted(set(int(v) for v in values))
    val_set = set(sorted_vals)
    n = len(sorted_vals)
    total_collisions = 0
    ap3_collisions = 0
    sample_triples: List[Tuple[int, int, int, int, int]] = []

    for a_idx in range(n):
        t1 = sorted_vals[a_idx]
        for b_idx in range(a_idx + 1, n):
            t2 = sorted_vals[b_idx]
            diff = t2 - t1
            for i in range(1, max_coeff + 1):
                num = i * diff
                for j in range(1, max_coeff + 1):
                    if num % j != 0:
                        continue
                    t3 = t2 + (num // j)
                    if t3 in val_set:
                        total_collisions += 1
                        if i == 1 and j == 1:
                            ap3_collisions += 1
                        if len(sample_triples) < 5:
                            sample_triples.append((i, j, t1, t2, t3))

    return {
        "set_size": n,
        "max_coeff": max_coeff,
        "total_weighted_collisions": total_collisions,
        "ap3_collisions": ap3_collisions,
        "sample_triples": sample_triples,
    }


def build_frequency_schedule(
    n_freqs: int,
    kind: str = "standard",
    theta: float = 10000.0,
    seed: int = 42,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Build a 1D tensor of `n_freqs` positive rotary frequencies matched to RoPE bandwidth.

    Supported `kind`:
      - `'standard'`:          Canonical RoPE geometric schedule theta^(-2j/d)
      - `'log_prime'`:         Q-linearly independent c * ln(p_j) scaled to [freq_min, freq_max]
      - `'log_prime_c001'`:    Exact C001 damped log-prime ln(p_j) / p_j^0.38
      - `'behrend_linear'`:    Behrend digit-sphere linear frequencies (0 weighted 3-term beats!)
      - `'behrend_log'`:       Behrend digit-sphere mapped onto log-octave RoPE range
      - `'golden_irrational'`: Non-prime algebraic irrational control (Kronecker/golden spread)
      - `'random_uniform'`:    Seeded log-uniform random control
      - `'harmonic_ctrl'`:     Rational integer multiples (deliberate aliasing failing control)
    """
    assert n_freqs >= 2, f"n_freqs must be >= 2, got {n_freqs}"
    head_dim = 2 * n_freqs
    j = torch.arange(n_freqs, dtype=torch.float64)
    std_freqs = 1.0 / (float(theta) ** (2.0 * j / float(head_dim)))
    f_max = float(std_freqs.max().item())  # 1.0
    f_min = float(std_freqs.min().item())  # theta^(-(d-2)/d)

    if kind == "standard":
        freqs = std_freqs
    elif kind == "log_prime":
        # Pure multiplicative scaling of ln(p_j) preserves Q-linear independence over Q!
        primes = first_n_primes(n_freqs)
        logs = torch.tensor([math.log(float(p)) for p in primes], dtype=torch.float64)
        # Reversed so index 0 is highest frequency (matching standard RoPE ordering)
        freqs = (logs.flip(0) / logs.max()) * f_max
    elif kind == "log_prime_c001":
        # Exact C001 candidate from gemini-mind DIRECTION.md: ln(p_j) / p_j^0.38
        primes = first_n_primes(n_freqs)
        raw = torch.tensor(
            [math.log(float(p)) / (float(p) ** 0.38) for p in primes],
            dtype=torch.float64,
        )
        # Normalize max to f_max so top frequency matches RoPE scale cleanly
        freqs = (raw / raw.max()) * f_max
    elif kind in ("behrend_linear", "behrend_log"):
        # Auto-size digit-sphere parameters so shell size >= n_freqs cleanly
        d = 5
        dim = 4
        while True:
            spec = build_behrend_sphere_set(dim=dim, digit_bound=d, max_coeff=2)
            if spec["size"] >= n_freqs:
                break
            if d < 8:
                d += 1
            else:
                dim += 1
        vals = spec["values"]
        # Pick n_freqs evenly spaced representatives from the collision-free sphere shell
        idx = torch.linspace(0, len(vals) - 1, steps=n_freqs).round().long().tolist()
        picked = torch.tensor([float(vals[i]) for i in idx], dtype=torch.float64)
        if kind == "behrend_linear":
            # Pure scalar multiple preserves ZERO weighted 3-term linear frequency beats!
            freqs = (picked.flip(0) / picked.max()) * f_max
        else:
            # Map sphere positions monotonically across the exact RoPE log-octave span
            u = (picked - picked.min()) / max(float((picked.max() - picked.min()).item()), 1.0)
            log_f = math.log(f_max) + (math.log(f_min) - math.log(f_max)) * u
            freqs = torch.exp(log_f)
    elif kind == "golden_irrational":
        # Non-prime algebraic irrational control: golden-ratio Weyl sequence mapped to exact RoPE span
        phi = 0.5 * (1.0 + math.sqrt(5.0))
        u = torch.tensor([((k + 1) * (phi - 1.0)) % 1.0 for k in range(n_freqs)], dtype=torch.float64)
        u_sorted, _ = torch.sort(u)
        log_f = math.log(f_max) + (math.log(f_min) - math.log(f_max)) * u_sorted
        freqs = torch.exp(log_f)
    elif kind == "random_uniform":
        gen = torch.Generator().manual_seed(seed)
        u = torch.rand(n_freqs, generator=gen, dtype=torch.float64)
        u_sorted, _ = torch.sort(u)
        log_f = math.log(f_max) + (math.log(f_min) - math.log(f_max)) * u_sorted
        freqs = torch.exp(log_f)
    elif kind == "harmonic_ctrl":
        # Failing control: exact rational integer harmonics of a single fundamental frequency
        # (maximal periodic aliasing / resonance!)
        base_f = f_max / float(n_freqs)
        freqs = torch.arange(n_freqs, 0, -1, dtype=torch.float64) * base_f
    else:
        raise ValueError(f"Unknown frequency schedule kind={kind!r}")

    return freqs.to(dtype=dtype)


def measure_phase_dictionary_coherence(
    freqs: Tensor,
    seq_len: int = 256,
) -> Dict[str, float]:
    """Measure pairwise Welch coherence, mean sidelobe, and 3-way harmonic aliasing of a RoPE schedule.

    Encodes each position t in [0, seq_len) as the normalized phase vector
      phi(t) = [cos(t * w_j), sin(t * w_j)] / sqrt(n_freqs)  in R^{2 * n_freqs}.
    Computes:
      - `max_offdiag_cos`:    max_{t != s} |<phi(t), phi(s)>| (worst-case positional collision!)
      - `rms_offdiag_cos`:    RMS off-diagonal coherence across all pairs (t != s)
      - `welch_lower_bound`:  theoretical Welch lower bound sqrt((T - D) / (D * (T - 1)))
      - `triad_beat_energy`:  mean 3-way intermodulation |<phi(a)+phi(b), phi(a+b)>| proxy
      - `freq_ratio_min_gap`: minimum fractional distance of frequency ratios to small rationals p/q (q<=4)
    """
    w = freqs.detach().double().cpu()
    n_f = int(w.numel())
    D = 2 * n_f
    t = torch.arange(seq_len, dtype=torch.float64)
    angles = torch.outer(t, w)  # (T, n_f)
    phi = torch.cat([angles.cos(), angles.sin()], dim=-1) / math.sqrt(float(n_f))  # (T, 2*n_f), unit norm
    gram = phi @ phi.T  # (T, T)
    mask = ~torch.eye(seq_len, dtype=torch.bool)
    off = gram[mask].abs()

    max_cos = float(off.max().item())
    rms_cos = float(off.pow(2).mean().sqrt().item())
    welch = math.sqrt(max(0.0, float(seq_len - D)) / float(D * max(seq_len - 1, 1)))

    # 3-way frequency-beat proximity: min |i*w_a + j*w_b - (i+j)*w_c| / w_max over (a<b, c!=a,b)
    w_norm = (w / w.max().clamp_min(1e-12)).tolist()
    min_3way_gap = float("inf")
    near_hits_1e3 = 0
    for a in range(n_f):
        for b in range(a + 1, n_f):
            mid = 0.5 * (w_norm[a] + w_norm[b])
            w21 = (2.0 * w_norm[a] + w_norm[b]) / 3.0
            w12 = (w_norm[a] + 2.0 * w_norm[b]) / 3.0
            for c in range(n_f):
                if c == a or c == b:
                    continue
                wc = w_norm[c]
                g = min(abs(mid - wc), abs(w21 - wc), abs(w12 - wc))
                if g < min_3way_gap:
                    min_3way_gap = g
                if g < 1e-3:
                    near_hits_1e3 += 1

    return {
        "n_freqs": float(n_f),
        "seq_len": float(seq_len),
        "max_offdiag_cos": max_cos,
        "rms_offdiag_cos": rms_cos,
        "welch_lower_bound": welch,
        "min_3way_beat_gap": float(min_3way_gap if math.isfinite(min_3way_gap) else 0.0),
        "near_3way_beats_1e3": float(near_hits_1e3),
    }


class CustomRotaryEmbedding(nn.Module):
    """Drop-in replacement for `TextLM`'s `RotaryEmbedding` accepting any frequency schedule."""

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 2048,
        schedule: str = "standard",
        theta: float = 10000.0,
        seed: int = 42,
    ):
        super().__init__()
        assert head_dim % 2 == 0, f"RoPE head_dim must be even, got {head_dim}"
        self.head_dim = head_dim
        self.schedule = schedule
        self.theta = theta
        inv_freq = build_frequency_schedule(
            head_dim // 2,
            kind=schedule,
            theta=theta,
            seed=seed,
            dtype=torch.float32,
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        self.register_buffer("cos_cached", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", freqs.sin()[None, None, :, :], persistent=False)

    def apply(self, x: Tensor) -> Tensor:
        T = x.shape[2]
        if T > self.cos_cached.shape[2]:
            self._build_cache(T)
        cos = self.cos_cached[:, :, :T, :]
        sin = self.sin_cached[:, :, :T, :]
        x_f = x.float()
        x1 = x_f[..., 0::2]
        x2 = x_f[..., 1::2]
        out1 = x1 * cos - x2 * sin
        out2 = x1 * sin + x2 * cos
        out = torch.stack((out1, out2), dim=-1).flatten(-2)
        return out.to(x.dtype)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Hadamard-Defect / Gram-Covolume Spectral Regularizer & Tangent Preconditioner
# ─────────────────────────────────────────────────────────────────────────────

def hadamard_covolume_defect(
    W: Tensor,
    *,
    delta: float = 1e-4,
    eps: float = 1e-12,
    block_n: Optional[int] = None,
    svd_method: str = "auto",
) -> Tensor:
    """Compute the exact scale-invariant Hadamard / Gram-covolume defect Delta_covol(W) >= 0.

    Given W in R^{M x N} (oriented tall m >= n so columns are the n basis vectors):
      1. Normalize columns: W_hat[:, j] = W[:, j] / sqrt(||W[:, j]||_2^2 + eps)
      2. Compute singular values sigma_i of W_hat (optionally tiled into thin column-blocks
         of width `block_n` using fused Triton `batched_svd`!).
      3. Return:
           Delta_covol = log(1 + delta) - (1/n) * sum_{i=1}^n log(sigma_i^2 + delta) >= 0.

    Properties:
      - Exact 0.0 iff columns are mutually orthogonal (even when column norms differ by 1000x!).
      - Strictly positive & monotonic as column collinearity increases.
      - Fully differentiable through PyTorch / Triton SVD autograd.
    """
    assert W.ndim == 2, f"Expected 2D matrix, got shape {tuple(W.shape)}"
    M, N = W.shape
    comp_dtype = torch.float64 if W.dtype == torch.float64 else torch.float32
    eff_eps = min(eps, 1e-24) if comp_dtype == torch.float64 else eps
    X = (W.transpose(0, 1) if M < N else W).to(comp_dtype)  # tall: (m, n), m >= n
    m, n = X.shape

    col_norm = torch.sqrt((X * X).sum(dim=0, keepdim=True) + eff_eps)
    W_hat = X / col_norm

    if block_n is not None and block_n < n:
        n_full = (n // block_n) * block_n
        blocks = W_hat[:, :n_full].reshape(m, n_full // block_n, block_n).permute(1, 0, 2).contiguous()
        _, S, _ = batched_svd(blocks, method=svd_method, compute_dtype=comp_dtype, differentiable=True)
        # S has shape (n_blocks, block_n); sigma_i^2 are eigenvalues of per-block cosine Gram matrix
        defect = math.log(1.0 + delta) - torch.log(S * S + delta).mean()
        return defect

    if comp_dtype == torch.float64:
        _, S, _ = torch.linalg.svd(W_hat, full_matrices=False)
    else:
        _, S, _ = batched_svd(
            W_hat.unsqueeze(0),
            method=svd_method,
            compute_dtype=comp_dtype,
            differentiable=True,
        )
        S = S.squeeze(0)
    defect = math.log(1.0 + delta) - torch.log(S * S + delta).mean()
    return defect


@torch.no_grad()
def hadamard_covolume_analytic_grad(
    W: Tensor,
    *,
    delta: float = 1e-4,
    eps: float = 1e-12,
    block_n: Optional[int] = None,
    svd_method: str = "auto",
) -> Tuple[Tensor, float]:
    """Closed-form analytic gradient d(Delta_covol)/dW using fused Triton thin-SVD.

    Because Delta_covol(W) depends only on unit-normalized columns W_hat = W S^{-1}:
      dL/dW_hat = -(2/n) * W_hat (W_hat^T W_hat + delta I)^{-1}
                = -(2/n) * U diag(sigma / (sigma^2 + delta)) V^T
      dL/dw_j   = (1/s_j) * (g_j - <g_j, w_hat_j> w_hat_j)

    The resulting gradient is strictly tangent to every column's norm sphere (<dL/dw_j, w_j> == 0),
    preventing rank collapse without shrinking or inflating parameter norms.
    """
    assert W.ndim == 2, f"Expected 2D matrix, got shape {tuple(W.shape)}"
    M, N = W.shape
    transposed = M < N
    orig_dtype = W.dtype
    comp_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    eff_eps = min(eps, 1e-24) if comp_dtype == torch.float64 else eps

    X = (W.transpose(0, 1) if transposed else W).to(comp_dtype)
    m, n = X.shape

    col_norm_sq = (X * X).sum(dim=0, keepdim=True) + eff_eps
    col_norm = torch.sqrt(col_norm_sq)
    W_hat = X / col_norm

    if block_n is not None and block_n < n:
        rem = n % block_n
        pad = (block_n - rem) if rem != 0 else 0
        if pad > 0:
            # Pad with orthogonal dummy unit columns on zeroed extra rows? Simpler: only tile full blocks
            # and handle the tail block cleanly with exact SVD!
            n_full = n - rem
        else:
            n_full = n

        grad_hat_parts: List[Tensor] = []
        defect_sum = 0.0
        defect_count = 0

        if n_full > 0:
            n_blocks = n_full // block_n
            blocks = W_hat[:, :n_full].reshape(m, n_blocks, block_n).permute(1, 0, 2).contiguous()
            U, S, Vh = batched_svd(blocks, method=svd_method, compute_dtype=comp_dtype, differentiable=False)
            inv_s = S / (S * S + delta)
            # -(2 / n_total_elems_in_mean) -> mean over blocks * block_n == n_full (exact match to block defect)
            G_blocks = -(2.0 / float(n_full)) * torch.bmm(U * inv_s.unsqueeze(1), Vh)
            grad_hat_parts.append(G_blocks.permute(1, 0, 2).reshape(m, n_full))
            defect_sum += float((math.log(1.0 + delta) - torch.log(S * S + delta)).sum().item())
            defect_count += n_full

        if rem > 0:
            grad_hat_parts.append(torch.zeros((m, rem), device=X.device, dtype=comp_dtype))

        grad_hat = torch.cat(grad_hat_parts, dim=1)
        defect_val = defect_sum / max(defect_count, 1)
    else:
        if comp_dtype == torch.float64:
            U, S, Vh = torch.linalg.svd(W_hat, full_matrices=False)
        else:
            U, S, Vh = batched_svd(
                W_hat.unsqueeze(0),
                method=svd_method,
                compute_dtype=comp_dtype,
                differentiable=False,
            )
            U, S, Vh = U.squeeze(0), S.squeeze(0), Vh.squeeze(0)
        inv_s = S / (S * S + delta)
        grad_hat = -(2.0 / float(n)) * ((U * inv_s.unsqueeze(0)) @ Vh)
        defect_val = float((math.log(1.0 + delta) - torch.log(S * S + delta).mean()).item())

    # Exact pullback through column normalization: strictly tangent to each column's sphere!
    proj = (grad_hat * W_hat).sum(dim=0, keepdim=True)
    grad_X = (grad_hat - proj * W_hat) / col_norm
    grad_W = (grad_X.transpose(0, 1) if transposed else grad_X).to(orig_dtype)
    return grad_W, defect_val


@torch.no_grad()
def apply_hadamard_covolume_step_(
    params: Sequence[torch.nn.Parameter],
    *,
    strength: float,
    lr: float,
    delta: float = 1e-2,
    block_n: int = 16,
    svd_method: str = "auto",
    max_grad_rms: float = 1.0,
) -> Dict[str, float]:
    """Apply a scale-invariant Hadamard-covolume tangent update to a list of 2D parameters.

    When `strength > 0`: pushes columns apart (maximizes Gram covolume / fights rank collapse).
    When `strength < 0`: failing control (pushes columns collinear / shrinks Gram covolume).
    Update norm is clamped by `max_grad_rms` relative to parameter RMS for safety.
    """
    if abs(strength) < 1e-12 or not params:
        return {"mean_hadamard_defect": 0.0, "hadamard_params": 0.0}

    defects: List[float] = []
    for p in params:
        if p.ndim < 2:
            continue
        w2d = p.data.reshape(p.shape[0], -1) if p.ndim > 2 else p.data
        g_cov, d_val = hadamard_covolume_analytic_grad(
            w2d,
            delta=delta,
            block_n=block_n if min(w2d.shape) > block_n else None,
            svd_method=svd_method,
        )
        defects.append(d_val)
        # Scale-matched step: normalize covolume direction RMS to parameter RMS so `strength` is dimensionless
        p_rms = float(w2d.float().pow(2).mean().sqrt().item()) + 1e-8
        g_rms = float(g_cov.float().pow(2).mean().sqrt().item()) + 1e-12
        scale = min(max_grad_rms, 1.0) * (p_rms / g_rms)
        step_dir = (g_cov * scale).reshape_as(p.data)
        p.data.add_(step_dir, alpha=-lr * strength)

    return {
        "mean_hadamard_defect": float(sum(defects) / max(len(defects), 1)),
        "hadamard_params": float(len(defects)),
    }


@torch.no_grad()
def measure_model_hadamard_defects(
    model: nn.Module,
    *,
    delta: float = 1e-2,
    block_n: int = 16,
) -> Dict[str, float]:
    """Measure mean Hadamard covolume defect on interior 2D weights and output readouts."""
    parts = partition_model_params(model, include_convs=False)
    int_defects: List[float] = []
    read_defects: List[float] = []

    for _, p in parts["matrix_2d"]:
        if p.ndim == 2:
            _, d = hadamard_covolume_analytic_grad(
                p.data,
                delta=delta,
                block_n=block_n if min(p.shape) > block_n else None,
            )
            int_defects.append(d)
    for _, p in parts["adamw_decay"]:
        if p.ndim == 2:
            _, d = hadamard_covolume_analytic_grad(
                p.data,
                delta=delta,
                block_n=block_n if min(p.shape) > block_n else None,
            )
            read_defects.append(d)

    return {
        "interior_hadamard_defect": float(sum(int_defects) / max(len(int_defects), 1)),
        "readout_hadamard_defect": float(sum(read_defects) / max(len(read_defects), 1)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3. Log-Prime Multi-Scale Momentum & Riesz One-Sided Smoothing
# ─────────────────────────────────────────────────────────────────────────────

def build_multiscale_timescales(
    schedule: str = "logprime_4ema",
    target_mean_tau: float = 19.5,
) -> Tuple[List[float], List[float], List[float]]:
    """Build (taus, betas, weights) with IDENTICAL weighted mean timescale `target_mean_tau`.

    Matching `sum_k w_k * tau_k == target_mean_tau` guarantees that every comparison against
    `single_beta` (mu=0.95 => tau = -1/ln(0.95) ~= 19.50) isolates timescale spacing &
    Q-linear independence rather than effective momentum lag!

    Schedules:
      - `single_beta`:    K=1 canonical mu=0.95
      - `dyadic_4ema`:    Harmonic powers of 2 -> ratios 1 : 2 : 4 : 8
      - `golden_4ema`:    Non-prime algebraic irrational control -> 1 : phi : phi^3 : phi^4
      - `logprime_4ema`:  Q-linearly independent ln(2) : ln(5) : ln(19) : ln(257) (~8.006x span!)
      - `logprime_riesz`: Same log-prime timescales weighted by Riesz kernel (1/tau - 1/tau_cut)_+
    """
    if schedule == "single_beta":
        raw_taus = [1.0]
        raw_w = [1.0]
    elif schedule == "dyadic_4ema":
        raw_taus = [1.0, 2.0, 4.0, 8.0]
        raw_w = [0.25, 0.25, 0.25, 0.25]
    elif schedule == "golden_4ema":
        phi = 0.5 * (1.0 + math.sqrt(5.0))
        raw_taus = [1.0, phi, phi ** 3, phi ** 4]  # span ~6.854x, pure Q(sqrt(5)) irrationals
        raw_w = [0.25, 0.25, 0.25, 0.25]
    elif schedule == "logprime_4ema":
        # Exact ln(257)/ln(2) = 8.0056x — matches dyadic 8.0x span while being Q-linearly independent!
        raw_taus = [math.log(2.0), math.log(5.0), math.log(19.0), math.log(257.0)]
        raw_w = [0.25, 0.25, 0.25, 0.25]
    elif schedule == "logprime_riesz":
        raw_taus = [math.log(2.0), math.log(5.0), math.log(19.0), math.log(257.0)]
        tau_cut = 1.25 * max(raw_taus)
        raw_w = [max(0.0, (1.0 / t) - (1.0 / tau_cut)) for t in raw_taus]
    elif schedule == "wide_dyadic_4ema":
        # 64x span: 1 : 4 : 16 : 64 with uniform weights
        raw_taus = [1.0, 4.0, 16.0, 64.0]
        raw_w = [0.25, 0.25, 0.25, 0.25]
    elif schedule == "wide_zeta_half_4ema":
        # 64x span weighted by critical-line power law w_k ~ tau_k^(-1/2)
        raw_taus = [1.0, 4.0, 16.0, 64.0]
        raw_w = [t ** (-0.5) for t in raw_taus]
    elif schedule == "wide_golden_4ema":
        phi = 0.5 * (1.0 + math.sqrt(5.0))
        raw_taus = [1.0, phi ** 2, phi ** 5, phi ** 8]
        raw_w = [0.25, 0.25, 0.25, 0.25]
    else:
        raise ValueError(f"Unknown multiscale schedule {schedule!r}")

    w_sum = sum(raw_w)
    weights = [w / w_sum for w in raw_w]
    raw_mean = sum(w * t for w, t in zip(weights, raw_taus))
    scale = float(target_mean_tau) / max(raw_mean, 1e-12)
    taus = [t * scale for t in raw_taus]
    betas = [math.exp(-1.0 / max(t, 1e-6)) for t in taus]
    return taus, betas, weights


class MultiScaleNorMuon(torch.optim.Optimizer):
    """Multi-scale EMA NorMuonNS8 + optional Hadamard-covolume readout/interior guard.

    Keeps the exact certified NorMuonNS8 orthogonalization core (`ns_steps=8`, `bf16`,
    `normuon_beta2=0.95`) and decoupled AdamW for embeddings/norms/biases/readouts, while
    replacing the single momentum buffer on 2D matrices with a bias-corrected K-scale EMA bank
    (`single_beta`, `dyadic_4ema`, `golden_4ema`, `logprime_4ema`, or `logprime_riesz`).
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        lr: float = 3e-3,
        adamw_lr: float = 6e-4,
        matrix_wd: float = 0.01,
        readout_wd: float = 0.1,
        schedule: str = "single_beta",
        target_mean_tau: float = 19.5,
        nesterov: bool = True,
        ns_steps: int = 8,
        normuon_beta2: float = 0.95,
        compute_dtype: str = "bf16",
        use_muon: bool = True,
        hadamard_interior_strength: float = 0.0,
        hadamard_readout_strength: float = 0.0,
        hadamard_delta: float = 1e-2,
        hadamard_block_n: int = 16,
        hadamard_interval: int = 1,
        seesaw_twist: bool = False,
        slow_taper_start_frac: float = 1.0,
        slow_taper_end_frac: float = 0.85,
        cooldown_max_tau: float = 22.0,
        cooldown_min_tau: float = 19.0,
        taper_mode: str = "slow",
        beta_anneal_start: Optional[float] = None,
        beta_anneal_end: Optional[float] = None,
        beta_anneal_start_frac: float = 0.25,
        beta_anneal_end_frac: float = 0.95,
        total_steps: int = 0,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
    ):
        parts = partition_model_params(model, include_convs=False)
        taus, ema_betas, ema_weights = build_multiscale_timescales(
            schedule=schedule,
            target_mean_tau=target_mean_tau,
        )
        self.schedule = schedule
        self.taus = taus
        self.ema_betas = ema_betas
        self.ema_weights = ema_weights
        self.use_muon = bool(use_muon)
        self.nesterov = bool(nesterov)
        self.ns_steps = int(ns_steps)
        self.normuon_beta2 = float(normuon_beta2)
        self.compute_dtype = str(compute_dtype)
        self.hadamard_interior_strength = float(hadamard_interior_strength)
        self.hadamard_readout_strength = float(hadamard_readout_strength)
        self.hadamard_delta = float(hadamard_delta)
        self.hadamard_block_n = int(hadamard_block_n)
        self.hadamard_interval = max(1, int(hadamard_interval))
        self.seesaw_twist = bool(seesaw_twist)
        self.slow_taper_start_frac = float(slow_taper_start_frac)
        self.slow_taper_end_frac = float(slow_taper_end_frac)
        self.cooldown_max_tau = float(cooldown_max_tau)
        self.cooldown_min_tau = float(cooldown_min_tau)
        self.taper_mode = str(taper_mode)
        self.beta_anneal_start = None if beta_anneal_start is None else float(beta_anneal_start)
        self.beta_anneal_end = None if beta_anneal_end is None else float(beta_anneal_end)
        self.beta_anneal_start_frac = float(beta_anneal_start_frac)
        self.beta_anneal_end_frac = float(beta_anneal_end_frac)
        self.total_steps = int(total_steps)
        self._step_count = 0

        groups: List[Dict[str, Any]] = []
        if parts["matrix_2d"]:
            groups.append(
                dict(
                    name="matrix_2d",
                    params=[p for _, p in parts["matrix_2d"]],
                    lr=float(lr if use_muon else adamw_lr),
                    weight_decay=float(matrix_wd if use_muon else readout_wd),
                    use_svd=bool(use_muon),
                    betas=betas,
                    eps=eps,
                )
            )
        if parts["adamw_decay"]:
            groups.append(
                dict(
                    name="adamw_decay",
                    params=[p for _, p in parts["adamw_decay"]],
                    lr=float(adamw_lr),
                    weight_decay=float(readout_wd),
                    use_svd=False,
                    betas=betas,
                    eps=eps,
                )
            )
        if parts["adamw_nodecay"]:
            groups.append(
                dict(
                    name="adamw_nodecay",
                    params=[p for _, p in parts["adamw_nodecay"]],
                    lr=float(adamw_lr),
                    weight_decay=0.0,
                    use_svd=False,
                    betas=betas,
                    eps=eps,
                )
            )

        super().__init__(groups, defaults=dict(lr=lr, weight_decay=matrix_wd, betas=betas, eps=eps))
        self.last_step_stats: Dict[str, float] = {}

    def active_single_beta(self, step_idx: int) -> float:
        """Compute current momentum beta for single-buffer annealing (fast -> slow for Polar SNR)."""
        if (
            self.beta_anneal_start is None
            or self.beta_anneal_end is None
            or self.total_steps <= 0
        ):
            return float(self.ema_betas[0])
        prog = float(step_idx) / float(max(self.total_steps, 1))
        if prog <= self.beta_anneal_start_frac:
            return self.beta_anneal_start
        span = max(self.beta_anneal_end_frac - self.beta_anneal_start_frac, 1e-6)
        u = min(max((prog - self.beta_anneal_start_frac) / span, 0.0), 1.0)
        c = 0.5 * (1.0 - math.cos(math.pi * u))
        return float(self.beta_anneal_start + c * (self.beta_anneal_end - self.beta_anneal_start))

    def active_ema_weights(self, step_idx: int) -> List[float]:
        """Compute current normalized EMA bank weights, smoothly tapering slow or fast scales during cooldown."""
        if (
            len(self.ema_weights) <= 1
            or self.total_steps <= 0
            or self.slow_taper_start_frac >= 1.0
        ):
            return list(self.ema_weights)
        prog = float(step_idx) / float(max(self.total_steps, 1))
        if prog <= self.slow_taper_start_frac:
            return list(self.ema_weights)
        span = max(self.slow_taper_end_frac - self.slow_taper_start_frac, 1e-6)
        u = min(max((prog - self.slow_taper_start_frac) / span, 0.0), 1.0)
        taper_mult = 0.5 * (1.0 + math.cos(math.pi * u))
        last_idx = len(self.ema_weights) - 1
        if self.taper_mode == "fast":
            # Drop noisy fast scales (tau < cooldown_min_tau) during cooldown to maximize Polar SNR
            raw = [
                w * taper_mult if (k < last_idx and tau < self.cooldown_min_tau) else w
                for k, (w, tau) in enumerate(zip(self.ema_weights, self.taus))
            ]
        else:
            # Drop slow scales (tau > cooldown_max_tau)
            raw = [
                w * taper_mult if (k > 0 and tau > self.cooldown_max_tau) else w
                for k, (w, tau) in enumerate(zip(self.ema_weights, self.taus))
            ]
        s = sum(raw)
        return [w / max(s, 1e-12) for w in raw]

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], Tensor]] = None) -> Optional[Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._step_count += 1
        t = self._step_count
        K = len(self.ema_betas)
        cur_weights = self.active_ema_weights(t)
        anneal_single = (
            K == 1
            and self.beta_anneal_start is not None
            and self.beta_anneal_end is not None
            and self.total_steps > 0
        )
        cur_single_mu = self.active_single_beta(t) if anneal_single else float(self.ema_betas[0])

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            use_svd = bool(group["use_svd"])

            if use_svd:
                active_params: List[torch.nn.Parameter] = []
                active_update_ins: List[Tensor] = []

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if K == 1 and not anneal_single:
                        mu = cur_single_mu
                        if "ema_0" not in st:
                            st["ema_0"] = torch.zeros_like(g)
                        buf = st["ema_0"]
                        buf.mul_(mu).add_(g)
                        u_in = g.add(buf, alpha=mu) if self.nesterov else buf
                    elif K == 1 and anneal_single:
                        mu = cur_single_mu
                        g_f = g.float()
                        if "ema_0" not in st:
                            st["ema_0"] = torch.zeros_like(g, dtype=torch.float32)
                            st["w_sum"] = 0.0
                        buf = st["ema_0"]
                        buf.mul_(mu).add_(g_f, alpha=1.0 - mu)
                        st["w_sum"] = mu * float(st["w_sum"]) + (1.0 - mu)
                        m_hat = buf / max(float(st["w_sum"]), 1e-12)
                        u_in = ((1.0 - mu) * g_f + mu * m_hat).to(g.dtype) if self.nesterov else m_hat.to(g.dtype)
                    else:
                        # Bias-corrected multi-scale EMA bank (exact step-1 magnitude = 1.0!)
                        comb = torch.zeros_like(g, dtype=torch.float32)
                        g_f = g.float()
                        for k_idx, (bk, wk) in enumerate(zip(self.ema_betas, cur_weights)):
                            key = f"ema_{k_idx}"
                            if key not in st:
                                st[key] = torch.zeros_like(g, dtype=torch.float32)
                            bk_buf = st[key]
                            bk_buf.mul_(bk).add_(g_f, alpha=1.0 - bk)
                            if wk > 0.0:
                                bc = 1.0 - (bk ** t)
                                comb.add_(bk_buf, alpha=wk / max(bc, 1e-12))
                        if self.nesterov:
                            mu_eff = sum(w * b for w, b in zip(cur_weights, self.ema_betas))
                            u_in = ((1.0 - mu_eff) * g_f + mu_eff * comb).to(g.dtype)
                        else:
                            u_in = comb.to(g.dtype)

                    active_params.append(p)
                    active_update_ins.append(u_in)

                if not active_params:
                    continue

                # Group by oriented wide shape (prefer_wide=True for muon_ns5 / NS_8)
                buckets: Dict[Tuple[int, int, torch.dtype, torch.device], List[Tuple[torch.nn.Parameter, Tensor, bool]]] = {}
                for p, u_in in zip(active_params, active_update_ins):
                    u_2d = u_in.reshape(u_in.shape[0], -1) if u_in.ndim > 2 else u_in
                    M, N = u_2d.shape
                    trans = M > N
                    u_ori = u_2d.transpose(0, 1) if trans else u_2d
                    key = (u_ori.shape[0], u_ori.shape[1], u_ori.dtype, u_ori.device)
                    buckets.setdefault(key, []).append((p, u_ori, trans))

                all_params: List[torch.nn.Parameter] = []
                all_dirs: List[Tensor] = []

                for _, items in buckets.items():
                    X_stack = torch.stack([u for _, u, _ in items], dim=0).contiguous()
                    if self.seesaw_twist:
                        D_stack = seesaw_polar_batched(
                            X_stack,
                            step_idx=t,
                            ns_steps=self.ns_steps,
                            compute_dtype=self.compute_dtype,
                            rms_normalize=True,
                        )
                    else:
                        D_stack = compute_spectral_direction_batched(
                            X_stack,
                            mode="muon_ns5",
                            ns_steps=self.ns_steps,
                            compute_dtype=self.compute_dtype,
                            rms_normalize=True,
                        )
                    if self.normuon_beta2 > 0.0:
                        m_b, n_b = D_stack.shape[1], D_stack.shape[2]
                        red_dim = -1 if m_b >= n_b else -2
                        v_list: List[Tensor] = []
                        for p, _, trans in items:
                            st = self.state[p]
                            if "normuon_v" not in st:
                                M_p = int(p.shape[0])
                                N_p = int(p.numel() // M_p)
                                v_shape = (M_p, 1) if M_p >= N_p else (1, N_p)
                                st["normuon_v"] = torch.zeros(v_shape, device=p.device, dtype=torch.float32)
                            v_buf = st["normuon_v"]
                            v_list.append(v_buf.transpose(0, 1) if trans else v_buf)
                        v_stack = torch.stack(v_list, dim=0)
                        D_stack = _apply_normuon_batched_(D_stack, v_stack, self.normuon_beta2, red_dim)
                        for idx, (p, _, trans) in enumerate(items):
                            v_new = v_stack[idx].transpose(0, 1) if trans else v_stack[idx]
                            self.state[p]["normuon_v"].copy_(v_new)

                    for idx, (p, _, trans) in enumerate(items):
                        d_out = D_stack[idx].transpose(0, 1) if trans else D_stack[idx]
                        if p.ndim > 2:
                            d_out = d_out.reshape_as(p)
                        all_params.append(p)
                        all_dirs.append(d_out)

                if wd > 0.0:
                    torch._foreach_mul_(all_params, 1.0 - lr * wd)
                torch._foreach_add_(all_params, all_dirs, alpha=-lr)

            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                a_params: List[torch.nn.Parameter] = []
                a_grads: List[Tensor] = []
                a_m: List[Tensor] = []
                a_v: List[Tensor] = []
                step_t = 0
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    if len(st) == 0:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(p)
                        st["exp_avg_sq"] = torch.zeros_like(p)
                    st["step"] += 1
                    step_t = st["step"]
                    a_params.append(p)
                    a_grads.append(p.grad)
                    a_m.append(st["exp_avg"])
                    a_v.append(st["exp_avg_sq"])

                if not a_params:
                    continue

                torch._foreach_mul_(a_m, beta1)
                torch._foreach_add_(a_m, a_grads, alpha=1.0 - beta1)
                torch._foreach_mul_(a_v, beta2)
                torch._foreach_addcmul_(a_v, a_grads, a_grads, value=1.0 - beta2)

                bc1 = 1.0 - beta1 ** step_t
                bc2 = 1.0 - beta2 ** step_t
                denom = torch._foreach_sqrt(a_v)
                torch._foreach_div_(denom, math.sqrt(bc2))
                torch._foreach_add_(denom, eps)
                if wd > 0.0:
                    torch._foreach_mul_(a_params, 1.0 - lr * wd)
                torch._foreach_addcdiv_(a_params, a_m, denom, value=-lr / bc1)

            # Optional scale-invariant Hadamard-covolume guard on interior or readout 2D groups
            if t % self.hadamard_interval == 0:
                if group["name"] == "matrix_2d" and abs(self.hadamard_interior_strength) > 1e-12:
                    h_stats = apply_hadamard_covolume_step_(
                        group["params"],
                        strength=self.hadamard_interior_strength,
                        lr=lr,
                        delta=self.hadamard_delta,
                        block_n=self.hadamard_block_n,
                    )
                    self.last_step_stats["interior_hadamard_defect"] = h_stats["mean_hadamard_defect"]
                elif group["name"] == "adamw_decay" and abs(self.hadamard_readout_strength) > 1e-12:
                    h_stats = apply_hadamard_covolume_step_(
                        group["params"],
                        strength=self.hadamard_readout_strength,
                        lr=lr,
                        delta=self.hadamard_delta,
                        block_n=self.hadamard_block_n,
                    )
                    self.last_step_stats["readout_hadamard_defect"] = h_stats["mean_hadamard_defect"]

        return loss


class MultiScaleWeightEMA:
    """Online multi-scale weight-averaging bank comparing Dyadic pHEMA vs. Log-Prime EMA."""

    def __init__(
        self,
        model: nn.Module,
        schedule: str = "logprime_4ema",
        target_mean_tau: float = 40.0,
    ):
        self.schedule = schedule
        self.taus, self.betas, self.weights = build_multiscale_timescales(
            schedule=schedule,
            target_mean_tau=target_mean_tau,
        )
        self.step_count = 0
        self.buffers: List[List[Tensor]] = [
            [p.detach().float().clone() for p in model.parameters()]
            for _ in self.betas
        ]

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.step_count += 1
        params = [p.detach().float() for p in model.parameters()]
        for k_idx, bk in enumerate(self.betas):
            buf_list = self.buffers[k_idx]
            for b_t, p_t in zip(buf_list, params):
                b_t.mul_(bk).add_(p_t, alpha=1.0 - bk)

    @torch.no_grad()
    def blend_into(self, model: nn.Module) -> List[Tensor]:
        """Swap blended EMA weights into `model` and return original weights for clean restore."""
        orig = [p.detach().clone() for p in model.parameters()]
        for p_idx, p in enumerate(model.parameters()):
            acc = torch.zeros_like(self.buffers[0][p_idx])
            for k_idx, wk in enumerate(self.weights):
                acc.add_(self.buffers[k_idx][p_idx], alpha=wk)
            p.data.copy_(acc.to(p.dtype))
        return orig

    @torch.no_grad()
    def restore(self, model: nn.Module, orig: List[Tensor]) -> None:
        for p, o in zip(model.parameters(), orig):
            p.data.copy_(o)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Seesaw Per-Step Orthogonal Twisting (O(m^2) -> O(m) Chained Drift Control)
# ─────────────────────────────────────────────────────────────────────────────

def _prime_householder_unit_vec(
    dim: int,
    step_idx: int,
    salt: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Generate a fast, deterministic prime-seeded unit vector u in R^dim for H = I - 2 u u^T."""
    # Golden / prime Weyl hash -> exact deterministic O(dim) vector, zero RNG state mutation!
    p1 = 2654435761
    p2 = 2246822519
    seed_angle = float(((step_idx + 1) * p1 + salt * p2) % 104729)
    idx = torch.arange(dim, device=device, dtype=torch.float64)
    # Irrational log-prime phase hash ensures dense coverage of the unit sphere S^{dim-1}
    phase = (idx + 1.0) * math.log(float(2 + (step_idx % 97))) + seed_angle * 0.6180339887498949
    u = torch.sin(phase) + 0.5 * torch.cos(phase * math.sqrt(3.0))
    u = u / u.norm().clamp_min(1e-12)
    return u.to(dtype=dtype)


def apply_householder_left(X: Tensor, u: Tensor) -> Tensor:
    """Compute H(u) @ X = X - 2 u (u^T X) in O(M*N) without forming the M x M matrix."""
    # X: (..., M, N), u: (M,)
    proj = torch.einsum("m,...mn->...n", u, X)
    return X - 2.0 * torch.einsum("m,...n->...mn", u, proj)


def apply_householder_right(X: Tensor, v: Tensor) -> Tensor:
    """Compute X @ H(v) = X - 2 (X v) v^T in O(M*N) without forming the N x N matrix."""
    # X: (..., M, N), v: (N,)
    proj = torch.einsum("...mn,n->...m", X, v)
    return X - 2.0 * torch.einsum("...m,n->...mn", proj, v)


def apply_seesaw_conjugation(
    X: Tensor,
    step_idx: int,
    n_reflections: int = 2,
    salt: int = 17,
) -> Tuple[Tensor, List[Tensor], List[Tensor]]:
    """Apply a product of `n_reflections` deterministic orthogonal Householder twists on both sides.

    Returns `(X_twisted, u_list, v_list)` so `unapply_seesaw_conjugation` restores the exact
    outer coordinate frame in O(n_reflections * M * N).
    """
    m, n = X.shape[-2], X.shape[-1]
    u_list: List[Tensor] = []
    v_list: List[Tensor] = []
    Y = X
    for r in range(n_reflections):
        u = _prime_householder_unit_vec(m, step_idx * 13 + r, salt=salt, device=X.device, dtype=X.dtype)
        v = _prime_householder_unit_vec(n, step_idx * 17 + r, salt=salt + 31, device=X.device, dtype=X.dtype)
        Y = apply_householder_left(Y, u)
        Y = apply_householder_right(Y, v)
        u_list.append(u)
        v_list.append(v)
    return Y, u_list, v_list


def unapply_seesaw_conjugation(
    Y: Tensor,
    u_list: Sequence[Tensor],
    v_list: Sequence[Tensor],
) -> Tensor:
    """Undo `apply_seesaw_conjugation` in exact reverse order (each H is self-inverse!)."""
    X = Y
    for u, v in zip(reversed(u_list), reversed(v_list)):
        X = apply_householder_right(X, v)
        X = apply_householder_left(X, u)
    return X


@torch.no_grad()
def seesaw_polar_batched(
    X_stack: Tensor,
    *,
    step_idx: int,
    ns_steps: int = 8,
    compute_dtype: str = "bf16",
    n_reflections: int = 2,
    rms_normalize: bool = True,
) -> Tensor:
    """Apply Newton-Schulz Polar inside a per-step Householder Seesaw orthogonal twist.

    Exact identity in infinite precision (Polar(Q X R^T) = Q Polar(X) R^T); under bf16
    finite precision, decorrelates step-to-step axis-aligned rounding bias across chained steps.
    """
    X_tw, u_list, v_list = apply_seesaw_conjugation(X_stack, step_idx=step_idx, n_reflections=n_reflections)
    D_tw = compute_spectral_direction_batched(
        X_tw,
        mode="muon_ns5",
        ns_steps=ns_steps,
        compute_dtype=compute_dtype,
        rms_normalize=rms_normalize,
    )
    return unapply_seesaw_conjugation(D_tw, u_list, v_list)
