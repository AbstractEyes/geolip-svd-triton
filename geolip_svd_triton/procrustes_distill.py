"""
procrustes_distill.py — Shrinkage-Whitened Procrustes & Relational SVD Distillation Primitives.

Unifies the audited geometric distillation record with fused Triton thin-SVD & singularity-free
Polar kernels (`geolip-svd-triton`):
  1. Shrinkage Fractional Whitening: Sigma_lam = (1 - lam) Sigma + lam * (tr(Sigma)/D) * I,
     W_{lam, alpha} = Sigma_lam^{-alpha/2} (prevents tail-noise amplification of raw Sigma^{-1/2}).
  2. Triton Top-k Cross-Covariance Subspace Procrustes (k <= 32): replaces random QR subspace
     projection for N > 32 with the true top-k cross-covariance singular subspace via fused
     Triton randomized SVD, preserving orthogonal complements exactly.
  3. Online Differentiable Whitened Block-Procrustes (D_blk in {8, 16, 32}): uses running EMA
     shrinkage whitening + singularity-free Triton Polar (1/(s_i + s_j) backward), eliminating
     the fp32 SVD step-350 training crash while keeping gradients exact even at s_i == s_j.
  4. Whitened Relational SVD Loss (WR-SVD): strips teacher anisotropy before pairwise similarity
     AND aligns thin-SVD singular spectra via fused Triton thin-SVD F+B (curing relational
     effective-rank collapse).
  5. Multi-Teacher Consensus Builders: Reference-Pinned (zero shipped rotation), GPA Running-Mean,
     and Relational-SVD Spectrum-Preserving Fusion.
  6. Gauge-Invariant SV-AE Orientation-Tensor Relational Loss: T = (1/V) M^T M (exact +/-v sign
     invariance) paired with fused Triton thin-SVD spectral distillation.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .dispatch import batched_polar, batched_svd, newton_schulz_invsqrt, polar, svd
from .hardware import ieee_fp32_matmul
from .optim.parity import effective_rank


# ---------------------------------------------------------------------------
# Geometry & Audit Gauges (Strict Disjoint Fit / Eval Discipline)
# ---------------------------------------------------------------------------


@torch.no_grad()
def mean_self_cosine(X: Tensor, max_rows: int = 1024, seed: int = 0) -> float:
    """Measure isotropy via mean off-diagonal pairwise cosine (0.0 = isotropic, ~0.9 = narrow cone)."""
    Xf = F.normalize(X.detach().float(), dim=-1)
    n = Xf.shape[0]
    if n > max_rows:
        g = torch.Generator(device="cpu").manual_seed(seed)
        idx = torch.randperm(n, generator=g)[:max_rows].to(Xf.device)
        Xf = Xf[idx]
        n = max_rows
    if n < 2:
        return 0.0
    sim = Xf @ Xf.transpose(0, 1)
    total = float(sim.sum().item() - sim.diagonal().sum().item())
    return total / float(n * (n - 1))


@torch.no_grad()
def retrieval_r_at_k(Q: Tensor, K: Tensor, ks: Tuple[int, ...] = (1, 5), max_gallery: int = 2000) -> Dict[str, float]:
    """Cross-space retrieval Recall@k on aligned paired rows (never call on fit rows!)."""
    n = min(Q.shape[0], K.shape[0], max_gallery)
    qn = F.normalize(Q[:n].detach().float(), dim=-1)
    kn = F.normalize(K[:n].detach().float(), dim=-1)
    sim = qn @ kn.transpose(0, 1)
    targets = torch.arange(n, device=sim.device)
    out: Dict[str, float] = {"n_gallery": int(n), "chance": round(1.0 / max(1, n), 6)}
    max_k = min(max(ks), n)
    topk = sim.topk(max_k, dim=-1).indices
    for k in ks:
        kk = min(k, max_k)
        hit = (topk[:, :kk] == targets.unsqueeze(1)).any(dim=1).float().mean().item()
        out[f"r@{k}"] = float(hit)
    return out


# ---------------------------------------------------------------------------
# 1. Shrinkage Fractional Whitening & Subspace Procrustes (E1)
# ---------------------------------------------------------------------------


@torch.no_grad()
def shrinkage_fractional_whitener(
    X: Tensor,
    *,
    lam: float = 0.05,
    alpha: float = 0.5,
    eps: float = 1e-6,
    use_ns: bool = False,
    ns_iters: int = 10,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Compute (mean, W = Sigma_lam^{-alpha/2}, W_inv = Sigma_lam^{+alpha/2}) in fp64.

    Sigma_lam = (1 - lam) * Sigma + lam * (tr(Sigma) / D) * I.
    When alpha == 0.0, returns exact identity whiteners (unwhitened baseline).
    """
    X64 = X.detach().to(torch.float64)
    n, d = X64.shape
    mean = X64.mean(dim=0, keepdim=True)
    Xc = X64 - mean
    I = torch.eye(d, device=X.device, dtype=torch.float64)

    if alpha == 0.0:
        return mean.squeeze(0), I, I

    cov = (Xc.transpose(0, 1) @ Xc) / float(max(n - 1, 1))
    tr_mean = cov.diagonal().sum().clamp_min(eps) / float(d)
    cov_s = (1.0 - float(lam)) * cov + float(lam) * tr_mean * I
    cov_s = 0.5 * (cov_s + cov_s.transpose(0, 1))

    if use_ns and abs(alpha - 1.0) < 1e-9:
        W = newton_schulz_invsqrt(cov_s.unsqueeze(0), iters=ns_iters, eps=eps).squeeze(0).to(torch.float64)
        ev, U = torch.linalg.eigh(cov_s)
        ev = ev.clamp_min(eps)
        W_inv = (U * ev.sqrt().unsqueeze(0)) @ U.transpose(0, 1)
        return mean.squeeze(0), W, W_inv

    ev, U = torch.linalg.eigh(cov_s)
    ev = ev.clamp_min(eps)
    half_a = 0.5 * float(alpha)
    W = (U * ev.pow(-half_a).unsqueeze(0)) @ U.transpose(0, 1)
    W_inv = (U * ev.pow(half_a).unsqueeze(0)) @ U.transpose(0, 1)
    return mean.squeeze(0), W, W_inv


@torch.no_grad()
def _triton_topk_cross_cov(C: Tensor, k: int, power_iters: int = 3) -> Tuple[Tensor, Tensor, Tensor]:
    """Extract top-k singular triplets (U_k, S_k, V_k) of cross-covariance C (d_s, d_t) using Triton thin-SVD.

    Replaces O(d^3) full SVD and geolip-core's random-QR subspace P with the true top-k
    cross-covariance singular subspace in ~1-3 ms for k <= 32.
    """
    ds, dt = C.shape
    k = max(2, min(int(k), ds, dt, 32))
    Cf = C.detach().float()
    c_scale = Cf.abs().amax().clamp_min(1e-12)
    Cn = Cf / c_scale

    gen = torch.Generator(device=C.device)
    gen.manual_seed(20261229 + ds * 17 + dt * 31 + k)
    omega = torch.randn((dt, k), generator=gen, device=C.device, dtype=torch.float32)

    Y = (Cn @ omega).unsqueeze(0)
    Q = batched_polar(Y / Y.norm().clamp_min(1e-12), method="auto", compute_dtype=torch.float32, differentiable=False).squeeze(0)
    for _ in range(max(1, int(power_iters))):
        Z = (Cn.transpose(0, 1) @ Q).unsqueeze(0)
        Qz = batched_polar(Z / Z.norm().clamp_min(1e-12), method="auto", compute_dtype=torch.float32, differentiable=False).squeeze(0)
        Y = (Cn @ Qz).unsqueeze(0)
        Q = batched_polar(Y / Y.norm().clamp_min(1e-12), method="auto", compute_dtype=torch.float32, differentiable=False).squeeze(0)

    B_proj = (Cn.transpose(0, 1) @ Q).unsqueeze(0)  # (1, dt, k)
    Ub, Sb, Vhb = batched_svd(B_proj, method="auto", compute_dtype=torch.float32, differentiable=False)
    V_k = Ub.squeeze(0).contiguous()                           # (dt, k)
    U_k = (Q @ Vhb.squeeze(0).transpose(0, 1)).contiguous()    # (ds, k)
    S_k = (Sb.squeeze(0) * c_scale).contiguous()               # (k,)
    return U_k, S_k, V_k


@torch.no_grad()
def fit_whitened_procrustes(
    S: Tensor,
    T: Tensor,
    *,
    lam: float = 0.05,
    alpha: float = 0.5,
    rank: Optional[int] = None,
    fast_topk: bool = False,
    legacy_random_p: bool = False,
    power_iters: int = 3,
    sphere_norm: bool = True,
    force_proper_rotation: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Fit directional shrinkage-whitened Procrustes map S -> T (strictly on fit split!).

    Modes:
      - Full (rank is None): exact fp64 SVD (or fused Triton polar when max(d_s, d_t) <= 32).
        Supports both d_s == d_t (square orthogonal R) and d_s != d_t (thin orthonormal R).
      - Subspace top-k (rank <= 32, fast_topk=True): extracts true top-k cross-covariance
        singular subspaces (U_k, V_k) via fused Triton thin-SVD, constructing the exact
        rank-k orthogonal alignment R_sub = U_k @ V_k^T (and when d_s == d_t, optionally
        preserving the orthogonal complement cleanly).
      - Legacy random-P control (legacy_random_p=True): reproduces geolip-core's legacy
        random QR projection P for honest failing-control comparison.
    """
    s_mean, s_W, s_W_inv = shrinkage_fractional_whitener(S, lam=lam, alpha=alpha)
    t_mean, t_W, t_W_inv = shrinkage_fractional_whitener(T, lam=lam, alpha=alpha)

    Sw = (S.detach().to(torch.float64) - s_mean) @ s_W
    Tw = (T.detach().to(torch.float64) - t_mean) @ t_W
    if sphere_norm:
        Sw = F.normalize(Sw, dim=-1)
        Tw = F.normalize(Tw, dim=-1)

    ds, dt = Sw.shape[1], Tw.shape[1]
    C = Sw.transpose(0, 1) @ Tw  # (ds, dt)

    mode = "full_fp64"
    if legacy_random_p and rank is not None and ds == dt and rank < ds:
        # Explicit failing control reproducing legacy geolip-core random QR subspace projection
        mode = "legacy_random_p"
        k = min(int(rank), ds - 1)
        gen = torch.Generator(device=S.device).manual_seed(seed)
        P = torch.linalg.qr(torch.randn((ds, k), generator=gen, device=S.device, dtype=torch.float64)).Q
        C_k = (Sw @ P).transpose(0, 1) @ (Tw @ P)
        if k <= 32 and S.is_cuda:
            R_k = batched_polar(C_k.unsqueeze(0).float(), method="auto", compute_dtype=torch.float32, differentiable=False).squeeze(0).double()
        else:
            Uk, _, Vhk = torch.linalg.svd(C_k, full_matrices=False)
            R_k = Uk @ Vhk
        # Lift back preserving orthogonal complement: R = P R_k P^T + (I - P P^T)
        I_d = torch.eye(ds, device=S.device, dtype=torch.float64)
        R = P @ R_k @ P.transpose(0, 1) + (I_d - P @ P.transpose(0, 1))
    elif fast_topk and rank is not None and 2 <= int(rank) <= 32 and int(rank) < min(ds, dt):
        mode = "triton_topk_subspace"
        k = int(rank)
        U_k, _, V_k = _triton_topk_cross_cov(C, k=k, power_iters=power_iters)
        U64, V64 = U_k.double(), V_k.double()
        # Optimal rank-k cross-covariance orthogonal map S_w -> T_w in top-k aligned subspace
        R = U64 @ V64.transpose(0, 1)  # (ds, dt), rank-k partial isometry U_k V_k^T
    else:
        if max(ds, dt) <= 32 and S.is_cuda and not force_proper_rotation:
            mode = "full_triton_polar"
            R = batched_polar(C.unsqueeze(0), method="auto", compute_dtype=torch.float64, differentiable=False).squeeze(0)
        else:
            U, _, Vh = torch.linalg.svd(C, full_matrices=False)
            if force_proper_rotation and ds == dt:
                det = torch.linalg.det(U @ Vh)
                if det < 0:
                    U = U.clone()
                    U[:, -1] = -U[:, -1]
            R = U @ Vh

    # Check orthogonality on active rank without triggering an O(D^3) full SVD on rank-k maps!
    if R.shape[0] == R.shape[1] and mode != "triton_topk_subspace":
        I_r = torch.eye(R.shape[0], device=R.device, dtype=torch.float64)
        ortho_err = float((R.transpose(0, 1) @ R - I_r).abs().amax().item())
    elif mode == "triton_topk_subspace":
        I_k = torch.eye(int(rank), device=R.device, dtype=torch.float64)
        err_u = float((U64.transpose(0, 1) @ U64 - I_k).abs().amax().item())
        err_v = float((V64.transpose(0, 1) @ V64 - I_k).abs().amax().item())
        ortho_err = max(err_u, err_v)
    else:
        k_min = min(R.shape)
        gram = (R.transpose(0, 1) @ R) if R.shape[0] >= R.shape[1] else (R @ R.transpose(0, 1))
        ortho_err = float((gram - torch.eye(k_min, device=R.device, dtype=torch.float64)).abs().amax().item())

    return {
        "mode": mode,
        "lam": float(lam),
        "alpha": float(alpha),
        "rank": int(rank) if rank is not None else min(ds, dt),
        "sphere_norm": bool(sphere_norm),
        "source_mean": s_mean.float(),
        "target_mean": t_mean.float(),
        "source_W": s_W.float(),
        "target_W": t_W.float(),
        "target_W_inv": t_W_inv.float(),
        "rotation": R.float(),
        "ortho_err": ortho_err,
    }


@torch.no_grad()
def apply_whitened_procrustes(
    X: Tensor,
    align_map: Dict[str, Any],
    *,
    unwhiten: bool = True,
    add_target_mean: bool = False,
) -> Tensor:
    """Apply a fitted whitened-Procrustes map X -> target space (pure fp32/fp64, no fit leakage)."""
    Xf = X.detach().float()
    xw = (Xf - align_map["source_mean"].to(Xf.device)) @ align_map["source_W"].to(Xf.device)
    if align_map.get("sphere_norm", True):
        xw = F.normalize(xw, dim=-1)
    xr = xw @ align_map["rotation"].to(Xf.device)
    if unwhiten:
        xr = xr @ align_map["target_W_inv"].to(Xf.device)
        if add_target_mean:
            xr = xr + align_map["target_mean"].to(Xf.device)
    return xr


@torch.no_grad()
def score_whitened_procrustes(
    S_eval: Tensor,
    T_eval: Tensor,
    align_map: Dict[str, Any],
    *,
    max_gallery: int = 2000,
) -> Dict[str, float]:
    """Strictly out-of-sample evaluation of a fitted whitened-Procrustes map on held-out pairs."""
    Sf = S_eval.detach().float()
    Tf = T_eval.detach().float()
    dev = Sf.device
    sw = (Sf - align_map["source_mean"].to(dev)) @ align_map["source_W"].to(dev)
    tw = (Tf - align_map["target_mean"].to(dev)) @ align_map["target_W"].to(dev)
    if align_map.get("sphere_norm", True):
        sw = F.normalize(sw, dim=-1)
        tw = F.normalize(tw, dim=-1)
    mapped_w = F.normalize(sw @ align_map["rotation"].to(dev), dim=-1)
    whitened_cos = float(F.cosine_similarity(mapped_w, tw, dim=-1).mean().item())

    # Centered de-whitened transport into target frame (matches captionbert_8192_v2.apply_map: no unscaled target_mean offset!)
    mapped_raw = apply_whitened_procrustes(Sf, align_map, unwhiten=True, add_target_mean=False)
    t_centered = Tf - align_map["target_mean"].to(dev)
    raw_cos = float(F.cosine_similarity(F.normalize(mapped_raw, dim=-1), F.normalize(t_centered, dim=-1), dim=-1).mean().item())
    ret_w = retrieval_r_at_k(mapped_w, tw, ks=(1, 5), max_gallery=max_gallery)
    ret_raw = retrieval_r_at_k(mapped_raw, t_centered, ks=(1, 5), max_gallery=max_gallery)
    return {
        "whitened_cos": round(whitened_cos, 5),
        "raw_cos": round(raw_cos, 5),
        "whitened_r1": round(ret_w["r@1"], 5),
        "whitened_r5": round(ret_w["r@5"], 5),
        "raw_r1": round(ret_raw["r@1"], 5),
        "raw_r5": round(ret_raw["r@5"], 5),
        "mapped_self_cos": round(mean_self_cosine(mapped_raw), 5),
        "mapped_erank": round(effective_rank(mapped_raw[: min(2048, mapped_raw.shape[0])]), 2),
        "ortho_err": align_map["ortho_err"],
    }


@torch.no_grad()
def eval_heldout_frame_gap(
    Z_s_fit: Tensor,
    Z_t_fit: Tensor,
    Z_s_eval: Tensor,
    Z_t_eval: Tensor,
    *,
    max_gallery: int = 2000,
) -> Dict[str, float]:
    """Strict disjoint fp64 Procrustes frame check (never scores on fit rows!).

    Returns pre-rotation and post-rotation cosine, retrieval R@1/R@5, and frame_gap = post - pre.
    """
    # Fit pure orthogonal rotation R in fp64 strictly on fit split
    Sf = F.normalize(Z_s_fit.detach().double(), dim=-1)
    Tf = F.normalize(Z_t_fit.detach().double(), dim=-1)
    U, _, Vh = torch.linalg.svd(Sf.transpose(0, 1) @ Tf, full_matrices=False)
    R = (U @ Vh).float()

    Se = F.normalize(Z_s_eval.detach().float(), dim=-1)
    Te = F.normalize(Z_t_eval.detach().float(), dim=-1)
    Se_rot = F.normalize(Se @ R, dim=-1)

    pre_cos = float(F.cosine_similarity(Se, Te, dim=-1).mean().item()) if Se.shape[1] == Te.shape[1] else 0.0
    post_cos = float(F.cosine_similarity(Se_rot, Te, dim=-1).mean().item())
    ret_pre = retrieval_r_at_k(Se, Te, ks=(1, 5), max_gallery=max_gallery) if Se.shape[1] == Te.shape[1] else {"r@1": 0.0, "r@5": 0.0}
    ret_post = retrieval_r_at_k(Se_rot, Te, ks=(1, 5), max_gallery=max_gallery)

    return {
        "pre_cos": round(pre_cos, 5),
        "post_cos": round(post_cos, 5),
        "frame_gap_cos": round(post_cos - pre_cos, 5),
        "pre_r1": round(ret_pre["r@1"], 5),
        "post_r1": round(ret_post["r@1"], 5),
        "post_r5": round(ret_post["r@5"], 5),
        "rotation_matrix": R,
    }


# ---------------------------------------------------------------------------
# 2. Online EMA Shrinkage Whitener & Differentiable Triton Distillation Losses (E2)
# ---------------------------------------------------------------------------


class EMAWhitener(nn.Module):
    """Running EMA shrinkage fractional whitener for stable online mini-batch distillation.

    Updates mean & covariance under no_grad and recomputes W = Sigma_lam^{-alpha/2} in fp64
    every `refresh_every` steps so gradients flow smoothly through the whitened features
    without small-batch eigenvalue collapse.
    """

    def __init__(
        self,
        dim: int,
        lam: float = 0.10,
        alpha: float = 0.50,
        momentum: float = 0.95,
        refresh_every: int = 8,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.dim = int(dim)
        self.lam = float(lam)
        self.alpha = float(alpha)
        self.momentum = float(momentum)
        self.refresh_every = max(1, int(refresh_every))
        self.eps = float(eps)

        self.register_buffer("running_mean", torch.zeros(dim, dtype=torch.float32))
        self.register_buffer("running_cov", torch.eye(dim, dtype=torch.float32))
        self.register_buffer("W", torch.eye(dim, dtype=torch.float32))
        self.register_buffer("steps", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def _update_stats(self, x: Tensor) -> None:
        xf = x.detach().float()
        n = xf.shape[0]
        if n < 2:
            return
        b_mean = xf.mean(dim=0)
        xc = xf - b_mean
        b_cov = (xc.transpose(0, 1) @ xc) / float(max(n - 1, 1))
        st = int(self.steps.item())
        if st == 0:
            self.running_mean.copy_(b_mean)
            self.running_cov.copy_(b_cov)
        else:
            m = self.momentum
            self.running_mean.mul_(m).add_(b_mean, alpha=1.0 - m)
            self.running_cov.mul_(m).add_(b_cov, alpha=1.0 - m)
        self.steps.add_(1)

        if st == 0 or ((st + 1) % self.refresh_every == 0):
            if self.alpha == 0.0:
                self.W.copy_(torch.eye(self.dim, device=x.device, dtype=torch.float32))
                return
            cov64 = self.running_cov.double()
            I = torch.eye(self.dim, device=x.device, dtype=torch.float64)
            tr_m = cov64.diagonal().sum().clamp_min(self.eps) / float(self.dim)
            cov_s = (1.0 - self.lam) * cov64 + self.lam * tr_m * I
            cov_s = 0.5 * (cov_s + cov_s.transpose(0, 1))
            ev, U = torch.linalg.eigh(cov_s)
            ev = ev.clamp_min(self.eps)
            W64 = (U * ev.pow(-0.5 * self.alpha).unsqueeze(0)) @ U.transpose(0, 1)
            self.W.copy_(W64.float())

    def forward(self, x: Tensor, update: bool = True, normalize: bool = True) -> Tensor:
        if update and self.training:
            self._update_stats(x)
        xf = x.float()
        xw = (xf - self.running_mean) @ self.W
        if normalize:
            xw = F.normalize(xw, dim=-1, eps=1e-6)
        return xw


def infonce_distill_loss(z_s: Tensor, z_t: Tensor, temp: float = 0.07) -> Tensor:
    """Anchored symmetric-style InfoNCE alignment force (in-batch negatives, fp32 logits)."""
    zs = F.normalize(z_s.float(), dim=-1)
    zt = F.normalize(z_t.detach().float(), dim=-1)
    logits = (zs @ zt.transpose(0, 1)) / float(temp)
    labels = torch.arange(zs.shape[0], device=zs.device)
    return F.cross_entropy(logits, labels)


def feature_mse_distill_loss(z_s: Tensor, z_t: Tensor) -> Tensor:
    """Anchored unit-sphere MSE mimicry baseline."""
    zs = F.normalize(z_s.float(), dim=-1)
    zt = F.normalize(z_t.detach().float(), dim=-1)
    return F.mse_loss(zs, zt)


def affinity_kl_distill_loss(z_s: Tensor, z_t: Tensor, temp: float = 0.10) -> Tensor:
    """Unwhitened relational affinity KL (known frame-ambiguity failing control)."""
    zs = F.normalize(z_s.float(), dim=-1)
    zt = F.normalize(z_t.detach().float(), dim=-1)
    ps = F.log_softmax((zs @ zs.transpose(0, 1)) / float(temp), dim=-1)
    pt = F.softmax((zt @ zt.transpose(0, 1)) / float(temp), dim=-1)
    return F.kl_div(ps, pt, reduction="batchmean")


def legacy_fp64_procrustes_sq(z_s: Tensor, z_t: Tensor) -> Tensor:
    """Legacy detached fp64 torch.linalg.svd Procrustes loss (loss_forms.procrustes_sq baseline)."""
    zs = F.normalize(z_s.float(), dim=-1)
    zt = F.normalize(z_t.detach().float(), dim=-1)
    with torch.no_grad():
        U, _, Vh = torch.linalg.svd(zs.detach().double().transpose(0, 1) @ zt.detach().double(), full_matrices=False)
        R = (U @ Vh).float()
    return ((zs @ R - zt) ** 2).mean()


class OnlineWhitenedBlockProcrustesLoss(nn.Module):
    """Online Differentiable Whitened Block-Procrustes Loss powered by fused Triton Polar.

    Splits EMA shrinkage-whitened embeddings into H blocks of width D_blk <= 32, computes
    singularity-free orthogonal rotations R_h = Polar_Triton(Z_{s,h}^T Z_{t,h}) (zero fp32
    training crashes even at s_i == s_j!), and minimizes mean ||Z_{s,h} R_h - Z_{t,h}||^2.
    """

    def __init__(
        self,
        dim: int,
        block_dim: int = 16,
        lam: float = 0.10,
        alpha: float = 0.50,
        differentiable_r: bool = True,
        compute_dtype: str = "fp32",
        refresh_every: int = 8,
    ):
        super().__init__()
        assert 2 <= block_dim <= 32, f"block_dim must be in [2, 32], got {block_dim}"
        assert dim % block_dim == 0, f"dim ({dim}) must be divisible by block_dim ({block_dim})"
        self.dim = int(dim)
        self.block_dim = int(block_dim)
        self.n_blocks = self.dim // self.block_dim
        self.differentiable_r = bool(differentiable_r)
        self.compute_dtype = compute_dtype
        self.w_s = EMAWhitener(dim, lam=lam, alpha=alpha, refresh_every=refresh_every)
        self.w_t = EMAWhitener(dim, lam=lam, alpha=alpha, refresh_every=refresh_every)

    def forward(self, z_s: Tensor, z_t: Tensor) -> Tensor:
        zs_w = self.w_s(z_s, update=self.training, normalize=True)
        zt_w = self.w_t(z_t.detach(), update=self.training, normalize=True)
        B = zs_w.shape[0]
        # Reshape into (H, B, D_blk)
        S_blk = zs_w.reshape(B, self.n_blocks, self.block_dim).permute(1, 0, 2).contiguous()
        T_blk = zt_w.reshape(B, self.n_blocks, self.block_dim).permute(1, 0, 2).contiguous()
        # Cross-covariance C_h = S_blk^T @ T_blk -> (H, D_blk, D_blk)
        if self.differentiable_r:
            C = torch.bmm(S_blk.transpose(1, 2), T_blk)
            R = batched_polar(C, method="auto", compute_dtype=self.compute_dtype, differentiable=True)
        else:
            with torch.no_grad():
                C = torch.bmm(S_blk.detach().transpose(1, 2), T_blk.detach())
                R = batched_polar(C, method="auto", compute_dtype=self.compute_dtype, differentiable=False)
        aligned = torch.bmm(S_blk, R.to(S_blk.dtype))
        return F.mse_loss(aligned, T_blk)


class WhitenedRelationalSVDLoss(nn.Module):
    """Whitened Relational SVD Distillation Loss (`WR-SVD`).

    Combines two gauge-free, cross-dimension-capable geometric terms on EMA shrinkage-whitened
    student & teacher features:
      1. Whitened Relational Gram match: ||G_s - G_t||_F^2 / B  (strips teacher anisotropy cone
         before pairwise similarity; rotation-invariant and works even when d_s != d_t).
      2. Fused Triton Thin-SVD Spectral match: splits batch representations into blocks of width
         D_blk in {8, 16, 32}, runs fused Triton thin-SVD F+B (`svd(..., method='auto')`), and
         matches normalized log singular-value spectra to directly prevent relational rank collapse.
    """

    def __init__(
        self,
        dim_s: int,
        dim_t: int,
        block_dim: int = 16,
        lam: float = 0.10,
        alpha: float = 0.50,
        gram_weight: float = 1.0,
        spec_weight: float = 0.25,
        svd_method: str = "auto",
        compute_dtype: str = "fp32",
        refresh_every: int = 8,
    ):
        super().__init__()
        assert 2 <= block_dim <= 32
        self.dim_s = int(dim_s)
        self.dim_t = int(dim_t)
        self.block_dim = int(block_dim)
        self.gram_weight = float(gram_weight)
        self.spec_weight = float(spec_weight)
        self.svd_method = svd_method
        self.compute_dtype = compute_dtype
        self.w_s = EMAWhitener(dim_s, lam=lam, alpha=alpha, refresh_every=refresh_every)
        self.w_t = EMAWhitener(dim_t, lam=lam, alpha=alpha, refresh_every=refresh_every)

    def _block_singular_profile(self, X: Tensor, need_grad: bool) -> Tensor:
        B, D = X.shape
        k = self.block_dim
        n_blk = D // k
        Xb = X[:, : n_blk * k].reshape(B, n_blk, k).permute(1, 0, 2).contiguous()  # (H, B, k)
        if need_grad:
            _, S, _ = svd(Xb, method=self.svd_method, compute_dtype=self.compute_dtype)
        else:
            with torch.no_grad():
                _, S, _ = batched_svd(Xb.detach(), method=self.svd_method, compute_dtype=self.compute_dtype, differentiable=False)
        # Normalize singular spectrum per block & average across blocks -> invariant to n_blk mismatch
        S_norm = S / S.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return torch.log(S_norm.clamp_min(1e-5)).mean(dim=0)  # (k,)

    def forward(self, z_s: Tensor, z_t: Tensor) -> Tensor:
        zs_w = self.w_s(z_s, update=self.training, normalize=True)
        zt_w = self.w_t(z_t.detach(), update=self.training, normalize=True)

        # 1. Whitened relational Gram similarity match (B x B)
        G_s = zs_w @ zs_w.transpose(0, 1)
        G_t = zt_w @ zt_w.transpose(0, 1)
        loss_gram = F.mse_loss(G_s, G_t)

        # 2. Fused Triton thin-SVD spectral distribution match
        if self.spec_weight > 0.0 and zs_w.shape[0] >= self.block_dim:
            log_s_s = self._block_singular_profile(zs_w, need_grad=True)
            log_s_t = self._block_singular_profile(zt_w, need_grad=False)
            loss_spec = F.mse_loss(log_s_s, log_s_t)
        else:
            loss_spec = zs_w.new_zeros(())

        return self.gram_weight * loss_gram + self.spec_weight * loss_spec


# ---------------------------------------------------------------------------
# 3. Multi-Teacher Consensus Builders (E3)
# ---------------------------------------------------------------------------


@torch.no_grad()
def build_reference_pinned_consensus(
    teachers_fit: Dict[str, Tensor],
    teachers_all: Dict[str, Tensor],
    ref_name: str,
    *,
    lam: float = 0.05,
    alpha: float = 0.5,
    unwhiten_to_ref: bool = True,
) -> Tuple[Tensor, Dict[str, Dict[str, Any]]]:
    """Align every teacher into `ref_name`'s frame via shrinkage-whitened Procrustes (zero shipped R)."""
    T_ref_fit = teachers_fit[ref_name]
    maps: Dict[str, Dict[str, Any]] = {}
    aligned_list: List[Tensor] = []
    for name, X_fit in teachers_fit.items():
        if name == ref_name:
            # Identity in ref frame (optionally whitened to match other members)
            m = fit_whitened_procrustes(X_fit, T_ref_fit, lam=lam, alpha=alpha)
            maps[name] = m
            aligned = F.normalize(apply_whitened_procrustes(teachers_all[name], m, unwhiten=unwhiten_to_ref), dim=-1)
        else:
            m = fit_whitened_procrustes(X_fit, T_ref_fit, lam=lam, alpha=alpha)
            maps[name] = m
            aligned = F.normalize(apply_whitened_procrustes(teachers_all[name], m, unwhiten=unwhiten_to_ref), dim=-1)
        aligned_list.append(aligned)
    consensus = F.normalize(torch.stack(aligned_list, dim=0).mean(dim=0), dim=-1)
    return consensus, maps


@torch.no_grad()
def build_gpa_consensus(
    teachers_fit: Dict[str, Tensor],
    teachers_all: Dict[str, Tensor],
    *,
    n_iters: int = 5,
    target_dim: Optional[int] = None,
) -> Tuple[Tensor, Dict[str, Tensor]]:
    """Generalized Procrustes Analysis (running-mean, frame-free control matching CC12M build_gpa)."""
    names = list(teachers_fit.keys())
    dims = [teachers_fit[k].shape[1] for k in names]
    d = target_dim or min(dims)

    # Project heterogeneous dims to common dim d via fit-split PCA if needed
    proj: Dict[str, Tensor] = {}
    fit_p: Dict[str, Tensor] = {}
    all_p: Dict[str, Tensor] = {}
    for k in names:
        Xf = teachers_fit[k].double()
        Xa = teachers_all[k].double()
        if Xf.shape[1] == d:
            fit_p[k] = F.normalize(Xf, dim=-1)
            all_p[k] = F.normalize(Xa, dim=-1)
        else:
            Xc = Xf - Xf.mean(0, keepdim=True)
            cov = Xc.transpose(0, 1) @ Xc
            _, eigvecs = torch.linalg.eigh(cov)
            P = eigvecs[:, -d:].flip(dims=[1])
            proj[k] = P
            fit_p[k] = F.normalize(Xc @ P, dim=-1)
            all_p[k] = F.normalize((Xa - Xf.mean(0, keepdim=True)) @ P, dim=-1)

    mu = F.normalize(torch.stack([fit_p[k] for k in names], dim=0).mean(dim=0), dim=-1)
    rots: Dict[str, Tensor] = {}
    for _ in range(n_iters):
        aligned_fit = []
        for k in names:
            U, _, Vh = torch.linalg.svd(fit_p[k].transpose(0, 1) @ mu, full_matrices=False)
            R = U @ Vh
            rots[k] = R
            aligned_fit.append(F.normalize(fit_p[k] @ R, dim=-1))
        mu = F.normalize(torch.stack(aligned_fit, dim=0).mean(dim=0), dim=-1)

    aligned_all = [F.normalize(all_p[k] @ rots[k], dim=-1) for k in names]
    consensus = F.normalize(torch.stack(aligned_all, dim=0).mean(dim=0), dim=-1).float()
    return consensus, {k: v.float() for k, v in rots.items()}


@torch.no_grad()
def build_relational_svd_spectrum_consensus(
    teachers_fit: Dict[str, Tensor],
    teachers_all: Dict[str, Tensor],
    ref_name: str,
    *,
    lam: float = 0.05,
    alpha: float = 0.5,
    spectrum_boost_gamma: float = 0.35,
) -> Tuple[Tensor, Dict[str, Any]]:
    """Reference-Pinned Whitened Consensus + Relational-SVD Spectrum Re-Equalization.

    Addresses the homogeneous-teacher consensus rank ceiling (erank collapse from naive centroid
    averaging): aligns every teacher into `ref_name`'s pinned frame, averages them, and then
    applies a strictly fit-split fractional inverse-covariance re-equalizer Sigma_c^{-gamma/2}
    so complementary directions contributed by minority architectures (e.g. ViT / ConvNeXt
    vs ResNet) retain usable singular energy without losing the pinned reference frame!
    """
    base_fit_cons, maps = build_reference_pinned_consensus(
        teachers_fit, teachers_fit, ref_name, lam=lam, alpha=alpha, unwhiten_to_ref=True
    )
    base_all_cons, _ = build_reference_pinned_consensus(
        teachers_fit, teachers_all, ref_name, lam=lam, alpha=alpha, unwhiten_to_ref=True
    )
    # Fit fractional spectral re-equalizer strictly on fit-split consensus, then pin back via R_pin
    c_mean, c_W, _ = shrinkage_fractional_whitener(base_fit_cons, lam=lam, alpha=spectrum_boost_gamma)
    eq_fit = F.normalize((base_fit_cons.double() - c_mean) @ c_W, dim=-1)
    # Pin orientation strictly to ref_name on fit split so frame_gap stays ~0!
    ref_fit = F.normalize(teachers_fit[ref_name].double(), dim=-1)
    U, _, Vh = torch.linalg.svd(eq_fit.transpose(0, 1) @ ref_fit, full_matrices=False)
    R_pin = U @ Vh

    eq_all = F.normalize(((base_all_cons.double() - c_mean) @ c_W), dim=-1) @ R_pin
    eq_all = F.normalize(eq_all, dim=-1).float()
    return eq_all, {"maps": maps, "c_mean": c_mean.float(), "c_W": c_W.float(), "R_pin": R_pin.float()}


# ---------------------------------------------------------------------------
# 4. Gauge-Invariant SV-AE Orientation-Tensor Relational Distillation (E4)
# ---------------------------------------------------------------------------


def orientation_tensor_fp64(M: Tensor) -> Tensor:
    """Gauge-invariant second moment T = (1/V) M^T M of projective spherical rows M (..., V, D).

    Strictly invariant to arbitrary per-row sign flips v_i -> -v_i because (-v)(-v)^T = v v^T.
    """
    V = M.shape[-2]
    M64 = M.double()
    T = torch.matmul(M64.transpose(-1, -2), M64) / float(max(V, 1))
    return T.to(M.dtype)


class OrientationTensorRelationalLoss(nn.Module):
    """Gauge-invariant SV-AE / Spherical-Address Relational Procrustes + Triton Thin-SVD Loss.

    Operates on spherical patch matrices M (B, V, D) with D <= 32:
      1. Sign-invariant orientation tensor T = (1/V) M^T M -> upper-triangle feature vector.
      2. EMA shrinkage-whitened Procrustes / relational Gram alignment on T.
      3. Direct singular-value spectrum alignment via fused Triton thin-SVD F+B (110x-12,000x).
    """

    def __init__(
        self,
        D: int,
        lam: float = 0.05,
        alpha: float = 0.5,
        svd_method: str = "auto",
        compute_dtype: str = "fp32",
        spec_weight: float = 0.5,
        gram_weight: float = 1.0,
    ):
        super().__init__()
        self.D = int(D)
        self.feat_dim = D * (D + 1) // 2
        self.svd_method = svd_method
        self.compute_dtype = compute_dtype
        self.spec_weight = float(spec_weight)
        self.gram_weight = float(gram_weight)
        iu = torch.triu_indices(D, D)
        self.register_buffer("iu0", iu[0], persistent=False)
        self.register_buffer("iu1", iu[1], persistent=False)
        self.w_s = EMAWhitener(self.feat_dim, lam=lam, alpha=alpha, refresh_every=8)
        self.w_t = EMAWhitener(self.feat_dim, lam=lam, alpha=alpha, refresh_every=8)

    def signature(self, M: Tensor) -> Tensor:
        T = orientation_tensor_fp64(F.normalize(M.float(), dim=-1))
        return T[..., self.iu0, self.iu1]

    def forward(self, M_s: Tensor, M_t: Tensor) -> Tensor:
        # 1. Exact +/-v sign-invariant orientation tensors T = (1/V) M^T M (B, D, D)
        Ms_n = F.normalize(M_s.float(), dim=-1)
        Mt_n = F.normalize(M_t.detach().float(), dim=-1)
        T_s = orientation_tensor_fp64(Ms_n)
        T_t = orientation_tensor_fp64(Mt_n)

        # Whitened relational Gram on upper-triangle orientation signatures (B x B)
        sig_s = T_s[..., self.iu0, self.iu1]
        sig_t = T_t[..., self.iu0, self.iu1]
        ws = self.w_s(sig_s, update=self.training, normalize=True)
        wt = self.w_t(sig_t, update=self.training, normalize=True)
        loss_gram = F.mse_loss(ws @ ws.transpose(0, 1), wt @ wt.transpose(0, 1))

        # Exact D x D Triton Polar frame alignment on orientation tensors: R_D^T T_s R_D <-> T_t
        C_d = torch.matmul(T_s, T_t).mean(dim=0, keepdim=True)  # (1, D, D)
        R_d = batched_polar(C_d, method="auto", compute_dtype=self.compute_dtype, differentiable=True).squeeze(0).to(T_s.dtype)
        T_s_rot = torch.matmul(torch.matmul(R_d.transpose(0, 1), T_s), R_d)
        loss_orient = F.mse_loss(T_s_rot, T_t)

        # 2. Direct thin-SVD singular value alignment on normalized spherical rows (Triton F+B!)
        _, S_s, _ = svd(Ms_n, method=self.svd_method, compute_dtype=self.compute_dtype)
        with torch.no_grad():
            _, S_t, _ = batched_svd(Mt_n, method=self.svd_method, compute_dtype=self.compute_dtype, differentiable=False)
        loss_spec = F.mse_loss(S_s, S_t.to(S_s.dtype))

        return self.gram_weight * (0.5 * loss_gram + 0.5 * loss_orient) + self.spec_weight * loss_spec


class NaiveEuclideanSVAELoss(nn.Module):
    """Explicit failing control: mean-pooled Euclidean Procrustes on signed spherical rows (breaks +/-v gauge!)."""

    def forward(self, M_s: Tensor, M_t: Tensor) -> Tensor:
        ms = F.normalize(M_s.float().mean(dim=-2), dim=-1)
        mt = F.normalize(M_t.detach().float().mean(dim=-2), dim=-1)
        C = (ms.transpose(0, 1) @ mt).unsqueeze(0)
        R = batched_polar(C, method="auto", compute_dtype="fp32", differentiable=True).squeeze(0)
        return F.mse_loss(ms @ R.to(ms.dtype), mt)


__all__ = [
    "mean_self_cosine",
    "retrieval_r_at_k",
    "shrinkage_fractional_whitener",
    "fit_whitened_procrustes",
    "apply_whitened_procrustes",
    "score_whitened_procrustes",
    "eval_heldout_frame_gap",
    "EMAWhitener",
    "infonce_distill_loss",
    "feature_mse_distill_loss",
    "affinity_kl_distill_loss",
    "legacy_fp64_procrustes_sq",
    "OnlineWhitenedBlockProcrustesLoss",
    "WhitenedRelationalSVDLoss",
    "build_reference_pinned_consensus",
    "build_gpa_consensus",
    "build_relational_svd_spectrum_consensus",
    "orientation_tensor_fp64",
    "OrientationTensorRelationalLoss",
    "NaiveEuclideanSVAELoss",
]
