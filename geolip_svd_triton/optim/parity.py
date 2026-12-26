"""
parity.py — Law D Step-1 Effective-LR Parity & Representation Telemetry.

Prevents hidden effective-LR confounds (such as a 21x step-size mismatch) by measuring
the exact step-1 RMS update norm ||Delta W||_RMS across optimizer modes on identical
gradients, and computing exact effective rank (erank) and final-layer diagnostics.
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Dict, Iterable, List, Optional

import torch
import torch.nn as nn
from torch import Tensor

from .svd_optim import SVDTextOptimizer, partition_text_model_params


@torch.no_grad()
def effective_rank(X: Tensor, squared: bool = True) -> float:
    """Compute Roy-Vetterli effective rank exp(H(p)) on centered 2D activations in fp64."""
    assert X.ndim == 2, f"Expected 2D (N, D), got {X.shape}"
    X64 = X.detach().to(torch.float64)
    X64 = X64 - X64.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(X64)
    spec = (sv * sv) if squared else sv
    spec = spec[spec > 1e-18]
    if spec.numel() == 0:
        return 0.0
    p = spec / spec.sum()
    return float(torch.exp(-(p * torch.log(p)).sum()).item())


@torch.no_grad()
def measure_step1_update_rms(
    model: nn.Module,
    loss_fn: Callable[[nn.Module], Tensor],
    optimizer_factory: Callable[[nn.Module], SVDTextOptimizer],
) -> Dict[str, float]:
    """Clone model state, run 1 backward + 1 optimizer step, and return exact per-group RMS deltas."""
    clone = copy.deepcopy(model)
    opt = optimizer_factory(clone)
    before = {name: p.detach().clone() for name, p in clone.named_parameters() if p.requires_grad}

    clone.zero_grad(set_to_none=True)
    with torch.enable_grad():
        loss = loss_fn(clone)
        loss.backward()
    opt.step()

    parts = partition_text_model_params(clone)
    out: Dict[str, float] = {"loss_step0": float(loss.item())}
    for gname, plist in parts.items():
        sq_sum = 0.0
        n_elem = 0
        for name, p in plist:
            diff = (p.detach() - before[name]).float()
            sq_sum += float(diff.pow(2).sum().item())
            n_elem += diff.numel()
        out[f"{gname}_rms"] = (sq_sum / max(n_elem, 1)) ** 0.5
    return out


def calibrate_lr_for_parity(
    model: nn.Module,
    loss_fn: Callable[[nn.Module], Tensor],
    mode: str,
    target_matrix_rms: float,
    probe_lr: float = 1e-3,
    adamw_lr: float = 3e-4,
    **optim_kwargs: Any,
) -> Dict[str, float]:
    """Compute the exact LR that matches `target_matrix_rms` on step 1 for `mode`."""
    stats = measure_step1_update_rms(
        model,
        loss_fn,
        lambda m: SVDTextOptimizer.from_model(m, mode=mode, lr=probe_lr, adamw_lr=adamw_lr, **optim_kwargs),
    )
    measured = max(stats["matrix_2d_rms"], 1e-12)
    matched_lr = probe_lr * (target_matrix_rms / measured)
    return {
        "mode": mode,
        "probe_lr": probe_lr,
        "probe_matrix_rms": measured,
        "target_matrix_rms": target_matrix_rms,
        "matched_lr": matched_lr,
        "ratio_vs_target": measured / max(target_matrix_rms, 1e-12),
    }


@torch.no_grad()
def measure_readout_and_last_block_health(
    model: nn.Module,
    last_hidden: Optional[Tensor] = None,
) -> Dict[str, float]:
    """Track the exact final-layer confidence-dial failure signature (readout spectral norm & PC1 share)."""
    stats: Dict[str, float] = {}
    for name, p in model.named_parameters():
        if p.ndim == 2 and any(k in name.lower() for k in ("lm_head", "head.weight", "readout")):
            w32 = p.detach().float()
            stats["readout_spectral_norm"] = float(torch.linalg.matrix_norm(w32, ord=2).item())
            stats["readout_fro_norm"] = float(w32.norm().item())
            break

    if last_hidden is not None:
        h = last_hidden.detach().float().reshape(-1, last_hidden.shape[-1])
        if h.shape[0] > 4096:
            step = max(1, h.shape[0] // 4096)
            h = h[::step][:4096]
        # Mean-direction energy share (raw) & centered PC1 share & erank
        mean_dir = h.mean(dim=0, keepdim=True)
        mean_dir = mean_dir / mean_dir.norm().clamp_min(1e-12)
        proj = (h @ mean_dir.T).pow(2).sum()
        total = h.pow(2).sum().clamp_min(1e-12)
        stats["last_block_mean_dir_share"] = float((proj / total).item())

        hc = h - h.mean(dim=0, keepdim=True)
        sv = torch.linalg.svdvals(hc)
        sv2 = sv * sv
        stats["last_block_pc1_share"] = float((sv2[0] / sv2.sum().clamp_min(1e-12)).item())
        stats["last_block_erank"] = effective_rank(h, squared=True)

    return stats
