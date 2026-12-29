"""
bench_procrustes_distill.py — Live GPU Timing, Parity & Convergence Benchmarks for
Procrustes Whitening Distillation + Relational SVD (Experiments E1–E4).

Implements two task-runner entrypoints:
  - `run_procrustes_e1_timing_and_sweep`  (type: "procrustes_e1_timing_sweep")
      Part 1A: CUDA-Event kernel & online distillation loss timings (Triton vs PyTorch SVD,
               degenerate fp32 crash gate, sign-flip gauge invariance gate).
      Part 1B: E1 real-teacher (ResNet-18 <-> ViT-Small & twin ResNet-18) shrinkage fractional
               whitening (alpha x lam) & Triton top-k vs legacy random-P & shuffled-pair controls.
  - `run_procrustes_e2_e3_e4_distillation` (type: "procrustes_e2_e3_e4_distill")
      E2: Online Differentiable Whitened Block-Procrustes & WR-SVD distillation shootout
          (10 arms + 2nd-seed replication, strict disjoint fit/eval, separate mimicry & capability).
      E3: Cross-architecture multi-teacher consensus (ResNet-18 + ViT-Small + ConvNeXt -> student):
          single-teacher vs naive avg vs GPA vs reference-pinned vs Relational-SVD spectrum union
          + shuffled-teacher failing control.
      E4: Gauge-invariant SV-AE / spherical-address relational Procrustes distillation (D=16)
          with Triton vs PyTorch SVD training step timings & +/-v sign-flip control.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .bench_architectures import (
    _CIFARResNet18,
    _CIFARViT,
    _ConvNeXtStageNet,
    _augment_cifar_batch,
    _load_cifar10_tensors,
    _peak_vram_gb,
    _set_cosine_lr,
    _sync_cuda,
    _time_fn_ms,
)
from .hardware import GPUProfile, cleanup_gpu, detect_gpu_profile, get_amp_dtype
from .optim import NorMuonNS8, SVDTextOptimizer, effective_rank
from .ortho import SpectralSVDBottleneck
from .procrustes_distill import (
    NaiveEuclideanSVAELoss,
    OnlineWhitenedBlockProcrustesLoss,
    OrientationTensorRelationalLoss,
    WhitenedRelationalSVDLoss,
    affinity_kl_distill_loss,
    build_gpa_consensus,
    build_reference_pinned_consensus,
    build_relational_svd_spectrum_consensus,
    eval_heldout_frame_gap,
    feature_mse_distill_loss,
    fit_whitened_procrustes,
    infonce_distill_loss,
    legacy_fp64_procrustes_sq,
    mean_self_cosine,
    score_whitened_procrustes,
)


# ---------------------------------------------------------------------------
# Compact Student & Teacher Helpers
# ---------------------------------------------------------------------------


class _CompactResNetStudent(nn.Module):
    """Compact ~1.75M ConvNet student projecting to arbitrary feature dim `out_dim`."""

    def __init__(self, out_dim: int = 512, base_c: int = 32, num_classes: int = 10):
        super().__init__()
        self.backbone = _CIFARResNet18(num_classes=num_classes, base_c=base_c)
        feat_dim = base_c * 8
        self.proj = nn.Linear(feat_dim, out_dim, bias=False) if feat_dim != out_dim else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        _, feat = self.backbone(x, return_feat=True)
        return self.proj(feat)


class _ConvNeXtTeacher(nn.Module):
    """ConvNeXt teacher returning both logits and pooled feature embeddings."""

    def __init__(self, dim: int = 256, depth: int = 6, num_classes: int = 10):
        super().__init__()
        self.net = _ConvNeXtStageNet(dim=dim, depth=depth, num_classes=num_classes)

    def forward(self, x: Tensor, return_feat: bool = False):
        h = self.net.blocks(self.net.stem(x))
        feat = h.mean(dim=(-2, -1))
        logits = self.net.head(feat)
        if return_feat:
            return logits, feat
        return logits


class _PatchSVAEModel(nn.Module):
    """Compact spherical-patch SV-AE model using SpectralSVDBottleneck (D=16) for E4."""

    def __init__(self, patch_dim: int = 192, V: int = 32, D: int = 16, n_blocks: int = 1, svd_method: str = "auto"):
        super().__init__()
        self.V = V
        self.D = D
        self.enc = nn.Sequential(
            nn.Linear(patch_dim, V * D),
            nn.GELU(),
            nn.Linear(V * D, V * D),
        )
        self.blocks = nn.ModuleList(
            [SpectralSVDBottleneck(D=D, svd_method=svd_method, compute_dtype="fp32") for _ in range(n_blocks)]
        )
        self.dec = nn.Sequential(
            nn.Linear(V * D, V * D),
            nn.GELU(),
            nn.Linear(V * D, patch_dim),
        )

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        B = x.shape[0]
        m = self.enc(x).reshape(B, self.V, self.D)
        for blk in self.blocks:
            m, _, _ = blk(m)
        recon = self.dec(m.reshape(B, self.V * self.D))
        return recon, m


def _train_cifar_teacher(
    build_fn: Callable[[], nn.Module],
    x_tr: Tensor,
    y_tr: Tensor,
    x_va: Tensor,
    y_va: Tensor,
    *,
    steps: int,
    batch_size: int,
    amp_dt: torch.dtype,
    opt_compute_dt: str,
    seed: int = 42,
) -> Tuple[nn.Module, float]:
    """Train a clean NorMuonNS8 CIFAR-10 teacher and return (eval_model, val_acc)."""
    device = x_tr.device
    torch.manual_seed(seed)
    model = build_fn().to(device).train()
    opt = NorMuonNS8.from_model(
        model,
        lr=5e-3,
        adamw_lr=1e-3,
        matrix_wd=0.05,
        readout_wd=0.05,
        normuon_beta2=0.95,
        compute_dtype=opt_compute_dt,
        include_convs=True,
    )
    base_lrs = [float(g["lr"]) for g in opt.param_groups]
    warmup = max(1, steps // 10)
    gen = torch.Generator(device=device).manual_seed(seed + 777)
    n_tr = x_tr.shape[0]

    for st in range(1, steps + 1):
        _set_cosine_lr(opt, base_lrs, st - 1, steps, warmup)
        idx = torch.randint(0, n_tr, (batch_size,), generator=gen, device=device)
        xb = _augment_cifar_batch(x_tr[idx], gen)
        yb = y_tr[idx]
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device.type == "cuda")):
            logits = model(xb)
            loss = F.cross_entropy(logits.float(), yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    ok, tot = 0, 0
    with torch.no_grad():
        for i in range(0, x_va.shape[0], 256):
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device.type == "cuda")):
                lg = model(x_va[i : i + 256])
            ok += int((lg.argmax(dim=-1) == y_va[i : i + 256]).sum().item())
            tot += int(y_va[i : i + 256].shape[0])
    return model, 100.0 * ok / max(1, tot)


@torch.no_grad()
def _extract_features(model: nn.Module, x: Tensor, amp_dt: torch.dtype, batch_size: int = 256) -> Tensor:
    model.eval()
    feats: List[Tensor] = []
    dev = x.device
    for i in range(0, x.shape[0], batch_size):
        xb = x[i : i + batch_size]
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(dev.type == "cuda")):
            out = model(xb, return_feat=True) if isinstance(model, (_CIFARResNet18, _CIFARViT, _ConvNeXtTeacher)) else model(xb)
            feat = out[1] if isinstance(out, tuple) else out
        feats.append(feat.float())
    return torch.cat(feats, dim=0)


@torch.no_grad()
def _eval_knn_acc(z_tr: Tensor, y_tr: Tensor, z_te: Tensor, y_te: Tensor, k: int = 20, max_bank: int = 10000) -> float:
    """Rotation-invariant cosine kNN capability probe (strictly evaluated on held-out test set)."""
    bank_n = min(z_tr.shape[0], max_bank)
    zb = F.normalize(z_tr[:bank_n].float(), dim=-1)
    yb = y_tr[:bank_n]
    zt = F.normalize(z_te.float(), dim=-1)
    kk = min(k, bank_n)
    ok = 0
    for i in range(0, zt.shape[0], 512):
        sim = zt[i : i + 512] @ zb.transpose(0, 1)
        top_idx = sim.topk(kk, dim=-1).indices
        top_lbl = yb[top_idx]  # (b, k)
        # Majority vote via one-hot sum
        votes = F.one_hot(top_lbl, num_classes=10).sum(dim=1)
        pred = votes.argmax(dim=-1)
        ok += int((pred == y_te[i : i + 512]).sum().item())
    return 100.0 * ok / max(1, zt.shape[0])


def _eval_linear_probe_acc(z_tr: Tensor, y_tr: Tensor, z_te: Tensor, y_te: Tensor, steps: int = 150) -> float:
    """Fast held-out linear probe trained strictly on train features and scored on test features."""
    dev = z_tr.device
    ztr = F.normalize(z_tr.detach().float(), dim=-1)
    zte = F.normalize(z_te.detach().float(), dim=-1)
    torch.manual_seed(1234)
    head = nn.Linear(ztr.shape[1], 10).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-2, weight_decay=1e-4)
    n = ztr.shape[0]
    bs = min(512, n)
    gen = torch.Generator(device=dev).manual_seed(1234)
    for _ in range(steps):
        idx = torch.randint(0, n, (bs,), generator=gen, device=dev)
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(head(ztr[idx]), y_tr[idx]).backward()
        opt.step()
    with torch.no_grad():
        pred = head(zte).argmax(dim=-1)
        return float(100.0 * (pred == y_te).float().mean().item())


# ---------------------------------------------------------------------------
# Task 179: E1 Kernel Timings, Degenerate Stability & Real-Teacher Sweep
# ---------------------------------------------------------------------------


def run_procrustes_e1_timing_and_sweep(
    params: Optional[Dict[str, Any]] = None,
    profile: Optional[GPUProfile] = None,
    cache_dir: str = "./data_cache",
) -> Dict[str, Any]:
    """Comprehensive GPU timing table + E1 real-teacher shrinkage fractional whitening & top-k sweep."""
    params = dict(params or {})
    profile = profile or detect_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dt = get_amp_dtype(profile) if device.type == "cuda" else torch.float32
    opt_compute_dt = "bf16" if (device.type == "cuda" and profile.supports_bf16) else "fp32"
    smoke = bool(params.get("smoke", device.type != "cuda"))
    warmup = int(params.get("warmup", 1 if smoke else 3))
    iters = int(params.get("iters", 2 if smoke else 12))

    # --- Part 1A-1: Fit-time Procrustes Alignment Speed across D ---
    from .procrustes_distill import _triton_topk_cross_cov

    fit_timing_rows: List[Dict[str, Any]] = []
    fit_dims = (16, 64) if smoke else (16, 32, 256, 512, 768, 1024, 2048)
    n_fit_bench = 64 if smoke else 4096
    for D in fit_dims:
        cleanup_gpu()
        torch.manual_seed(100 + D)
        S = torch.randn(n_fit_bench, D, device=device)
        Q_true, _ = torch.linalg.qr(torch.randn(D, D, device=device))
        T = S @ Q_true + 0.15 * torch.randn(n_fit_bench, D, device=device)

        t_full = _time_fn_ms(lambda: fit_whitened_procrustes(S, T, lam=0.05, alpha=0.5, fast_topk=False), warmup=warmup, iters=iters)
        C_d = (F.normalize(S, dim=-1).double().transpose(0, 1) @ F.normalize(T, dim=-1).double())
        t_svd_full = _time_fn_ms(lambda: torch.linalg.svd(C_d, full_matrices=False), warmup=warmup, iters=iters)
        row: Dict[str, Any] = {
            "dim": D,
            "n_samples": n_fit_bench,
            "full_fit_ms": round(t_full, 3),
            "svd_only_full_fp64_ms": round(t_svd_full, 3),
        }
        if D > 32:
            for k in (16,) if smoke else (16, 32):
                t_tk = _time_fn_ms(lambda k=k: fit_whitened_procrustes(S, T, lam=0.05, alpha=0.5, rank=k, fast_topk=True), warmup=warmup, iters=iters)
                t_svd_tk = _time_fn_ms(lambda k=k: _triton_topk_cross_cov(C_d, k=k, power_iters=3), warmup=warmup, iters=iters)
                row[f"triton_topk{k}_fit_ms"] = round(t_tk, 3)
                row[f"topk{k}_fit_speedup_x"] = round(t_full / max(t_tk, 1e-6), 2)
                row[f"svd_only_topk{k}_ms"] = round(t_svd_tk, 3)
                row[f"svd_only_topk{k}_speedup_x"] = round(t_svd_full / max(t_svd_tk, 1e-6), 2)
            t_rp = _time_fn_ms(lambda: fit_whitened_procrustes(S, T, lam=0.05, alpha=0.5, rank=min(24, D - 1), legacy_random_p=True), warmup=warmup, iters=iters)
            row["legacy_random_p_fit_ms"] = round(t_rp, 3)
        fit_timing_rows.append(row)

    if bool(params.get("fit_timing_only", False)):
        return {
            "passed": True,
            "gpu_tier": profile.tier,
            "device_name": profile.device_name,
            "fit_timing_rows": fit_timing_rows,
        }

    # --- Part 1A-2: Online Distillation Loss Forward+Backward Timings (B=256) ---
    loss_timing_rows: List[Dict[str, Any]] = []
    loss_dims = (64,) if smoke else (128, 256, 512, 768, 1024)
    B_loss = 32 if smoke else 256
    for D in loss_dims:
        cleanup_gpu()
        torch.manual_seed(200 + D)
        zt = torch.randn(B_loss, D, device=device)
        zs_base = torch.randn(B_loss, D, device=device)

        def _time_loss(loss_fn: Callable[[Tensor, Tensor], Tensor]) -> float:
            def _step():
                zs = zs_base.detach().clone().requires_grad_(True)
                loss = loss_fn(zs, zt)
                loss.backward()
            return _time_fn_ms(_step, warmup=warmup, iters=iters)

        wb_diff = OnlineWhitenedBlockProcrustesLoss(D, block_dim=16, differentiable_r=True).to(device).train()
        wb_sg = OnlineWhitenedBlockProcrustesLoss(D, block_dim=16, differentiable_r=False).to(device).train()
        wr_triton = WhitenedRelationalSVDLoss(D, D, block_dim=16, svd_method="auto").to(device).train()
        wr_torch = WhitenedRelationalSVDLoss(D, D, block_dim=16, svd_method="torch").to(device).train()

        # Prime EMA whiteners once
        with torch.no_grad():
            for mod in (wb_diff, wb_sg, wr_triton, wr_torch):
                _ = mod(zs_base, zt)

        t_nce = _time_loss(infonce_distill_loss)
        t_akl = _time_loss(affinity_kl_distill_loss)
        t_leg = _time_loss(legacy_fp64_procrustes_sq)
        t_wb_diff = _time_loss(wb_diff)
        t_wb_sg = _time_loss(wb_sg)
        t_wr_tr = _time_loss(wr_triton)
        t_wr_pt = _time_loss(wr_torch)

        loss_timing_rows.append(
            {
                "dim": D,
                "batch": B_loss,
                "infonce_ms": round(t_nce, 3),
                "affinity_kl_ms": round(t_akl, 3),
                "legacy_fp64_procrustes_ms": round(t_leg, 3),
                "triton_wblock16_diff_ms": round(t_wb_diff, 3),
                "triton_wblock16_sg_ms": round(t_wb_sg, 3),
                "wblock_vs_legacy_speedup_x": round(t_leg / max(t_wb_diff, 1e-6), 2),
                "wr_svd_triton_ms": round(t_wr_tr, 3),
                "wr_svd_torch_ms": round(t_wr_pt, 3),
                "wr_svd_speedup_x": round(t_wr_pt / max(t_wr_tr, 1e-6), 2),
            }
        )

    # --- Part 1A-3: SV-AE Orientation-Tensor + Thin-SVD Loss Timings & Sign-Flip Gate ---
    svae_timing_rows: List[Dict[str, Any]] = []
    svae_dims = (4, 16) if smoke else (4, 8, 16, 32)
    B_sv = 16 if smoke else 512
    V_sv = 32 if smoke else 64
    for D in svae_dims:
        cleanup_gpu()
        torch.manual_seed(300 + D)
        Mt = F.normalize(torch.randn(B_sv, V_sv, D, device=device), dim=-1)
        Qr, _ = torch.linalg.qr(torch.randn(D, D, device=device))
        Ms0 = F.normalize(Mt @ Qr + 0.08 * torch.randn(B_sv, V_sv, D, device=device), dim=-1)

        ot_tr = OrientationTensorRelationalLoss(D, svd_method="auto", compute_dtype="fp32").to(device).train()
        ot_pt = OrientationTensorRelationalLoss(D, svd_method="torch", compute_dtype="fp32").to(device).train()
        naive = NaiveEuclideanSVAELoss().to(device).train()

        # Verify exact +/-v sign-flip invariance on OrientationTensor vs failing NaiveEuclidean control
        signs = torch.where(torch.rand((B_sv, V_sv, 1), device=device) < 0.5, -1.0, 1.0)
        ot_tr.eval()
        with torch.no_grad():
            l_orig = float(ot_tr(Ms0, Mt).item())
            l_flip = float(ot_tr(Ms0 * signs, Mt).item())
            ot_sign_err = abs(l_orig - l_flip)
            n_orig = float(naive(Ms0, Mt).item())
            n_flip = float(naive(Ms0 * signs, Mt).item())
            naive_sign_err = abs(n_orig - n_flip)
        ot_tr.train()

        def _fb_sv(mod: nn.Module):
            Ms = Ms0.detach().clone().requires_grad_(True)
            mod(Ms, Mt).backward()

        t_tr = _time_fn_ms(lambda: _fb_sv(ot_tr), warmup=warmup, iters=iters)
        t_pt = _time_fn_ms(lambda: _fb_sv(ot_pt), warmup=warmup, iters=iters)
        svae_timing_rows.append(
            {
                "D": D,
                "B": B_sv,
                "V": V_sv,
                "triton_fb_ms": round(t_tr, 3),
                "torch_svd_fb_ms": round(t_pt, 3),
                "speedup_x": round(t_pt / max(t_tr, 1e-6), 2),
                "orient_sign_flip_err": round(ot_sign_err, 8),
                "naive_sign_flip_err": round(naive_sign_err, 5),
            }
        )

    # --- Part 1A-4: Degenerate & Extreme-Condition fp32 Stability Gate ---
    # Exact degenerate batch (identical singular values s_i == s_j) where naive fp32 SVD backward explodes
    wb_gate = OnlineWhitenedBlockProcrustesLoss(64, block_dim=16, differentiable_r=True).to(device).train()
    I_rep = torch.eye(16, device=device).repeat(2, 4)  # (32, 64), exact degenerate singular values!
    zs_deg = (I_rep + 1e-7 * torch.randn_like(I_rep)).requires_grad_(True)
    zt_deg = I_rep.clone()
    l_deg = wb_gate(zs_deg, zt_deg)
    l_deg.backward()
    triton_deg_finite = bool(torch.isfinite(l_deg).all() and torch.isfinite(zs_deg.grad).all())

    # Compare raw fp32 torch.linalg.svd polar backward on exact identity (known NaN trap!)
    A_id = torch.eye(16, device=device, dtype=torch.float32, requires_grad=True)
    U_id, _, Vh_id = torch.linalg.svd(A_id, full_matrices=False)
    ((U_id @ Vh_id) * torch.randn_like(A_id)).sum().backward()
    raw_torch_svd_deg_finite = bool(torch.isfinite(A_id.grad).all())

    # --- Part 1B: E1 Real-Teacher Shrinkage Fractional Whitening + Top-k Subspace Sweep ---
    x_tr, y_tr, x_va, y_va, ds_name = _load_cifar10_tensors(cache_dir, device=device, smoke=smoke)
    teacher_steps = int(params.get("teacher_steps", 4 if smoke else 600))
    bs = 16 if smoke else 128

    t_res1, acc_res1 = _train_cifar_teacher(
        lambda: _CIFARResNet18(10, base_c=16 if smoke else 64),
        x_tr, y_tr, x_va, y_va, steps=teacher_steps, batch_size=bs, amp_dt=amp_dt, opt_compute_dt=opt_compute_dt, seed=42,
    )
    t_res2, acc_res2 = _train_cifar_teacher(
        lambda: _CIFARResNet18(10, base_c=16 if smoke else 64),
        x_tr, y_tr, x_va, y_va, steps=teacher_steps, batch_size=bs, amp_dt=amp_dt, opt_compute_dt=opt_compute_dt, seed=99,
    )
    t_vit, acc_vit = _train_cifar_teacher(
        lambda: _CIFARViT(32, 4, dim=64 if smoke else 384, depth=2 if smoke else 8, n_heads=4 if smoke else 6),
        x_tr, y_tr, x_va, y_va, steps=teacher_steps, batch_size=bs, amp_dt=amp_dt, opt_compute_dt=opt_compute_dt, seed=42,
    )

    n_fit = min(x_tr.shape[0], 48 if smoke else 20000)
    fit_idx = torch.arange(n_fit, device=device)
    f_res1_fit = _extract_features(t_res1, x_tr[fit_idx], amp_dt)
    f_res1_eval = _extract_features(t_res1, x_va, amp_dt)
    f_res2_fit = _extract_features(t_res2, x_tr[fit_idx], amp_dt)
    f_res2_eval = _extract_features(t_res2, x_va, amp_dt)
    f_vit_fit = _extract_features(t_vit, x_tr[fit_idx], amp_dt)
    f_vit_eval = _extract_features(t_vit, x_va, amp_dt)
    del t_res1, t_res2, t_vit
    cleanup_gpu()

    e1_sweep_rows: List[Dict[str, Any]] = []
    alphas = (0.0, 0.5, 1.0) if smoke else (0.0, 0.25, 0.50, 1.0)
    lams = (0.05,) if smoke else (1e-4, 1e-2, 1e-1)
    pairs = [
        ("ResNet18_s42->ResNet18_s99", f_res1_fit, f_res2_fit, f_res1_eval, f_res2_eval, True),
        ("ResNet18->ViT_Small_crossdim", f_res1_fit, f_vit_fit, f_res1_eval, f_vit_eval, False),
    ]
    for pname, Sf, Tf, Se, Te, same_dim in pairs:
        # 1. Sweep full shrinkage fractional whitening (alpha x lam)
        for alpha in alphas:
            lam_list = (0.0,) if alpha == 0.0 else lams
            for lam in lam_list:
                _sync_cuda()
                t0 = time.perf_counter()
                m = fit_whitened_procrustes(Sf, Tf, lam=lam, alpha=alpha, fast_topk=False)
                _sync_cuda()
                fms = (time.perf_counter() - t0) * 1000.0
                sc = score_whitened_procrustes(Se, Te, m, max_gallery=min(2000, Se.shape[0]))
                e1_sweep_rows.append({"pair": pname, "method": "full_fp64", "alpha": alpha, "lam": lam, "rank": m["rank"], "fit_ms": round(fms, 2), **sc})

        # 2. Triton top-k cross-covariance subspace (k=16, 32) at alpha=0.5, lam=0.01
        for k in (16,) if smoke else (16, 32):
            _sync_cuda()
            t0 = time.perf_counter()
            m_tk = fit_whitened_procrustes(Sf, Tf, lam=0.01, alpha=0.5, rank=k, fast_topk=True)
            _sync_cuda()
            fms = (time.perf_counter() - t0) * 1000.0
            sc_tk = score_whitened_procrustes(Se, Te, m_tk, max_gallery=min(2000, Se.shape[0]))
            e1_sweep_rows.append({"pair": pname, "method": f"triton_topk{k}", "alpha": 0.5, "lam": 0.01, "rank": k, "fit_ms": round(fms, 2), **sc_tk})

        # 3. Legacy geolip-core random-P failing control (same-dim only)
        if same_dim:
            _sync_cuda()
            t0 = time.perf_counter()
            m_rp = fit_whitened_procrustes(Sf, Tf, lam=0.01, alpha=0.5, rank=24, legacy_random_p=True)
            _sync_cuda()
            fms = (time.perf_counter() - t0) * 1000.0
            sc_rp = score_whitened_procrustes(Se, Te, m_rp, max_gallery=min(2000, Se.shape[0]))
            e1_sweep_rows.append({"pair": pname, "method": "legacy_random_p_control", "alpha": 0.5, "lam": 0.01, "rank": 24, "fit_ms": round(fms, 2), **sc_rp})

        # 4. Shuffled-pair null failing control (must read ~chance!)
        gen_shuf = torch.Generator(device=device).manual_seed(9999)
        perm = torch.randperm(Tf.shape[0], generator=gen_shuf, device=device)
        m_null = fit_whitened_procrustes(Sf, Tf[perm], lam=0.01, alpha=0.5, fast_topk=False)
        sc_null = score_whitened_procrustes(Se, Te, m_null, max_gallery=min(2000, Se.shape[0]))
        e1_sweep_rows.append({"pair": pname, "method": "shuffled_pair_null", "alpha": 0.5, "lam": 0.01, "rank": m_null["rank"], "fit_ms": 0.0, **sc_null})

    return {
        "passed": triton_deg_finite and all(r["orient_sign_flip_err"] < 1e-5 for r in svae_timing_rows),
        "dataset": ds_name,
        "gpu_tier": profile.tier,
        "device_name": profile.device_name,
        "teachers": {
            "resnet18_s42_acc": round(acc_res1, 2),
            "resnet18_s99_acc": round(acc_res2, 2),
            "vit_small_s42_acc": round(acc_vit, 2),
            "fit_rows": int(n_fit),
            "eval_rows": int(x_va.shape[0]),
        },
        "degenerate_gate": {
            "triton_wblock_fp32_finite": triton_deg_finite,
            "raw_torch_svd_fp32_finite": raw_torch_svd_deg_finite,
        },
        "fit_timing_rows": fit_timing_rows,
        "loss_timing_rows": loss_timing_rows,
        "svae_timing_rows": svae_timing_rows,
        "e1_sweep_rows": e1_sweep_rows,
    }


# ---------------------------------------------------------------------------
# Task 180: E2 (Online Distillation), E3 (Multi-Teacher Consensus), E4 (SV-AE)
# ---------------------------------------------------------------------------


def _run_student_distill_arm(
    arm_name: str,
    loss_kind: str,
    opt_kind: str,
    *,
    x_tr: Tensor,
    y_tr: Tensor,
    x_va: Tensor,
    y_va: Tensor,
    t_tr: Tensor,
    t_va: Tensor,
    teacher_head: Optional[nn.Module],
    steps: int,
    batch_size: int,
    student_base_c: int,
    amp_dt: torch.dtype,
    opt_compute_dt: str,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train one compact student against frozen cached teacher targets and score strictly out-of-sample."""
    device = x_tr.device
    cleanup_gpu()
    torch.manual_seed(seed)
    out_dim = t_tr.shape[1]
    student = _CompactResNetStudent(out_dim=out_dim, base_c=student_base_c).to(device).train()

    # Optional online relational loss modules
    block_dim = 16 if out_dim % 16 == 0 else 8
    wb_diff = OnlineWhitenedBlockProcrustesLoss(out_dim, block_dim=block_dim, lam=0.10, alpha=0.50, differentiable_r=True).to(device).train()
    wb_sg = OnlineWhitenedBlockProcrustesLoss(out_dim, block_dim=block_dim, lam=0.10, alpha=0.50, differentiable_r=False).to(device).train()
    wr_svd = WhitenedRelationalSVDLoss(out_dim, out_dim, block_dim=block_dim, lam=0.10, alpha=0.50, gram_weight=1.0, spec_weight=0.25).to(device).train()

    if opt_kind == "adamw":
        opt = SVDTextOptimizer.from_model(student, mode="adamw", lr=1.5e-3, adamw_lr=1.5e-3, matrix_wd=0.02, readout_wd=0.02, include_convs=True)
    else:
        opt = NorMuonNS8.from_model(
            student, lr=5e-3, adamw_lr=1.5e-3, matrix_wd=0.05, readout_wd=0.02, normuon_beta2=0.95, compute_dtype=opt_compute_dt, include_convs=True
        )
    base_lrs = [float(g["lr"]) for g in opt.param_groups]
    warmup = max(1, steps // 10)

    # Pre-fit pinned whitened target if requested (strictly on train split)
    t_tr_use = t_tr
    if loss_kind == "ref_pinned_wr_svd":
        m_pin = fit_whitened_procrustes(t_tr[: min(20000, t_tr.shape[0])], t_tr[: min(20000, t_tr.shape[0])], lam=0.05, alpha=0.35)
        t_tr_use = F.normalize((t_tr.float() - m_pin["target_mean"].to(device)) @ m_pin["target_W"].to(device), dim=-1)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    gen = torch.Generator(device=device).manual_seed(seed + 505)
    n_tr = x_tr.shape[0]
    step_times: List[float] = []
    loss_times: List[float] = []
    nonfinite = 0

    for st in range(1, steps + 1):
        _set_cosine_lr(opt, base_lrs, st - 1, steps, warmup)
        idx = torch.randint(0, n_tr, (batch_size,), generator=gen, device=device)
        xb = _augment_cifar_batch(x_tr[idx], gen)
        tb = t_tr_use[idx]

        _sync_cuda()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device.type == "cuda")):
            zs = student(xb)

        _sync_cuda()
        tl0 = time.perf_counter()
        if loss_kind == "procrustes_only":
            loss = wb_diff(zs, tb)
        elif loss_kind == "affinity_kl":
            loss = affinity_kl_distill_loss(zs, tb)
        elif loss_kind == "feature_mse":
            loss = feature_mse_distill_loss(zs, tb)
        elif loss_kind == "infonce":
            loss = infonce_distill_loss(zs, tb)
        elif loss_kind == "infonce_legacy_fp64_proc":
            loss = infonce_distill_loss(zs, tb) + 0.5 * legacy_fp64_procrustes_sq(zs, tb)
        elif loss_kind == "infonce_triton_wblock_diff":
            loss = infonce_distill_loss(zs, tb) + 0.5 * wb_diff(zs, tb)
        elif loss_kind == "infonce_triton_wblock_sg":
            loss = infonce_distill_loss(zs, tb) + 0.5 * wb_sg(zs, tb)
        elif loss_kind in ("infonce_wr_svd", "ref_pinned_wr_svd"):
            loss = infonce_distill_loss(zs, tb) + 0.5 * wr_svd(zs, tb)
        elif loss_kind == "infonce_plus_mse":
            loss = infonce_distill_loss(zs, tb) + 2.0 * feature_mse_distill_loss(zs, tb)
        else:
            raise ValueError(f"Unknown loss_kind: {loss_kind}")
        _sync_cuda()
        loss_times.append((time.perf_counter() - tl0) * 1000.0)

        if not torch.isfinite(loss):
            nonfinite += 1
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        _sync_cuda()
        step_times.append((time.perf_counter() - t0) * 1000.0)

    # Strict disjoint evaluation: extract student train (subset for probe/kNN/rot-fit) & test features
    n_probe = min(x_tr.shape[0], 64 if steps <= 10 else 10000)
    z_s_tr = _extract_features(student, x_tr[:n_probe], amp_dt)
    z_s_va = _extract_features(student, x_va, amp_dt)

    # Disjoint test split for Procrustes frame check: fit on first 25% of test, score ONLY on remaining 75%!
    n_va = z_s_va.shape[0]
    n_rot_fit = max(8, min(2500, n_va // 4))
    fg = eval_heldout_frame_gap(
        z_s_va[:n_rot_fit], t_va[:n_rot_fit], z_s_va[n_rot_fit:], t_va[n_rot_fit:], max_gallery=min(2000, n_va - n_rot_fit)
    )
    R_held = fg.pop("rotation_matrix")

    # Separate CAPABILITY gauges
    knn_acc = _eval_knn_acc(z_s_tr, y_tr[:n_probe], z_s_va, y_va, k=20)
    lin_acc = _eval_linear_probe_acc(z_s_tr, y_tr[:n_probe], z_s_va, y_va, steps=20 if steps <= 10 else 150)

    # Zero-shot transfer through frozen teacher linear head (pre-rotation vs post-rotation on held-out 75%!)
    zs_head_pre, zs_head_post = 0.0, 0.0
    if teacher_head is not None:
        with torch.no_grad():
            t_norm = t_va[:n_rot_fit].float().norm(dim=-1).mean().clamp_min(1e-6)
            s_eval = F.normalize(z_s_va[n_rot_fit:].float(), dim=-1) * t_norm
            s_eval_rot = F.normalize(z_s_va[n_rot_fit:].float() @ R_held.to(device), dim=-1) * t_norm
            y_eval = y_va[n_rot_fit:]
            zs_head_pre = float(100.0 * (teacher_head(s_eval).argmax(dim=-1) == y_eval).float().mean().item())
            zs_head_post = float(100.0 * (teacher_head(s_eval_rot).argmax(dim=-1) == y_eval).float().mean().item())

    step_times.sort()
    loss_times.sort()
    return {
        "arm": arm_name,
        "loss_kind": loss_kind,
        "optimizer": opt_kind,
        "seed": seed,
        "params_m": round(sum(p.numel() for p in student.parameters()) / 1e6, 2),
        # Capability gauges
        "knn20_acc": round(knn_acc, 2),
        "linear_probe_acc": round(lin_acc, 2),
        "teacher_head_pre_acc": round(zs_head_pre, 2),
        "teacher_head_post_acc": round(zs_head_post, 2),
        # Mimicry & Geometry gauges (strictly out-of-sample)
        **fg,
        "self_cos": round(mean_self_cosine(z_s_va), 5),
        "erank": round(effective_rank(z_s_va[: min(2048, n_va)]), 2),
        # Timing & Health
        "step_ms_median": round(step_times[len(step_times) // 2], 2) if step_times else 0.0,
        "loss_ms_median": round(loss_times[len(loss_times) // 2], 3) if loss_times else 0.0,
        "peak_vram_gb": round(_peak_vram_gb(), 3),
        "nonfinite_steps": nonfinite,
    }


def _run_e4_svae_distill(
    x_tr: Tensor,
    x_va: Tensor,
    *,
    steps: int,
    batch_size: int,
    smoke: bool,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """E4: Gauge-invariant SV-AE relational Procrustes distillation on real CIFAR-10 8x8 patches."""
    device = x_tr.device
    # Extract deterministic 8x8 RGB patches -> (N_patches, 192)
    def _to_patches(imgs: Tensor, max_imgs: int) -> Tensor:
        sub = imgs[: min(max_imgs, imgs.shape[0])]
        # Unfold into non-overlapping 8x8 patches: (B, 3, 4, 4, 8, 8) -> (B*16, 192)
        p = sub.unfold(2, 8, 8).unfold(3, 8, 8).permute(0, 2, 3, 1, 4, 5).reshape(-1, 3 * 8 * 8)
        return p.contiguous()

    p_tr = _to_patches(x_tr, 16 if smoke else 2000)
    p_va = _to_patches(x_va, 8 if smoke else 500)
    data_range = float((p_va.max() - p_va.min()).clamp_min(1.0).item())

    # Train 3-block SV-AE Teacher (D=16)
    torch.manual_seed(seed)
    teacher = _PatchSVAEModel(patch_dim=192, V=16 if smoke else 32, D=16, n_blocks=2 if smoke else 3, svd_method="auto").to(device).train()
    t_opt = torch.optim.Adam(teacher.parameters(), lr=1e-3)
    gen = torch.Generator(device=device).manual_seed(seed + 11)
    t_steps = max(2, steps // 2)
    for _ in range(t_steps):
        idx = torch.randint(0, p_tr.shape[0], (batch_size,), generator=gen, device=device)
        pb = p_tr[idx]
        t_opt.zero_grad(set_to_none=True)
        rec, _ = teacher(pb)
        F.mse_loss(rec, pb).backward()
        t_opt.step()
    teacher.eval()
    with torch.no_grad():
        rec_t, m_t_va = teacher(p_va)
        t_mse = float(F.mse_loss(rec_t, p_va).item())
        t_psnr = 10.0 * math.log10((data_range * data_range) / max(t_mse, 1e-12))

    # Student arms: 1-block compact SV-AE student
    arms = [
        ("recon_mse_only", "mse", "auto"),
        ("naive_euclidean_procrustes_control", "naive", "auto"),
        ("orientation_tensor_triton_svd", "orient", "auto"),
        ("orientation_tensor_torch_svd", "orient", "torch"),
    ]
    rows: List[Dict[str, Any]] = [
        {
            "arm": "teacher_3block_svae_D16",
            "val_psnr_db": round(t_psnr, 3),
            "val_mse": round(t_mse, 6),
            "latent_erank": round(effective_rank(m_t_va.reshape(-1, 16)[: min(2048, m_t_va.shape[0] * m_t_va.shape[1])]), 2),
            "sign_flip_err": 0.0,
            "step_ms_median": 0.0,
            "loss_ms_median": 0.0,
            "nonfinite_steps": 0,
        }
    ]
    for arm_name, mode, svd_m in arms:
        cleanup_gpu()
        torch.manual_seed(seed + 7)
        student = _PatchSVAEModel(patch_dim=192, V=16 if smoke else 32, D=16, n_blocks=1, svd_method=svd_m).to(device).train()
        opt = torch.optim.Adam(student.parameters(), lr=1.5e-3)
        ot_loss = OrientationTensorRelationalLoss(16, svd_method=svd_m, compute_dtype="fp32").to(device).train()
        naive_loss = NaiveEuclideanSVAELoss().to(device).train()

        g_arm = torch.Generator(device=device).manual_seed(seed + 33)
        step_times: List[float] = []
        loss_times: List[float] = []
        nonfinite = 0
        for _ in range(steps):
            idx = torch.randint(0, p_tr.shape[0], (batch_size,), generator=g_arm, device=device)
            pb = p_tr[idx]
            with torch.no_grad():
                _, mt = teacher(pb)
            _sync_cuda()
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            rec, ms = student(pb)
            loss_rec = F.mse_loss(rec, pb)
            _sync_cuda()
            tl0 = time.perf_counter()
            if mode == "mse":
                loss_dist = loss_rec.new_zeros(())
            elif mode == "naive":
                loss_dist = 0.25 * naive_loss(ms, mt)
            else:
                loss_dist = 0.25 * ot_loss(ms, mt)
            _sync_cuda()
            loss_times.append((time.perf_counter() - tl0) * 1000.0)
            loss = loss_rec + loss_dist
            if not torch.isfinite(loss):
                nonfinite += 1
                continue
            loss.backward()
            opt.step()
            _sync_cuda()
            step_times.append((time.perf_counter() - t0) * 1000.0)

        student.eval()
        ot_loss.eval()
        with torch.no_grad():
            rec_s, m_s_va = student(p_va)
            vmse = float(F.mse_loss(rec_s, p_va).item())
            vpsnr = 10.0 * math.log10((data_range * data_range) / max(vmse, 1e-12))
            er = effective_rank(m_s_va.reshape(-1, 16)[: min(2048, m_s_va.shape[0] * m_s_va.shape[1])])
            # Sign-flip gauge invariance verification on real validation latents
            signs = torch.where(torch.rand((m_s_va.shape[0], m_s_va.shape[1], 1), device=device) < 0.5, -1.0, 1.0)
            if mode == "naive":
                sf_err = abs(float(naive_loss(m_s_va[:64], m_t_va[:64]).item()) - float(naive_loss(m_s_va[:64] * signs[:64], m_t_va[:64]).item()))
            elif mode == "orient":
                sf_err = abs(float(ot_loss(m_s_va[:64], m_t_va[:64]).item()) - float(ot_loss(m_s_va[:64] * signs[:64], m_t_va[:64]).item()))
            else:
                sf_err = 0.0

        step_times.sort()
        loss_times.sort()
        rows.append(
            {
                "arm": arm_name,
                "val_psnr_db": round(vpsnr, 3),
                "val_mse": round(vmse, 6),
                "latent_erank": round(er, 2),
                "sign_flip_err": round(sf_err, 8),
                "step_ms_median": round(step_times[len(step_times) // 2], 3) if step_times else 0.0,
                "loss_ms_median": round(loss_times[len(loss_times) // 2], 3) if loss_times else 0.0,
                "nonfinite_steps": nonfinite,
            }
        )
    return rows


def run_procrustes_e2_e3_e4_distillation(
    params: Optional[Dict[str, Any]] = None,
    profile: Optional[GPUProfile] = None,
    cache_dir: str = "./data_cache",
) -> Dict[str, Any]:
    """Run E2 (online relational SVD distillation), E3 (heterogeneous multi-teacher consensus), and E4 (SV-AE)."""
    params = dict(params or {})
    profile = profile or detect_gpu_profile()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dt = get_amp_dtype(profile) if device.type == "cuda" else torch.float32
    opt_compute_dt = "bf16" if (device.type == "cuda" and profile.supports_bf16) else "fp32"
    smoke = bool(params.get("smoke", device.type != "cuda"))

    teacher_steps = int(params.get("teacher_steps", 4 if smoke else 1000))
    e2_steps = int(params.get("e2_steps", 4 if smoke else 1000))
    e3_steps = int(params.get("e3_steps", 4 if smoke else 1000))
    e4_steps = int(params.get("e4_steps", 4 if smoke else 500))
    batch_size = int(params.get("batch_size", 16 if smoke else 128))
    student_base_c = 16 if smoke else 32

    x_tr, y_tr, x_va, y_va, ds_name = _load_cifar10_tensors(cache_dir, device=device, smoke=smoke)

    # 1. Train 3 genuinely heterogeneous NorMuonNS8 teachers (shared across E2 & E3!)
    t_res, acc_res = _train_cifar_teacher(
        lambda: _CIFARResNet18(10, base_c=16 if smoke else 64),
        x_tr, y_tr, x_va, y_va, steps=teacher_steps, batch_size=batch_size, amp_dt=amp_dt, opt_compute_dt=opt_compute_dt, seed=42,
    )
    t_vit, acc_vit = _train_cifar_teacher(
        lambda: _CIFARViT(32, 4, dim=64 if smoke else 384, depth=2 if smoke else 8, n_heads=4 if smoke else 6),
        x_tr, y_tr, x_va, y_va, steps=teacher_steps, batch_size=batch_size, amp_dt=amp_dt, opt_compute_dt=opt_compute_dt, seed=42,
    )
    t_cnx, acc_cnx = _train_cifar_teacher(
        lambda: _ConvNeXtTeacher(dim=64 if smoke else 256, depth=2 if smoke else 6),
        x_tr, y_tr, x_va, y_va, steps=teacher_steps, batch_size=batch_size, amp_dt=amp_dt, opt_compute_dt=opt_compute_dt, seed=42,
    )

    f_res_tr = _extract_features(t_res, x_tr, amp_dt)
    f_res_va = _extract_features(t_res, x_va, amp_dt)
    f_vit_tr = _extract_features(t_vit, x_tr, amp_dt)
    f_vit_va = _extract_features(t_vit, x_va, amp_dt)
    f_cnx_tr = _extract_features(t_cnx, x_tr, amp_dt)
    f_cnx_va = _extract_features(t_cnx, x_va, amp_dt)
    res_head = t_res.head.eval()
    for p in res_head.parameters():
        p.requires_grad_(False)
    del t_vit, t_cnx
    cleanup_gpu()

    # --- E2: Online Differentiable Whitened Block-Procrustes & WR-SVD Distillation ---
    e2_specs = [
        ("procrustes_only_control", "procrustes_only", "adamw", 42),
        ("affinity_kl_unwhitened", "affinity_kl", "adamw", 42),
        ("feature_mse", "feature_mse", "adamw", 42),
        ("infonce_baseline", "infonce", "adamw", 42),
        ("infonce_plus_legacy_fp64_proc", "infonce_legacy_fp64_proc", "adamw", 42),
        ("infonce_plus_triton_wblock_diff", "infonce_triton_wblock_diff", "adamw", 42),
        ("infonce_plus_triton_wblock_sg", "infonce_triton_wblock_sg", "adamw", 42),
        ("infonce_plus_wr_svd", "infonce_wr_svd", "adamw", 42),
        ("infonce_baseline_normuon", "infonce", "normuon", 42),
        ("ref_pinned_wr_svd_normuon", "ref_pinned_wr_svd", "normuon", 42),
    ]
    if not smoke:
        # 2nd-seed replication on key head-to-head arms
        e2_specs.extend([
            ("infonce_baseline_s43", "infonce", "adamw", 43),
            ("infonce_plus_triton_wblock_diff_s43", "infonce_triton_wblock_diff", "adamw", 43),
            ("infonce_plus_wr_svd_s43", "infonce_wr_svd", "adamw", 43),
            ("ref_pinned_wr_svd_normuon_s43", "ref_pinned_wr_svd", "normuon", 43),
        ])

    e2_rows: List[Dict[str, Any]] = []
    for name, lkind, okind, sd in e2_specs:
        e2_rows.append(
            _run_student_distill_arm(
                name, lkind, okind,
                x_tr=x_tr, y_tr=y_tr, x_va=x_va, y_va=y_va,
                t_tr=f_res_tr, t_va=f_res_va, teacher_head=res_head,
                steps=e2_steps, batch_size=batch_size, student_base_c=student_base_c,
                amp_dt=amp_dt, opt_compute_dt=opt_compute_dt, seed=sd,
            )
        )

    # --- E3: Cross-Architecture Multi-Teacher Consensus (ResNet-18 + ViT-Small + ConvNeXt) ---
    n_fit_e3 = min(x_tr.shape[0], 48 if smoke else 20000)
    t_fit = {"resnet": f_res_tr[:n_fit_e3], "vit": f_vit_tr[:n_fit_e3], "convnext": f_cnx_tr[:n_fit_e3]}
    t_tr_all = {"resnet": f_res_tr, "vit": f_vit_tr, "convnext": f_cnx_tr}
    t_va_all = {"resnet": f_res_va, "vit": f_vit_va, "convnext": f_cnx_va}
    d_ref = f_res_tr.shape[1]

    # Build consensus targets strictly from fit-split alignment maps!
    def _pad_to(X: Tensor, d: int) -> Tensor:
        if X.shape[1] == d:
            return F.normalize(X.float(), dim=-1)
        pad = X.new_zeros((X.shape[0], d - X.shape[1]), dtype=torch.float32)
        return F.normalize(torch.cat([X.float(), pad], dim=-1), dim=-1)

    naive_tr = F.normalize((_pad_to(f_res_tr, d_ref) + _pad_to(f_vit_tr, d_ref) + _pad_to(f_cnx_tr, d_ref)) / 3.0, dim=-1)
    naive_va = F.normalize((_pad_to(f_res_va, d_ref) + _pad_to(f_vit_va, d_ref) + _pad_to(f_cnx_va, d_ref)) / 3.0, dim=-1)

    gpa_tr, _ = build_gpa_consensus(t_fit, t_tr_all, n_iters=5, target_dim=min(f_res_tr.shape[1], f_vit_tr.shape[1], f_cnx_tr.shape[1]))
    gpa_va, _ = build_gpa_consensus(t_fit, t_va_all, n_iters=5, target_dim=gpa_tr.shape[1])

    refpin_tr, _ = build_reference_pinned_consensus(t_fit, t_tr_all, ref_name="resnet", lam=0.05, alpha=0.5, unwhiten_to_ref=True)
    refpin_va, _ = build_reference_pinned_consensus(t_fit, t_va_all, ref_name="resnet", lam=0.05, alpha=0.5, unwhiten_to_ref=True)

    relspec_tr, _ = build_relational_svd_spectrum_consensus(t_fit, t_tr_all, ref_name="resnet", lam=0.05, alpha=0.5, spectrum_boost_gamma=0.35)
    relspec_va, _ = build_relational_svd_spectrum_consensus(t_fit, t_va_all, ref_name="resnet", lam=0.05, alpha=0.5, spectrum_boost_gamma=0.35)

    gen_null = torch.Generator(device=device).manual_seed(4242)
    shuf_perm = torch.randperm(f_res_tr.shape[0], generator=gen_null, device=device)

    e3_targets = [
        ("best_single_teacher_resnet18", f_res_tr, f_res_va, res_head),
        ("naive_unwhitened_avg", naive_tr, naive_va, res_head),
        ("gpa_running_mean_consensus", gpa_tr, gpa_va, None),
        ("ref_pinned_whitened_consensus", refpin_tr, refpin_va, res_head),
        ("relational_svd_spectrum_consensus", relspec_tr, relspec_va, res_head),
        ("shuffled_teacher_null", refpin_tr[shuf_perm], refpin_va, res_head),
    ]
    e3_target_stats: List[Dict[str, Any]] = []
    e3_rows: List[Dict[str, Any]] = []
    for tname, tgt_tr, tgt_va, thead in e3_targets:
        t_er = effective_rank(tgt_va[: min(2048, tgt_va.shape[0])])
        t_sc = mean_self_cosine(tgt_va)
        e3_target_stats.append({"target": tname, "dim": int(tgt_va.shape[1]), "target_erank": round(t_er, 2), "target_self_cos": round(t_sc, 5)})
        row = _run_student_distill_arm(
            tname, "infonce_wr_svd", "normuon",
            x_tr=x_tr, y_tr=y_tr, x_va=x_va, y_va=y_va,
            t_tr=tgt_tr, t_va=tgt_va, teacher_head=thead,
            steps=e3_steps, batch_size=batch_size, student_base_c=student_base_c,
            amp_dt=amp_dt, opt_compute_dt=opt_compute_dt, seed=42,
        )
        # Also record exact frame gap directly against ResNet-18 reference frame on held-out test set
        row["target_erank"] = round(t_er, 2)
        row["target_self_cos"] = round(t_sc, 5)
        e3_rows.append(row)

    # --- E4: Gauge-Invariant SV-AE Relational Procrustes Distillation ---
    e4_rows = _run_e4_svae_distill(x_tr, x_va, steps=e4_steps, batch_size=batch_size, smoke=smoke, seed=42)

    all_nonfinite = sum(int(r.get("nonfinite_steps", 0)) for r in (e2_rows + e3_rows + e4_rows))
    return {
        "passed": all_nonfinite == 0,
        "dataset": ds_name,
        "gpu_tier": profile.tier,
        "device_name": profile.device_name,
        "teachers": {
            "resnet18_acc": round(acc_res, 2),
            "resnet18_erank": round(effective_rank(f_res_va[: min(2048, f_res_va.shape[0])]), 2),
            "resnet18_self_cos": round(mean_self_cosine(f_res_va), 5),
            "vit_small_acc": round(acc_vit, 2),
            "vit_small_erank": round(effective_rank(f_vit_va[: min(2048, f_vit_va.shape[0])]), 2),
            "vit_small_self_cos": round(mean_self_cosine(f_vit_va), 5),
            "convnext_acc": round(acc_cnx, 2),
            "convnext_erank": round(effective_rank(f_cnx_va[: min(2048, f_cnx_va.shape[0])]), 2),
            "convnext_self_cos": round(mean_self_cosine(f_cnx_va), 5),
        },
        "e2_rows": e2_rows,
        "e3_target_stats": e3_target_stats,
        "e3_rows": e3_rows,
        "e4_rows": e4_rows,
    }


__all__ = [
    "run_procrustes_e1_timing_and_sweep",
    "run_procrustes_e2_e3_e4_distillation",
]
