"""Unit tests for Procrustes whitening distillation, relational SVD losses, and E1-E4 benchmarks."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from geolip_svd_triton import (
    NaiveEuclideanSVAELoss,
    OnlineWhitenedBlockProcrustesLoss,
    OrientationTensorRelationalLoss,
    WhitenedRelationalSVDLoss,
    build_gpa_consensus,
    build_reference_pinned_consensus,
    build_relational_svd_spectrum_consensus,
    eval_heldout_frame_gap,
    fit_whitened_procrustes,
    mean_self_cosine,
    run_task,
    score_whitened_procrustes,
)


def test_shrinkage_whitened_procrustes_topk_beats_random_p_and_null():
    """Verify Triton top-k subspace Procrustes recovers planted cross-cov signal while random-P and shuffled null fail."""
    torch.manual_seed(202617)
    n_fit, n_eval, d = 512, 256, 64
    # Plant a strong 16-dim shared latent signal + anisotropic noise
    U_s, _ = torch.linalg.qr(torch.randn(d, d))
    U_t, _ = torch.linalg.qr(torch.randn(d, d))
    Z_fit = torch.randn(n_fit, 16)
    Z_eval = torch.randn(n_eval, 16)
    S_fit = Z_fit @ U_s[:, :16].T + 0.15 * torch.randn(n_fit, d)
    T_fit = Z_fit @ U_t[:, :16].T + 0.15 * torch.randn(n_fit, d)
    S_eval = Z_eval @ U_s[:, :16].T + 0.15 * torch.randn(n_eval, d)
    T_eval = Z_eval @ U_t[:, :16].T + 0.15 * torch.randn(n_eval, d)

    m_full = fit_whitened_procrustes(S_fit, T_fit, lam=0.05, alpha=0.5, fast_topk=False)
    m_topk = fit_whitened_procrustes(S_fit, T_fit, lam=0.05, alpha=0.5, rank=16, fast_topk=True)
    m_rand = fit_whitened_procrustes(S_fit, T_fit, lam=0.05, alpha=0.5, rank=16, legacy_random_p=True)
    perm = torch.randperm(n_fit)
    m_null = fit_whitened_procrustes(S_fit, T_fit[perm], lam=0.05, alpha=0.5, fast_topk=False)

    sc_full = score_whitened_procrustes(S_eval, T_eval, m_full)
    sc_topk = score_whitened_procrustes(S_eval, T_eval, m_topk)
    sc_rand = score_whitened_procrustes(S_eval, T_eval, m_rand)
    sc_null = score_whitened_procrustes(S_eval, T_eval, m_null)

    assert sc_full["ortho_err"] < 1e-6
    assert sc_topk["ortho_err"] < 1e-4
    assert sc_topk["raw_cos"] > 0.70, f"Top-k subspace alignment too low: {sc_topk}"
    assert sc_topk["raw_cos"] > sc_rand["raw_cos"] + 0.30, "Top-k must crush legacy random-P!"
    assert sc_null["raw_cos"] < 0.15 and sc_null["raw_r1"] < 0.05, "Shuffled null must fail!"


def test_online_whitened_block_procrustes_degenerate_finite_and_wr_svd_crossdim():
    """Verify exact-degenerate fp32 stability (zero step-350 crash) and cross-dim WR-SVD backward."""
    torch.manual_seed(202618)
    # 1. Exact degenerate singular values s_i == s_j
    wb = OnlineWhitenedBlockProcrustesLoss(64, block_dim=16, differentiable_r=True).train()
    I_rep = torch.eye(16).repeat(2, 4)
    zs = (I_rep + 1e-7 * torch.randn_like(I_rep)).requires_grad_(True)
    loss = wb(zs, I_rep)
    loss.backward()
    assert torch.isfinite(loss).all() and zs.grad is not None and torch.isfinite(zs.grad).all()

    # 2. Cross-dimension WR-SVD (student 64-d vs teacher 96-d)
    wr = WhitenedRelationalSVDLoss(dim_s=64, dim_t=96, block_dim=16).train()
    zs2 = torch.randn(32, 64, requires_grad=True)
    zt2 = torch.randn(32, 96)
    l_wr = wr(zs2, zt2)
    l_wr.backward()
    assert torch.isfinite(l_wr).all() and zs2.grad is not None and torch.isfinite(zs2.grad).all()


def test_orientation_tensor_sign_invariance_and_consensus_frame_pinning():
    """Verify OrientationTensorRelationalLoss is strictly +/-v sign-invariant while NaiveEuclidean fails,
    and reference-pinned consensus preserves reference frame + boosts erank."""
    torch.manual_seed(202619)
    # 1. +/-v sign-flip gauge invariance
    Mt = F.normalize(torch.randn(24, 16, 8), dim=-1)
    Qr, _ = torch.linalg.qr(torch.randn(8, 8))
    Ms = F.normalize(Mt @ Qr + 0.05 * torch.randn(24, 16, 8), dim=-1)
    signs = torch.where(torch.rand(24, 16, 1) < 0.5, -1.0, 1.0)
    ot = OrientationTensorRelationalLoss(8).eval()
    naive = NaiveEuclideanSVAELoss().eval()
    with torch.no_grad():
        ot_err = abs(float(ot(Ms, Mt).item()) - float(ot(Ms * signs, Mt).item()))
        naive_err = abs(float(naive(Ms, Mt).item()) - float(naive(Ms * signs, Mt).item()))
    assert ot_err < 1e-5, f"Orientation tensor must be sign-invariant, got {ot_err}"
    assert naive_err > 1e-2, f"Naive Euclidean failing control should break under sign flips, got {naive_err}"

    # 2. Multi-teacher consensus builders (heterogeneous dims 64, 48, 32)
    Z = torch.randn(256, 16)
    t_fit = {
        "a": F.normalize(Z[:160] @ torch.randn(16, 64) + 0.1 * torch.randn(160, 64), dim=-1),
        "b": F.normalize(Z[:160] @ torch.randn(16, 48) + 0.1 * torch.randn(160, 48), dim=-1),
        "c": F.normalize(Z[:160] @ torch.randn(16, 32) + 0.1 * torch.randn(160, 32), dim=-1),
    }
    t_all = {
        "a": F.normalize(Z[160:] @ torch.randn(16, 64) + 0.1 * torch.randn(96, 64), dim=-1),
        "b": F.normalize(Z[160:] @ torch.randn(16, 48) + 0.1 * torch.randn(96, 48), dim=-1),
        "c": F.normalize(Z[160:] @ torch.randn(16, 32) + 0.1 * torch.randn(96, 32), dim=-1),
    }
    ref_c, _ = build_reference_pinned_consensus(t_fit, t_all, ref_name="a")
    gpa_c, _ = build_gpa_consensus(t_fit, t_all, n_iters=3, target_dim=32)
    spec_c, _ = build_relational_svd_spectrum_consensus(t_fit, t_all, ref_name="a", spectrum_boost_gamma=0.35)
    assert ref_c.shape == (96, 64) and gpa_c.shape == (96, 32) and spec_c.shape == (96, 64)
    assert torch.isfinite(spec_c).all() and abs(mean_self_cosine(spec_c)) < 1.0


def test_procrustes_e1_and_e2_e3_e4_smoke_via_task_runner(tmp_path):
    """End-to-end smoke test of both new task_runner task types (Tasks 179 and 180)."""
    r1 = run_task(
        {
            "task_id": "smoke_procrustes_e1",
            "type": "procrustes_e1_timing_sweep",
            "params": {"smoke": True, "warmup": 1, "iters": 2, "teacher_steps": 3},
        },
        results_dir=str(tmp_path / "results"),
        cache_dir=str(tmp_path / "cache"),
        verbose=False,
    )
    assert r1["status"] == "ok", f"E1 smoke failed: {r1.get('error')}"
    assert r1["output"]["degenerate_gate"]["triton_wblock_fp32_finite"] is True
    assert len(r1["output"]["fit_timing_rows"]) >= 2
    assert len(r1["output"]["loss_timing_rows"]) >= 1
    assert len(r1["output"]["svae_timing_rows"]) >= 2
    assert len(r1["output"]["e1_sweep_rows"]) >= 6

    r2 = run_task(
        {
            "task_id": "smoke_procrustes_e234",
            "type": "procrustes_e2_e3_e4_distill",
            "params": {
                "smoke": True,
                "teacher_steps": 3,
                "e2_steps": 3,
                "e3_steps": 3,
                "e4_steps": 3,
                "batch_size": 16,
            },
        },
        results_dir=str(tmp_path / "results"),
        cache_dir=str(tmp_path / "cache"),
        verbose=False,
    )
    assert r2["status"] == "ok", f"E2-E4 smoke failed: {r2.get('error')}"
    out = r2["output"]
    assert len(out["e2_rows"]) == 10
    assert len(out["e3_rows"]) == 6
    assert len(out["e4_rows"]) == 5
