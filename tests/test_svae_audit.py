"""Unit tests for geolip_svd_triton.svae_audit (CPU-safe, zero HF download)."""

from __future__ import annotations

import torch

from geolip_svd_triton.svae_audit import (
    AuditPatchSVAE,
    batched_procrustes_align,
    cell14_random_noise,
    compute_patch_seam_ratio,
    compute_weight_drift,
    cv_of_matrix,
    effective_rank_svae,
    extract_alpha_profile,
    generate_16_noise,
    probe_u5_projective_codebook,
    recon_quality_metrics,
)


def test_audit_patch_svae_state_dict_keys_and_forward_backward():
    m = AuditPatchSVAE(V=32, D=4, ps=8, hidden=32, depth=2, n_cross=2, svd_engine="gram_eigh_fp64")
    keys = set(m.state_dict().keys())
    expected_prefixes = {
        "enc_in.weight",
        "enc_out.weight",
        "dec_in.weight",
        "dec_out.weight",
        "enc_blocks.0.0.weight",
        "dec_blocks.0.0.weight",
        "cross_attn.0.qkv.weight",
        "cross_attn.0.alpha_logits",
        "boundary_smooth.net.0.weight",
    }
    assert expected_prefixes.issubset(keys)

    x = torch.randn(2, 3, 16, 16)
    for eng in ("gram_eigh_fp64", "torch_svd_fp64", "triton_factored_fp64", "triton_factored_fp32"):
        m.svd_engine = eng
        m.zero_grad(set_to_none=True)
        out = m(x)
        assert out["recon"].shape == x.shape
        assert out["svd"]["S"].shape == (2, 4, 4)
        out["recon"].pow(2).mean().backward()
        assert m.enc_out.weight.grad is not None
        assert torch.isfinite(m.enc_out.weight.grad).all()


def test_u5_projective_codebook_and_procrustes_and_drift():
    # Build synthetic exact antipodal pairs on S^3
    torch.manual_seed(0)
    base = torch.randn(16, 4)
    base = base / base.norm(dim=1, keepdim=True)
    M_antipodal = torch.cat([base, -base], dim=0).unsqueeze(0).expand(4, -1, -1)
    u5 = probe_u5_projective_codebook(M_antipodal, uniform_samples=512, seed=0)
    assert u5["n_pairs"] == 16
    assert u5["n_axes"] == 16
    assert u5["pair_frac"] == 1.0

    # Procrustes exact rotation recovery
    A = torch.randn(3, 32, 6, dtype=torch.float64)
    Q, _ = torch.linalg.qr(torch.randn(3, 6, 6, dtype=torch.float64))
    B = torch.bmm(A, Q)
    R, rel_err, _ = batched_procrustes_align(A.float(), B.float())
    assert rel_err < 1e-5
    assert (R.double() - Q).abs().max().item() < 1e-4

    # Weight drift identity vs perturbed
    m1 = AuditPatchSVAE(V=16, D=4, ps=8, hidden=16, depth=1, n_cross=1)
    m2 = AuditPatchSVAE(V=16, D=4, ps=8, hidden=16, depth=1, n_cross=1)
    m2.load_state_dict(m1.state_dict())
    d0 = compute_weight_drift(m1, m2)
    assert d0["summary"]["all_params"]["rel_l2"] == 0.0
    assert d0["summary"]["all_params"]["cos_sim"] == 1.0
    with torch.no_grad():
        m2.dec_out.weight.add_(0.1)
    d1 = compute_weight_drift(m1, m2)
    assert d1["summary"]["encoder_total"]["rel_l2"] == 0.0
    assert d1["summary"]["decoder_total"]["rel_l2"] > 0.0

    ap = extract_alpha_profile(m1)
    assert len(ap["layers"]) == 1
    assert len(ap["layers"][0]["values"]) == 4


def test_noise_generators_and_spectral_helpers():
    for ntype in range(16):
        imgs = generate_16_noise(ntype, n=2, s=32, seed=7)
        assert imgs.shape == (2, 3, 32, 32)
        assert torch.isfinite(imgs).all()
        assert imgs.abs().max().item() <= 4.0001
    clean = torch.randn(4, 3, 32, 32)
    noisy = cell14_random_noise(clean, seed=9)
    assert noisy.shape == clean.shape and torch.isfinite(noisy).all()
    assert cv_of_matrix(torch.randn(64, 16), n_samples=50, seed=1) > 0.0
    assert float(effective_rank_svae(torch.ones(2, 16)).mean().item()) > 15.9


def test_recon_quality_metrics_and_seam_detector():
    # Identical image -> perfect PSNR, SSIM=1, sharpness=1
    x = torch.randn(2, 3, 64, 64) * 0.5
    m_id = recon_quality_metrics(x, x, patch_size=16)
    assert m_id["psnr_db"] >= 100.0
    assert m_id["ssim"] > 0.999
    assert abs(m_id["sharpness_ratio"] - 1.0) < 1e-4

    # Blocky 16x16 patch image should spike seam_ratio well above 1.0
    blocky = torch.zeros(1, 3, 64, 64)
    for by in range(4):
        for bx in range(4):
            val = 0.8 if (bx + by) % 2 == 0 else 0.2
            blocky[:, :, by * 16 : (by + 1) * 16, bx * 16 : (bx + 1) * 16] = val
    blocky = blocky + torch.randn_like(blocky) * 0.01
    assert compute_patch_seam_ratio(blocky, patch_size=16) > 5.0
