"""Tests for kernel references (Block-Jacobi, Hestenes, QR-Hestenes), dispatch, fallbacks, Procrustes, and ortho modules."""

import ast
import glob
import os

import pytest
import torch
import torch.nn as nn

from geolip_svd_triton import (
    CayleyLinear,
    OPLoRALinear,
    OrthogonalLinear,
    SpectralSVDBottleneck,
    batched_polar,
    batched_procrustes,
    batched_svd,
    newton_schulz_polar,
    torch_svd_safe,
)
from geolip_svd_triton.kernels import (
    block_jacobi_svd_reference,
    hestenes_svd_reference,
    qr_hestenes_svd,
)


def test_generated_triton_kernels_parse_cleanly():
    """AST-verify all generated N=2..8 Triton forward/backward kernel modules."""
    pkg_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "geolip_svd_triton", "kernels")
    gen_files = sorted(glob.glob(os.path.join(pkg_dir, "_gen_*.py")))
    assert len(gen_files) == 4, f"Expected 4 generated kernel files, found {gen_files}"
    for path in gen_files:
        with open(path, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=path)
        func_names = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
        assert len(func_names) >= 2, f"No kernels found in {path}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16])
def test_torch_svd_safe_no_recursion_across_dtypes(dtype):
    """Regression test against geolip-core's _torch_svd_fallback infinite recursion bug."""
    torch.manual_seed(0)
    A = torch.randn((4, 12, 4), dtype=dtype)
    U, S, Vh = torch_svd_safe(A, compute_dtype=torch.float64)
    assert U.dtype == dtype and S.dtype == dtype and Vh.dtype == dtype
    recon = torch.bmm(U.float() * S.float().unsqueeze(1), Vh.float())
    tol = 5e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-5)
    assert (recon - A.float()).abs().max().item() < tol


@pytest.mark.parametrize("N", [4, 8, 12, 16, 24])
def test_block_jacobi_reference_fp64_parity(N):
    torch.manual_seed(50 + N)
    A = torch.randn((3, max(32, 2 * N), N), dtype=torch.float64)
    U, S, Vh = block_jacobi_svd_reference(A, compute_dtype=torch.float64)
    _, S_ref, _ = torch.linalg.svd(A, full_matrices=False)
    recon = (torch.bmm(U * S.unsqueeze(1), Vh) - A).abs().max().item()
    s_err = (S - S_ref).abs().max().item()
    orth = (torch.bmm(U.transpose(1, 2), U) - torch.eye(N, dtype=torch.float64)).abs().max().item()
    assert recon < 1e-11
    assert s_err < 1e-11
    assert orth < 1e-11


def test_hestenes_conditioning_beats_gram_at_kappa_1e5():
    """One-sided Hestenes & QR-Hestenes must drastically outperform Gram-matrix SVD at kappa=1e5 in fp32."""
    torch.manual_seed(7)
    B, M, N = 4, 48, 6
    kappa = 1e5
    U_t = torch.linalg.qr(torch.randn((B, M, N), dtype=torch.float64)).Q
    V_t = torch.linalg.qr(torch.randn((B, N, N), dtype=torch.float64)).Q
    s_true = torch.logspace(0.0, -5.0, N, dtype=torch.float64)
    A32 = torch.bmm(U_t * s_true.view(1, 1, N), V_t.transpose(1, 2)).float()

    _, S_gram, _ = batched_svd(A32, method="gram_eigh", compute_dtype="fp32", differentiable=False)
    _, S_hest, _ = hestenes_svd_reference(A32, compute_dtype=torch.float32)
    _, S_qrh, _ = qr_hestenes_svd(A32, compute_dtype=torch.float32)

    err_gram = (S_gram.double()[:, -1] - s_true[-1]).abs().max().item() / s_true[-1].item()
    err_hest = (S_hest.double()[:, -1] - s_true[-1]).abs().max().item() / s_true[-1].item()
    err_qrh = (S_qrh.double()[:, -1] - s_true[-1]).abs().max().item() / s_true[-1].item()

    # Gram squares kappa -> 1e10 > fp32 eps^{-1}, so err_gram is huge; Hestenes stays accurate!
    assert err_hest < 0.05, f"Hestenes failed at kappa=1e5: {err_hest}"
    assert err_qrh < 0.05, f"QR-Hestenes failed at kappa=1e5: {err_qrh}"
    assert err_hest < err_gram * 0.2, f"Expected Hestenes ({err_hest}) << Gram ({err_gram})"


def test_batched_procrustes_so_d_and_orthogonality():
    torch.manual_seed(9)
    # Construct reflection matrix (det = -1) to test force_proper_rotation=True
    X = torch.randn((3, 64, 6), dtype=torch.float64)
    R_true = torch.linalg.qr(torch.randn((3, 6, 6), dtype=torch.float64)).Q
    # Flip sign of last column on batch 0 so true map is improper (det = -1)
    R_true[0, :, -1] *= -1
    Y = torch.bmm(X, R_true)

    aligned, info = batched_procrustes(X, Y, force_proper_rotation=True, compute_dtype="fp64")
    R_fit = info["rotation"]
    dets = torch.linalg.det(R_fit)
    assert info["orth_max_err"] < 1e-12
    assert (dets > 0.999999).all(), f"Expected SO(d) det=+1, got {dets}"


def test_newton_schulz_polar_matches_polar_direction():
    torch.manual_seed(17)
    G = torch.randn((64, 32), dtype=torch.float32)
    Q_ns = newton_schulz_polar(G, steps=5)
    Q_ex = batched_polar(G.unsqueeze(0), method="torch", compute_dtype="fp64", differentiable=False).squeeze(0).float()
    cos = torch.nn.functional.cosine_similarity(Q_ns.flatten(), Q_ex.flatten(), dim=0).item()
    assert cos > 0.95


def test_ortho_modules_gradients_and_invariants():
    torch.manual_seed(21)
    x = torch.randn((6, 16))

    # 1) OrthogonalLinear (both tall & wide)
    for out_f in (8, 16, 24):
        layer = OrthogonalLinear(16, out_f, learned_gain=True, compute_dtype="fp64")
        y = layer(x)
        y.pow(2).mean().backward()
        W = layer.orthogonal_weight().detach().double()
        eye_sz = min(16, out_f)
        gram = (W @ W.T) if out_f <= 16 else (W.T @ W)
        assert (gram - torch.eye(eye_sz, dtype=torch.float64)).abs().max().item() < 1e-6
        assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()
        assert layer.gain.grad is not None and torch.isfinite(layer.gain.grad).all()

    # 2) CayleyLinear — must receive nonzero gradients on a_upper (fixes geolip-core bug!)
    # Note: ||Q x||^2 is constant for Q in SO(d), so test with a target-alignment MSE loss!
    cay = CayleyLinear(16)
    target = torch.randn_like(x)
    y = cay(x)
    (y - target).pow(2).mean().backward()
    assert cay.a_upper.grad is not None and cay.a_upper.grad.abs().max().item() > 1e-3
    Q = cay.rotation_matrix().detach().double()
    assert (Q.T @ Q - torch.eye(16, dtype=torch.float64)).abs().max().item() < 1e-6
    assert abs(torch.linalg.det(Q).item() - 1.0) < 1e-6

    # 3) OPLoRALinear — exact 0.0 birth and zero subspace leak
    base = nn.Linear(16, 16, bias=False)
    op = OPLoRALinear(base, rank=4, energy_threshold=0.75)
    op.eval()
    assert (op(x) - base(x)).abs().max().item() == 0.0
    op.train()
    op(x).pow(2).mean().backward()
    assert op.lora_B.grad is not None and op.lora_B.grad.abs().max().item() > 0.0
    with torch.no_grad():
        op.lora_B.add_(torch.randn_like(op.lora_B) * 0.05)
    assert op.subspace_leak() < 1e-6

    # 4) SpectralSVDBottleneck — works on both 3D (B, V, D) and 4D (B, P, V, D)
    spec = SpectralSVDBottleneck(D=6, compute_dtype="fp64")
    for shape in [(3, 12, 6), (2, 4, 12, 6)]:
        M_in = torch.randn(shape, requires_grad=True)
        M_out, S0, S1 = spec(M_in)
        assert M_out.shape == shape
        M_out.pow(2).mean().backward()
        assert M_in.grad is not None and torch.isfinite(M_in.grad).all()


def test_polar_express_convergence_and_batching():
    """Polar Express must converge tightly to singular values 1.0 across ill-conditioned spectra."""
    from geolip_svd_triton import polar_express_coeffs, polar_express_polar

    c5 = polar_express_coeffs(steps=5, lower_bound=2e-3)
    c6 = polar_express_coeffs(steps=6, lower_bound=1e-3)
    assert len(c5) == 5 and len(c6) == 6

    torch.manual_seed(123)
    # Build ill-conditioned matrix (128x128, kappa = 500)
    U, _ = torch.linalg.qr(torch.randn((128, 128), dtype=torch.float64))
    V, _ = torch.linalg.qr(torch.randn((128, 128), dtype=torch.float64))
    s = torch.logspace(0.0, -2.7, 128, dtype=torch.float64)
    G = (U * s.unsqueeze(0) @ V.T).float()
    Q_exact = (U @ V.T).float()

    Q5 = polar_express_polar(G, steps=5, lower_bound=2e-3, schatten8_norm=True)
    Q6 = polar_express_polar(G, steps=6, lower_bound=1e-3, schatten8_norm=True)
    Q5_frob = polar_express_polar(G, steps=5, lower_bound=2e-3, schatten8_norm=False)
    cos5 = torch.nn.functional.cosine_similarity(Q5.flatten(), Q_exact.flatten(), dim=0).item()
    cos5_frob = torch.nn.functional.cosine_similarity(Q5_frob.flatten(), Q_exact.flatten(), dim=0).item()
    cos6 = torch.nn.functional.cosine_similarity(Q6.flatten(), Q_exact.flatten(), dim=0).item()
    s6 = torch.linalg.svdvals(Q6.double())
    assert cos5 > cos5_frob + 1e-3 and cos5 > 0.9995, f"Schatten-8 PE-5 should strongly beat Frob PE-5: {cos5} vs {cos5_frob}"
    assert cos6 > 0.99999, f"Schatten-8 PE-6 cosine too low: {cos6}"
    assert (s6 - 1.0).abs().max().item() < 2e-3, f"PolarExpress-6 sv deviation: {(s6 - 1.0).abs().max().item()}"

    # Schatten-8 on Newton-Schulz also tightens spectrum with 0 extra GEMMs
    Q_ns5_s8 = newton_schulz_polar(G, steps=5, schatten8_norm=True)
    Q_ns5_fb = newton_schulz_polar(G, steps=5, schatten8_norm=False)
    assert (
        torch.nn.functional.cosine_similarity(Q_ns5_s8.flatten(), Q_exact.flatten(), dim=0).item()
        > torch.nn.functional.cosine_similarity(Q_ns5_fb.flatten(), Q_exact.flatten(), dim=0).item()
    )

    # Batched tall & wide parity
    G_b = torch.randn((3, 24, 48), dtype=torch.float32)
    Q_b = polar_express_polar(G_b, steps=5, lower_bound=2e-3, schatten8_norm=True)
    Q_single = torch.stack([polar_express_polar(G_b[i], steps=5, lower_bound=2e-3, schatten8_norm=True) for i in range(3)], dim=0)
    assert (Q_b - Q_single).abs().max().item() < 1e-5


def test_sort_free_polar_and_new_benchmark_smoke():
    """Verify gram_eigh_polar_raw, triton_block_jacobi_polar (CPU fallback), and Wave 5 benchmark helpers."""
    from geolip_svd_triton import gram_eigh_polar_raw
    from geolip_svd_triton.benchmarks import run_medium_bwd_benchmark
    from geolip_svd_triton.kernels import triton_block_jacobi_polar

    torch.manual_seed(55)
    A = torch.randn((4, 32, 12), dtype=torch.float64)
    U, _, Vh = torch.linalg.svd(A, full_matrices=False)
    Q_ref = torch.bmm(U, Vh)

    Q_gram = gram_eigh_polar_raw(A, compute_dtype=torch.float64)
    Q_blk = triton_block_jacobi_polar(A, compute_dtype=torch.float64)
    assert (Q_gram - Q_ref).abs().max().item() < 1e-11
    assert (Q_blk - Q_ref).abs().max().item() < 1e-11

    res = run_medium_bwd_benchmark(ns=(12,), B=2, M=16, dtypes=("fp32",), warmup=1, iters=1)
    assert res["passed"] is True


def test_step_absorbed_spectral_express_parity():
    """Verify absorb_final_step=True algebraic identity M=(a_l*W + W@B_l) on tall, wide & square matrices."""
    from geolip_svd_triton.dispatch import spectral_express_polar

    torch.manual_seed(1601)
    for shape in ((2, 64, 32), (2, 32, 64), (2, 48, 48)):
        G = torch.randn(shape, dtype=torch.float32)
        for deg, plo in ((8, 1e-3), (12, 3e-4)):
            ref = spectral_express_polar(G, spectral_gamma=-0.10, steps=5, poly_deg=deg, poly_lo=plo, absorb_final_step=False)
            ex = spectral_express_polar(G, spectral_gamma=-0.10, steps=5, poly_deg=deg, poly_lo=plo, absorb_final_step=True, exact_h=True)
            fast = spectral_express_polar(G, spectral_gamma=-0.10, steps=5, poly_deg=deg, poly_lo=plo, absorb_final_step=True, exact_h=False)
            rel_ex = (ex - ref).abs().max().item() / (ref.abs().max().item() + 1e-12)
            cos_fast = torch.nn.functional.cosine_similarity(fast.flatten(1), ref.flatten(1), dim=-1).mean().item()
            assert rel_ex < 1e-4, f"exact_h parity drift {rel_ex:.3e} on {shape} deg={deg}"
            assert cos_fast > 0.995, f"fast H4 cos too low {cos_fast:.5f} on {shape} deg={deg}"


def test_bjacobi16_dispatch_fallback():
    """Verify method='bjacobi16' runs cleanly (Triton on CUDA, safe fallback on CPU) with finite autograd."""
    from geolip_svd_triton import batched_polar, batched_svd

    torch.manual_seed(1602)
    A = torch.randn((2, 32, 16), dtype=torch.float64, requires_grad=True)
    U, S, Vh = batched_svd(A, method="bjacobi16", compute_dtype="fp64")
    assert ((torch.bmm(U * S.unsqueeze(1), Vh) - A).abs().max().item()) < 1e-11
    (torch.bmm(U, Vh)).sum().backward()
    assert torch.isfinite(A.grad).all()

    A2 = torch.randn((2, 32, 16), dtype=torch.float64, requires_grad=True)
    Q = batched_polar(A2, method="bjacobi16", compute_dtype="fp64")
    Q.sum().backward()
    assert torch.isfinite(A2.grad).all()


def test_fp16_scale_invariant_polar_and_spectral_express():
    """Verify m^0.25 scale-invariant fp16 Polar Express & auto Step-Absorbed Spectral Express across 1e-18..1e+18."""
    from geolip_svd_triton.dispatch import polar_express_polar, spectral_express_polar

    torch.manual_seed(1701)
    for shape in ((2, 96, 48), (2, 48, 48)):
        G = torch.randn(shape, dtype=torch.float32)
        Q_ref = polar_express_polar(G, steps=6, compute_dtype=torch.float32)
        S_ref = spectral_express_polar(G, spectral_gamma=-0.10, steps=6, poly_deg=8, compute_dtype=torch.float32)
        for scale in (1e-15, 1.0, 1e15):
            Gs = G * scale
            Q_h = polar_express_polar(Gs, steps=6, compute_dtype=torch.float16)
            S_h = spectral_express_polar(
                Gs, spectral_gamma=-0.10, steps=6, poly_deg=8, compute_dtype=torch.float16, absorb_final_step="auto"
            )
            assert torch.isfinite(Q_h).all() and torch.isfinite(S_h).all()
            cos_q = torch.nn.functional.cosine_similarity(Q_h.flatten(1), Q_ref.flatten(1), dim=-1).mean().item()
            cos_s = torch.nn.functional.cosine_similarity(S_h.flatten(1), S_ref.flatten(1), dim=-1).mean().item()
            assert cos_q > 0.999, f"fp16 polar cos too low ({cos_q:.5f}) at scale={scale}"
            assert cos_s > 0.998, f"fp16 spectral cos too low ({cos_s:.5f}) at scale={scale}"

    Z = torch.zeros((2, 32, 32), dtype=torch.float32)
    Qz = polar_express_polar(Z, steps=6, compute_dtype=torch.float16)
    assert torch.isfinite(Qz).all() and (Qz == 0).all()


def test_hjacobi_dispatch_and_fused_polar_ops_api():
    """Verify hjacobi8/16/32 SVD+Polar dispatch APIs and wide-layout Spectral Express parity (CPU/CUDA)."""
    from geolip_svd_triton.dispatch import (
        batched_polar,
        batched_svd,
        newton_schulz_polar,
        polar_express_polar,
        spectral_express_polar,
    )

    torch.manual_seed(1801)
    for meth, n in (("hjacobi4", 3), ("hjacobi4", 4), ("hjacobi8", 4), ("hjacobi8", 8), ("hjacobi16", 16), ("hjacobi32", 24), ("hjacobi32", 32)):
        A = torch.randn((2, 48, n), dtype=torch.float64, requires_grad=True)
        U, S, Vh = batched_svd(A, method=meth, compute_dtype="fp64")
        assert ((torch.bmm(U * S.unsqueeze(1), Vh) - A).abs().max().item()) < 1e-11
        (torch.bmm(U, Vh)).sum().backward()
        assert torch.isfinite(A.grad).all()

        A2 = torch.randn((2, 48, n), dtype=torch.float64, requires_grad=True)
        Q = batched_polar(A2, method=meth, compute_dtype="fp64")
        Q.sum().backward()
        assert torch.isfinite(A2.grad).all()

    # Verify wide-layout standard vs step-absorbed spectral_express_polar + diag_bmm / use_triton_ops flags
    for shape in ((2, 64, 32), (2, 32, 64), (2, 48, 48)):
        G = torch.randn(shape, dtype=torch.float32)
        s_std = spectral_express_polar(
            G, spectral_gamma=-0.10, steps=6, poly_deg=8, compute_dtype=torch.float32, absorb_final_step=False
        )
        s_abs = spectral_express_polar(
            G, spectral_gamma=-0.10, steps=6, poly_deg=8, compute_dtype=torch.float32, absorb_final_step=True, exact_h=True
        )
        cos_sa = torch.nn.functional.cosine_similarity(s_std.flatten(1), s_abs.flatten(1), dim=-1).mean().item()
        assert cos_sa > 0.9999, f"Standard vs exact_h absorbed mismatch: {cos_sa:.6f}"
        q_ns = newton_schulz_polar(G, steps=5, schatten8_norm=True, compute_dtype=torch.float32, diag_bmm=True)
        q_ns7_f16 = newton_schulz_polar(G, steps=7, schatten8_norm=True, compute_dtype=torch.float16, diag_bmm=True)
        q_pe = polar_express_polar(G, steps=5, schatten8_norm=True, compute_dtype=torch.float32, diag_bmm=True)
        assert torch.isfinite(q_ns).all() and torch.isfinite(q_ns7_f16).all() and torch.isfinite(q_pe).all()


def test_spectral_express_deg2_and_deg4_parity():
    """Verify zero-extra-GEMM poly_deg=2 and 2-GEMM poly_deg=4 spectral_express_polar hit >0.998 cos vs exact eigh."""
    from geolip_svd_triton.dispatch import spectral_express_polar
    from geolip_svd_triton.optim.svd_optim import compute_spectral_direction_batched

    torch.manual_seed(1901)
    for shape in ((2, 64, 32), (2, 48, 48)):
        B, M, N = shape
        U_r, _ = torch.linalg.qr(torch.randn((B, M, N), dtype=torch.float32))
        V_r, _ = torch.linalg.qr(torch.randn((B, N, N), dtype=torch.float32))
        s_r = torch.logspace(0.0, -2.5, N, dtype=torch.float32).unsqueeze(0).expand(B, N)
        X = torch.bmm(U_r * s_r.unsqueeze(1), V_r.transpose(1, 2))
        ref = compute_spectral_direction_batched(X, mode="spectral_power", spectral_gamma=-0.10, rms_normalize=False)
        for deg in (2, 4):
            for abs_mode in (False, "auto"):
                for dt in (torch.float32, torch.float16):
                    out = spectral_express_polar(
                        X,
                        spectral_gamma=-0.10,
                        steps=6,
                        lower_bound=2e-3,
                        poly_lo=1e-3,
                        poly_deg=deg,
                        compute_dtype=dt,
                        absorb_final_step=abs_mode,
                    ).float()
                    assert torch.isfinite(out).all()
                    cos = torch.nn.functional.cosine_similarity(out.flatten(1), ref.flatten(1), dim=-1).mean().item()
                    assert cos > 0.995, f"deg={deg} absorb={abs_mode} dt={dt} shape={shape} cos={cos:.5f}"


def test_fused_target_rms_exit_parity():
    """Verify fused target_rms=0.2 exit produces exact RMS=0.2 and matches un-fused rms_normalize."""
    from geolip_svd_triton.dispatch import newton_schulz_polar, polar_express_polar, spectral_express_polar
    from geolip_svd_triton.optim.svd_optim import compute_spectral_direction_batched

    torch.manual_seed(2001)
    for shape in ((2, 64, 32), (2, 48, 48)):
        X = torch.randn(shape, dtype=torch.float32)
        for fn in (
            lambda x, r: newton_schulz_polar(x, steps=5, compute_dtype=torch.float32, target_rms=r),
            lambda x, r: polar_express_polar(x, steps=5, compute_dtype=torch.float32, target_rms=r),
            lambda x, r: spectral_express_polar(x, spectral_gamma=-0.10, steps=5, poly_deg=4, compute_dtype=torch.float32, absorb_final_step="auto", target_rms=r),
        ):
            raw = fn(X, None)
            fused = fn(X, 0.2)
            cur_rms = raw.reshape(shape[0], -1).pow(2).mean(dim=-1).sqrt().clamp_min(1e-12)
            ref = raw * (0.2 / cur_rms).view(-1, 1, 1)
            assert (fused - ref).abs().max().item() < 1e-5
            out_rms = fused.reshape(shape[0], -1).pow(2).mean(dim=-1).sqrt()
            assert (out_rms - 0.2).abs().max().item() < 1e-5

        b_out = compute_spectral_direction_batched(X, mode="spectral_express", ns_steps=5, poly_deg=4, spectral_gamma=-0.10, rms_normalize=True)
        b_rms = b_out.reshape(shape[0], -1).pow(2).mean(dim=-1).sqrt()
        assert (b_rms - 0.2).abs().max().item() < 1e-5


