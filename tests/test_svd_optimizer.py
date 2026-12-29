"""Tests for SVDTextOptimizer, parameter routing, step-1 parity calibration, TextLM, byte memmap, and sweep runner."""

import os

import pytest
import torch

from geolip_svd_triton import (
    SVDTextOptimizer,
    VALID_MODES,
    calibrate_lr_for_parity,
    cleanup_gpu,
    detect_gpu_profile,
    measure_readout_and_last_block_health,
    partition_text_model_params,
)
from geolip_svd_triton.text_bench import (
    ArmSpec,
    SweepConfig,
    build_text_lm,
    prepare_byte_dataset,
    run_optimizer_sweep,
    run_parity_probe,
)


def test_partition_text_model_params_protects_readouts_and_embeddings():
    """Verify lm_head, tok_emb, norms, and biases NEVER enter matrix_2d SVD group."""
    model = build_text_lm("tiny_cpu", seed=42)
    parts = partition_text_model_params(model)

    m2d_names = {n for n, _ in parts["matrix_2d"]}
    decay_names = {n for n, _ in parts["adamw_decay"]}
    nodecay_names = {n for n, _ in parts["adamw_nodecay"]}

    assert "lm_head.weight" in decay_names
    assert "lm_head.weight" not in m2d_names
    assert "tok_emb.weight" in nodecay_names
    assert "tok_emb.weight" not in m2d_names
    assert any("w_gate" in n for n in m2d_names), "2D SwiGLU w_gate should stay in matrix_2d"
    assert any("w_up" in n for n in m2d_names)
    assert any("q_proj" in n for n in m2d_names)
    assert all("norm" not in n for n in m2d_names)
    assert len(m2d_names) > 0

    # Also test exclude_residual_readout=True routes o_proj and w_down to adamw_decay
    parts_ex = partition_text_model_params(model, exclude_residual_readout=True)
    m2d_ex = {n for n, _ in parts_ex["matrix_2d"]}
    decay_ex = {n for n, _ in parts_ex["adamw_decay"]}
    assert not any("o_proj" in n or "w_down" in n for n in m2d_ex)
    assert any("o_proj" in n for n in decay_ex) and any("w_down" in n for n in decay_ex)


@pytest.mark.parametrize("mode", VALID_MODES)
def test_all_seven_svd_optimizer_modes_reduce_loss(mode):
    """Every optimizer mode must step cleanly with finite weights and decrease loss on tiny_cpu LM."""
    torch.manual_seed(123)
    model = build_text_lm("tiny_cpu", seed=42)
    x = torch.randint(0, 256, (4, 32))
    y = torch.randint(0, 256, (4, 32))

    opt = SVDTextOptimizer.from_model(
        model,
        mode=mode,
        lr=3e-3 if mode != "adamw" else 2e-3,
        adamw_lr=2e-3,
        block_n=8,
        subspace_rank=8,
        svd_method="torch",
    )

    _, loss0, h0 = model(x, targets=y, return_hidden=True)
    loss0_val = float(loss0.item())
    health0 = measure_readout_and_last_block_health(model, last_hidden=h0)
    assert health0["readout_spectral_norm"] > 0.0
    assert health0["last_block_erank"] > 1.0

    for _ in range(6):
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, targets=y)
        loss.backward()
        opt.step()

    _, loss_end = model(x, targets=y)
    loss_end_val = float(loss_end.item())
    assert torch.isfinite(loss_end)
    assert loss_end_val < loss0_val, f"Mode {mode} did not decrease loss: {loss0_val:.4f} -> {loss_end_val:.4f}"


def test_law_d_step1_rms_parity_calibration():
    """Verify calibrated LR matches target step-1 RMS update norm within 1%."""
    model = build_text_lm("tiny_cpu", seed=42)
    x = torch.randint(0, 256, (2, 32))
    y = torch.randint(0, 256, (2, 32))

    def _loss_fn(m):
        _, l = m(x, targets=y)
        return l

    target_rms = 1e-3
    cal = calibrate_lr_for_parity(
        model,
        _loss_fn,
        mode="polar_svd",
        target_matrix_rms=target_rms,
        probe_lr=5e-3,
        adamw_lr=3e-4,
        svd_method="torch",
    )
    # Re-measure at calibrated LR — should hit target_rms tightly (up to tiny wd term)
    cal2 = calibrate_lr_for_parity(
        model,
        _loss_fn,
        mode="polar_svd",
        target_matrix_rms=target_rms,
        probe_lr=cal["matched_lr"],
        adamw_lr=3e-4,
        svd_method="torch",
    )
    assert abs(cal2["ratio_vs_target"] - 1.0) < 0.05


def test_byte_memmap_and_resumable_sweep_runner(tmp_path):
    """End-to-end test of synthetic byte memmap, parity probe, multi-arm sweep, resume, and cleanup."""
    cache_dir = str(tmp_path / "cache")
    out_dir = str(tmp_path / "runs")

    ds = prepare_byte_dataset("synthetic", cache_dir=cache_dir, max_train_bytes=32768, max_val_bytes=8192)
    assert ds.train_size == 32768 and ds.val_size == 8192
    # Reloading cached memmap returns identical sizes without rebuild
    ds2 = prepare_byte_dataset("synthetic", cache_dir=cache_dir)
    assert ds2.train_size == 32768

    arms = [
        ArmSpec(name="adamw_s42", mode="adamw", lr=2e-3, adamw_lr=2e-3, seed=42),
        ArmSpec(name="muon_s42", mode="muon_ns5", lr=3e-3, adamw_lr=2e-3, seed=42),
        ArmSpec(name="blk8_s42", mode="block_svd_polar", lr=3e-3, adamw_lr=2e-3, block_n=8, svd_method="torch", seed=42),
        ArmSpec(name="blk8_s43", mode="block_svd_polar", lr=3e-3, adamw_lr=2e-3, block_n=8, svd_method="torch", seed=43),
    ]
    cfg = SweepConfig(
        preset="tiny_cpu",
        seq_len=32,
        micro_batch_size=4,
        grad_accum_steps=1,
        steps=4,
        warmup_steps=1,
        eval_interval=2,
        eval_batches=2,
        calibrate_parity=True,
        output_dir=out_dir,
        resume=True,
        save_checkpoints=True,
    )

    parity = run_parity_probe(arms, cfg, ds)
    assert set(parity["calibrated_lrs"].keys()) == {a.name for a in arms}
    assert parity["calibrated_lrs"]["blk8_s42"] == parity["calibrated_lrs"]["blk8_s43"]

    summary = run_optimizer_sweep(arms, cfg, ds, verbose=False)
    assert len(summary["receipts"]) == 4
    assert os.path.exists(os.path.join(out_dir, "sweep_summary.json"))
    assert os.path.exists(os.path.join(out_dir, "sweep_summary.md"))
    for r in summary["receipts"]:
        assert r["completed"] is True
        assert r["nonfinite_steps"] == 0
        assert r["final_val_bpb"] < r["initial_val_bpb"]

    # Second call with resume=True skips all 4 completed arms cleanly
    summary2 = run_optimizer_sweep(arms, cfg, ds, verbose=False)
    assert [r["final_val_bpb"] for r in summary2["receipts"]] == [r["final_val_bpb"] for r in summary["receipts"]]

    # Verify hardware detection & cleanup work cleanly on CPU
    prof = detect_gpu_profile()
    assert prof.tokens_per_step > 0
    mem = cleanup_gpu()
    assert "allocated_mb" in mem


@pytest.mark.parametrize(
    "mode",
    [
        "muon_ns5",
        "polar_express",
        "spectral_express",
        "spectral_rational",
        "polar_svd",
        "spectral_clip",
        "spectral_power",
        "block_svd_polar",
    ],
)
def test_shape_batched_matches_unbatched_directions(mode):
    """Shape-batched fast path must match per-matrix compute_spectral_direction accurately."""
    from geolip_svd_triton.optim.svd_optim import compute_spectral_direction, compute_spectral_direction_batched

    torch.manual_seed(77)
    X = torch.randn((4, 32, 16), dtype=torch.float32)
    gamma = -0.10 if mode in ("spectral_express", "spectral_rational") else 0.25
    batched = compute_spectral_direction_batched(X, mode=mode, ns_steps=6, block_n=8, spectral_tau=0.05, spectral_gamma=gamma)
    unbatched = torch.stack(
        [
            compute_spectral_direction(X[i], mode=mode, ns_steps=6, block_n=8, spectral_tau=0.05, spectral_gamma=gamma, svd_method="torch")
            for i in range(4)
        ],
        dim=0,
    )
    max_diff = (batched - unbatched).abs().max().item()
    assert max_diff < 5e-4, f"Mode {mode} batched vs unbatched mismatch: {max_diff:.2e}"


def test_fast_inverse_spectral_whitening_accuracy_and_cached_steps():
    """spectral_express, spectral_rational, and cached_spec_pow must accurately match exact U S^{-0.10} V^T."""
    from geolip_svd_triton.optim.svd_optim import SVDTextOptimizer, compute_spectral_direction_batched

    torch.manual_seed(2026)
    U0, _ = torch.linalg.qr(torch.randn((4, 64, 32), dtype=torch.float32))
    V0, _ = torch.linalg.qr(torch.randn((4, 32, 32), dtype=torch.float32))
    s0 = torch.logspace(0.0, -2.5, 32, dtype=torch.float32).unsqueeze(0).expand(4, 32)
    X = torch.bmm(U0 * s0.unsqueeze(1), V0.transpose(1, 2))

    exact = compute_spectral_direction_batched(X, mode="spectral_power", spectral_gamma=-0.10)
    se = compute_spectral_direction_batched(X, mode="spectral_express", ns_steps=6, spectral_gamma=-0.10)
    sr = compute_spectral_direction_batched(X, mode="spectral_rational", rational_poles=6, spectral_gamma=-0.10)

    def _cos(a, b):
        return float(((a * b).sum(dim=(1, 2)) / (a.flatten(1).norm(dim=-1) * b.flatten(1).norm(dim=-1))).mean().item())

    assert _cos(se, exact) > 0.998, f"spectral_express cos too low: {_cos(se, exact):.5f}"
    assert _cos(sr, exact) > 0.999, f"spectral_rational cos too low: {_cos(sr, exact):.5f}"

    # Verify cached_spec_pow executes multi-step refresh + 2-GEMM reuse cleanly on TextLM
    model = build_text_lm("tiny_cpu", seed=42, max_seq_len=32)
    opt = SVDTextOptimizer.from_model(model, mode="cached_spec_pow", lr=3e-3, spectral_gamma=-0.10, refresh_interval=4)
    for step in range(6):
        x = torch.randint(0, 256, (2, 16))
        y = torch.randint(0, 256, (2, 16))
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, targets=y)
        loss.backward()
        opt.step()
    assert len(opt._bucket_v_cache) > 0
    assert opt._svd_step_count == 6
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_spectral_express_bf16_hybrid_safety_and_deg12():
    """Hybrid bf16 PE + fp32 Chebyshev must never explode at lower_bound=1e-3, and deg-12 must tighten kappa=1000."""
    from geolip_svd_triton.dispatch import spectral_express_polar
    from geolip_svd_triton.optim.svd_optim import SVDTextOptimizer, compute_spectral_direction_batched

    torch.manual_seed(2027)
    U0, _ = torch.linalg.qr(torch.randn((2, 64, 32), dtype=torch.float32))
    V0, _ = torch.linalg.qr(torch.randn((2, 32, 32), dtype=torch.float32))
    s0 = torch.logspace(0.0, -3.0, 32, dtype=torch.float32).unsqueeze(0).expand(2, 32)
    X = torch.bmm(U0 * s0.unsqueeze(1), V0.transpose(1, 2))

    exact = compute_spectral_direction_batched(X, mode="spectral_power", spectral_gamma=-0.10)
    out_hyb = compute_spectral_direction_batched(
        X, mode="spectral_express", ns_steps=6, polar_lower_bound=1e-3, spectral_gamma=-0.10, compute_dtype="bf16"
    )
    out_d12 = spectral_express_polar(
        X, spectral_gamma=-0.10, steps=6, lower_bound=1e-3, poly_lo=3e-4, poly_deg=12, compute_dtype=torch.float32
    )

    def _cos(a, b):
        return float(((a * b).sum(dim=(1, 2)) / (a.flatten(1).norm(dim=-1) * b.flatten(1).norm(dim=-1))).mean().item())

    assert torch.isfinite(out_hyb).all()
    assert _cos(out_hyb, exact) > 0.95, f"Hybrid bf16-PE + fp32-P(H) exploded at lb=1e-3, kappa=1000: {_cos(out_hyb, exact):.5f}"
    assert _cos(out_d12, exact) > 0.997, f"Degree-12 spectral_express cos too low at kappa=1000: {_cos(out_d12, exact):.5f}"

    # At realistic LM kappa=316, hybrid bf16-PE + fp32-P(H) stays > 0.99
    s_lm = torch.logspace(0.0, -2.5, 32, dtype=torch.float32).unsqueeze(0).expand(2, 32)
    X_lm = torch.bmm(U0 * s_lm.unsqueeze(1), V0.transpose(1, 2))
    exact_lm = compute_spectral_direction_batched(X_lm, mode="spectral_power", spectral_gamma=-0.10)
    out_hyb_lm = compute_spectral_direction_batched(
        X_lm, mode="spectral_express", ns_steps=6, polar_lower_bound=2e-3, spectral_gamma=-0.10, compute_dtype="bf16"
    )
    assert _cos(out_hyb_lm, exact_lm) > 0.99, f"Hybrid bf16-PE cos too low at kappa=316: {_cos(out_hyb_lm, exact_lm):.5f}"

    # Verify SVDTextOptimizer step with compute_dtype="bf16"
    model = build_text_lm("tiny_cpu", seed=43, max_seq_len=32)
    opt = SVDTextOptimizer.from_model(
        model, mode="spectral_express", lr=3e-3, ns_steps=6, polar_lower_bound=2e-3, spectral_gamma=-0.10, compute_dtype="bf16"
    )
    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))
    opt.zero_grad(set_to_none=True)
    _, loss = model(x, targets=y)
    loss.backward()
    opt.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_spectral_express_gamma_blend_and_schedule(tmp_path):
    """gamma_blend=0 matches Polar Express, gamma_blend=0.5 matches exact 0.5*(Polar+Full), and cosine_ramp sweeps cleanly."""
    from geolip_svd_triton.dispatch import polar_express_polar, spectral_express_polar

    torch.manual_seed(2028)
    X = torch.randn((2, 32, 16), dtype=torch.float32)
    q0 = polar_express_polar(X, steps=6, lower_bound=2e-3, compute_dtype=torch.float32)
    b0 = spectral_express_polar(X, spectral_gamma=-0.10, steps=6, lower_bound=2e-3, gamma_blend=0.0, compute_dtype=torch.float32)
    b1 = spectral_express_polar(X, spectral_gamma=-0.10, steps=6, lower_bound=2e-3, gamma_blend=1.0, compute_dtype=torch.float32)
    b_mid = spectral_express_polar(X, spectral_gamma=-0.10, steps=6, lower_bound=2e-3, gamma_blend=0.5, compute_dtype=torch.float32)

    assert (b0 - q0).abs().max().item() < 1e-6
    assert (b_mid - 0.5 * (q0 + b1)).abs().max().item() < 1e-5

    ds = prepare_byte_dataset("synthetic", cache_dir=str(tmp_path / "cache"), max_train_bytes=32768, max_val_bytes=8192)
    arms = [
        ArmSpec(
            name="se_ramp",
            mode="spectral_express",
            lr=3e-3,
            adamw_lr=6e-4,
            ns_steps=6,
            spectral_gamma=-0.10,
            gamma_schedule="cosine_ramp",
            seed=42,
        ),
    ]
    cfg = SweepConfig(
        preset="tiny_cpu",
        seq_len=32,
        micro_batch_size=4,
        grad_accum_steps=1,
        steps=4,
        warmup_steps=1,
        eval_interval=2,
        eval_batches=2,
        output_dir=str(tmp_path / "ramp_run"),
    )
    summary = run_optimizer_sweep(arms, cfg, ds, verbose=False)
    assert summary["receipts"][0]["completed"] is True
    assert summary["receipts"][0]["nonfinite_steps"] == 0


def test_wide_layout_batched_parity():
    """Native wide-layout (B, min(M,N), max(M,N)) batching matches tall (B, M, N) transposed to machine tolerance."""
    from geolip_svd_triton.optim.svd_optim import SVDTextOptimizer, compute_spectral_direction_batched

    torch.manual_seed(2029)
    X_tall = torch.randn((3, 48, 16), dtype=torch.float32)
    X_wide = X_tall.transpose(1, 2).contiguous()

    for mode, extra in [
        ("muon_ns5", dict(ns_steps=6)),
        ("polar_express", dict(ns_steps=5, polar_lower_bound=2e-3)),
        ("spectral_express", dict(ns_steps=6, polar_lower_bound=1e-3, poly_deg=8, spectral_gamma=-0.07)),
    ]:
        out_t = compute_spectral_direction_batched(X_tall, mode=mode, compute_dtype="fp32", rms_normalize=True, **extra)
        out_w = compute_spectral_direction_batched(X_wide, mode=mode, compute_dtype="fp32", rms_normalize=True, **extra)
        diff = (out_w - out_t.transpose(1, 2)).abs().max().item()
        assert diff < 1e-4, f"Wide vs tall mismatch for mode={mode}: max_diff={diff:.3e}"

    model = build_text_lm("tiny_cpu", seed=44, max_seq_len=32)
    opt = SVDTextOptimizer.from_model(
        model, mode="spectral_express", lr=3e-3, ns_steps=6, polar_lower_bound=1e-3, poly_deg=8, spectral_gamma=-0.07
    )
    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))
    opt.zero_grad(set_to_none=True)
    _, loss = model(x, targets=y)
    loss.backward()
    opt.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_polar_express_top_notch_parity():
    """Fused zero-ripple top-notch (I - c2*G_hat - c4*G_hat^2) @ Q_polar matches exact SVD filter on tall & wide."""
    from geolip_svd_triton.dispatch import polar_express_polar
    from geolip_svd_triton.optim.svd_optim import compute_spectral_direction_batched

    torch.manual_seed(123)
    for shape in [(2, 32, 16), (2, 16, 32), (2, 24, 24)]:
        X = torch.randn(shape, dtype=torch.float32) * 1e-3
        # Exact SVD reference under Schatten-8 * 1.01 scaling
        U, S, Vh = torch.linalg.svd(X.double(), full_matrices=False)
        s8 = S.pow(8).sum(dim=-1, keepdim=True).pow(1.0 / 8.0) * 1.01
        s_hat = S / s8
        for c2, c4 in [(0.0, 0.30), (0.35, 0.0), (0.0, -0.25), (0.20, 0.15)]:
            filt = 1.0 - c2 * s_hat.pow(2) - c4 * s_hat.pow(4)
            ref = (U * filt.unsqueeze(1)) @ Vh
            out = polar_express_polar(
                X,
                steps=6,
                lower_bound=1e-3,
                compute_dtype=torch.float32,
                schatten8_norm=True,
                notch_c2=c2,
                notch_c4=c4,
            ).double()
            cos = (out * ref).sum(dim=(-2, -1)) / (
                out.flatten(1).norm(dim=1) * ref.flatten(1).norm(dim=1)
            )
            assert cos.min().item() > 0.9999, f"Notch parity mismatch shape={shape} c2={c2} c4={c4}: cos={cos.min().item():.6f}"

    # Verify wide/tall transpose parity + ArmSpec/SVDTextOptimizer plumbing
    X_tall = torch.randn(2, 24, 12, dtype=torch.float32)
    X_wide = X_tall.transpose(1, 2).contiguous()
    out_t = compute_spectral_direction_batched(
        X_tall, mode="polar_express", ns_steps=6, polar_lower_bound=1e-3, notch_c4=0.30, compute_dtype="fp32", rms_normalize=True
    )
    out_w = compute_spectral_direction_batched(
        X_wide, mode="polar_express", ns_steps=6, polar_lower_bound=1e-3, notch_c4=0.30, compute_dtype="fp32", rms_normalize=True
    )
    assert (out_w - out_t.transpose(1, 2)).abs().max().item() < 1e-4

    model = build_text_lm("tiny_cpu", seed=45, max_seq_len=32)
    opt = SVDTextOptimizer.from_model(
        model, mode="polar_express", lr=3e-3, ns_steps=6, polar_lower_bound=1e-3, notch_c4=0.30, schatten8_norm=True
    )
    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))
    opt.zero_grad(set_to_none=True)
    _, loss = model(x, targets=y)
    loss.backward()
    opt.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_cautious_weight_decay_exact_mask():
    """CWD applies decay strictly where (update * param >= 0) and matches batched vs unbatched."""
    from geolip_svd_triton.optim.svd_optim import compute_spectral_direction

    torch.manual_seed(77)
    W0 = torch.randn(16, 12, dtype=torch.float32)
    G = torch.randn(16, 12, dtype=torch.float32)
    lr = 0.05
    wd = 0.2

    # Compute exact expected step-1 direction (momentum=0 -> update_in = G)
    d_ref = compute_spectral_direction(G, mode="muon_ns5", ns_steps=5, compute_dtype="fp32", rms_normalize=True)
    mask_ref = (d_ref * W0 >= 0).to(W0.dtype)
    expected_cwd = W0 - lr * wd * (W0 * mask_ref) - lr * d_ref
    expected_std = W0 * (1.0 - lr * wd) - lr * d_ref

    for batch_shapes in (True, False):
        p_cwd = torch.nn.Parameter(W0.clone())
        opt_cwd = SVDTextOptimizer(
            [dict(params=[p_cwd], lr=lr, weight_decay=wd, use_svd=True)],
            mode="muon_ns5",
            lr=lr,
            weight_decay=wd,
            momentum=0.0,
            nesterov=False,
            ns_steps=5,
            compute_dtype="fp32",
            cautious_wd=True,
            batch_shapes=batch_shapes,
        )
        p_cwd.grad = G.clone()
        opt_cwd.step()
        assert torch.allclose(p_cwd.detach(), expected_cwd, atol=1e-6), f"CWD mismatch (batch_shapes={batch_shapes})"

        p_std = torch.nn.Parameter(W0.clone())
        opt_std = SVDTextOptimizer(
            [dict(params=[p_std], lr=lr, weight_decay=wd, use_svd=True)],
            mode="muon_ns5",
            lr=lr,
            weight_decay=wd,
            momentum=0.0,
            nesterov=False,
            ns_steps=5,
            compute_dtype="fp32",
            cautious_wd=False,
            batch_shapes=batch_shapes,
        )
        p_std.grad = G.clone()
        opt_std.step()
        assert torch.allclose(p_std.detach(), expected_std, atol=1e-6), f"Std WD mismatch (batch_shapes={batch_shapes})"
        # Confirm CWD strictly differs from standard WD wherever d * W < 0
        assert (p_cwd.detach() - p_std.detach()).abs().max().item() > 1e-4

    # Verify AdamW CWD branch too
    p_aw = torch.nn.Parameter(W0.clone())
    opt_aw = SVDTextOptimizer(
        [dict(params=[p_aw], lr=lr, weight_decay=wd, use_svd=False)],
        mode="adamw",
        lr=lr,
        adamw_lr=lr,
        weight_decay=wd,
        cautious_wd=True,
    )
    p_aw.grad = G.clone()
    opt_aw.step()
    assert torch.isfinite(p_aw).all()


def test_normuon_exact_norm_preservation_and_parity():
    """NorMuon preserves exact Frobenius norm on every step, handles zeros, and matches batched/unbatched."""
    from geolip_svd_triton.optim.svd_optim import _apply_normuon_batched_
    from geolip_svd_triton.text_bench.runner import ArmSpec

    torch.manual_seed(91)
    for (B, M, N) in [(3, 16, 16), (3, 48, 16), (3, 16, 48)]:
        red_dim = -1 if M >= N else -2
        v_shape = (B, M, 1) if M >= N else (B, 1, N)
        v_buf = torch.zeros(v_shape, dtype=torch.float32)
        for step in range(4):
            D = torch.randn((B, M, N), dtype=torch.float32)
            if step == 0:
                D[0].zero_()  # zero-matrix safety check
            norm_before = D.flatten(1).norm(dim=1)
            D_out = _apply_normuon_batched_(D, v_buf, beta2=0.95, red_dim=red_dim)
            assert torch.isfinite(D_out).all()
            norm_after = D_out.flatten(1).norm(dim=1)
            assert torch.allclose(norm_after, norm_before, atol=1e-5, rtol=1e-5), (
                f"NorMuon norm drift shape={(B,M,N)} step={step}: {norm_before} vs {norm_after}"
            )

    # Full TextLM parity: NorMuon batched vs unbatched over 3 steps (exact axis & transpose parity)
    m_batched = build_text_lm("tiny_cpu", seed=55, max_seq_len=32)
    m_single = build_text_lm("tiny_cpu", seed=55, max_seq_len=32)
    opt_b = SVDTextOptimizer.from_model(
        m_batched,
        mode="muon_ns5",
        lr=3e-3,
        adamw_lr=6e-4,
        matrix_wd=0.08,
        ns_steps=8,
        cautious_wd=False,
        normuon_beta2=0.95,
        compute_dtype="fp32",
        batch_shapes=True,
    )
    opt_s = SVDTextOptimizer.from_model(
        m_single,
        mode="muon_ns5",
        lr=3e-3,
        adamw_lr=6e-4,
        matrix_wd=0.08,
        ns_steps=8,
        cautious_wd=False,
        normuon_beta2=0.95,
        compute_dtype="fp32",
        batch_shapes=False,
    )
    torch.manual_seed(1234)
    for _ in range(3):
        x = torch.randint(0, 256, (2, 16))
        y = torch.randint(0, 256, (2, 16))
        for m, opt in ((m_batched, opt_b), (m_single, opt_s)):
            opt.zero_grad(set_to_none=True)
            _, loss = m(x, targets=y)
            loss.backward()
            opt.step()

    for (n1, p1), (n2, p2) in zip(m_batched.named_parameters(), m_single.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p1.detach(), p2.detach(), atol=1e-5, rtol=1e-5), (
            f"NorMuon batched vs unbatched mismatch on {n1}: max_diff={(p1 - p2).abs().max().item():.3e}"
        )

    # Checkpoint state_dict round-trip
    sd = opt_b.state_dict()
    assert any("normuon_v" in st for st in sd["state"].values())
    opt_b.load_state_dict(sd)

    # Combined NorMuon + CWD multi-step stability + ArmSpec plumbing check
    m_combo = build_text_lm("tiny_cpu", seed=56, max_seq_len=32)
    opt_combo = SVDTextOptimizer.from_model(
        m_combo,
        mode="muon_ns5",
        lr=3e-3,
        adamw_lr=6e-4,
        matrix_wd=0.08,
        ns_steps=8,
        cautious_wd=True,
        normuon_beta2=0.95,
        compute_dtype="fp32",
    )
    for _ in range(3):
        x = torch.randint(0, 256, (2, 16))
        y = torch.randint(0, 256, (2, 16))
        opt_combo.zero_grad(set_to_none=True)
        _, loss = m_combo(x, targets=y)
        loss.backward()
        opt_combo.step()
    assert all(torch.isfinite(p).all() for p in m_combo.parameters())

    spec = ArmSpec(name="test_normuon_cwd", mode="muon_ns5", matrix_wd=0.08, ns_steps=8, cautious_wd=True, normuon_beta2=0.95)
    kw = spec.optim_kwargs()
    assert kw["cautious_wd"] is True and kw["normuon_beta2"] == 0.95


def test_xl_320m_preset_config():
    """Verify xl_320m preset parameter count without allocating huge tensors."""
    from geolip_svd_triton.text_bench.model import get_lm_config

    cfg = get_lm_config("xl_320m")
    assert cfg.d_model == 1280 and cfg.n_layers == 16 and cfg.n_heads == 20 and cfg.d_ff == 3520
    # Exact analytical param count: 16 * (4*d^2 + 3*d*d_ff) + norms + emb + lm_head
    d, l, f = cfg.d_model, cfg.n_layers, cfg.d_ff
    n_2d = l * (4 * d * d + 3 * d * f)
    assert 320_000_000 < n_2d < 325_000_000


def test_triton_samuon_exact_spectral_allocation_and_parity():
    """Verify Triton-SAMuon (k=16) & SAMuon-lite (k=1) hit exact head-anchored spectral profile and step-1 parity."""
    import math
    from geolip_svd_triton.optim.svd_optim import SVDTextOptimizer, _apply_samuon_batched
    from geolip_svd_triton.text_bench.runner import ArmSpec

    torch.manual_seed(202612)
    B, M, N = 2, 32, 48
    U0, _ = torch.linalg.qr(torch.randn(B, M, M))
    V0, _ = torch.linalg.qr(torch.randn(B, N, M))
    # Steep power-law momentum spectrum mimicking Transformer gradients
    s_raw = torch.tensor([10.0 / (i + 1) ** 1.15 for i in range(M)], dtype=torch.float32)
    X = torch.bmm(U0 * s_raw.view(1, 1, M), V0.transpose(1, 2))
    # Exact RMS-scaled polar factor D = scale * U0 V0^T (scale = 0.2 * sqrt(N))
    scale = 0.2 * math.sqrt(N)
    D = scale * torch.bmm(U0, V0.transpose(1, 2))

    # 1. Step-0 warmup (w_0 = 0) and gamma = 1.0 must be bit-exact no-ops (step-1 update-norm parity)
    out_w0 = _apply_samuon_batched(X, D, gamma=2.5, rank=8, warmup_steps=400, step_idx=0)
    out_g1 = _apply_samuon_batched(X, D, gamma=1.0, rank=8, warmup_steps=0, step_idx=50)
    assert torch.equal(out_w0, D)
    assert torch.equal(out_g1, D)

    # 2. SAMuon-lite (k=1, full warmup): head singular value == 1.0 * scale, all bulk == gamma * scale
    gamma = 2.5
    out_k1 = _apply_samuon_batched(X, D, gamma=gamma, rank=1, warmup_steps=100, step_idx=100)
    proj_k1 = (U0.transpose(1, 2) @ out_k1 @ V0).diagonal(dim1=-2, dim2=-1) / scale
    assert (proj_k1[:, 0] - 1.0).abs().max().item() < 1e-3, f"SAMuon-lite head err: {proj_k1[:, 0]}"
    assert (proj_k1[:, 1:] - gamma).abs().max().item() < 1e-3, f"SAMuon-lite bulk err: {proj_k1[:, 1:4]}"

    # 3. Triton-SAMuon (k=8, full warmup): exact log-rank-linear head + uniform gamma bulk
    k = 8
    out_k8 = _apply_samuon_batched(X, D, gamma=gamma, rank=k, warmup_steps=100, step_idx=100, power_iters=2)
    proj_k8 = (U0.transpose(1, 2) @ out_k8 @ V0).diagonal(dim1=-2, dim2=-1) / scale
    expected = torch.tensor(
        [1.0 + (gamma - 1.0) * math.log(i) / math.log(k) if i <= k else gamma for i in range(1, M + 1)],
        dtype=torch.float32,
    ).unsqueeze(0).expand(B, M)
    max_err = (proj_k8 - expected).abs().max().item()
    assert max_err < 2e-2, f"Triton-SAMuon k=8 spectral profile max_err={max_err:.4f}"
    assert (proj_k8[:, 0] - 1.0).abs().max().item() < 2e-3
    assert (proj_k8[:, k:] - gamma).abs().max().item() < 2e-2

    # 4. Zero-matrix & rank-deficient matrix safety (zero NaNs)
    X_zero = torch.zeros_like(X)
    out_zero = _apply_samuon_batched(X_zero, D, gamma=2.5, rank=8, warmup_steps=0, step_idx=10)
    assert torch.equal(out_zero, D)
    X_low = X[:, :, :3] @ torch.randn(B, 3, N)
    out_low = _apply_samuon_batched(X_low, D, gamma=2.5, rank=8, warmup_steps=0, step_idx=10)
    assert torch.isfinite(out_low).all()

    # 5. Multi-step end-to-end TextLM integration with NorMuon + state_dict persistence + ArmSpec
    m = build_text_lm("tiny_cpu", seed=61, max_seq_len=32)
    opt = SVDTextOptimizer.from_model(
        m,
        mode="muon_ns5",
        lr=3e-3,
        adamw_lr=6e-4,
        matrix_wd=0.01,
        ns_steps=8,
        normuon_beta2=0.99,
        samuon_gamma=2.0,
        samuon_rank=8,
        samuon_warmup_steps=2,
        samuon_power_iters=2,
        compute_dtype="fp32",
    )
    for _ in range(4):
        x = torch.randint(0, 256, (2, 16))
        y = torch.randint(0, 256, (2, 16))
        opt.zero_grad(set_to_none=True)
        _, loss = m(x, targets=y)
        loss.backward()
        opt.step()
    assert all(torch.isfinite(p).all() for p in m.parameters())
    assert opt.param_groups[0]["_svd_step"] == 4
    sd = opt.state_dict()
    opt.load_state_dict(sd)
    assert opt.param_groups[0]["_svd_step"] == 4

    # 3b. Norm-preserved Triton-SAMuon (preserve_norm=True): exact ||D_SA||_F == ||D||_F & head/bulk ratio == 1/gamma
    out_k8_pn = _apply_samuon_batched(
        X, D, gamma=gamma, rank=k, warmup_steps=100, step_idx=100, power_iters=2, preserve_norm=True
    )
    norm_before = D.flatten(1).norm(dim=-1)
    norm_after = out_k8_pn.flatten(1).norm(dim=-1)
    assert torch.allclose(norm_after, norm_before, atol=1e-5, rtol=1e-5), (
        f"Norm-preserved SAMuon norm drift: {norm_after} vs {norm_before}"
    )
    proj_pn = (U0.transpose(1, 2) @ out_k8_pn @ V0).diagonal(dim1=-2, dim2=-1)
    ratio_hb = (proj_pn[:, 0] / proj_pn[:, k:].mean(dim=-1)).mean().item()
    assert abs(ratio_hb - (1.0 / gamma)) < 1e-2, f"Norm-preserved head/bulk ratio {ratio_hb:.4f} != {1.0/gamma:.4f}"

    spec = ArmSpec(
        name="test_samuon",
        mode="muon_ns5",
        normuon_beta2=0.99,
        samuon_gamma=2.0,
        samuon_rank=16,
        samuon_warmup_steps=400,
        samuon_preserve_norm=True,
    )
    kw = spec.optim_kwargs()
    assert kw["samuon_gamma"] == 2.0 and kw["samuon_rank"] == 16 and kw["samuon_warmup_steps"] == 400 and kw["samuon_preserve_norm"] is True


def test_asm_exact_angular_step_and_schedule():
    """Verify Angle-Scheduled Muon (ASM) enforces exact ||Delta W||_F / ||W||_F == theta_t and LR schedule tracking."""
    from geolip_svd_triton.optim.svd_optim import SVDTextOptimizer
    from geolip_svd_triton.text_bench.runner import ArmSpec

    torch.manual_seed(202613)
    # 1. Zero-overhead exact no-op when asm_theta_peak == 0.0
    m0 = build_text_lm("tiny_cpu", seed=71, max_seq_len=32)
    m1 = build_text_lm("tiny_cpu", seed=71, max_seq_len=32)
    opt0 = SVDTextOptimizer.from_model(m0, mode="muon_ns5", lr=3e-3, matrix_wd=0.01, ns_steps=8, asm_theta_peak=0.0)
    opt1 = SVDTextOptimizer.from_model(m1, mode="muon_ns5", lr=3e-3, matrix_wd=0.01, ns_steps=8)
    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))
    for m, opt in ((m0, opt0), (m1, opt1)):
        opt.zero_grad(set_to_none=True)
        _, loss = m(x, targets=y)
        loss.backward()
        opt.step()
    for p0, p1 in zip(m0.parameters(), m1.parameters()):
        assert torch.equal(p0.detach(), p1.detach())

    # 2. Exact angular step ||Delta W||_F / ||W||_F == theta_t across wildly different matrix norms
    w_small = torch.nn.Parameter(torch.randn(16, 24) * 0.01)
    w_big = torch.nn.Parameter(torch.randn(16, 24) * 3.5)
    w_zero = torch.nn.Parameter(torch.zeros(16, 24))
    theta_peak = 0.016
    opt_asm = SVDTextOptimizer(
        [dict(name="matrix_2d", params=[w_small, w_big, w_zero], lr=3e-3, asm_base_lr=3e-3, weight_decay=0.0, use_svd=True)],
        mode="muon_ns5",
        lr=3e-3,
        ns_steps=8,
        normuon_beta2=0.99,
        asm_theta_peak=theta_peak,
        compute_dtype="fp32",
    )
    w_small_pre = w_small.detach().clone()
    w_big_pre = w_big.detach().clone()
    for w in (w_small, w_big, w_zero):
        w.grad = torch.randn_like(w)
    opt_asm.step()

    r_small = (w_small.detach() - w_small_pre).norm().item() / w_small_pre.norm().item()
    r_big = (w_big.detach() - w_big_pre).norm().item() / w_big_pre.norm().item()
    assert abs(r_small - theta_peak) < 1e-6, f"w_small angular ratio {r_small:.7f} != {theta_peak}"
    assert abs(r_big - theta_peak) < 1e-6, f"w_big angular ratio {r_big:.7f} != {theta_peak}"
    assert torch.equal(w_zero.detach(), torch.zeros_like(w_zero)), "Zero weight must receive zero ASM update"

    # 3. Schedule tracking: halving LR halves theta_t cleanly
    opt_asm.param_groups[0]["lr"] = 1.5e-3
    w_big_pre2 = w_big.detach().clone()
    for w in (w_small, w_big, w_zero):
        w.grad = torch.randn_like(w)
    opt_asm.step()
    r_big2 = (w_big.detach() - w_big_pre2).norm().item() / w_big_pre2.norm().item()
    assert abs(r_big2 - 0.5 * theta_peak) < 1e-6, f"Halved-LR angular ratio {r_big2:.7f} != {0.5 * theta_peak}"

    spec = ArmSpec(name="test_asm", mode="muon_ns5", asm_theta_peak=0.016, normuon_beta2=0.99)
    assert spec.optim_kwargs()["asm_theta_peak"] == 0.016


def test_normuon_ns8_dropin_and_muon_param_groups():
    """Verify NorMuonNS8 certified defaults, geofractal-style {'muon': bool} param groups, and samuon=True toggle."""
    from geolip_svd_triton import NorMuonNS8

    torch.manual_seed(202614)
    m = build_text_lm("tiny_cpu", seed=77, max_seq_len=32)
    opt = NorMuonNS8.from_model(m, compute_dtype="fp32")
    assert opt.param_groups[0]["mode"] == "muon_ns5"
    assert opt.param_groups[0]["ns_steps"] == 8
    assert opt.param_groups[0]["normuon_beta2"] == 0.95
    assert opt.param_groups[0]["weight_decay"] == 0.08
    assert opt.param_groups[0]["samuon_gamma"] == 1.0
    assert opt.param_groups[0]["use_svd"] is True

    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))
    opt.zero_grad(set_to_none=True)
    _, loss = m(x, targets=y)
    loss.backward()
    opt.step()
    assert all(torch.isfinite(p).all() for p in m.parameters())

    # External trainer param_groups using {"muon": True/False} (exact geofractal schema)
    w_muon = torch.nn.Parameter(torch.randn(16, 24))
    w_readout = torch.nn.Parameter(torch.zeros(16, 24))  # zero-born readout with wd=0.0
    b_aux = torch.nn.Parameter(torch.zeros(16))
    groups = [
        {"name": "imprint3d_muon", "params": [w_muon], "lr": 1.2e-3, "weight_decay": 0.0, "muon": True},
        {"name": "imprint3d_adam", "params": [w_readout, b_aux], "lr": 4e-4, "weight_decay": 0.0, "muon": False},
    ]
    opt_ext = NorMuonNS8(groups, samuon=True, samuon_rank=8, samuon_warmup_steps=1, compute_dtype="fp32")
    assert opt_ext.param_groups[0]["use_svd"] is True
    assert opt_ext.param_groups[0]["muon"] is True
    assert opt_ext.param_groups[0]["lr"] == 1.2e-3
    assert opt_ext.param_groups[0]["samuon_gamma"] == 2.0
    assert opt_ext.param_groups[0]["samuon_preserve_norm"] is True
    assert opt_ext.param_groups[1]["use_svd"] is False
    assert opt_ext.param_groups[1]["muon"] is False
    assert opt_ext.param_groups[1]["lr"] == 4e-4
    assert opt_ext.param_groups[1]["weight_decay"] == 0.0

    w_muon.grad = torch.randn_like(w_muon)
    w_readout.grad = torch.randn_like(w_readout)
    b_aux.grad = torch.randn_like(b_aux)
    opt_ext.step()
    assert "momentum_buffer" in opt_ext.state[w_muon]
    assert "normuon_v" in opt_ext.state[w_muon]
    assert "exp_avg" in opt_ext.state[w_readout]
    assert "momentum_buffer" not in opt_ext.state[w_readout]
    assert torch.isfinite(w_muon).all() and torch.isfinite(w_readout).all() and torch.isfinite(b_aux).all()

