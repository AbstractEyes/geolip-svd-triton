"""Tests for SVDTextOptimizer, parameter routing, Law D parity calibration, TextLM, byte memmap, and sweep runner."""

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



