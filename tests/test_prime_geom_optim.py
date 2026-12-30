"""Unit & fp64 parity verification suite for `prime_geom_optim` and `prime_geom_bench`."""

from __future__ import annotations

import json
import math
import os
import tempfile

import pytest
import torch

from geolip_svd_triton.prime_geom_bench import run_queue
from geolip_svd_triton.prime_geom_optim import (
    CustomRotaryEmbedding,
    MultiScaleNorMuon,
    MultiScaleWeightEMA,
    apply_hadamard_covolume_step_,
    apply_seesaw_conjugation,
    build_behrend_sphere_set,
    build_frequency_schedule,
    build_multiscale_timescales,
    count_weighted_3term_collisions,
    first_n_primes,
    hadamard_covolume_analytic_grad,
    hadamard_covolume_defect,
    measure_phase_dictionary_coherence,
    unapply_seesaw_conjugation,
)
from geolip_svd_triton.text_bench.model import build_text_lm


def test_first_n_primes_exact() -> None:
    assert first_n_primes(10) == [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
    assert first_n_primes(0) == []


def test_behrend_digit_sphere_zero_collisions_and_failing_controls() -> None:
    # Exact theorem check: single Euclidean sphere + safe base B >= 2*L*(d-1) + 1 => 0 collisions
    spec = build_behrend_sphere_set(dim=4, digit_bound=5, max_coeff=2, drop_sphere_constraint=False)
    assert spec["size"] == 30
    coll = count_weighted_3term_collisions(spec["values"], max_coeff=2)
    assert coll["total_weighted_collisions"] == 0
    assert coll["ap3_collisions"] == 0

    # Failing control 1: dropping sphere constraint MUST produce many weighted collisions
    ctrl_cube = build_behrend_sphere_set(dim=4, digit_bound=4, max_coeff=2, drop_sphere_constraint=True)
    coll_cube = count_weighted_3term_collisions(ctrl_cube["values"][:120], max_coeff=2)
    assert coll_cube["total_weighted_collisions"] > 100

    # Failing control 2: unsafe base B < 2*L*(d-1) + 1 allows carries -> collisions appear
    ctrl_base = build_behrend_sphere_set(dim=4, digit_bound=5, max_coeff=2, base=5, drop_sphere_constraint=False)
    coll_base = count_weighted_3term_collisions(ctrl_base["values"], max_coeff=2)
    assert coll_base["total_weighted_collisions"] > 0


def test_frequency_schedules_and_custom_rope() -> None:
    schedules = (
        "standard",
        "log_prime",
        "log_prime_c001",
        "behrend_linear",
        "behrend_log",
        "golden_irrational",
        "random_uniform",
        "harmonic_ctrl",
    )
    for sched in schedules:
        f = build_frequency_schedule(32, kind=sched, seed=42, dtype=torch.float32)
        assert f.shape == (32,)
        assert torch.isfinite(f).all()
        assert (f > 0).all()
        coh = measure_phase_dictionary_coherence(f, seq_len=64)
        assert 0.0 <= coh["rms_offdiag_cos"] <= 1.0
        assert 0.0 <= coh["max_offdiag_cos"] <= 1.0001

        rope = CustomRotaryEmbedding(head_dim=64, max_seq_len=128, schedule=sched)
        x = torch.randn(2, 4, 32, 64)
        y = rope.apply(x)
        assert y.shape == x.shape
        # RoPE is an exact per-position rotation -> preserves vector norm!
        norm_err = (y.norm(dim=-1) - x.norm(dim=-1)).abs().max().item()
        assert norm_err < 1e-5, f"RoPE {sched} did not preserve norm: {norm_err}"


def test_hadamard_covolume_fp64_parity_scale_invariance_and_tangency() -> None:
    torch.manual_seed(42)
    # 1) Exact 0.0 on orthogonal columns even under 10,000x column rescaling
    Q = torch.linalg.qr(torch.randn(24, 8, dtype=torch.float64)).Q
    scales = torch.logspace(-2, 2, 8, dtype=torch.float64)
    W_orth = Q * scales.unsqueeze(0)
    d_orth = float(hadamard_covolume_defect(W_orth, delta=1e-6).item())
    assert abs(d_orth) < 1e-12, f"Expected 0 defect on scaled orthogonal columns, got {d_orth}"

    # 2) Strict scale invariance on arbitrary non-orthogonal matrices
    W = torch.randn(24, 8, dtype=torch.float64)
    d1 = float(hadamard_covolume_defect(W, delta=1e-2).item())
    d2 = float(hadamard_covolume_defect(W * scales.unsqueeze(0), delta=1e-2).item())
    assert d1 > 0.0
    assert abs(d1 - d2) < 1e-12, f"Scale invariance violated: {d1} vs {d2}"

    # 3) Exact analytic gradient parity against PyTorch autograd (full & blocked, tall & wide!)
    for shape, block_n in [((24, 8), None), ((8, 24), None), ((32, 16), 8)]:
        W_a = torch.randn(shape, dtype=torch.float64, requires_grad=True)
        val = hadamard_covolume_defect(W_a, delta=1e-2, block_n=block_n)
        val.backward()
        g_auto = W_a.grad.detach()
        g_ana, val_ana = hadamard_covolume_analytic_grad(W_a.detach(), delta=1e-2, block_n=block_n)
        rel_err = float((g_ana - g_auto).abs().max().item() / (g_auto.abs().max().item() + 1e-12))
        assert abs(val_ana - float(val.item())) < 1e-12
        assert rel_err < 1e-10, f"Analytic vs autograd mismatch for {shape}, block_n={block_n}: {rel_err}"

    # 4) Strict tangency to each column's sphere (<g_j, w_j> == 0)
    W_t = torch.randn(24, 8, dtype=torch.float64)
    g_t, _ = hadamard_covolume_analytic_grad(W_t, delta=1e-2)
    max_cos = float(((g_t * W_t).sum(dim=0).abs() / (g_t.norm(dim=0) * W_t.norm(dim=0) + 1e-12)).max().item())
    assert max_cos < 1e-11, f"Hadamard gradient not tangent to column spheres: cos={max_cos}"

    # 5) Positive strength reduces defect; negative strength (failing control) increases defect!
    p_pos = torch.nn.Parameter(W_t.float().clone())
    p_neg = torch.nn.Parameter(W_t.float().clone())
    d0 = float(hadamard_covolume_defect(p_pos.data, delta=1e-2).item())
    for _ in range(5):
        apply_hadamard_covolume_step_([p_pos], strength=0.2, lr=0.1, delta=1e-2, block_n=16)
        apply_hadamard_covolume_step_([p_neg], strength=-0.2, lr=0.1, delta=1e-2, block_n=16)
    d_pos = float(hadamard_covolume_defect(p_pos.data, delta=1e-2).item())
    d_neg = float(hadamard_covolume_defect(p_neg.data, delta=1e-2).item())
    assert d_pos < d0 < d_neg, f"Expected d_pos ({d_pos}) < d0 ({d0}) < d_neg ({d_neg})"


def test_multiscale_timescales_exact_matched_mean_lag() -> None:
    target = 19.5
    for sched in ("single_beta", "dyadic_4ema", "golden_4ema", "logprime_4ema", "logprime_riesz"):
        taus, betas, weights = build_multiscale_timescales(sched, target_mean_tau=target)
        assert abs(sum(weights) - 1.0) < 1e-12
        mean_tau = sum(w * t for w, t in zip(weights, taus))
        assert abs(mean_tau - target) < 1e-10, f"Schedule {sched} mean tau mismatch: {mean_tau}"
        assert all(0.0 < b < 1.0 for b in betas)


def test_seesaw_householder_exact_orthogonal_equivariance_fp64() -> None:
    torch.manual_seed(99)
    X = torch.randn(3, 16, 12, dtype=torch.float64)
    # Exact roundtrip
    X_tw, u_l, v_l = apply_seesaw_conjugation(X, step_idx=7, n_reflections=3)
    X_back = unapply_seesaw_conjugation(X_tw, u_l, v_l)
    assert float((X_back - X).abs().max().item()) < 1e-13

    # Exact orthogonal equivariance of exact Polar factor: Q^T Polar(Q X R^T) R == Polar(X)
    U, _, Vh = torch.linalg.svd(X, full_matrices=False)
    P_ref = U @ Vh
    Ut, _, Vht = torch.linalg.svd(X_tw, full_matrices=False)
    P_ss = unapply_seesaw_conjugation(Ut @ Vht, u_l, v_l)
    assert float((P_ss - P_ref).abs().max().item()) < 1e-12


def test_multiscale_normuon_and_weight_ema_smoke() -> None:
    model = build_text_lm("tiny_cpu", seed=42)
    opt = MultiScaleNorMuon(
        model,
        lr=3e-3,
        adamw_lr=6e-4,
        schedule="logprime_riesz",
        ns_steps=5,
        compute_dtype="fp32",
        hadamard_readout_strength=0.05,
        seesaw_twist=True,
    )
    ema = MultiScaleWeightEMA(model, schedule="logprime_4ema", target_mean_tau=10.0)
    idx = torch.randint(0, 256, (2, 32))
    targets = torch.randint(0, 256, (2, 32))
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        _, loss = model(idx, targets=targets)
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        ema.update(model)
    orig = ema.blend_into(model)
    _, loss_ema = model(idx, targets=targets)
    assert torch.isfinite(loss_ema)
    ema.restore(model, orig)


def test_end_to_end_queue_runner_cpu_smoke() -> None:
    """Exercise all 4 task types + receipt generation + skip-on-rerun cleanly on CPU."""
    with tempfile.TemporaryDirectory() as tmp:
        q_path = os.path.join(tmp, "smoke_queue.json")
        res_dir = os.path.join(tmp, "results")
        cache_dir = os.path.join(tmp, "cache")
        queue = {
            "tasks": [
                {
                    "task_id": "S01_gates",
                    "type": "behrend_and_hadamard_gates",
                    "params": {"coherence_n_freqs": [16], "coherence_seq_lens": [64]},
                },
                {
                    "task_id": "S02_hadamard_lm",
                    "type": "hadamard_covolume_lm_sweep",
                    "params": {
                        "dataset": "synthetic",
                        "preset": "tiny_cpu",
                        "steps": 4,
                        "warmup_steps": 1,
                        "eval_interval": 4,
                        "eval_batches": 2,
                        "seq_len": 32,
                        "micro_batch_size": 2,
                        "grad_accum_steps": 1,
                    },
                },
                {
                    "task_id": "S03_logprime_ema",
                    "type": "logprime_multiscale_lm_sweep",
                    "params": {
                        "dataset": "synthetic",
                        "preset": "tiny_cpu",
                        "steps": 4,
                        "warmup_steps": 1,
                        "eval_interval": 4,
                        "eval_batches": 2,
                        "seq_len": 32,
                        "micro_batch_size": 2,
                        "grad_accum_steps": 1,
                    },
                },
                {
                    "task_id": "S04_seesaw_rope",
                    "type": "seesaw_and_rope_crucible",
                    "params": {
                        "dataset": "synthetic",
                        "preset": "tiny_cpu",
                        "ar_steps": 4,
                        "ar_n_pairs": 8,
                        "ar_n_queries": 2,
                        "ar_batch_size": 4,
                        "lm_steps": 4,
                        "seq_len": 32,
                        "micro_batch_size": 2,
                        "grad_accum_steps": 1,
                    },
                },
            ]
        }
        with open(q_path, "w", encoding="utf-8") as f:
            json.dump(queue, f)

        out1 = run_queue([q_path], results_dir=res_dir, cache_dir=cache_dir, hf_repo="")
        assert all(t["status"] == "ok" for t in out1["summary"]), f"Smoke task failed: {out1}"

        # Re-run without force: all 4 tasks MUST skip cleanly
        out2 = run_queue([q_path], results_dir=res_dir, cache_dir=cache_dir, hf_repo="")
        assert all(t["status"] == "skipped" for t in out2["summary"])


def test_multiscale_normuon_cooldown_taper() -> None:
    """Verify slow-EMA cosine cooldown taper preserves sum=1 and zeroes tau > cooldown_max_tau."""
    model = torch.nn.Sequential(torch.nn.Linear(16, 16, bias=False))
    opt = MultiScaleNorMuon(
        model,
        schedule="wide_zeta_half_4ema",
        target_mean_tau=40.0,
        slow_taper_start_frac=0.50,
        slow_taper_end_frac=0.85,
        cooldown_max_tau=22.0,
        total_steps=800,
    )
    assert opt.active_ema_weights(1) == list(opt.ema_weights)
    assert opt.active_ema_weights(400) == list(opt.ema_weights)
    w_mid = opt.active_ema_weights(540)
    assert abs(sum(w_mid) - 1.0) < 1e-12
    w_end = opt.active_ema_weights(680)
    assert abs(sum(w_end) - 1.0) < 1e-12
    for tau, wi in zip(opt.taus, w_end):
        if tau > 22.0:
            assert wi == 0.0
    assert opt.active_ema_weights(800) == w_end

    # Fast-taper mode (Polar-SNR cooldown: drop noisy fast tau < 19.0)
    opt_fast = MultiScaleNorMuon(
        model,
        schedule="dyadic_4ema",
        target_mean_tau=19.5,
        taper_mode="fast",
        slow_taper_start_frac=0.50,
        slow_taper_end_frac=0.85,
        cooldown_min_tau=19.0,
        total_steps=800,
    )
    assert opt_fast.active_ema_weights(400) == list(opt_fast.ema_weights)
    wf_end = opt_fast.active_ema_weights(680)
    assert abs(sum(wf_end) - 1.0) < 1e-12
    for tau, wi in zip(opt_fast.taus, wf_end):
        if tau < 19.0:
            assert wi == 0.0

    # Single-buffer cosine fast->slow beta annealing
    opt_ann = MultiScaleNorMuon(
        model,
        schedule="single_beta",
        target_mean_tau=19.5,
        beta_anneal_start=0.88,
        beta_anneal_end=0.975,
        beta_anneal_start_frac=0.25,
        beta_anneal_end_frac=0.95,
        total_steps=800,
    )
    assert abs(opt_ann.active_single_beta(1) - 0.88) < 1e-12
    assert abs(opt_ann.active_single_beta(200) - 0.88) < 1e-12
    assert 0.92 < opt_ann.active_single_beta(480) < 0.935
    assert abs(opt_ann.active_single_beta(760) - 0.975) < 1e-12
    assert abs(opt_ann.active_single_beta(800) - 0.975) < 1e-12


