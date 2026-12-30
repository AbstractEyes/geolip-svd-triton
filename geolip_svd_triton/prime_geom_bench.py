"""
prime_geom_bench.py — Fault-isolated, resumable GPU benchmark runner for Prime-Geometry Optimization.

Executes queued tasks from JSON files (e.g. `tasks/prime_geom_optim_queue.json`), writes
atomic local receipts, and syncs each completed task to Hugging Face Hub
(`AbstractPhil/geolip-prime-geom-optim-runs`) so live Colab cards (A100-40G / A100-80G / G4)
can be fed new waves continuously without restarting the runtime or losing progress.

Supported task types:
  1. `behrend_and_hadamard_gates`:
       Exact Behrend digit-sphere anti-collision proof + failing controls, matched-bandwidth
       rotary phase coherence benchmark, and fp64/fp32 Hadamard-covolume parity & GPU speed.
  2. `hadamard_covolume_lm_sweep`:
       Real WikiText-103 ByteLM head-to-head sweep testing scale-invariant Hadamard-covolume
       regularization on AdamW & NorMuonNS8 readouts + explicit negative-strength failing control.
  3. `logprime_multiscale_lm_sweep`:
       Real WikiText-103 ByteLM head-to-head sweep comparing single-beta vs dyadic vs golden
       irrational vs Q-linearly-independent Log-Prime vs Log-Prime Riesz multi-scale momentum
       (exact matched mean lag) + online Dyadic pHEMA vs Log-Prime EMA weight-averaging check.
  4. `seesaw_and_rope_crucible`:
       (A1) Chained bf16 Polar/NS drift suppression via Seesaw Householder conjugation;
       (A2) Iterative short-term -> long-term Procrustes sleep-consolidation drift test;
       (B1) Long-range Associative Recall RoPE frequency showdown (Behrend vs Log-Prime vs Golden
            vs Standard vs Harmonic failing control);
       (B2) Live WikiText-103 ByteLM RoPE frequency showdown.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
import time
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .benchmarks.svd_bench import format_markdown_table
from .dispatch import batched_polar, newton_schulz_polar
from .hardware import (
    GPUProfile,
    cleanup_gpu,
    configure_runtime_env,
    detect_gpu_profile,
    get_amp_dtype,
    ieee_fp32_matmul,
)
from .hf_sync import HFResultsSync, fetch_hf_text, list_hf_tree
from .optim.parity import measure_readout_and_last_block_health
from .prime_geom_optim import (
    CustomRotaryEmbedding,
    MultiScaleNorMuon,
    MultiScaleWeightEMA,
    apply_seesaw_conjugation,
    build_behrend_sphere_set,
    build_frequency_schedule,
    count_weighted_3term_collisions,
    hadamard_covolume_analytic_grad,
    hadamard_covolume_defect,
    measure_model_hadamard_defects,
    measure_phase_dictionary_coherence,
    unapply_seesaw_conjugation,
)
from .text_bench.data import ByteMemmapDataset, prepare_byte_dataset
from .text_bench.model import TextLM, get_lm_config
from .text_bench.runner import _lr_multiplier, evaluate_lm

DEFAULT_PRIME_HF_REPO = "AbstractPhil/geolip-prime-geom-optim-runs"


def _atomic_write_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def _atomic_write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def _seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_lm_with_rope(
    preset: str,
    rope_schedule: str = "standard",
    max_seq_len: Optional[int] = None,
    vocab_size: Optional[int] = None,
    seed: int = 42,
) -> TextLM:
    """Build `TextLM` seeded BEFORE creation and swap in `CustomRotaryEmbedding` if requested."""
    _seed_everything(seed)
    overrides: Dict[str, Any] = {}
    if max_seq_len is not None:
        overrides["max_seq_len"] = int(max_seq_len)
    if vocab_size is not None:
        overrides["vocab_size"] = int(vocab_size)
    cfg = get_lm_config(preset, **overrides)
    model = TextLM(cfg)
    if rope_schedule != "standard":
        model.rope = CustomRotaryEmbedding(
            head_dim=cfg.d_model // cfg.n_heads,
            max_seq_len=cfg.max_seq_len,
            schedule=rope_schedule,
            theta=cfg.rope_theta,
            seed=seed,
        )
    return model


def _parse_amp_dtype(amp_str: str) -> torch.dtype:
    key = str(amp_str).strip().lower()
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "half": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if key not in mapping:
        raise ValueError(f"Unsupported amp_dtype={amp_str!r}")
    return mapping[key]


def _resolve_batch_geometry(
    profile: GPUProfile,
    params: Dict[str, Any],
) -> Tuple[int, int, int, torch.dtype]:
    """Match effective tokens/step across A100-40G / A100-80G / G4 / L4 / CPU without OOM."""
    seq_len = int(params.get("seq_len", 512 if profile.tier != "cpu" else 128))
    if profile.tier in ("g4_blackwell_96g", "a100_80g"):
        mbs = int(params.get("micro_batch_size", 64))
        gacc = int(params.get("grad_accum_steps", 1))
    elif profile.tier == "a100_40g":
        mbs = int(params.get("micro_batch_size", 32))
        gacc = int(params.get("grad_accum_steps", 2))
    elif profile.tier in ("l4_24g", "rtx4090_24g"):
        mbs = int(params.get("micro_batch_size", 16))
        gacc = int(params.get("grad_accum_steps", 4))
    elif profile.tier == "cpu":
        mbs = int(params.get("micro_batch_size", 4))
        gacc = int(params.get("grad_accum_steps", 1))
    else:
        mbs = int(params.get("micro_batch_size", 16))
        gacc = int(params.get("grad_accum_steps", 2))

    amp_str = str(params.get("amp_dtype", profile.amp_dtype))
    amp_dt = _parse_amp_dtype(amp_str) if torch.cuda.is_available() else torch.float32
    return seq_len, mbs, gacc, amp_dt


# ─────────────────────────────────────────────────────────────────────────────
# Task 1: Behrend Anti-Collision, Rotary Coherence & Hadamard-Covolume Gates
# ─────────────────────────────────────────────────────────────────────────────

def run_behrend_and_hadamard_gates(params: Dict[str, Any], profile: GPUProfile) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[P01] Running Behrend digit-sphere, RoPE coherence & Hadamard-covolume gates on {profile.tier}...")

    # 1. Exact Behrend digit-sphere anti-collision gate + failing controls
    behrend_rows: List[Dict[str, Any]] = []
    configs = [
        ("sphere_d4_k4_L1", dict(dim=4, digit_bound=4, max_coeff=1, drop_sphere_constraint=False)),
        ("sphere_d5_k4_L2", dict(dim=4, digit_bound=5, max_coeff=2, drop_sphere_constraint=False)),
        ("sphere_d4_k5_L2", dict(dim=5, digit_bound=4, max_coeff=2, drop_sphere_constraint=False)),
        ("FAIL_CTRL_no_sphere", dict(dim=4, digit_bound=4, max_coeff=2, drop_sphere_constraint=True)),
        ("FAIL_CTRL_unsafe_base", dict(dim=4, digit_bound=5, max_coeff=2, base=5, drop_sphere_constraint=False)),
    ]
    behrend_ok = True
    for label, kw in configs:
        spec = build_behrend_sphere_set(**kw)
        # Cap collision scan set size on failing full-cube control so runtime stays instant
        scan_vals = spec["values"][:160]
        coll = count_weighted_3term_collisions(scan_vals, max_coeff=kw["max_coeff"])
        is_fail_ctrl = label.startswith("FAIL_CTRL")
        passed = (coll["total_weighted_collisions"] > 0) if is_fail_ctrl else (coll["total_weighted_collisions"] == 0)
        if not passed:
            behrend_ok = False
        behrend_rows.append(
            {
                "config": label,
                "size": spec["size"],
                "scanned": len(scan_vals),
                "base": spec["base"],
                "min_safe_base": spec["min_safe_base"],
                "radius_sq": spec["shell_radius_sq"],
                "weighted_3term_collisions": coll["total_weighted_collisions"],
                "ap3_collisions": coll["ap3_collisions"],
                "gate": "PASS" if passed else "FAIL",
            }
        )

    # 2. Matched-bandwidth phase dictionary coherence across all rotary schedules
    schedules = [
        "standard",
        "log_prime",
        "log_prime_c001",
        "behrend_linear",
        "behrend_log",
        "golden_irrational",
        "random_uniform",
        "harmonic_ctrl",
    ]
    coherence_rows: List[Dict[str, Any]] = []
    for n_f in tuple(params.get("coherence_n_freqs", (32, 64))):
        for seq_l in tuple(params.get("coherence_seq_lens", (256,))):
            for sched in schedules:
                freqs = build_frequency_schedule(int(n_f), kind=sched, seed=42, dtype=torch.float64)
                c = measure_phase_dictionary_coherence(freqs, seq_len=int(seq_l))
                coherence_rows.append(
                    {
                        "schedule": sched,
                        "n_freqs": int(n_f),
                        "seq_len": int(seq_l),
                        "max_cos": round(c["max_offdiag_cos"], 5),
                        "rms_cos": round(c["rms_offdiag_cos"], 5),
                        "welch_lb": round(c["welch_lower_bound"], 5),
                        "min_3way_gap": f"{c['min_3way_beat_gap']:.2e}",
                        "near_3way_beats": int(c["near_3way_beats_1e3"]),
                    }
                )

    # 3. Hadamard-covolume fp64 parity, exact scale-invariance, tangent check & GPU speed
    _seed_everything(42)
    M_test, N_test = 32, 8
    Q0 = torch.linalg.qr(torch.randn((M_test, N_test), dtype=torch.float64)).Q
    scales = torch.logspace(-2, 2, N_test, dtype=torch.float64)
    W_orth_scaled = Q0 * scales.unsqueeze(0)
    d_orth_scaled = float(hadamard_covolume_defect(W_orth_scaled, delta=1e-6).item())

    W_rand = torch.randn((M_test, N_test), dtype=torch.float64, requires_grad=True)
    loss_auto = hadamard_covolume_defect(W_rand, delta=1e-2)
    loss_auto.backward()
    g_auto = W_rand.grad.detach()
    g_ana, d_ana = hadamard_covolume_analytic_grad(W_rand.detach(), delta=1e-2)
    grad_rel_err = float((g_ana - g_auto).abs().max().item() / (g_auto.abs().max().item() + 1e-12))

    # Tangent check: <g_j, w_j> / (||g_j|| ||w_j||) should be ~0 for every column
    w_det = W_rand.detach()
    col_cos = ((g_ana * w_det).sum(dim=0).abs() / (g_ana.norm(dim=0) * w_det.norm(dim=0) + 1e-12)).max().item()

    # Scale invariance of defect on non-orthogonal random matrix
    d_base = float(hadamard_covolume_defect(w_det, delta=1e-2).item())
    d_rescaled = float(hadamard_covolume_defect(w_det * scales.unsqueeze(0), delta=1e-2).item())
    scale_inv_err = abs(d_base - d_rescaled)

    hadamard_ok = (
        (d_orth_scaled < 1e-11)
        and (grad_rel_err < 1e-10)
        and (col_cos < 1e-11)
        and (scale_inv_err < 1e-12)
    )

    # 4. GPU micro-benchmark of block-Triton Hadamard analytic grad vs full torch.linalg.svd
    speed_rows: List[Dict[str, Any]] = []
    shapes = [(512, 512), (1024, 1024), (1280, 3520)] if device.type == "cuda" else [(128, 64), (256, 128)]
    n_iters = 20 if device.type == "cuda" else 3
    for m_s, n_s in shapes:
        W_b = torch.randn((m_s, n_s), device=device, dtype=torch.float32)
        # Warmup
        _ = hadamard_covolume_analytic_grad(W_b, delta=1e-2, block_n=16)
        _ = hadamard_covolume_analytic_grad(W_b, delta=1e-2, block_n=None)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_iters):
            _ = hadamard_covolume_analytic_grad(W_b, delta=1e-2, block_n=16)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_block_ms = 1000.0 * (time.perf_counter() - t0) / n_iters

        t0 = time.perf_counter()
        for _ in range(n_iters):
            _ = hadamard_covolume_analytic_grad(W_b, delta=1e-2, block_n=None)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_full_ms = 1000.0 * (time.perf_counter() - t0) / n_iters

        speed_rows.append(
            {
                "shape": f"{m_s}x{n_s}",
                "block16_ms": round(t_block_ms, 3),
                "full_svd_ms": round(t_full_ms, 3),
                "speedup": f"{t_full_ms / max(t_block_ms, 1e-6):.2f}x",
            }
        )

    passed = bool(behrend_ok and hadamard_ok)
    md = "\n\n".join(
        [
            "### 1. Behrend Digit-Sphere Anti-Collision Gate",
            format_markdown_table(behrend_rows),
            "### 2. Matched-Bandwidth Rotary Phase Coherence",
            format_markdown_table(coherence_rows),
            "### 3. Hadamard-Covolume Speed (Block-16 Triton SVD vs Full SVD)",
            format_markdown_table(speed_rows),
        ]
    )
    print(md)
    return {
        "passed": passed,
        "behrend_gate_passed": behrend_ok,
        "hadamard_gate_passed": hadamard_ok,
        "hadamard_fp64_metrics": {
            "orth_scaled_10000x_defect": d_orth_scaled,
            "analytic_vs_autograd_rel_err": grad_rel_err,
            "max_column_tangent_cos": float(col_cos),
            "random_scale_invariance_err": scale_inv_err,
            "defect_val_match_err": abs(d_ana - d_base),
        },
        "behrend_rows": behrend_rows,
        "coherence_rows": coherence_rows,
        "speed_rows": speed_rows,
        "markdown_table": md,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Shared Single-Arm ByteLM Trainer (Resumable & Telemetry-Rich)
# ─────────────────────────────────────────────────────────────────────────────

def _train_single_lm_arm(
    *,
    arm_name: str,
    dataset: ByteMemmapDataset,
    profile: GPUProfile,
    preset: str,
    steps: int,
    warmup_steps: int,
    seq_len: int,
    mbs: int,
    gacc: int,
    amp_dtype: torch.dtype,
    seed: int = 42,
    rope_schedule: str = "standard",
    optim_kwargs: Optional[Dict[str, Any]] = None,
    track_weight_emas: bool = False,
    single_phema_only: bool = False,
    eval_batches: int = 16,
    eval_interval: int = 100,
    log_interval: int = 100,
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and amp_dtype != torch.float32
    okw = dict(optim_kwargs or {})

    model = _build_lm_with_rope(
        preset=preset,
        rope_schedule=rope_schedule,
        max_seq_len=max(seq_len, 512),
        seed=seed,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    opt = MultiScaleNorMuon(model, **okw)
    base_lrs = [float(g["lr"]) for g in opt.param_groups]

    ema_trackers: Dict[str, MultiScaleWeightEMA] = {}
    if track_weight_emas:
        ema_trackers["dyadic_phema"] = MultiScaleWeightEMA(model, schedule="dyadic_4ema", target_mean_tau=40.0)
        if not single_phema_only:
            ema_trackers["golden_ema"] = MultiScaleWeightEMA(model, schedule="golden_4ema", target_mean_tau=40.0)
            ema_trackers["logprime_ema"] = MultiScaleWeightEMA(model, schedule="logprime_4ema", target_mean_tau=40.0)
            ema_trackers["logprime_riesz_ema"] = MultiScaleWeightEMA(model, schedule="logprime_riesz", target_mean_tau=40.0)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    rng = np.random.default_rng(seed + 10007)
    train_losses: List[float] = []
    history: List[Dict[str, Any]] = []
    t_start = time.perf_counter()
    tokens_total = 0
    step1_rms = 0.0
    nonfinite = False

    # Initial eval before training
    init_eval = evaluate_lm(model, dataset, mbs, seq_len, min(eval_batches, 8), device, amp_dtype)
    history.append({"step": 0, **init_eval})

    model.train()
    for step in range(1, steps + 1):
        mult = _lr_multiplier(step - 1, steps, warmup_steps, min_ratio=0.1)
        for g, blr in zip(opt.param_groups, base_lrs):
            g["lr"] = blr * mult

        opt.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(gacc):
            x, y = dataset.sample_batch(mbs, seq_len, split="train", device=device, rng=rng)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                _, loss = model(x, targets=y)
                scaled_loss = loss / float(gacc)
            if not torch.isfinite(loss):
                nonfinite = True
                break
            scaled_loss.backward()
            accum_loss += float(loss.item()) / float(gacc)
            tokens_total += int(x.numel())

        if nonfinite:
            print(f"  [{arm_name}] NONFINITE loss at step {step}; halting arm cleanly.")
            break

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        # Measure exact step-1 parameter update RMS (Law D diagnostic)
        if step == 1:
            snap = [p.detach().float().clone() for p in model.parameters() if p.ndim == 2]
            opt.step()
            cur = [p.detach().float() for p in model.parameters() if p.ndim == 2]
            diffs = [float((c - s).pow(2).mean().sqrt().item()) for c, s in zip(cur, snap)]
            step1_rms = float(sum(diffs) / max(len(diffs), 1))
        else:
            opt.step()

        if track_weight_emas:
            for tr in ema_trackers.values():
                tr.update(model)

        train_losses.append(accum_loss)

        if step % eval_interval == 0 or step == steps:
            ev = evaluate_lm(model, dataset, mbs, seq_len, eval_batches, device, amp_dtype)
            ev["step"] = step
            ev["train_loss"] = accum_loss
            history.append(ev)
            if step % log_interval == 0 or step == steps:
                elapsed = max(time.perf_counter() - t_start, 1e-6)
                pc1_v = float(ev.get("last_block_pc1_share", ev.get("pc1_share", 0.0)))
                print(
                    f"  [{arm_name}] step {step:4d}/{steps} | train={accum_loss:.4f} "
                    f"| val_bpb={ev['val_bpb']:.4f} | erank={ev['last_block_erank']:.1f} "
                    f"| pc1={pc1_v:.3f} | {tokens_total / elapsed:,.0f} tok/s"
                )

    elapsed = max(time.perf_counter() - t_start, 1e-6)
    final_eval = history[-1]
    had_defects = measure_model_hadamard_defects(model, delta=1e-2, block_n=16)

    ema_results: Dict[str, Dict[str, float]] = {}
    if track_weight_emas and not nonfinite:
        for ema_name, tr in ema_trackers.items():
            orig = tr.blend_into(model)
            ev_e = evaluate_lm(model, dataset, mbs, seq_len, eval_batches, device, amp_dtype)
            ema_results[ema_name] = {
                "val_bpb": float(ev_e["val_bpb"]),
                "val_loss": float(ev_e["val_loss"]),
                "last_block_erank": float(ev_e["last_block_erank"]),
            }
            tr.restore(model, orig)

    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated() / (1024 ** 3))
        if device.type == "cuda"
        else 0.0
    )

    result = {
        "arm": arm_name,
        "preset": preset,
        "params_m": round(n_params / 1e6, 2),
        "rope_schedule": rope_schedule,
        "steps_completed": len(train_losses),
        "nonfinite": nonfinite,
        "val_bpb": round(float(final_eval["val_bpb"]), 5),
        "val_loss": round(float(final_eval["val_loss"]), 5),
        "final_train_loss": round(float(train_losses[-1]) if train_losses else float("nan"), 5),
        "last_block_erank": round(float(final_eval["last_block_erank"]), 2),
        "pc1_share": round(float(final_eval.get("last_block_pc1_share", final_eval.get("pc1_share", 0.0))), 4),
        "readout_spec_norm": round(float(final_eval.get("readout_spectral_norm", 0.0)), 3),
        "int_had_defect": round(had_defects["interior_hadamard_defect"], 5),
        "read_had_defect": round(had_defects["readout_hadamard_defect"], 5),
        "step1_rms": float(f"{step1_rms:.3e}"),
        "tok_per_s": round(tokens_total / elapsed, 1),
        "wall_s": round(elapsed, 2),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "ema_evals": ema_results,
        "history": history,
    }
    del model, opt, ema_trackers
    cleanup_gpu()
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Task 2: Hadamard-Covolume Spectral Guard on Real WikiText-103 ByteLM
# ─────────────────────────────────────────────────────────────────────────────

def run_hadamard_covolume_lm_sweep(
    params: Dict[str, Any],
    profile: GPUProfile,
    cache_dir: str,
) -> Dict[str, Any]:
    dataset_name = str(params.get("dataset", "wikitext103" if profile.tier != "cpu" else "synthetic"))
    max_train_bytes = int(params.get("max_train_bytes", 16_000_000))
    max_val_bytes = int(params.get("max_val_bytes", 1_000_000))
    dataset = prepare_byte_dataset(
        dataset_name,
        cache_dir=cache_dir,
        max_train_bytes=max_train_bytes,
        max_val_bytes=max_val_bytes,
    )

    preset = str(params.get("preset", "nano_15m" if profile.tier != "cpu" else "tiny_cpu"))
    steps = int(params.get("steps", 600 if profile.tier != "cpu" else 20))
    warmup = int(params.get("warmup_steps", max(1, steps // 10)))
    seed = int(params.get("seed", 42))
    eval_interval = int(params.get("eval_interval", max(1, steps // 4)))
    eval_batches = int(params.get("eval_batches", 16 if profile.tier != "cpu" else 4))
    seq_len, mbs, gacc, amp_dt = _resolve_batch_geometry(profile, params)
    muon_dtype = "bf16" if (profile.supports_bf16 and torch.cuda.is_available()) else "fp32"

    arms_cfg: List[Tuple[str, Dict[str, Any]]] = [
        (
            "adamw_baseline",
            dict(use_muon=False, adamw_lr=6e-4, readout_wd=0.1),
        ),
        (
            "hadamard_adamw_int005",
            dict(
                use_muon=False,
                adamw_lr=6e-4,
                readout_wd=0.1,
                hadamard_interior_strength=0.05,
                hadamard_readout_strength=0.05,
                hadamard_interval=4,
            ),
        ),
        (
            "normuon_ns8_champion",
            dict(
                use_muon=True,
                lr=3e-3,
                adamw_lr=6e-4,
                matrix_wd=0.01,
                readout_wd=0.1,
                schedule="single_beta",
                ns_steps=8,
                normuon_beta2=0.95,
                compute_dtype=muon_dtype,
            ),
        ),
        (
            "hadamard_normuon_read010",
            dict(
                use_muon=True,
                lr=3e-3,
                adamw_lr=6e-4,
                matrix_wd=0.01,
                readout_wd=0.1,
                schedule="single_beta",
                ns_steps=8,
                normuon_beta2=0.95,
                compute_dtype=muon_dtype,
                hadamard_readout_strength=0.10,
                hadamard_interval=4,
            ),
        ),
        (
            "hadamard_normuon_both",
            dict(
                use_muon=True,
                lr=3e-3,
                adamw_lr=6e-4,
                matrix_wd=0.01,
                readout_wd=0.1,
                schedule="single_beta",
                ns_steps=8,
                normuon_beta2=0.95,
                compute_dtype=muon_dtype,
                hadamard_interior_strength=0.02,
                hadamard_readout_strength=0.10,
                hadamard_interval=4,
            ),
        ),
        (
            "FAIL_CTRL_anti_hadamard",
            dict(
                use_muon=True,
                lr=3e-3,
                adamw_lr=6e-4,
                matrix_wd=0.01,
                readout_wd=0.1,
                schedule="single_beta",
                ns_steps=8,
                normuon_beta2=0.95,
                compute_dtype=muon_dtype,
                hadamard_interior_strength=-0.25,
                hadamard_readout_strength=-0.25,
                hadamard_interval=2,
            ),
        ),
    ]

    print(
        f"[P02] Hadamard-Covolume LM Sweep | preset={preset} steps={steps} "
        f"bs={mbs}x{gacc}@S={seq_len} ({mbs * gacc * seq_len:,} tok/step) dataset={dataset_name}"
    )
    results: List[Dict[str, Any]] = []
    for name, okw in arms_cfg:
        r = _train_single_lm_arm(
            arm_name=name,
            dataset=dataset,
            profile=profile,
            preset=preset,
            steps=steps,
            warmup_steps=warmup,
            seq_len=seq_len,
            mbs=mbs,
            gacc=gacc,
            amp_dtype=amp_dt,
            seed=seed,
            optim_kwargs=okw,
            eval_batches=eval_batches,
            eval_interval=eval_interval,
            log_interval=eval_interval,
        )
        results.append(r)

    summary_rows = [
        {k: r[k] for k in (
            "arm", "val_bpb", "last_block_erank", "pc1_share",
            "int_had_defect", "read_had_defect", "readout_spec_norm", "tok_per_s", "nonfinite",
        )}
        for r in results
    ]
    md = "### P02 — Hadamard-Covolume Spectral Guard (WikiText-103 ByteLM)\n\n" + format_markdown_table(summary_rows)
    print(md)
    by_name = {r["arm"]: r for r in results}
    fail_ctrl_degraded = (
        by_name["FAIL_CTRL_anti_hadamard"]["nonfinite"]
        or by_name["FAIL_CTRL_anti_hadamard"]["val_bpb"] > by_name["normuon_ns8_champion"]["val_bpb"]
        or by_name["FAIL_CTRL_anti_hadamard"]["int_had_defect"] > by_name["normuon_ns8_champion"]["int_had_defect"]
    )
    return {
        "passed": True,
        "failing_control_active": bool(fail_ctrl_degraded),
        "summary_rows": summary_rows,
        "arms": results,
        "markdown_table": md,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Task 3: Log-Prime Multi-Scale Momentum & Riesz Smoothing (+ Weight EMA Duel)
# ─────────────────────────────────────────────────────────────────────────────

def run_logprime_multiscale_lm_sweep(
    params: Dict[str, Any],
    profile: GPUProfile,
    cache_dir: str,
) -> Dict[str, Any]:
    dataset_name = str(params.get("dataset", "wikitext103" if profile.tier != "cpu" else "synthetic"))
    max_train_bytes = int(params.get("max_train_bytes", 16_000_000))
    max_val_bytes = int(params.get("max_val_bytes", 1_000_000))
    dataset = prepare_byte_dataset(
        dataset_name,
        cache_dir=cache_dir,
        max_train_bytes=max_train_bytes,
        max_val_bytes=max_val_bytes,
    )

    preset = str(params.get("preset", "nano_15m" if profile.tier != "cpu" else "tiny_cpu"))
    steps = int(params.get("steps", 600 if profile.tier != "cpu" else 20))
    warmup = int(params.get("warmup_steps", max(1, steps // 10)))
    seed = int(params.get("seed", 42))
    eval_interval = int(params.get("eval_interval", max(1, steps // 4)))
    eval_batches = int(params.get("eval_batches", 16 if profile.tier != "cpu" else 4))
    seq_len, mbs, gacc, amp_dt = _resolve_batch_geometry(profile, params)
    muon_dtype = "bf16" if (profile.supports_bf16 and torch.cuda.is_available()) else "fp32"

    schedules = [
        ("normuon_single_beta", "single_beta", True),
        ("normuon_dyadic_4ema", "dyadic_4ema", False),
        ("normuon_golden_4ema", "golden_4ema", False),
        ("normuon_logprime_4ema", "logprime_4ema", False),
        ("normuon_logprime_riesz", "logprime_riesz", False),
    ]

    print(
        f"[P03] Log-Prime Multi-Scale EMA Sweep (matched mean tau=19.5) | preset={preset} "
        f"steps={steps} bs={mbs}x{gacc}@S={seq_len} dataset={dataset_name}"
    )
    results: List[Dict[str, Any]] = []
    for arm_name, sched, track_ema in schedules:
        r = _train_single_lm_arm(
            arm_name=arm_name,
            dataset=dataset,
            profile=profile,
            preset=preset,
            steps=steps,
            warmup_steps=warmup,
            seq_len=seq_len,
            mbs=mbs,
            gacc=gacc,
            amp_dtype=amp_dt,
            seed=seed,
            optim_kwargs=dict(
                use_muon=True,
                lr=3e-3,
                adamw_lr=6e-4,
                matrix_wd=0.01,
                readout_wd=0.1,
                schedule=sched,
                target_mean_tau=19.5,
                ns_steps=8,
                normuon_beta2=0.95,
                compute_dtype=muon_dtype,
            ),
            track_weight_emas=track_ema,
            eval_batches=eval_batches,
            eval_interval=eval_interval,
            log_interval=eval_interval,
        )
        results.append(r)

    summary_rows = [
        {k: r[k] for k in (
            "arm", "val_bpb", "last_block_erank", "pc1_share",
            "step1_rms", "tok_per_s", "nonfinite",
        )}
        for r in results
    ]

    ema_rows: List[Dict[str, Any]] = []
    raw_ref = results[0]
    ema_rows.append(
        {
            "weight_avg": "raw_final_weights",
            "val_bpb": raw_ref["val_bpb"],
            "delta_vs_raw": 0.0,
            "last_block_erank": raw_ref["last_block_erank"],
        }
    )
    for ename, ev in raw_ref.get("ema_evals", {}).items():
        ema_rows.append(
            {
                "weight_avg": ename,
                "val_bpb": round(ev["val_bpb"], 5),
                "delta_vs_raw": round(ev["val_bpb"] - raw_ref["val_bpb"], 5),
                "last_block_erank": round(ev["last_block_erank"], 2),
            }
        )

    md = "\n\n".join(
        [
            "### P03A — Multi-Scale Momentum Schedules (Matched Mean Lag tau=19.5)",
            format_markdown_table(summary_rows),
            "### P03B — Online Weight Averaging (Dyadic pHEMA vs Golden vs Log-Prime EMA)",
            format_markdown_table(ema_rows),
        ]
    )
    print(md)
    return {
        "passed": True,
        "summary_rows": summary_rows,
        "weight_ema_rows": ema_rows,
        "arms": results,
        "markdown_table": md,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Task 4: Seesaw Per-Step Orthogonal Twisting + RoPE Frequency Showdown
# ─────────────────────────────────────────────────────────────────────────────

def _run_seesaw_drift_experiment(device: torch.device, profile: GPUProfile) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Part A1 (chained bf16 Polar/NS drift) & Part A2 (Procrustes sleep-consolidation drift)."""
    low_dt = torch.bfloat16 if (device.type == "cuda" and profile.supports_bf16) else torch.float32
    M, N = (128, 128) if device.type == "cuda" else (48, 48)
    checkpoints = (10, 25, 50, 100, 200) if device.type == "cuda" else (10, 25, 50)
    max_m = max(checkpoints)

    # Part A1: Chained bf16 Newton-Schulz Polar trajectory vs exact fp64 Polar reference
    polar_rows: List[Dict[str, Any]] = []
    for cond in (100.0, 10000.0):
        _seed_everything(101 + int(cond))
        U0 = torch.linalg.qr(torch.randn((M, N), device=device, dtype=torch.float64)).Q
        V0 = torch.linalg.qr(torch.randn((N, N), device=device, dtype=torch.float64)).Q
        s_vec = torch.logspace(0.0, -math.log10(cond), N, device=device, dtype=torch.float64)
        base_grad = (U0 * s_vec.unsqueeze(0)) @ V0.T

        W_ref = torch.zeros((M, N), device=device, dtype=torch.float64)
        W_plain = torch.zeros((M, N), device=device, dtype=torch.float32)
        W_seesaw = torch.zeros((M, N), device=device, dtype=torch.float32)
        eta = 0.02

        errs_plain: Dict[int, float] = {}
        errs_seesaw: Dict[int, float] = {}
        t_plain = 0.0
        t_seesaw = 0.0

        for k in range(1, max_m + 1):
            # Slowly drifting structured gradient + small isotropic noise (mimics real SGD/Muon!)
            noise = 0.05 * torch.randn((M, N), device=device, dtype=torch.float64)
            G_k = base_grad + noise
            # Exact fp64 Polar direction
            Ur, _, Vhr = torch.linalg.svd(G_k, full_matrices=False)
            D_ref = Ur @ Vhr
            W_ref = W_ref - eta * D_ref

            G_low = G_k.to(low_dt)
            t0 = time.perf_counter()
            D_plain = newton_schulz_polar(G_low, steps=5, compute_dtype=low_dt).float()
            t_plain += time.perf_counter() - t0
            W_plain = W_plain - eta * D_plain

            t0 = time.perf_counter()
            G_tw, u_l, v_l = apply_seesaw_conjugation(G_low, step_idx=k, n_reflections=2)
            D_tw = newton_schulz_polar(G_tw, steps=5, compute_dtype=low_dt)
            D_ss = unapply_seesaw_conjugation(D_tw, u_l, v_l).float()
            t_seesaw += time.perf_counter() - t0
            W_seesaw = W_seesaw - eta * D_ss

            if k in checkpoints:
                ref_norm = float(W_ref.norm().item()) + 1e-12
                errs_plain[k] = float((W_plain.double() - W_ref).norm().item() / ref_norm)
                errs_seesaw[k] = float((W_seesaw.double() - W_ref).norm().item() / ref_norm)

        # Fit log-log drift exponent alpha in err(m) ~ m^alpha
        xs = np.log(np.array(checkpoints, dtype=np.float64))
        alpha_plain = float(np.polyfit(xs, np.log(np.array([errs_plain[c] for c in checkpoints]) + 1e-12), 1)[0])
        alpha_seesaw = float(np.polyfit(xs, np.log(np.array([errs_seesaw[c] for c in checkpoints]) + 1e-12), 1)[0])
        polar_rows.append(
            {
                "cond": f"{cond:.0e}",
                "dtype": str(low_dt).replace("torch.", ""),
                f"err_plain_m{max_m}": round(errs_plain[max_m], 5),
                f"err_seesaw_m{max_m}": round(errs_seesaw[max_m], 5),
                "drift_ratio": f"{errs_plain[max_m] / max(errs_seesaw[max_m], 1e-12):.2f}x",
                "alpha_plain": round(alpha_plain, 3),
                "alpha_seesaw": round(alpha_seesaw, 3),
                "overhead_pct": round(100.0 * (t_seesaw - t_plain) / max(t_plain, 1e-9), 1),
            }
        )

    # Part A2: Iterative Short-Term -> Long-Term Procrustes Sleep Consolidation (m = 1..50 cycles)
    sleep_cycles = 50 if device.type == "cuda" else 25
    D_emb, K_anc = (128, 16) if device.type == "cuda" else (48, 8)
    _seed_everything(777)
    # Ground-truth long-term anchor dictionary on unit sphere
    A_true = torch.linalg.qr(torch.randn((D_emb, K_anc), device=device, dtype=torch.float64)).Q
    A_lt_plain = A_true.to(low_dt).clone()
    A_lt_seesaw = A_true.to(low_dt).clone()
    A_lt_fp64 = A_true.clone()

    for cyc in range(1, sleep_cycles + 1):
        # Short-term buffer observes an orthogonal drift + anisotropic sensor noise
        R_true = torch.linalg.qr(torch.randn((D_emb, D_emb), device=device, dtype=torch.float64)).Q
        S_obs = R_true @ A_true + 0.08 * torch.randn((D_emb, K_anc), device=device, dtype=torch.float64)

        # Exact fp64 Procrustes alignment: min_Q ||Q S_obs - A_lt||_F -> Q = Polar(A_lt S_obs^T)
        M64 = A_lt_fp64 @ S_obs.T
        U64, _, Vh64 = torch.linalg.svd(M64, full_matrices=False)
        aligned_64 = (U64 @ Vh64) @ S_obs
        A_lt_fp64 = 0.85 * A_lt_fp64 + 0.15 * aligned_64
        A_lt_fp64 = torch.linalg.qr(A_lt_fp64).Q

        # Untwisted bf16 NS-5 Procrustes consolidation
        M_pl = A_lt_plain @ S_obs.to(low_dt).T
        Q_pl = newton_schulz_polar(M_pl, steps=5, compute_dtype=low_dt)
        A_lt_plain = (0.85 * A_lt_plain.float() + 0.15 * (Q_pl @ S_obs.to(low_dt)).float()).to(low_dt)
        A_lt_plain = newton_schulz_polar(A_lt_plain, steps=5, compute_dtype=low_dt).to(low_dt)

        # Seesaw-Twisted bf16 NS-5 Procrustes consolidation
        M_ss = A_lt_seesaw @ S_obs.to(low_dt).T
        M_tw, u1, v1 = apply_seesaw_conjugation(M_ss, step_idx=cyc * 2, n_reflections=2)
        Q_ss = unapply_seesaw_conjugation(newton_schulz_polar(M_tw, steps=5, compute_dtype=low_dt), u1, v1)
        A_mix = (0.85 * A_lt_seesaw.float() + 0.15 * (Q_ss @ S_obs.to(low_dt)).float()).to(low_dt)
        A_tw, u2, v2 = apply_seesaw_conjugation(A_mix, step_idx=cyc * 2 + 1, n_reflections=2)
        A_lt_seesaw = unapply_seesaw_conjugation(
            newton_schulz_polar(A_tw, steps=5, compute_dtype=low_dt), u2, v2
        ).to(low_dt)

    def _anchor_cos(A: Tensor, B: Tensor) -> float:
        a = F.normalize(A.double(), dim=0)
        b = F.normalize(B.double(), dim=0)
        return float((a * b).sum(dim=0).mean().item())

    sleep_rows = [
        {
            "consolidation": "fp64_exact_procrustes",
            "cycles": sleep_cycles,
            "anchor_cos_vs_true": round(_anchor_cos(A_lt_fp64, A_true), 5),
            "hadamard_defect": round(float(hadamard_covolume_defect(A_lt_fp64, delta=1e-4).item()), 6),
        },
        {
            "consolidation": "bf16_ns5_untwisted",
            "cycles": sleep_cycles,
            "anchor_cos_vs_true": round(_anchor_cos(A_lt_plain, A_true), 5),
            "hadamard_defect": round(float(hadamard_covolume_defect(A_lt_plain.float(), delta=1e-4).item()), 6),
        },
        {
            "consolidation": "bf16_ns5_seesaw_twisted",
            "cycles": sleep_cycles,
            "anchor_cos_vs_true": round(_anchor_cos(A_lt_seesaw, A_true), 5),
            "hadamard_defect": round(float(hadamard_covolume_defect(A_lt_seesaw.float(), delta=1e-4).item()), 6),
        },
    ]
    return polar_rows, sleep_rows


def _sample_assoc_recall_batch(
    batch_size: int,
    n_pairs: int,
    n_queries: int,
    vocab_keys: int,
    vocab_vals: int,
    device: torch.device,
    rng: np.random.Generator,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Generate causal Multi-Query Associative Recall sequences: [k1, v1, ..., kP, vP, SEP, q1, a1, ...]."""
    # Token layout: keys in [0, vocab_keys), values in [vocab_keys, vocab_keys+vocab_vals), SEP = vocab_keys+vocab_vals
    sep_tok = vocab_keys + vocab_vals
    seq_len = 2 * n_pairs + 1 + 2 * n_queries
    seq = np.zeros((batch_size, seq_len), dtype=np.int64)
    loss_mask = np.zeros((batch_size, seq_len - 1), dtype=np.float32)

    for b in range(batch_size):
        keys = rng.choice(vocab_keys, size=n_pairs, replace=False)
        vals = rng.integers(vocab_keys, vocab_keys + vocab_vals, size=n_pairs)
        for i in range(n_pairs):
            seq[b, 2 * i] = keys[i]
            seq[b, 2 * i + 1] = vals[i]
        seq[b, 2 * n_pairs] = sep_tok
        # Query from the earliest half of pairs to stress long-range rotary fidelity!
        q_indices = rng.choice(max(1, n_pairs // 2), size=n_queries, replace=False)
        base = 2 * n_pairs + 1
        for qi, idx in enumerate(q_indices):
            seq[b, base + 2 * qi] = keys[idx]
            seq[b, base + 2 * qi + 1] = vals[idx]
            loss_mask[b, base + 2 * qi] = 1.0  # predict vals[idx] given keys[idx]

    t_seq = torch.from_numpy(seq).to(device)
    x = t_seq[:, :-1]
    y = t_seq[:, 1:]
    mask = torch.from_numpy(loss_mask).to(device)
    return x, y, mask


def run_seesaw_and_rope_crucible(
    params: Dict[str, Any],
    profile: GPUProfile,
    cache_dir: str,
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dt = _parse_amp_dtype(profile.amp_dtype) if device.type == "cuda" else torch.float32
    use_amp = device.type == "cuda" and amp_dt != torch.float32
    muon_dtype = "bf16" if (profile.supports_bf16 and device.type == "cuda") else "fp32"

    print(f"[P04A] Running Seesaw Per-Step Orthogonal Twisting drift & Procrustes sleep tests...")
    polar_rows, sleep_rows = _run_seesaw_drift_experiment(device, profile)

    # Part B1: Long-Range Multi-Query Associative Recall across RoPE frequency schedules
    rope_schedules = [
        "standard",
        "log_prime",
        "log_prime_c001",
        "behrend_linear",
        "behrend_log",
        "golden_irrational",
        "harmonic_ctrl",
    ]
    ar_steps = int(params.get("ar_steps", 250 if device.type == "cuda" else 20))
    n_pairs = int(params.get("ar_n_pairs", 64 if device.type == "cuda" else 16))
    n_queries = int(params.get("ar_n_queries", 8 if device.type == "cuda" else 4))
    ar_bs = int(params.get("ar_batch_size", 64 if device.type == "cuda" else 8))
    vocab_k = max(n_pairs * 2, 128)
    vocab_v = 64
    total_vocab = vocab_k + vocab_v + 1

    print(f"[P04B1] Running Long-Range Associative Recall (n_pairs={n_pairs}, steps={ar_steps})...")
    ar_rows: List[Dict[str, Any]] = []
    for sched in rope_schedules:
        model = _build_lm_with_rope(
            preset="tiny_cpu",
            rope_schedule=sched,
            max_seq_len=2 * n_pairs + 2 * n_queries + 4,
            vocab_size=total_vocab,
            seed=42,
        ).to(device)
        opt = MultiScaleNorMuon(
            model,
            lr=4e-3,
            adamw_lr=1e-3,
            matrix_wd=0.01,
            readout_wd=0.01,
            schedule="single_beta",
            ns_steps=8,
            normuon_beta2=0.95,
            compute_dtype=muon_dtype,
        )
        rng_tr = np.random.default_rng(2026)
        model.train()
        for step in range(1, ar_steps + 1):
            x, y, mask = _sample_assoc_recall_batch(ar_bs, n_pairs, n_queries, vocab_k, vocab_v, device, rng_tr)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                logits, _ = model(x)
                per_tok = F.cross_entropy(logits.float().reshape(-1, total_vocab), y.reshape(-1), reduction="none").view_as(y)
                loss = (per_tok * mask).sum() / mask.sum().clamp_min(1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        # Deterministic held-out recall eval
        model.eval()
        rng_ev = np.random.default_rng(9999)
        correct = 0.0
        total = 0.0
        eval_loss = 0.0
        n_ev_batches = 8 if device.type == "cuda" else 2
        with torch.no_grad():
            for _ in range(n_ev_batches):
                x, y, mask = _sample_assoc_recall_batch(ar_bs, n_pairs, n_queries, vocab_k, vocab_v, device, rng_ev)
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                    logits, _ = model(x)
                    per_tok = F.cross_entropy(logits.float().reshape(-1, total_vocab), y.reshape(-1), reduction="none").view_as(y)
                    eval_loss += float(((per_tok * mask).sum() / mask.sum().clamp_min(1.0)).item())
                    preds = logits.argmax(dim=-1)
                    correct += float(((preds == y).float() * mask).sum().item())
                    total += float(mask.sum().item())
        ar_acc = correct / max(total, 1.0)
        ar_rows.append(
            {
                "rope_schedule": sched,
                "ar_acc": round(ar_acc, 4),
                "ar_loss": round(eval_loss / n_ev_batches, 4),
            }
        )
        print(f"  [AR {sched:18s}] acc={ar_acc:.4f} loss={eval_loss / n_ev_batches:.4f}")
        del model, opt
        cleanup_gpu()

    # Part B2: Real WikiText-103 ByteLM RoPE frequency showdown
    dataset_name = str(params.get("dataset", "wikitext103" if profile.tier != "cpu" else "synthetic"))
    dataset = prepare_byte_dataset(
        dataset_name,
        cache_dir=cache_dir,
        max_train_bytes=int(params.get("max_train_bytes", 16_000_000)),
        max_val_bytes=int(params.get("max_val_bytes", 1_000_000)),
    )
    lm_preset = str(params.get("preset", "nano_15m" if profile.tier != "cpu" else "tiny_cpu"))
    lm_steps = int(params.get("lm_steps", 400 if profile.tier != "cpu" else 16))
    seq_len, mbs, gacc, amp_dt = _resolve_batch_geometry(profile, params)

    print(f"[P04B2] Running WikiText-103 ByteLM RoPE Showdown ({lm_preset}, {lm_steps} steps)...")
    lm_arms: List[Dict[str, Any]] = []
    for sched in rope_schedules:
        r = _train_single_lm_arm(
            arm_name=f"rope_{sched}",
            dataset=dataset,
            profile=profile,
            preset=lm_preset,
            steps=lm_steps,
            warmup_steps=max(1, lm_steps // 10),
            seq_len=seq_len,
            mbs=mbs,
            gacc=gacc,
            amp_dtype=amp_dt,
            seed=42,
            rope_schedule=sched,
            optim_kwargs=dict(
                use_muon=True,
                lr=3e-3,
                adamw_lr=6e-4,
                matrix_wd=0.01,
                readout_wd=0.1,
                schedule="single_beta",
                ns_steps=8,
                normuon_beta2=0.95,
                compute_dtype=muon_dtype,
            ),
            eval_batches=16 if device.type == "cuda" else 4,
            eval_interval=max(1, lm_steps // 2),
            log_interval=max(1, lm_steps // 2),
        )
        lm_arms.append(r)

    lm_rows = [
        {k: r[k] for k in ("arm", "rope_schedule", "val_bpb", "last_block_erank", "pc1_share", "tok_per_s")}
        for r in lm_arms
    ]

    md = "\n\n".join(
        [
            "### P04A1 — Seesaw Householder Twisting: Chained BF16 Polar Drift vs FP64",
            format_markdown_table(polar_rows),
            "### P04A2 — Seesaw Twisting: Iterative Procrustes Sleep Consolidation",
            format_markdown_table(sleep_rows),
            "### P04B1 — Long-Range Multi-Query Associative Recall by RoPE Schedule",
            format_markdown_table(ar_rows),
            "### P04B2 — WikiText-103 ByteLM by RoPE Schedule (NorMuonNS8)",
            format_markdown_table(lm_rows),
        ]
    )
    print(md)
    return {
        "passed": True,
        "polar_drift_rows": polar_rows,
        "sleep_consolidation_rows": sleep_rows,
        "assoc_recall_rows": ar_rows,
        "lm_rope_rows": lm_rows,
        "markdown_table": md,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Wave 2 Tasks: P05 (Sleep Polar vs QR + Hadamard Gate), P06 (Anti-Overwhitening Dose), P07 (45M Stack)
# ─────────────────────────────────────────────────────────────────────────────

def run_sleep_polar_vs_qr_audit(params: Dict[str, Any], profile: GPUProfile) -> Dict[str, Any]:
    """Settle P04A2 Polar vs QR anchor retention AND test Hadamard-defect gating against bad sleep batches."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    low_dt = torch.bfloat16 if (device.type == "cuda" and profile.supports_bf16) else torch.float32
    sleep_cycles = int(params.get("sleep_cycles", 100 if device.type == "cuda" else 30))
    D_emb = int(params.get("d_emb", 128 if device.type == "cuda" else 48))
    K_anc = int(params.get("k_anc", 16 if device.type == "cuda" else 8))
    corrupt_frac = float(params.get("corrupt_frac", 0.20))

    def _anchor_cos(A: Tensor, B: Tensor) -> float:
        a = F.normalize(A.double(), dim=0)
        b = F.normalize(B.double(), dim=0)
        return float((a * b).sum(dim=0).mean().item())

    def _exact_polar(M: Tensor) -> Tensor:
        U, _, Vh = torch.linalg.svd(M, full_matrices=False)
        return U @ Vh

    def _triton_polar(M: Tensor) -> Tensor:
        return batched_polar(M.float().unsqueeze(0), method="auto", compute_dtype="fp32", differentiable=False).squeeze(0)

    rows: List[Dict[str, Any]] = []
    for scenario in ("clean_stream", "corrupt_20pct_stream"):
        _seed_everything(2026 if scenario == "clean_stream" else 3037)
        A_true = torch.linalg.qr(torch.randn((D_emb, K_anc), device=device, dtype=torch.float64)).Q

        states: Dict[str, Tensor] = {
            "fp64_exact_polar": A_true.clone(),
            "triton_fp32_polar": A_true.float().clone(),
            "bf16_ns5_polar": A_true.to(low_dt).clone(),
            "fp64_qr_FAIL_CTRL": A_true.clone(),
            "triton_polar_had_gate": A_true.float().clone(),
        }
        accepted_counts = {k: 0 for k in states}
        rejected_corrupt = 0
        total_corrupt = 0

        for cyc in range(1, sleep_cycles + 1):
            R_true = torch.linalg.qr(torch.randn((D_emb, D_emb), device=device, dtype=torch.float64)).Q
            is_corrupt = (scenario == "corrupt_20pct_stream") and ((cyc % max(1, int(round(1.0 / corrupt_frac)))) == 0)
            if is_corrupt:
                total_corrupt += 1
                # Rank-collapsed / strongly collinear corrupted short-term memory batch!
                rank2 = torch.randn((D_emb, 2), device=device, dtype=torch.float64)
                mix = torch.randn((2, K_anc), device=device, dtype=torch.float64)
                S_obs = (rank2 @ mix) / math.sqrt(2.0) + 0.02 * torch.randn((D_emb, K_anc), device=device, dtype=torch.float64)
            else:
                S_obs = R_true @ A_true + 0.08 * torch.randn((D_emb, K_anc), device=device, dtype=torch.float64)

            batch_had_defect = float(hadamard_covolume_defect(S_obs.float(), delta=1e-3).item())
            gate_accept = batch_had_defect < 0.35
            if is_corrupt and not gate_accept:
                rejected_corrupt += 1

            # 1) fp64 exact Polar
            Q64 = _exact_polar(states["fp64_exact_polar"] @ S_obs.T)
            A_mix = 0.85 * states["fp64_exact_polar"] + 0.15 * (Q64 @ S_obs)
            states["fp64_exact_polar"] = _exact_polar(A_mix)
            accepted_counts["fp64_exact_polar"] += 1

            # 2) Triton fp32 Polar
            S32 = S_obs.float()
            Q32 = _exact_polar(states["triton_fp32_polar"] @ S32.T)
            A_mix32 = 0.85 * states["triton_fp32_polar"] + 0.15 * (Q32 @ S32)
            states["triton_fp32_polar"] = _triton_polar(A_mix32)
            accepted_counts["triton_fp32_polar"] += 1

            # 3) bf16 NS-5 Polar
            Sl = S_obs.to(low_dt)
            Ql = newton_schulz_polar(states["bf16_ns5_polar"] @ Sl.T, steps=5, compute_dtype=low_dt)
            A_mixl = (0.85 * states["bf16_ns5_polar"].float() + 0.15 * (Ql @ Sl).float()).to(low_dt)
            states["bf16_ns5_polar"] = newton_schulz_polar(A_mixl, steps=5, compute_dtype=low_dt).to(low_dt)
            accepted_counts["bf16_ns5_polar"] += 1

            # 4) fp64 QR failing control (order-dependent sign flipping!)
            Qqr = _exact_polar(states["fp64_qr_FAIL_CTRL"] @ S_obs.T)
            A_mixqr = 0.85 * states["fp64_qr_FAIL_CTRL"] + 0.15 * (Qqr @ S_obs)
            states["fp64_qr_FAIL_CTRL"] = torch.linalg.qr(A_mixqr).Q
            accepted_counts["fp64_qr_FAIL_CTRL"] += 1

            # 5) Triton fp32 Polar + Hadamard-defect admission gate
            if gate_accept:
                Qg = _exact_polar(states["triton_polar_had_gate"] @ S32.T)
                A_mixg = 0.85 * states["triton_polar_had_gate"] + 0.15 * (Qg @ S32)
                states["triton_polar_had_gate"] = _triton_polar(A_mixg)
                accepted_counts["triton_polar_had_gate"] += 1

        for method_name, A_fin in states.items():
            rows.append(
                {
                    "scenario": scenario,
                    "method": method_name,
                    "cycles": sleep_cycles,
                    "accepted": accepted_counts[method_name],
                    "anchor_cos": round(_anchor_cos(A_fin, A_true), 5),
                    "hadamard_defect": round(float(hadamard_covolume_defect(A_fin.float(), delta=1e-4).item()), 6),
                    "corrupt_rejected": f"{rejected_corrupt}/{total_corrupt}" if method_name == "triton_polar_had_gate" else "-",
                }
            )

    md = "### P05 — Sleep Procrustes Consolidation: Polar vs QR & Hadamard Admission Gate\n\n" + format_markdown_table(rows)
    print(md)
    return {"passed": True, "rows": rows, "markdown_table": md}


def run_hadamard_anti_overwhitening_dose(
    params: Dict[str, Any],
    profile: GPUProfile,
    cache_dir: str,
) -> Dict[str, Any]:
    """Controlled dose-response & interior-vs-readout ablation of the P02 anti-overwhitening discovery."""
    dataset_name = str(params.get("dataset", "wikitext103" if profile.tier != "cpu" else "synthetic"))
    dataset = prepare_byte_dataset(
        dataset_name,
        cache_dir=cache_dir,
        max_train_bytes=int(params.get("max_train_bytes", 16_000_000)),
        max_val_bytes=int(params.get("max_val_bytes", 1_000_000)),
    )
    preset = str(params.get("preset", "nano_15m" if profile.tier != "cpu" else "tiny_cpu"))
    steps = int(params.get("steps", 600 if profile.tier != "cpu" else 16))
    warmup = int(params.get("warmup_steps", max(1, steps // 10)))
    seed = int(params.get("seed", 42))
    eval_interval = int(params.get("eval_interval", max(1, steps // 4)))
    eval_batches = int(params.get("eval_batches", 16 if profile.tier != "cpu" else 4))
    seq_len, mbs, gacc, amp_dt = _resolve_batch_geometry(profile, params)
    muon_dtype = "bf16" if (profile.supports_bf16 and torch.cuda.is_available()) else "fp32"

    base_kw = dict(
        use_muon=True,
        lr=3e-3,
        adamw_lr=6e-4,
        matrix_wd=0.01,
        readout_wd=0.1,
        schedule="single_beta",
        ns_steps=8,
        normuon_beta2=0.95,
        compute_dtype=muon_dtype,
        hadamard_interval=2,
    )
    arms_cfg: List[Tuple[str, Dict[str, Any]]] = [
        ("normuon_base_0", dict(**base_kw, hadamard_interior_strength=0.0, hadamard_readout_strength=0.0)),
        ("anti_had_int_m025", dict(**base_kw, hadamard_interior_strength=-0.25, hadamard_readout_strength=0.0)),
        ("anti_had_read_m025", dict(**base_kw, hadamard_interior_strength=0.0, hadamard_readout_strength=-0.25)),
        ("anti_had_both_m012", dict(**base_kw, hadamard_interior_strength=-0.12, hadamard_readout_strength=-0.12)),
        ("anti_had_both_m025", dict(**base_kw, hadamard_interior_strength=-0.25, hadamard_readout_strength=-0.25)),
        ("anti_had_both_m060", dict(**base_kw, hadamard_interior_strength=-0.60, hadamard_readout_strength=-0.60)),
        ("FAIL_CTRL_collapse_m300", dict(**base_kw, hadamard_interior_strength=-3.00, hadamard_readout_strength=-3.00)),
    ]

    print(f"[P06] Anti-Overwhitening Hadamard Dose-Response | preset={preset} steps={steps} seed={seed}")
    results: List[Dict[str, Any]] = []
    for name, okw in arms_cfg:
        r = _train_single_lm_arm(
            arm_name=name,
            dataset=dataset,
            profile=profile,
            preset=preset,
            steps=steps,
            warmup_steps=warmup,
            seq_len=seq_len,
            mbs=mbs,
            gacc=gacc,
            amp_dtype=amp_dt,
            seed=seed,
            optim_kwargs=okw,
            track_weight_emas=True,
            eval_batches=eval_batches,
            eval_interval=eval_interval,
            log_interval=eval_interval,
        )
        results.append(r)

    rows = []
    for r in results:
        ema_bpb = r.get("ema_evals", {}).get("dyadic_phema", {}).get("val_bpb", float("nan"))
        rows.append(
            {
                "arm": r["arm"],
                "val_bpb_raw": r["val_bpb"],
                "val_bpb_phema": round(float(ema_bpb), 5) if not math.isnan(ema_bpb) else None,
                "erank": r["last_block_erank"],
                "pc1_share": r["pc1_share"],
                "int_had_defect": r["int_had_defect"],
                "read_had_defect": r["read_had_defect"],
                "nonfinite": r["nonfinite"],
            }
        )
    md = "### P06 — Anti-Overwhitening Hadamard Dose-Response & Ablation\n\n" + format_markdown_table(rows)
    print(md)
    return {"passed": True, "summary_rows": rows, "arms": results, "markdown_table": md}


def run_multiscale_wide_stack_sweep(
    params: Dict[str, Any],
    profile: GPUProfile,
    cache_dir: str,
) -> Dict[str, Any]:
    """Scale-up test (45M / 800 steps) of Wide Multi-Scale EMA, Critical-Line Zeta(-1/2) Weighting & Anti-Hadamard Stack."""
    dataset_name = str(params.get("dataset", "wikitext103" if profile.tier != "cpu" else "synthetic"))
    dataset = prepare_byte_dataset(
        dataset_name,
        cache_dir=cache_dir,
        max_train_bytes=int(params.get("max_train_bytes", 32_000_000)),
        max_val_bytes=int(params.get("max_val_bytes", 1_000_000)),
    )
    preset = str(params.get("preset", "small_45m" if profile.tier != "cpu" else "tiny_cpu"))
    steps = int(params.get("steps", 800 if profile.tier != "cpu" else 16))
    warmup = int(params.get("warmup_steps", max(1, steps // 10)))
    seed = int(params.get("seed", 42))
    eval_interval = int(params.get("eval_interval", max(1, steps // 4)))
    eval_batches = int(params.get("eval_batches", 16 if profile.tier != "cpu" else 4))
    seq_len, mbs, gacc, amp_dt = _resolve_batch_geometry(profile, params)
    muon_dtype = "bf16" if (profile.supports_bf16 and torch.cuda.is_available()) else "fp32"

    base_kw = dict(
        use_muon=True,
        lr=3e-3,
        adamw_lr=6e-4,
        matrix_wd=0.01,
        readout_wd=0.1,
        ns_steps=8,
        normuon_beta2=0.95,
        compute_dtype=muon_dtype,
    )
    arms_cfg: List[Tuple[str, Dict[str, Any]]] = [
        ("normuon_ns8_baseline", dict(**base_kw, schedule="single_beta", target_mean_tau=19.5)),
        ("normuon_dyadic_4ema_19p5", dict(**base_kw, schedule="dyadic_4ema", target_mean_tau=19.5)),
        ("normuon_wide_dyadic_40", dict(**base_kw, schedule="wide_dyadic_4ema", target_mean_tau=40.0)),
        ("normuon_wide_zeta_half_40", dict(**base_kw, schedule="wide_zeta_half_4ema", target_mean_tau=40.0)),
        (
            "normuon_stack_zeta_anti_had",
            dict(
                **base_kw,
                schedule="wide_zeta_half_4ema",
                target_mean_tau=40.0,
                hadamard_interior_strength=-0.25,
                hadamard_readout_strength=-0.25,
                hadamard_interval=4,
            ),
        ),
    ]

    print(f"[P07] 45M Wide Multi-Scale & Stack Sweep | preset={preset} steps={steps} bs={mbs}x{gacc}@S={seq_len}")
    results: List[Dict[str, Any]] = []
    for name, okw in arms_cfg:
        r = _train_single_lm_arm(
            arm_name=name,
            dataset=dataset,
            profile=profile,
            preset=preset,
            steps=steps,
            warmup_steps=warmup,
            seq_len=seq_len,
            mbs=mbs,
            gacc=gacc,
            amp_dtype=amp_dt,
            seed=seed,
            optim_kwargs=okw,
            track_weight_emas=True,
            eval_batches=eval_batches,
            eval_interval=eval_interval,
            log_interval=eval_interval,
        )
        results.append(r)

    rows = []
    for r in results:
        ema_bpb = r.get("ema_evals", {}).get("dyadic_phema", {}).get("val_bpb", float("nan"))
        mid_bpb = next((h["val_bpb"] for h in r["history"] if h["step"] == steps // 2), float("nan"))
        rows.append(
            {
                "arm": r["arm"],
                "mid_bpb": round(float(mid_bpb), 5) if not math.isnan(mid_bpb) else None,
                "val_bpb_raw": r["val_bpb"],
                "val_bpb_phema": round(float(ema_bpb), 5) if not math.isnan(ema_bpb) else None,
                "erank": r["last_block_erank"],
                "pc1_share": r["pc1_share"],
                "tok_per_s": r["tok_per_s"],
                "nonfinite": r["nonfinite"],
            }
        )
    md = f"### P07 — {preset} ({steps} steps) Wide Multi-Scale EMA, Zeta(-1/2) & Anti-Hadamard Stack\n\n" + format_markdown_table(rows)
    print(md)
    return {"passed": True, "summary_rows": rows, "arms": results, "markdown_table": md}


# ─────────────────────────────────────────────────────────────────────────────
# Wave 3 Tasks: P08 (Law E 2-Seed Anti-Hadamard 15M) & P09 (45M Cooldown-Tapered Multi-Scale)
# ─────────────────────────────────────────────────────────────────────────────

def run_law_e_anti_hadamard_2seed(
    params: Dict[str, Any],
    profile: GPUProfile,
    cache_dir: str,
) -> Dict[str, Any]:
    """Law E multi-seed verification of P06's anti-overwhitening sweet spot (0.0 vs -0.60 vs -0.90)."""
    dataset_name = str(params.get("dataset", "wikitext103" if profile.tier != "cpu" else "synthetic"))
    dataset = prepare_byte_dataset(
        dataset_name,
        cache_dir=cache_dir,
        max_train_bytes=int(params.get("max_train_bytes", 16_000_000)),
        max_val_bytes=int(params.get("max_val_bytes", 1_000_000)),
    )
    preset = str(params.get("preset", "nano_15m" if profile.tier != "cpu" else "tiny_cpu"))
    steps = int(params.get("steps", 600 if profile.tier != "cpu" else 16))
    warmup = int(params.get("warmup_steps", max(1, steps // 10)))
    seeds = tuple(int(s) for s in params.get("seeds", (42, 43)))
    eval_interval = int(params.get("eval_interval", max(1, steps // 4)))
    eval_batches = int(params.get("eval_batches", 16 if profile.tier != "cpu" else 4))
    seq_len, mbs, gacc, amp_dt = _resolve_batch_geometry(profile, params)
    muon_dtype = "bf16" if (profile.supports_bf16 and torch.cuda.is_available()) else "fp32"

    base_kw = dict(
        use_muon=True,
        lr=3e-3,
        adamw_lr=6e-4,
        matrix_wd=0.01,
        readout_wd=0.1,
        schedule="single_beta",
        ns_steps=8,
        normuon_beta2=0.95,
        compute_dtype=muon_dtype,
        hadamard_interval=2,
    )
    configs = [
        ("normuon_base_0", 0.0),
        ("anti_had_m060", -0.60),
        ("anti_had_m090", -0.90),
    ]

    print(f"[P08] Law E Multi-Seed Anti-Overwhitening | preset={preset} steps={steps} seeds={seeds}")
    all_arms: List[Dict[str, Any]] = []
    grouped: Dict[str, List[Dict[str, Any]]] = {c[0]: [] for c in configs}

    for seed in seeds:
        for label, strength in configs:
            okw = dict(**base_kw, hadamard_interior_strength=strength, hadamard_readout_strength=strength)
            r = _train_single_lm_arm(
                arm_name=f"{label}_s{seed}",
                dataset=dataset,
                profile=profile,
                preset=preset,
                steps=steps,
                warmup_steps=warmup,
                seq_len=seq_len,
                mbs=mbs,
                gacc=gacc,
                amp_dtype=amp_dt,
                seed=seed,
                optim_kwargs=okw,
                track_weight_emas=True,
                single_phema_only=True,
                eval_batches=eval_batches,
                eval_interval=eval_interval,
                log_interval=eval_interval,
            )
            all_arms.append(r)
            grouped[label].append(r)

    per_seed_rows = []
    for r in all_arms:
        ema_bpb = r.get("ema_evals", {}).get("dyadic_phema", {}).get("val_bpb", float("nan"))
        per_seed_rows.append(
            {
                "arm": r["arm"],
                "val_bpb_raw": r["val_bpb"],
                "val_bpb_phema": round(float(ema_bpb), 5) if not math.isnan(ema_bpb) else None,
                "erank": r["last_block_erank"],
                "int_had_defect": r["int_had_defect"],
                "read_had_defect": r["read_had_defect"],
            }
        )

    agg_rows = []
    base_raw_mean = float(np.mean([r["val_bpb"] for r in grouped["normuon_base_0"]]))
    base_ema_mean = float(
        np.mean([r["ema_evals"]["dyadic_phema"]["val_bpb"] for r in grouped["normuon_base_0"]])
    )
    for label, _ in configs:
        rs = grouped[label]
        raws = [r["val_bpb"] for r in rs]
        emas = [r["ema_evals"]["dyadic_phema"]["val_bpb"] for r in rs]
        rm, rs_std = float(np.mean(raws)), float(np.std(raws))
        em, es_std = float(np.mean(emas)), float(np.std(emas))
        agg_rows.append(
            {
                "config": label,
                "raw_mean": round(rm, 5),
                "raw_std": round(rs_std, 5),
                "delta_raw": round(rm - base_raw_mean, 5),
                "phema_mean": round(em, 5),
                "phema_std": round(es_std, 5),
                "delta_phema": round(em - base_ema_mean, 5),
                "mean_erank": round(float(np.mean([r["last_block_erank"] for r in rs])), 2),
            }
        )

    md = "\n\n".join(
        [
            f"### P08A — Law E {len(seeds)}-Seed Aggregated Verdict ({preset}, {steps} steps)",
            format_markdown_table(agg_rows),
            "### P08B — Per-Seed Breakdown",
            format_markdown_table(per_seed_rows),
        ]
    )
    print(md)
    return {"passed": True, "agg_rows": agg_rows, "per_seed_rows": per_seed_rows, "arms": all_arms, "markdown_table": md}


def run_cooldown_taper_multiscale_45m(
    params: Dict[str, Any],
    profile: GPUProfile,
    cache_dir: str,
) -> Dict[str, Any]:
    """Test P07 crossover cure: smoothly taper slow EMA buffers (tau > 22) during cosine cooldown + pure anti-Hadamard on 45M."""
    dataset_name = str(params.get("dataset", "wikitext103" if profile.tier != "cpu" else "synthetic"))
    dataset = prepare_byte_dataset(
        dataset_name,
        cache_dir=cache_dir,
        max_train_bytes=int(params.get("max_train_bytes", 32_000_000)),
        max_val_bytes=int(params.get("max_val_bytes", 1_000_000)),
    )
    preset = str(params.get("preset", "small_45m" if profile.tier != "cpu" else "tiny_cpu"))
    steps = int(params.get("steps", 800 if profile.tier != "cpu" else 16))
    warmup = int(params.get("warmup_steps", max(1, steps // 10)))
    seed = int(params.get("seed", 42))
    eval_interval = int(params.get("eval_interval", max(1, steps // 4)))
    eval_batches = int(params.get("eval_batches", 16 if profile.tier != "cpu" else 4))
    seq_len, mbs, gacc, amp_dt = _resolve_batch_geometry(profile, params)
    muon_dtype = "bf16" if (profile.supports_bf16 and torch.cuda.is_available()) else "fp32"

    base_kw = dict(
        use_muon=True,
        lr=3e-3,
        adamw_lr=6e-4,
        matrix_wd=0.01,
        readout_wd=0.1,
        ns_steps=8,
        normuon_beta2=0.95,
        compute_dtype=muon_dtype,
    )
    arms_cfg: List[Tuple[str, Dict[str, Any]]] = [
        ("normuon_ns8_baseline", dict(**base_kw, schedule="single_beta", target_mean_tau=19.5)),
        (
            "anti_had_m060_45m",
            dict(
                **base_kw,
                schedule="single_beta",
                target_mean_tau=19.5,
                hadamard_interior_strength=-0.60,
                hadamard_readout_strength=-0.60,
                hadamard_interval=2,
            ),
        ),
        (
            "dyadic_4ema_taper50",
            dict(
                **base_kw,
                schedule="dyadic_4ema",
                target_mean_tau=19.5,
                slow_taper_start_frac=0.50,
                slow_taper_end_frac=0.85,
                cooldown_max_tau=22.0,
                total_steps=steps,
            ),
        ),
        (
            "wide_zeta_taper50",
            dict(
                **base_kw,
                schedule="wide_zeta_half_4ema",
                target_mean_tau=40.0,
                slow_taper_start_frac=0.50,
                slow_taper_end_frac=0.85,
                cooldown_max_tau=22.0,
                total_steps=steps,
            ),
        ),
        (
            "wide_zeta_taper50_had060",
            dict(
                **base_kw,
                schedule="wide_zeta_half_4ema",
                target_mean_tau=40.0,
                slow_taper_start_frac=0.50,
                slow_taper_end_frac=0.85,
                cooldown_max_tau=22.0,
                total_steps=steps,
                hadamard_interior_strength=-0.60,
                hadamard_readout_strength=-0.60,
                hadamard_interval=2,
            ),
        ),
    ]

    print(f"[P09] 45M Cooldown-Tapered Multi-Scale & Pure Anti-Hadamard | preset={preset} steps={steps}")
    results: List[Dict[str, Any]] = []
    for name, okw in arms_cfg:
        r = _train_single_lm_arm(
            arm_name=name,
            dataset=dataset,
            profile=profile,
            preset=preset,
            steps=steps,
            warmup_steps=warmup,
            seq_len=seq_len,
            mbs=mbs,
            gacc=gacc,
            amp_dtype=amp_dt,
            seed=seed,
            optim_kwargs=okw,
            track_weight_emas=True,
            single_phema_only=True,
            eval_batches=eval_batches,
            eval_interval=eval_interval,
            log_interval=eval_interval,
        )
        results.append(r)

    rows = []
    for r in results:
        ema_bpb = r.get("ema_evals", {}).get("dyadic_phema", {}).get("val_bpb", float("nan"))
        mid_bpb = next((h["val_bpb"] for h in r["history"] if h["step"] == steps // 2), float("nan"))
        q3_bpb = next((h["val_bpb"] for h in r["history"] if h["step"] == (3 * steps) // 4), float("nan"))
        rows.append(
            {
                "arm": r["arm"],
                "step_50pct": round(float(mid_bpb), 4) if not math.isnan(mid_bpb) else None,
                "step_75pct": round(float(q3_bpb), 4) if not math.isnan(q3_bpb) else None,
                "val_bpb_raw": r["val_bpb"],
                "val_bpb_phema": round(float(ema_bpb), 5) if not math.isnan(ema_bpb) else None,
                "erank": r["last_block_erank"],
                "int_had_defect": r["int_had_defect"],
                "tok_per_s": r["tok_per_s"],
            }
        )
    md = f"### P09 — {preset} ({steps} steps) Cooldown-Tapered Multi-Scale & Pure Anti-Hadamard\n\n" + format_markdown_table(rows)
    print(md)
    return {"passed": True, "summary_rows": rows, "arms": results, "markdown_table": md}


def run_fast_to_slow_polar_snr_45m(
    params: Dict[str, Any],
    profile: GPUProfile,
    cache_dir: str,
) -> Dict[str, Any]:
    """Wave 4 Causal Test (P10): Fast-to-Slow Polar-SNR annealing vs constant beta={0.90, 0.95, 0.975} & fast-tapered dyadic_4ema."""
    dataset_name = str(params.get("dataset", "wikitext103" if profile.tier != "cpu" else "synthetic"))
    dataset = prepare_byte_dataset(
        dataset_name,
        cache_dir=cache_dir,
        max_train_bytes=int(params.get("max_train_bytes", 32_000_000)),
        max_val_bytes=int(params.get("max_val_bytes", 1_000_000)),
    )
    preset = str(params.get("preset", "small_45m" if profile.tier != "cpu" else "tiny_cpu"))
    steps = int(params.get("steps", 800 if profile.tier != "cpu" else 16))
    warmup = int(params.get("warmup_steps", max(1, steps // 10)))
    seed = int(params.get("seed", 42))
    eval_interval = int(params.get("eval_interval", max(1, steps // 4)))
    eval_batches = int(params.get("eval_batches", 16 if profile.tier != "cpu" else 4))
    seq_len, mbs, gacc, amp_dt = _resolve_batch_geometry(profile, params)
    muon_dtype = "bf16" if (profile.supports_bf16 and torch.cuda.is_available()) else "fp32"

    base_kw = dict(
        use_muon=True,
        lr=3e-3,
        adamw_lr=6e-4,
        matrix_wd=0.01,
        readout_wd=0.1,
        ns_steps=8,
        normuon_beta2=0.95,
        compute_dtype=muon_dtype,
    )
    arms_cfg: List[Tuple[str, Dict[str, Any]]] = [
        ("normuon_const_b95", dict(**base_kw, schedule="single_beta", target_mean_tau=19.5)),
        ("normuon_const_b90_CTRL", dict(**base_kw, schedule="single_beta", target_mean_tau=9.5)),
        ("normuon_const_b975_CTRL", dict(**base_kw, schedule="single_beta", target_mean_tau=39.5)),
        (
            "normuon_anneal_b88_to_b975",
            dict(
                **base_kw,
                schedule="single_beta",
                target_mean_tau=19.5,
                beta_anneal_start=0.88,
                beta_anneal_end=0.975,
                beta_anneal_start_frac=0.25,
                beta_anneal_end_frac=0.95,
                total_steps=steps,
            ),
        ),
        (
            "dyadic_4ema_fast_taper50",
            dict(
                **base_kw,
                schedule="dyadic_4ema",
                target_mean_tau=19.5,
                taper_mode="fast",
                slow_taper_start_frac=0.50,
                slow_taper_end_frac=0.85,
                cooldown_min_tau=19.0,
                total_steps=steps,
            ),
        ),
    ]

    print(f"[P10] 45M Fast-to-Slow Polar-SNR Annealing Crucible | preset={preset} steps={steps}")
    results: List[Dict[str, Any]] = []
    for name, okw in arms_cfg:
        r = _train_single_lm_arm(
            arm_name=name,
            dataset=dataset,
            profile=profile,
            preset=preset,
            steps=steps,
            warmup_steps=warmup,
            seq_len=seq_len,
            mbs=mbs,
            gacc=gacc,
            amp_dtype=amp_dt,
            seed=seed,
            optim_kwargs=okw,
            track_weight_emas=True,
            single_phema_only=True,
            eval_batches=eval_batches,
            eval_interval=eval_interval,
            log_interval=eval_interval,
        )
        results.append(r)

    rows = []
    for r in results:
        ema_bpb = r.get("ema_evals", {}).get("dyadic_phema", {}).get("val_bpb", float("nan"))
        q1_bpb = next((h["val_bpb"] for h in r["history"] if h["step"] == steps // 4), float("nan"))
        mid_bpb = next((h["val_bpb"] for h in r["history"] if h["step"] == steps // 2), float("nan"))
        q3_bpb = next((h["val_bpb"] for h in r["history"] if h["step"] == (3 * steps) // 4), float("nan"))
        rows.append(
            {
                "arm": r["arm"],
                "step_25pct": round(float(q1_bpb), 4) if not math.isnan(q1_bpb) else None,
                "step_50pct": round(float(mid_bpb), 4) if not math.isnan(mid_bpb) else None,
                "step_75pct": round(float(q3_bpb), 4) if not math.isnan(q3_bpb) else None,
                "val_bpb_raw": r["val_bpb"],
                "val_bpb_phema": round(float(ema_bpb), 5) if not math.isnan(ema_bpb) else None,
                "erank": r["last_block_erank"],
                "tok_per_s": r["tok_per_s"],
            }
        )
    md = f"### P10 — {preset} ({steps} steps) Fast-to-Slow Polar-SNR Annealing Crucible\n\n" + format_markdown_table(rows)
    print(md)
    return {"passed": True, "summary_rows": rows, "arms": results, "markdown_table": md}


def run_law_e_polar_snr_anneal_45m(
    params: Dict[str, Any],
    profile: GPUProfile,
    cache_dir: str,
) -> Dict[str, Any]:
    """Wave 5 Law E 2-Seed Certification (P11): Same-codepath control (0.95->0.95) vs 0.88->0.975 (seeds 42, 43) + 0.90->0.98 ceiling."""
    dataset_name = str(params.get("dataset", "wikitext103" if profile.tier != "cpu" else "synthetic"))
    dataset = prepare_byte_dataset(
        dataset_name,
        cache_dir=cache_dir,
        max_train_bytes=int(params.get("max_train_bytes", 32_000_000)),
        max_val_bytes=int(params.get("max_val_bytes", 1_000_000)),
    )
    preset = str(params.get("preset", "small_45m" if profile.tier != "cpu" else "tiny_cpu"))
    steps = int(params.get("steps", 800 if profile.tier != "cpu" else 16))
    warmup = int(params.get("warmup_steps", max(1, steps // 10)))
    seeds = tuple(int(s) for s in params.get("seeds", (42, 43)))
    eval_interval = int(params.get("eval_interval", max(1, steps // 4)))
    eval_batches = int(params.get("eval_batches", 16 if profile.tier != "cpu" else 4))
    seq_len, mbs, gacc, amp_dt = _resolve_batch_geometry(profile, params)
    muon_dtype = "bf16" if (profile.supports_bf16 and torch.cuda.is_available()) else "fp32"

    base_kw = dict(
        use_muon=True,
        lr=3e-3,
        adamw_lr=6e-4,
        matrix_wd=0.01,
        readout_wd=0.1,
        schedule="single_beta",
        target_mean_tau=19.5,
        ns_steps=8,
        normuon_beta2=0.95,
        compute_dtype=muon_dtype,
        beta_anneal_start_frac=0.25,
        beta_anneal_end_frac=0.95,
        total_steps=steps,
    )

    run_plan: List[Tuple[str, str, int, Dict[str, Any]]] = []
    for seed in seeds:
        run_plan.append(
            (
                f"const_b95_biascorr_s{seed}",
                "const_b95_biascorr",
                seed,
                dict(**base_kw, beta_anneal_start=0.95, beta_anneal_end=0.95),
            )
        )
        run_plan.append(
            (
                f"anneal_b88_to_b975_s{seed}",
                "anneal_b88_to_b975",
                seed,
                dict(**base_kw, beta_anneal_start=0.88, beta_anneal_end=0.975),
            )
        )
    # Plus ceiling probe on primary seed
    run_plan.append(
        (
            f"anneal_b90_to_b98_s{seeds[0]}",
            "anneal_b90_to_b98",
            seeds[0],
            dict(**base_kw, beta_anneal_start=0.90, beta_anneal_end=0.98),
        )
    )

    print(f"[P11] Law E 2-Seed 45M Polar-SNR Annealing Cert | preset={preset} steps={steps} seeds={seeds}")
    all_arms: List[Dict[str, Any]] = []
    grouped: Dict[str, List[Dict[str, Any]]] = {}

    for arm_name, cfg_name, seed, okw in run_plan:
        r = _train_single_lm_arm(
            arm_name=arm_name,
            dataset=dataset,
            profile=profile,
            preset=preset,
            steps=steps,
            warmup_steps=warmup,
            seq_len=seq_len,
            mbs=mbs,
            gacc=gacc,
            amp_dtype=amp_dt,
            seed=seed,
            optim_kwargs=okw,
            track_weight_emas=True,
            single_phema_only=True,
            eval_batches=eval_batches,
            eval_interval=eval_interval,
            log_interval=eval_interval,
        )
        r["config"] = cfg_name
        r["seed"] = seed
        all_arms.append(r)
        grouped.setdefault(cfg_name, []).append(r)

    per_seed_rows = []
    for r in all_arms:
        ema_bpb = r.get("ema_evals", {}).get("dyadic_phema", {}).get("val_bpb", float("nan"))
        mid_bpb = next((h["val_bpb"] for h in r["history"] if h["step"] == steps // 2), float("nan"))
        q3_bpb = next((h["val_bpb"] for h in r["history"] if h["step"] == (3 * steps) // 4), float("nan"))
        per_seed_rows.append(
            {
                "arm": r["arm"],
                "step_50pct": round(float(mid_bpb), 4) if not math.isnan(mid_bpb) else None,
                "step_75pct": round(float(q3_bpb), 4) if not math.isnan(q3_bpb) else None,
                "val_bpb_raw": r["val_bpb"],
                "val_bpb_phema": round(float(ema_bpb), 5) if not math.isnan(ema_bpb) else None,
                "erank": r["last_block_erank"],
                "tok_per_s": r["tok_per_s"],
            }
        )

    agg_rows = []
    base_rs = grouped["const_b95_biascorr"]
    base_raw_m = float(np.mean([r["val_bpb"] for r in base_rs]))
    base_ema_m = float(np.mean([r["ema_evals"]["dyadic_phema"]["val_bpb"] for r in base_rs]))
    for cfg_name in ("const_b95_biascorr", "anneal_b88_to_b975", "anneal_b90_to_b98"):
        rs = grouped[cfg_name]
        raws = [r["val_bpb"] for r in rs]
        emas = [r["ema_evals"]["dyadic_phema"]["val_bpb"] for r in rs]
        rm, rstd = float(np.mean(raws)), float(np.std(raws))
        em, estd = float(np.mean(emas)), float(np.std(emas))
        agg_rows.append(
            {
                "config": cfg_name,
                "n_seeds": len(rs),
                "raw_mean": round(rm, 5),
                "raw_std": round(rstd, 5),
                "delta_raw": round(rm - base_raw_m, 5),
                "phema_mean": round(em, 5),
                "phema_std": round(estd, 5),
                "delta_phema": round(em - base_ema_m, 5),
                "mean_erank": round(float(np.mean([r["last_block_erank"] for r in rs])), 2),
            }
        )

    md = "\n\n".join(
        [
            f"### P11A — Law E {len(seeds)}-Seed 45M Aggregated Polar-SNR Verdict ({preset}, {steps} steps)",
            format_markdown_table(agg_rows),
            "### P11B — Per-Seed Breakdown",
            format_markdown_table(per_seed_rows),
        ]
    )
    print(md)
    return {"passed": True, "agg_rows": agg_rows, "per_seed_rows": per_seed_rows, "arms": all_arms, "markdown_table": md}


# ─────────────────────────────────────────────────────────────────────────────
# Queue Dispatch, HF Resume & CLI Entry Point
# ─────────────────────────────────────────────────────────────────────────────

def _local_task_succeeded(receipt_json: str) -> bool:
    if not os.path.isfile(receipt_json):
        return False
    try:
        with open(receipt_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        return str(data.get("status", "")) == "ok"
    except Exception:
        return False


def _remote_completed_task_ids(hf_repo: str, tier: str) -> set[str]:
    """Query HF Hub `tier/latest/tasks/*.json` and only skip tasks with `status == 'ok'`."""
    done: set[str] = set()
    if not hf_repo:
        return done
    try:
        entries = list_hf_tree(hf_repo, path=f"{tier}/latest/tasks", recursive=False)
        for item in entries:
            p = str(item.get("path", ""))
            base = os.path.basename(p)
            if not base.endswith(".json"):
                continue
            try:
                raw = fetch_hf_text(hf_repo, p)
                data = json.loads(raw)
                if str(data.get("status", "")) == "ok":
                    done.add(base[:-5])
            except Exception:
                continue
    except Exception:
        pass
    return done


def run_queue(
    queue_paths: Sequence[str],
    *,
    results_dir: str,
    cache_dir: str,
    hf_repo: Optional[str] = DEFAULT_PRIME_HF_REPO,
    session_id: Optional[str] = None,
    force: bool = False,
) -> Dict[str, Any]:
    configure_runtime_env()
    profile = detect_gpu_profile()
    print(f"[PRIME-LAB] {profile.summary()}")

    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)
    tasks_out_dir = os.path.join(results_dir, profile.tier, "tasks")
    os.makedirs(tasks_out_dir, exist_ok=True)

    sync = HFResultsSync(
        repo_id=hf_repo or "",
        tier=profile.tier,
        session_id=session_id,
        private=True,
        enabled=bool(hf_repo),
        verbose=True,
    )
    remote_done = set() if force else _remote_completed_task_ids(hf_repo or "", profile.tier)

    tasks: List[Dict[str, Any]] = []
    for qp in queue_paths:
        with open(qp, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict) and "tasks" in raw:
            tasks.extend(raw["tasks"])
        elif isinstance(raw, list):
            tasks.extend(raw)
        else:
            raise ValueError(f"Unexpected queue format in {qp}")

    summary: List[Dict[str, Any]] = []
    for idx, task in enumerate(tasks, start=1):
        task_id = str(task.get("task_id", f"task_{idx:02d}"))
        kind = str(task.get("type", ""))
        params = dict(task.get("params", {}))
        receipt_json = os.path.join(tasks_out_dir, f"{task_id}.json")
        receipt_md = os.path.join(tasks_out_dir, f"{task_id}.md")

        if not force and (_local_task_succeeded(receipt_json) or task_id in remote_done):
            print(f"\n[{idx}/{len(tasks)}] SKIP `{task_id}` (status=ok already archived for tier `{profile.tier}`).")
            summary.append({"task_id": task_id, "type": kind, "status": "skipped"})
            continue

        print(f"\n{'=' * 78}\n[{idx}/{len(tasks)}] START `{task_id}` ({kind})\n{'=' * 78}")
        t0 = time.perf_counter()
        status = "ok"
        payload: Dict[str, Any] = {}
        error_msg = ""

        try:
            if kind == "behrend_and_hadamard_gates":
                payload = run_behrend_and_hadamard_gates(params, profile)
            elif kind == "hadamard_covolume_lm_sweep":
                payload = run_hadamard_covolume_lm_sweep(params, profile, cache_dir=cache_dir)
            elif kind == "logprime_multiscale_lm_sweep":
                payload = run_logprime_multiscale_lm_sweep(params, profile, cache_dir=cache_dir)
            elif kind == "seesaw_and_rope_crucible":
                payload = run_seesaw_and_rope_crucible(params, profile, cache_dir=cache_dir)
            elif kind == "sleep_polar_vs_qr_audit":
                payload = run_sleep_polar_vs_qr_audit(params, profile)
            elif kind == "hadamard_anti_overwhitening_dose":
                payload = run_hadamard_anti_overwhitening_dose(params, profile, cache_dir=cache_dir)
            elif kind == "multiscale_wide_stack_sweep":
                payload = run_multiscale_wide_stack_sweep(params, profile, cache_dir=cache_dir)
            elif kind == "law_e_anti_hadamard_2seed":
                payload = run_law_e_anti_hadamard_2seed(params, profile, cache_dir=cache_dir)
            elif kind == "cooldown_taper_multiscale_45m":
                payload = run_cooldown_taper_multiscale_45m(params, profile, cache_dir=cache_dir)
            elif kind == "fast_to_slow_polar_snr_45m":
                payload = run_fast_to_slow_polar_snr_45m(params, profile, cache_dir=cache_dir)
            elif kind == "law_e_polar_snr_anneal_45m":
                payload = run_law_e_polar_snr_anneal_45m(params, profile, cache_dir=cache_dir)
            else:
                raise ValueError(f"Unknown task type {kind!r}")
            if not payload.get("passed", True):
                status = "gate_failed"
        except Exception as exc:
            status = "failed"
            error_msg = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            print(f"[TASK ERROR] `{task_id}` failed safely:\n{error_msg}")
        finally:
            cleanup_gpu()

        wall_s = round(time.perf_counter() - t0, 2)
        receipt = {
            "task_id": task_id,
            "type": kind,
            "status": status,
            "wall_s": wall_s,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "gpu_profile": profile.to_dict(),
            "params": params,
            "result": payload,
            "error": error_msg,
        }
        _atomic_write_json(receipt_json, receipt)
        md_body = (
            f"# {task_id} (`{kind}`)\n\n"
            f"- Status: **{status}** | Tier: `{profile.tier}` | Wall: `{wall_s}s`\n\n"
            + str(payload.get("markdown_table", ""))
            + (f"\n\n```\n{error_msg}\n```\n" if error_msg else "\n")
        )
        _atomic_write_text(receipt_md, md_body)

        sync.upload_files(
            {
                receipt_json: f"tasks/{task_id}.json",
                receipt_md: f"tasks/{task_id}.md",
            },
            commit_message=f"[{profile.tier}] {task_id}: {status} ({wall_s}s)",
            mirror_to_latest=True,
        )
        summary.append({"task_id": task_id, "type": kind, "status": status, "wall_s": wall_s})
        print(f"[{idx}/{len(tasks)}] DONE `{task_id}` -> {status} ({wall_s}s)")

    idx_path = os.path.join(results_dir, profile.tier, "queue_summary.json")
    _atomic_write_json(idx_path, {"tier": profile.tier, "tasks": summary})
    sync.upload_files(
        {idx_path: "queue_summary.json"},
        commit_message=f"[{profile.tier}] queue_summary ({len(summary)} tasks)",
        mirror_to_latest=True,
    )
    return {"tier": profile.tier, "summary": summary}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Prime-Geometry Optimization Lab GPU Runner")
    parser.add_argument("--queue", nargs="+", required=True, help="One or more JSON task queue files")
    parser.add_argument("--results-dir", default="/content/prime_geom_optim_results")
    parser.add_argument("--cache-dir", default="/content/prime_geom_optim_cache")
    parser.add_argument("--hf-repo", default=DEFAULT_PRIME_HF_REPO)
    parser.add_argument("--no-hf", action="store_true")
    parser.add_argument("--session-id", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    run_queue(
        args.queue,
        results_dir=args.results_dir,
        cache_dir=args.cache_dir,
        hf_repo="" if args.no_hf else args.hf_repo,
        session_id=args.session_id,
        force=args.force,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
