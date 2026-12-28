"""
runner.py — GPU-preserving, resumable multi-arm SVD text optimizer sweep runner.

Built specifically for Colab A100-40GB, A100-80GB, and G4 (RTX PRO 6000 Blackwell):
  - Auto-configures micro-batch x grad-accum to hold effective token batch matched (32,768 tok/step)
  - Optional Law D step-1 RMS update-norm parity calibration across all arms
  - Per-arm atomic checkpointing (`latest.pt`) and receipt persistence (`receipt.json`)
  - Strict VRAM teardown (`cleanup_gpu()`) in `finally:` between arms so one live Colab GPU
    runs an entire multi-arm / multi-seed sweep without restarting runtime
  - Tracks exact bits-per-byte (`val_bpb = val_loss / ln(2)`), throughput (`tok/s`),
    readout spectral norm, last-block `erank`, and PC1 share
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import os
import statistics
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from ..benchmarks.svd_bench import format_markdown_table
from ..hardware import GPUProfile, cleanup_gpu, detect_gpu_profile, get_amp_dtype
from ..optim.parity import (
    calibrate_lr_for_parity,
    measure_readout_and_last_block_health,
    measure_step1_update_rms,
)
from ..optim.svd_optim import SVDTextOptimizer
from .data import ByteMemmapDataset
from .model import TextLM, build_text_lm


@dataclass
class ArmSpec:
    """Configuration for a single optimizer arm + seed in a sweep."""

    name: str
    mode: str = "polar_svd"
    lr: float = 3e-3
    adamw_lr: float = 6e-4
    matrix_wd: float = 0.01
    readout_wd: float = 0.1
    cautious_wd: bool = False
    normuon_beta2: float = 0.0
    samuon_gamma: float = 1.0
    samuon_rank: int = 16
    samuon_warmup_steps: int = 400
    samuon_power_iters: int = 2
    samuon_preserve_norm: bool = False
    asm_theta_peak: float = 0.0
    momentum: float = 0.95
    nesterov: bool = True
    ns_steps: int = 5
    polar_lower_bound: float = 2e-3
    schatten8_norm: Optional[bool] = None
    notch_c2: float = 0.0
    notch_c4: float = 0.0
    block_n: int = 8
    spectral_gamma: float = 0.25
    spectral_tau: float = 0.1
    poly_deg: int = 8
    poly_lo: float = 1e-3
    gamma_schedule: str = "const"
    refresh_interval: int = 8
    rational_poles: int = 6
    subspace_rank: int = 16
    subspace_residual: float = 0.25
    svd_method: str = "auto"
    compute_dtype: str = "fp32"
    cheb_dtype: Optional[str] = None
    exclude_residual_readout: bool = False
    rms_normalize: bool = True
    phase_switch_step: int = 0
    phase2_ns_steps: Optional[int] = None
    phase2_schatten8_norm: Optional[bool] = None
    phase2_compute_dtype: Optional[str] = None
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def optim_kwargs(self) -> Dict[str, Any]:
        return dict(
            matrix_wd=self.matrix_wd,
            readout_wd=self.readout_wd,
            cautious_wd=self.cautious_wd,
            normuon_beta2=self.normuon_beta2,
            samuon_gamma=self.samuon_gamma,
            samuon_rank=self.samuon_rank,
            samuon_warmup_steps=self.samuon_warmup_steps,
            samuon_power_iters=self.samuon_power_iters,
            samuon_preserve_norm=self.samuon_preserve_norm,
            asm_theta_peak=self.asm_theta_peak,
            momentum=self.momentum,
            nesterov=self.nesterov,
            ns_steps=self.ns_steps,
            polar_lower_bound=self.polar_lower_bound,
            schatten8_norm=self.schatten8_norm,
            notch_c2=self.notch_c2,
            notch_c4=self.notch_c4,
            block_n=self.block_n,
            spectral_gamma=self.spectral_gamma,
            spectral_tau=self.spectral_tau,
            poly_deg=self.poly_deg,
            poly_lo=self.poly_lo,
            refresh_interval=self.refresh_interval,
            rational_poles=self.rational_poles,
            subspace_rank=self.subspace_rank,
            subspace_residual=self.subspace_residual,
            svd_method=self.svd_method,
            compute_dtype=self.compute_dtype,
            cheb_dtype=self.cheb_dtype,
            exclude_residual_readout=self.exclude_residual_readout,
            rms_normalize=self.rms_normalize,
        )


@dataclass
class SweepConfig:
    """Top-level training, parity, and checkpointing configuration for an optimizer sweep."""

    preset: str = "auto"
    seq_len: Optional[int] = None
    micro_batch_size: Optional[int] = None
    grad_accum_steps: Optional[int] = None
    steps: int = 400
    warmup_steps: int = 40
    min_lr_ratio: float = 0.1
    eval_interval: int = 50
    eval_batches: int = 16
    grad_clip: float = 1.0
    calibrate_parity: bool = False
    parity_ref_mode: str = "muon_ns5"
    parity_ref_lr: float = 3e-3
    parity_adamw_lr: float = 6e-4
    output_dir: str = "./svd_crucible_runs"
    resume: bool = True
    save_checkpoints: bool = True
    amp_dtype: Optional[str] = None
    log_interval: int = 25

    def resolve(self, profile: GPUProfile) -> Dict[str, Any]:
        preset = profile.lm_preset if self.preset == "auto" else self.preset
        seq_len = profile.seq_len if self.seq_len is None else int(self.seq_len)
        mbs = profile.micro_batch_size if self.micro_batch_size is None else int(self.micro_batch_size)
        gacc = profile.grad_accum_steps if self.grad_accum_steps is None else int(self.grad_accum_steps)
        amp_str = profile.amp_dtype if self.amp_dtype is None else self.amp_dtype
        return {
            "preset": preset,
            "seq_len": seq_len,
            "micro_batch_size": mbs,
            "grad_accum_steps": gacc,
            "tokens_per_step": mbs * gacc * seq_len,
            "amp_dtype": amp_str,
        }


def default_optimizer_arms(
    base_svd_lr: float = 3e-3,
    adamw_lr: float = 6e-4,
    seeds: Sequence[int] = (42,),
) -> List[ArmSpec]:
    """Build the canonical 8-arm SVD / Polar / Muon / AdamW comparison suite."""
    templates = [
        dict(name="adamw", mode="adamw", lr=adamw_lr, adamw_lr=adamw_lr),
        dict(name="muon_ns5", mode="muon_ns5", lr=base_svd_lr, adamw_lr=adamw_lr, ns_steps=5),
        dict(name="polar_svd", mode="polar_svd", lr=base_svd_lr, adamw_lr=adamw_lr),
        dict(name="block_svd_n8", mode="block_svd_polar", lr=base_svd_lr, adamw_lr=adamw_lr, block_n=8),
        dict(name="block_svd_n16", mode="block_svd_polar", lr=base_svd_lr, adamw_lr=adamw_lr, block_n=16),
        dict(name="spectral_power_025", mode="spectral_power", lr=base_svd_lr, adamw_lr=adamw_lr, spectral_gamma=0.25),
        dict(name="spectral_clip_01", mode="spectral_clip", lr=base_svd_lr, adamw_lr=adamw_lr, spectral_tau=0.1),
        dict(name="subspace_svd_r16", mode="subspace_svd", lr=base_svd_lr, adamw_lr=adamw_lr, subspace_rank=16),
    ]
    arms: List[ArmSpec] = []
    multi = len(seeds) > 1
    for s in seeds:
        for t in templates:
            spec = dict(t)
            spec["seed"] = int(s)
            if multi:
                spec["name"] = f"{spec['name']}_s{s}"
            arms.append(ArmSpec(**spec))
    return arms


def _lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_ratio: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    denom = max(total_steps - warmup_steps, 1)
    progress = min(max((step - warmup_steps) / denom, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


def _atomic_json_dump(path: str, payload: Dict[str, Any]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


@torch.no_grad()
def evaluate_lm(
    model: TextLM,
    dataset: ByteMemmapDataset,
    batch_size: int,
    seq_len: int,
    num_batches: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> Dict[str, float]:
    """Deterministic validation loss, bits-per-byte, and final-layer representation telemetry."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    n = 0
    last_hidden = None
    use_amp = device.type == "cuda" and amp_dtype != torch.float32

    for x, y in dataset.iter_eval_batches(batch_size, seq_len, num_batches, device):
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            _, loss, h = model(x, targets=y, return_hidden=True)
        total_loss += float(loss.item())
        last_hidden = h
        n += 1

    val_loss = total_loss / max(n, 1)
    val_bpb = val_loss / math.log(2.0)
    health = measure_readout_and_last_block_health(model, last_hidden=last_hidden)
    if was_training:
        model.train()
    return {
        "val_loss": val_loss,
        "val_bpb": val_bpb,
        **health,
    }


def run_parity_probe(
    arms: Sequence[ArmSpec],
    cfg: SweepConfig,
    dataset: ByteMemmapDataset,
    profile: Optional[GPUProfile] = None,
) -> Dict[str, Any]:
    """Measure Law D step-1 RMS update norm for every unique arm mode on one identical batch."""
    profile = profile or detect_gpu_profile()
    res = cfg.resolve(profile)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = None
    try:
        model = build_text_lm(res["preset"], seed=42, max_seq_len=max(res["seq_len"], 256)).to(device)
        rng = np.random.default_rng(777)
        probe_bs = min(res["micro_batch_size"], 4)
        x, y = dataset.sample_batch(probe_bs, res["seq_len"], device, split="train", rng=rng)

        def _loss_fn(m: nn.Module) -> torch.Tensor:
            _, loss = m(x, targets=y)
            return loss

        ref_stats = measure_step1_update_rms(
            model,
            _loss_fn,
            lambda m: SVDTextOptimizer.from_model(
                m,
                mode=cfg.parity_ref_mode,
                lr=cfg.parity_ref_lr,
                adamw_lr=cfg.parity_adamw_lr,
            ),
        )
        target_rms = ref_stats["matrix_2d_rms"]

        rows: List[Dict[str, Any]] = []
        calibrated_lrs: Dict[str, float] = {}
        key_to_lr: Dict[tuple, float] = {}
        for arm in arms:
            key = (
                arm.mode,
                arm.lr,
                arm.adamw_lr,
                arm.block_n,
                arm.spectral_gamma,
                arm.spectral_tau,
                arm.subspace_rank,
                arm.ns_steps,
                arm.exclude_residual_readout,
            )
            if key in key_to_lr:
                calibrated_lrs[arm.name] = key_to_lr[key]
                continue
            if arm.mode == "adamw":
                st = measure_step1_update_rms(
                    model,
                    _loss_fn,
                    lambda m, a=arm: SVDTextOptimizer.from_model(m, mode="adamw", lr=a.adamw_lr, adamw_lr=a.adamw_lr),
                )
                measured = max(st["matrix_2d_rms"], 1e-12)
                matched = arm.adamw_lr * (target_rms / measured)
                cal = {
                    "arm": arm.name,
                    "mode": arm.mode,
                    "probe_lr": arm.adamw_lr,
                    "probe_matrix_rms": measured,
                    "target_matrix_rms": target_rms,
                    "matched_lr": matched,
                    "ratio_vs_target": measured / max(target_rms, 1e-12),
                }
            else:
                c = calibrate_lr_for_parity(
                    model,
                    _loss_fn,
                    mode=arm.mode,
                    target_matrix_rms=target_rms,
                    probe_lr=arm.lr,
                    adamw_lr=arm.adamw_lr,
                    **arm.optim_kwargs(),
                )
                cal = {"arm": arm.name, **c}
            rows.append(cal)
            matched_lr = float(cal["matched_lr"])
            key_to_lr[key] = matched_lr
            calibrated_lrs[arm.name] = matched_lr
        return {
            "ref_mode": cfg.parity_ref_mode,
            "ref_lr": cfg.parity_ref_lr,
            "target_matrix_rms": target_rms,
            "rows": rows,
            "calibrated_lrs": calibrated_lrs,
        }
    finally:
        del model
        cleanup_gpu(synchronize=True)


def run_single_arm(
    arm: ArmSpec,
    cfg: SweepConfig,
    dataset: ByteMemmapDataset,
    profile: Optional[GPUProfile] = None,
    override_lr: Optional[float] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train one optimizer arm with atomic checkpoint/resume and guaranteed GPU cleanup on exit."""
    profile = profile or detect_gpu_profile()
    res = cfg.resolve(profile)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dt = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[res["amp_dtype"]]
    use_amp = device.type == "cuda" and amp_dt != torch.float32

    arm_dir = os.path.join(cfg.output_dir, arm.name)
    os.makedirs(arm_dir, exist_ok=True)
    receipt_path = os.path.join(arm_dir, "receipt.json")
    ckpt_path = os.path.join(arm_dir, "latest.pt")

    if cfg.resume and os.path.exists(receipt_path):
        with open(receipt_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
        if prev.get("completed") and int(prev.get("steps_completed", 0)) >= cfg.steps:
            if verbose:
                print(f"[{arm.name}] already completed ({prev['steps_completed']} steps, val_bpb={prev['final_val_bpb']:.4f}); skipping.")
            return prev

    eff_lr = float(override_lr) if override_lr is not None else float(arm.lr)
    eff_adamw_lr = float(override_lr) if (override_lr is not None and arm.mode == "adamw") else float(arm.adamw_lr)

    model: Optional[TextLM] = None
    optimizer: Optional[SVDTextOptimizer] = None
    scaler: Optional[torch.amp.GradScaler] = None

    try:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        model = build_text_lm(res["preset"], seed=arm.seed, max_seq_len=max(res["seq_len"], 256)).to(device)
        param_counts = model.count_parameters()
        optimizer = SVDTextOptimizer.from_model(
            model,
            mode=arm.mode,
            lr=eff_lr,
            adamw_lr=eff_adamw_lr,
            **arm.optim_kwargs(),
        )
        base_lrs = [float(g["lr"]) for g in optimizer.param_groups]
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dt == torch.float16))

        start_step = 0
        history: List[Dict[str, Any]] = []
        step_times_ms: List[float] = []
        nonfinite_steps = 0

        if cfg.resume and os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            start_step = int(ckpt["step"])
            history = list(ckpt.get("history", []))
            nonfinite_steps = int(ckpt.get("nonfinite_steps", 0))
            if verbose:
                print(f"[{arm.name}] resumed from step {start_step}/{cfg.steps}")

        rng = np.random.default_rng(arm.seed + 10_000 + start_step)

        if start_step == 0:
            ev0 = evaluate_lm(
                model,
                dataset,
                batch_size=res["micro_batch_size"],
                seq_len=res["seq_len"],
                num_batches=cfg.eval_batches,
                device=device,
                amp_dtype=amp_dt,
            )
            history.append({"step": 0, **ev0})
            if verbose:
                print(
                    f"[{arm.name}] step=0 val_bpb={ev0['val_bpb']:.4f} "
                    f"readout_sn={ev0.get('readout_spectral_norm', 0.0):.3f} "
                    f"erank={ev0.get('last_block_erank', 0.0):.1f}"
                )

        model.train()
        for step in range(start_step + 1, cfg.steps + 1):
            mult = _lr_multiplier(step - 1, cfg.steps, cfg.warmup_steps, cfg.min_lr_ratio)
            sched = str(getattr(arm, "gamma_schedule", "const"))
            if sched == "const":
                g_blend = 1.0
            else:
                denom = max(1, cfg.steps - cfg.warmup_steps)
                prog = min(1.0, max(0.0, (step - 1 - cfg.warmup_steps) / denom))
                if sched == "cosine_ramp":
                    g_blend = 0.0 if (step - 1) < cfg.warmup_steps else 0.5 * (1.0 - math.cos(math.pi * prog))
                elif sched == "late_half":
                    p_late = min(1.0, max(0.0, (prog - 0.35) / 0.65))
                    g_blend = 0.5 * (1.0 - math.cos(math.pi * p_late))
                elif sched == "inverse_ramp":
                    g_blend = 0.5 * (1.0 + math.cos(math.pi * prog))
                else:
                    raise ValueError(f"Unknown gamma_schedule {sched!r}")
            for g, blr in zip(optimizer.param_groups, base_lrs):
                g["lr"] = blr * mult
                g["gamma_blend"] = g_blend
                if arm.phase_switch_step > 0 and step > arm.phase_switch_step and g.get("use_svd", False):
                    if arm.phase2_ns_steps is not None:
                        g["ns_steps"] = int(arm.phase2_ns_steps)
                    if arm.phase2_schatten8_norm is not None:
                        g["schatten8_norm"] = bool(arm.phase2_schatten8_norm)
                    if arm.phase2_compute_dtype is not None:
                        g["compute_dtype"] = str(arm.phase2_compute_dtype)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            for _ in range(res["grad_accum_steps"]):
                x, y = dataset.sample_batch(res["micro_batch_size"], res["seq_len"], device, split="train", rng=rng)
                with torch.amp.autocast("cuda", dtype=amp_dt, enabled=use_amp):
                    _, loss = model(x, targets=y)
                    scaled_loss = loss / res["grad_accum_steps"]
                if scaler.is_enabled():
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                accum_loss += float(loss.item()) / res["grad_accum_steps"]

            if not math.isfinite(accum_loss):
                nonfinite_steps += 1
                optimizer.zero_grad(set_to_none=True)
                continue

            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            if cfg.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

            if scaler.is_enabled():
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            if device.type == "cuda":
                torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            step_times_ms.append(dt_ms)

            should_eval = (step % cfg.eval_interval == 0) or (step == cfg.steps)
            if should_eval:
                ev = evaluate_lm(
                    model,
                    dataset,
                    batch_size=res["micro_batch_size"],
                    seq_len=res["seq_len"],
                    num_batches=cfg.eval_batches,
                    device=device,
                    amp_dtype=amp_dt,
                )
                row = {
                    "step": step,
                    "train_loss": accum_loss,
                    "train_bpb": accum_loss / math.log(2.0),
                    "step_ms": dt_ms,
                    **ev,
                }
                history.append(row)
                if verbose:
                    print(
                        f"[{arm.name}] step={step}/{cfg.steps} train_bpb={row['train_bpb']:.4f} "
                        f"val_bpb={ev['val_bpb']:.4f} ms={dt_ms:.1f} "
                        f"readout_sn={ev.get('readout_spectral_norm', 0.0):.3f} "
                        f"erank={ev.get('last_block_erank', 0.0):.1f}"
                    )
                if cfg.save_checkpoints:
                    tmp_ckpt = ckpt_path + ".tmp"
                    torch.save(
                        {
                            "step": step,
                            "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "history": history,
                            "nonfinite_steps": nonfinite_steps,
                            "arm": arm.to_dict(),
                        },
                        tmp_ckpt,
                    )
                    os.replace(tmp_ckpt, ckpt_path)
            elif verbose and cfg.log_interval > 0 and (step % cfg.log_interval == 0):
                print(f"[{arm.name}] step={step}/{cfg.steps} train_bpb={accum_loss / math.log(2.0):.4f} ms={dt_ms:.1f}")

        med_ms = float(statistics.median(step_times_ms)) if step_times_ms else 0.0
        tok_s = float(res["tokens_per_step"] / (med_ms / 1000.0)) if med_ms > 0.0 else 0.0
        peak_vram_gb = float(torch.cuda.max_memory_allocated() / (1024 ** 3)) if device.type == "cuda" else 0.0
        final_ev = history[-1]
        best_val_bpb = min(h["val_bpb"] for h in history if "val_bpb" in h)

        receipt: Dict[str, Any] = {
            "arm": arm.name,
            "mode": arm.mode,
            "seed": arm.seed,
            "lr": eff_lr,
            "adamw_lr": eff_adamw_lr,
            "completed": True,
            "steps_completed": cfg.steps,
            "gpu_tier": profile.tier,
            "device_name": profile.device_name,
            "preset": res["preset"],
            "tokens_per_step": res["tokens_per_step"],
            "amp_dtype": res["amp_dtype"],
            "params": param_counts,
            "initial_val_bpb": float(history[0]["val_bpb"]),
            "final_val_bpb": float(final_ev["val_bpb"]),
            "best_val_bpb": float(best_val_bpb),
            "delta_val_bpb": float(final_ev["val_bpb"] - history[0]["val_bpb"]),
            "step_ms_median": med_ms,
            "tokens_per_sec": tok_s,
            "peak_vram_gb": peak_vram_gb,
            "nonfinite_steps": nonfinite_steps,
            "final_readout_spectral_norm": float(final_ev.get("readout_spectral_norm", 0.0)),
            "final_last_block_erank": float(final_ev.get("last_block_erank", 0.0)),
            "final_last_block_pc1_share": float(final_ev.get("last_block_pc1_share", 0.0)),
            "history": history,
            "arm_spec": arm.to_dict(),
        }
        _atomic_json_dump(receipt_path, receipt)
        return receipt
    finally:
        # Strict teardown so one live Colab GPU runs all arms cleanly without restarting runtime!
        del model, optimizer, scaler
        cleanup_gpu(synchronize=True)


def run_optimizer_sweep(
    arms: Sequence[ArmSpec],
    cfg: SweepConfig,
    dataset: ByteMemmapDataset,
    profile: Optional[GPUProfile] = None,
    verbose: bool = True,
    hf_sync: Optional[Any] = None,
    hf_rel_prefix: Optional[str] = None,
) -> Dict[str, Any]:
    """Run all optimizer arms sequentially with VRAM cleanup, incremental summary, and per-arm HF sync."""
    profile = profile or detect_gpu_profile()
    os.makedirs(cfg.output_dir, exist_ok=True)
    res = cfg.resolve(profile)
    if verbose:
        print(f"=== SVD Text Optimizer Crucible ===")
        print(profile.summary())
        print(f"Resolved run: {res} | steps={cfg.steps} | output_dir={cfg.output_dir}")

    parity_info: Optional[Dict[str, Any]] = None
    calibrated_lrs: Dict[str, float] = {}
    if cfg.calibrate_parity:
        parity_info = run_parity_probe(arms, cfg, dataset, profile=profile)
        calibrated_lrs = parity_info["calibrated_lrs"]
        if verbose:
            print("\nLaw D Step-1 RMS Parity Probe:")
            print(format_markdown_table(parity_info["rows"]))

    summary_json_path = os.path.join(cfg.output_dir, "sweep_summary.json")
    summary_md_path = os.path.join(cfg.output_dir, "sweep_summary.md")
    rel_prefix = (hf_rel_prefix or f"sweeps/{os.path.basename(os.path.abspath(cfg.output_dir))}").strip("/")

    def _build_and_save_summary(cur_receipts: List[Dict[str, Any]]) -> Dict[str, Any]:
        s_rows = [
            {
                "arm": r["arm"],
                "mode": r["mode"],
                "seed": r["seed"],
                "lr": r["lr"],
                "init_bpb": r["initial_val_bpb"],
                "final_bpb": r["final_val_bpb"],
                "best_bpb": r["best_val_bpb"],
                "step_ms": r["step_ms_median"],
                "tok_s": r["tokens_per_sec"],
                "peak_gb": r["peak_vram_gb"],
                "readout_sn": r["final_readout_spectral_norm"],
                "erank": r["final_last_block_erank"],
                "pc1": r["final_last_block_pc1_share"],
                "nan_steps": r["nonfinite_steps"],
            }
            for r in cur_receipts
        ]
        md_t = format_markdown_table(s_rows)
        s_payload = {
            "profile": profile.to_dict(),
            "resolved": res,
            "parity_probe": parity_info,
            "rows": s_rows,
            "receipts": cur_receipts,
            "markdown_table": md_t,
        }
        _atomic_json_dump(summary_json_path, s_payload)
        with open(summary_md_path, "w", encoding="utf-8") as f:
            f.write(f"# SVD Text Optimizer Crucible Summary\n\n{profile.summary()}\n\n{md_t}\n")
        return s_payload

    receipts: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = _build_and_save_summary(receipts)
    for arm in arms:
        ov_lr = calibrated_lrs.get(arm.name) if cfg.calibrate_parity else None
        r = run_single_arm(arm, cfg, dataset, profile=profile, override_lr=ov_lr, verbose=verbose)
        receipts.append(r)
        summary = _build_and_save_summary(receipts)
        if hf_sync is not None and getattr(hf_sync, "active", False):
            arm_receipt_path = os.path.join(cfg.output_dir, arm.name, "receipt.json")
            hf_sync.upload_files(
                {
                    arm_receipt_path: f"{rel_prefix}/{arm.name}/receipt.json",
                    summary_json_path: f"{rel_prefix}/sweep_summary.json",
                    summary_md_path: f"{rel_prefix}/sweep_summary.md",
                },
                commit_message=f"[{profile.tier}] sweep arm {arm.name}: val_bpb={r['final_val_bpb']:.4f}",
            )
    return summary
