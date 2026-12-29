"""
task_runner.py — Fault-isolated continual task queue runner for GPU-preserving Colab notebooks.

Designed so a single live A100-40G / A100-80G / G4 Blackwell runtime can be continually fed
new benchmark, parity, or text-optimizer tasks (via inline Python lists, pasted JSON strings,
or git-pulled JSON task files) WITHOUT ever imploding the notebook or restarting the GPU:

  - Every task executes inside an isolated try/except/finally sandbox.
  - Assertion errors, runtime errors, and CUDA OOMs are caught, recorded into per-task
    JSON receipts (`status="failed"`), and cleaned up via `cleanup_gpu()` so subsequent
    tasks keep running cleanly.
  - Completed `task_id`s are automatically skipped on re-run unless `force=True`.
  - Cached byte-level datasets stay in memory across tasks in the same runtime.
  - `pull_and_reload()` updates repo code and reloads `geolip_svd_triton` in-place without
    restarting Python or dropping the Colab GPU allocation.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import torch
import torch.nn as nn

from .benchmarks import (
    format_markdown_table,
    run_conditioning_stress_test,
    run_forward_backward_benchmark,
    run_polar_vs_ns5_benchmark,
)
from .dispatch import batched_polar, batched_svd
from .hardware import GPUProfile, cleanup_gpu, configure_runtime_env, detect_gpu_profile, ieee_fp32_matmul
from .ortho import CayleyLinear, OPLoRALinear, OrthogonalLinear, SpectralSVDBottleneck
from .text_bench import (
    ArmSpec,
    ByteMemmapDataset,
    SweepConfig,
    default_optimizer_arms,
    prepare_byte_dataset,
    run_optimizer_sweep,
    run_parity_probe,
)


def _atomic_write_json(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def _default_task_id(task: Dict[str, Any]) -> str:
    payload = json.dumps(task, sort_keys=True, default=str).encode("utf-8")
    digest = hashlib.sha1(payload).hexdigest()[:10]
    kind = str(task.get("type", "task"))
    return f"{kind}_{digest}"


def run_parity_gate_task(params: Dict[str, Any], profile: GPUProfile) -> Dict[str, Any]:
    """Execute live IEEE-fp32 & fp64 parity checks (N=2..8 Triton fwd/bwd/Polar, degenerate Polar, deep-N, bf16)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fwd_m = "triton" if (profile.has_triton and device.type == "cuda") else "auto"
    bwd_m = "triton" if (profile.has_triton and device.type == "cuda") else "auto"

    small_ns = tuple(params.get("small_ns", (2, 3, 4, 5, 6, 7, 8)))
    deep_ns = tuple(params.get("deep_ns", (12, 16, 24, 32)))
    small_B = int(params.get("small_B", 32))
    small_M = int(params.get("small_M", 96))
    deep_B = int(params.get("deep_B", 16))
    deep_M = int(params.get("deep_M", 128))
    run_deg_gradcheck = bool(params.get("run_degenerate_gradcheck", True))

    rows: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    # 1) N=2..8 fused Triton forward + analytic SVD backward + singularity-free Polar backward
    for dt_name, torch_dt, tol_fwd, tol_bwd in [
        ("fp32", torch.float32, float(params.get("fp32_tol_fwd", 2e-4)), float(params.get("fp32_tol_bwd", 2e-3))),
        ("fp64", torch.float64, float(params.get("fp64_tol_fwd", 1e-11)), float(params.get("fp64_tol_bwd", 1e-9))),
    ]:
        for N in small_ns:
            torch.manual_seed(100 + N)
            A_base = torch.randn((small_B, small_M, N), device=device, dtype=torch_dt)
            dQ = torch.randn_like(A_base)

            with ieee_fp32_matmul(torch_dt == torch.float32):
                A_ref = A_base.clone().requires_grad_(True)
                U_r, S_r, Vh_r = torch.linalg.svd(A_ref, full_matrices=False)
                ((U_r @ Vh_r) * dQ).sum().backward()
                g_ref = A_ref.grad.detach()

                A_s = A_base.clone().requires_grad_(True)
                U_s, S_s, Vh_s = batched_svd(A_s, method=fwd_m, compute_dtype=dt_name, bwd_method=bwd_m)
                ((U_s @ Vh_s) * dQ).sum().backward()
                g_s = A_s.grad.detach()

                A_p = A_base.clone().requires_grad_(True)
                Q_p = batched_polar(A_p, method=fwd_m, compute_dtype=dt_name, bwd_method=bwd_m)
                (Q_p * dQ).sum().backward()
                g_p = A_p.grad.detach()

                recon = float(((U_s.detach() * S_s.detach().unsqueeze(1)) @ Vh_s.detach() - A_base).abs().max().item())
                s_err = float((S_s.detach() - S_r.detach()).abs().max().item())
                bwd_s = float((g_s - g_ref).abs().max().item() / (g_ref.abs().max().item() + 1e-12))
                bwd_p = float((g_p - g_ref).abs().max().item() / (g_ref.abs().max().item() + 1e-12))

            ok = (recon < tol_fwd) and (s_err < tol_fwd) and (bwd_s < tol_bwd) and (bwd_p < tol_bwd)
            entry = {
                "gate": f"small_{dt_name}_N{N}",
                "status": "PASS" if ok else "FAIL",
                "recon": recon,
                "s_err": s_err,
                "svd_bwd": bwd_s,
                "pol_bwd": bwd_p,
            }
            rows.append(entry)
            if not ok:
                failures.append(entry)

    # 2) Exact degenerate singular values (s_i == s_j == 2.0) Polar gradcheck
    deg_passed = True
    if run_deg_gradcheck:
        torch.manual_seed(42)
        U0 = torch.linalg.qr(torch.randn((2, 16, 4), device=device, dtype=torch.float64)).Q
        V0 = torch.linalg.qr(torch.randn((2, 4, 4), device=device, dtype=torch.float64)).Q
        A_deg = (2.0 * torch.bmm(U0, V0.transpose(1, 2))).detach().requires_grad_(True)
        deg_passed = bool(
            torch.autograd.gradcheck(
                lambda x: batched_polar(x, method="auto", compute_dtype="fp64", bwd_method="auto"),
                (A_deg,),
                eps=1e-6,
                atol=1e-4,
                rtol=1e-3,
            )
        )
        rows.append({"gate": "degenerate_polar_fp64", "status": "PASS" if deg_passed else "FAIL", "recon": 0.0, "s_err": 0.0, "svd_bwd": 0.0, "pol_bwd": 0.0})
        if not deg_passed:
            failures.append(rows[-1])

    # 3) Deep-N (N=12..32) Block-Jacobi, Hestenes, QR-Hestenes parity in IEEE fp32
    deep_tol = float(params.get("deep_fp32_tol", 5e-4))
    for N in deep_ns:
        torch.manual_seed(200 + N)
        A = torch.randn((deep_B, deep_M, N), device=device, dtype=torch.float32)
        _, S_ref, _ = torch.linalg.svd(A, full_matrices=False)
        for m in ("block_jacobi", "hestenes", "qr_hestenes"):
            with ieee_fp32_matmul(True):
                U, S, Vh = batched_svd(A, method=m, compute_dtype="fp32", differentiable=False)
                recon = float(((U * S.unsqueeze(1)) @ Vh - A).abs().max().item())
                s_err = float((S - S_ref).abs().max().item())
            ok = (recon < deep_tol) and (s_err < deep_tol)
            entry = {
                "gate": f"deep_fp32_N{N}_{m}",
                "status": "PASS" if ok else "FAIL",
                "recon": recon,
                "s_err": s_err,
                "svd_bwd": 0.0,
                "pol_bwd": 0.0,
            }
            rows.append(entry)
            if not ok:
                failures.append(entry)

    # 4) bf16 I/O precision retention check
    if profile.supports_bf16 and device.type == "cuda":
        A_bf = torch.randn((16, 64, 6), device=device, dtype=torch.bfloat16, requires_grad=True)
        Q_bf = batched_polar(A_bf, method="auto", compute_dtype="fp32", bwd_method="auto")
        Q_bf.sum().backward()
        bf_ok = bool(Q_bf.dtype == torch.bfloat16 and A_bf.grad is not None and torch.isfinite(A_bf.grad).all())
        entry = {"gate": "bf16_io_polar_fb", "status": "PASS" if bf_ok else "FAIL", "recon": 0.0, "s_err": 0.0, "svd_bwd": 0.0, "pol_bwd": 0.0}
        rows.append(entry)
        if not bf_ok:
            failures.append(entry)

    return {
        "passed": len(failures) == 0,
        "num_passed": sum(1 for r in rows if r["status"] == "PASS"),
        "num_failed": len(failures),
        "failures": failures,
        "rows": rows,
        "markdown_table": format_markdown_table(rows),
    }


def run_ortho_smoke_task(params: Dict[str, Any], profile: GPUProfile) -> Dict[str, Any]:
    """Verify live forward/backward invariants on OrthogonalLinear, CayleyLinear, OPLoRALinear, SpectralSVDBottleneck."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dim = int(params.get("dim", 64))
    out_dim = int(params.get("out_dim", 32))
    x = torch.randn((8, dim), device=device)

    orth = OrthogonalLinear(dim, out_dim, svd_method="auto", compute_dtype="fp32").to(device)
    orth(x).pow(2).mean().backward()
    with ieee_fp32_matmul(True):
        W_orth = orth.orthogonal_weight().detach()
        orth_err = float((W_orth @ W_orth.T - torch.eye(out_dim, device=device)).abs().max().item())
    assert orth.weight.grad is not None and torch.isfinite(orth.weight.grad).all(), "OrthogonalLinear nonfinite grad"

    cay = CayleyLinear(dim).to(device)
    target = torch.randn_like(x)
    (cay(x) - target).pow(2).mean().backward()
    R_cay = cay.rotation_matrix().detach()
    cay_det = float(torch.linalg.det(R_cay.double()).item())
    cay_grad_max = float(cay.a_upper.grad.abs().max().item())
    assert cay_grad_max > 1e-3, f"CayleyLinear grad too small: {cay_grad_max:.2e}"

    base = nn.Linear(dim, dim, bias=False).to(device)
    op = OPLoRALinear(base, rank=8, energy_threshold=0.80).to(device)
    op(x).pow(2).mean().backward()
    with torch.no_grad():
        op.lora_B.add_(torch.randn_like(op.lora_B) * 0.01)
    leak = float(op.subspace_leak())
    assert leak < 1e-5, f"OPLoRALinear subspace leak too large: {leak:.2e}"

    spec = SpectralSVDBottleneck(D=8, compute_dtype="fp32").to(device)
    M_in = torch.randn((4, 16, 32, 8), device=device, requires_grad=True)
    M_out, _, _ = spec(M_in)
    M_out.pow(2).mean().backward()
    assert M_in.grad is not None and torch.isfinite(M_in.grad).all(), "SpectralSVDBottleneck nonfinite grad"

    return {
        "passed": True,
        "orth_err": orth_err,
        "cayley_det": cay_det,
        "cayley_grad_max": cay_grad_max,
        "oplora_leak": leak,
        "spectral_4d_grad_finite": True,
    }


def _build_arms_from_params(params: Dict[str, Any]) -> List[ArmSpec]:
    if "arms" in params and params["arms"] is not None:
        return [a if isinstance(a, ArmSpec) else ArmSpec(**a) for a in params["arms"]]
    return default_optimizer_arms(
        base_svd_lr=float(params.get("base_svd_lr", 3e-3)),
        adamw_lr=float(params.get("adamw_lr", 6e-4)),
        seeds=tuple(params.get("seeds", (42,))),
    )


def run_task(
    task: Dict[str, Any],
    *,
    results_dir: str,
    cache_dir: str,
    profile: Optional[GPUProfile] = None,
    dataset_cache: Optional[Dict[str, ByteMemmapDataset]] = None,
    custom_handlers: Optional[Dict[str, Callable[[Dict[str, Any], GPUProfile], Dict[str, Any]]]] = None,
    hf_sync: Optional[Any] = None,
    force: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Execute one task in a fault-isolated sandbox; NEVER raises into caller on task error."""
    profile = profile or detect_gpu_profile()
    task_id = str(task.get("task_id") or _default_task_id(task))
    task_type = str(task.get("type", ""))
    params = dict(task.get("params", {}))
    task_force = bool(task.get("force", force))

    tasks_dir = os.path.join(results_dir, "tasks")
    os.makedirs(tasks_dir, exist_ok=True)
    receipt_path = os.path.join(tasks_dir, f"{task_id}.json")

    if not task_force and os.path.exists(receipt_path):
        with open(receipt_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
        if prev.get("status") == "ok":
            if verbose:
                print(f"[SKIP] {task_id} ({task_type}) already completed ({prev.get('duration_s', 0):.1f}s).")
            return prev

    if verbose:
        print(f"\n>>> [RUN] {task_id} | type={task_type} | gpu={profile.tier}")

    t0 = time.perf_counter()
    receipt: Dict[str, Any] = {
        "task_id": task_id,
        "type": task_type,
        "gpu_tier": profile.tier,
        "device_name": profile.device_name,
        "params": params,
    }

    try:
        if custom_handlers and task_type in custom_handlers:
            output = custom_handlers[task_type](params, profile)
        elif task_type == "parity_gate":
            output = run_parity_gate_task(params, profile)
        elif task_type == "bench_fwd_bwd":
            B = int(params.get("B", 512 if profile.vram_gb >= 32 else 128))
            M = int(params.get("M", 256))
            ns = tuple(params.get("ns", tuple(n for n in (2, 3, 4, 6, 8, 12, 16, 24, 32) if n <= profile.bench_max_n)))
            dtypes = tuple(params.get("dtypes", ("fp32", "fp64") if profile.supports_fp64_fast else ("fp32",)))
            rows = run_forward_backward_benchmark(
                ns=ns,
                B=B,
                M=M,
                dtypes=dtypes,
                warmup=int(params.get("warmup", 5)),
                iters=int(params.get("iters", 20)),
            )
            output = {"rows": rows, "markdown_table": format_markdown_table(rows)}
        elif task_type == "bench_deep_methods":
            from .benchmarks import run_deep_method_shootout

            rows = run_deep_method_shootout(
                ns=tuple(params.get("ns", (6, 8, 12, 16, 24, 32, 48, 64))),
                B=int(params.get("B", 256 if profile.vram_gb >= 32 else 64)),
                M=int(params.get("M", 256)),
                dtypes=tuple(params.get("dtypes", ("fp32", "fp64") if profile.supports_fp64_fast else ("fp32",))),
                warmup=int(params.get("warmup", 3)),
                iters=int(params.get("iters", 12)),
            )
            output = {"rows": rows, "markdown_table": format_markdown_table(rows)}
        elif task_type == "bench_medium_bwd":
            from .benchmarks import run_medium_bwd_benchmark

            output = run_medium_bwd_benchmark(
                ns=tuple(params.get("ns", (8, 12, 16, 24, 32, 48, 64))),
                B=int(params.get("B", 256 if profile.vram_gb >= 32 else 64)),
                M=int(params.get("M", 256)),
                dtypes=tuple(params.get("dtypes", ("fp32", "fp64") if profile.supports_fp64_fast else ("fp32",))),
                warmup=int(params.get("warmup", 5)),
                iters=int(params.get("iters", 20)),
            )
        elif task_type == "bench_svae_integration":
            from .benchmarks import run_svae_integration_benchmark

            output = run_svae_integration_benchmark(
                dtypes=tuple(params.get("dtypes", ("fp64", "fp32") if profile.supports_fp64_fast else ("fp32",))),
                warmup=int(params.get("warmup", 3)),
                iters=int(params.get("iters", 12)),
            )
        elif task_type == "extreme_scale_gate":
            from .benchmarks import run_extreme_scale_and_degenerate_gate

            output = run_extreme_scale_and_degenerate_gate(
                ns=tuple(params.get("ns", (3, 4, 8, 16, 32))),
                dtypes=tuple(params.get("dtypes", ("fp32", "fp64") if profile.supports_fp64_fast else ("fp32",))),
                B=int(params.get("B", 16)),
                M=int(params.get("M", 64)),
            )
        elif task_type == "bench_fast_whitening":
            from .benchmarks import run_fast_whitening_benchmark

            buckets = params.get("buckets")
            kw: Dict[str, Any] = dict(
                spectral_gamma=float(params.get("spectral_gamma", -0.10)),
                refresh_interval=int(params.get("refresh_interval", 8)),
                warmup=int(params.get("warmup", 4)),
                iters=int(params.get("iters", 15)),
            )
            if buckets is not None:
                kw["buckets"] = tuple((str(b[0]), int(b[1]), int(b[2]), int(b[3])) for b in buckets)
            output = run_fast_whitening_benchmark(**kw)
        elif task_type == "bench_conditioning":
            rows = run_conditioning_stress_test(
                kappas=tuple(params.get("kappas", (1e1, 1e2, 1e3, 1e4, 1e5, 1e6))),
                B=int(params.get("B", 32)),
                M=int(params.get("M", 128)),
                N=int(params.get("N", 8)),
            )
            output = {"rows": rows, "markdown_table": format_markdown_table(rows)}
        elif task_type == "bench_polar_vs_ns5":
            shapes = tuple(tuple(s) for s in params.get("shapes", ((512, 512), (640, 640), (1792, 640), (1024, 1024))))
            rows = run_polar_vs_ns5_benchmark(
                shapes=shapes,
                block_ns=tuple(params.get("block_ns", (8, 16, 32))),
                warmup=int(params.get("warmup", 5)),
                iters=int(params.get("iters", 20)),
            )
            output = {"rows": rows, "markdown_table": format_markdown_table(rows)}
        elif task_type == "ortho_smoke":
            output = run_ortho_smoke_task(params, profile)
        elif task_type in ("text_sweep", "text_parity"):
            ds_name = str(params.get("dataset_name", "wikitext103"))
            max_tr = params.get("max_train_bytes", 64_000_000)
            max_va = params.get("max_val_bytes", 2_000_000)
            ds_key = f"{ds_name}:{max_tr}:{max_va}"
            if dataset_cache is not None and ds_key in dataset_cache:
                ds = dataset_cache[ds_key]
            else:
                ds = prepare_byte_dataset(
                    dataset_name=ds_name,
                    cache_dir=cache_dir,
                    max_train_bytes=max_tr,
                    max_val_bytes=max_va,
                )
                if dataset_cache is not None:
                    dataset_cache[ds_key] = ds

            arms = _build_arms_from_params(params)
            cfg = SweepConfig(
                preset=str(params.get("preset", "auto")),
                seq_len=params.get("seq_len"),
                micro_batch_size=params.get("micro_batch_size"),
                grad_accum_steps=params.get("grad_accum_steps"),
                steps=int(params.get("steps", 400)),
                warmup_steps=int(params.get("warmup_steps", 40)),
                eval_interval=int(params.get("eval_interval", 50)),
                eval_batches=int(params.get("eval_batches", 16)),
                calibrate_parity=bool(params.get("calibrate_parity", False)),
                parity_ref_mode=str(params.get("parity_ref_mode", "muon_ns5")),
                parity_ref_lr=float(params.get("parity_ref_lr", 3e-3)),
                parity_adamw_lr=float(params.get("parity_adamw_lr", 6e-4)),
                output_dir=os.path.join(results_dir, "sweeps", task_id),
                resume=bool(params.get("resume", True)),
                save_checkpoints=bool(params.get("save_checkpoints", True)),
                amp_dtype=params.get("amp_dtype"),
            )
            if task_type == "text_parity":
                pinfo = run_parity_probe(arms, cfg, ds, profile=profile)
                output = {**pinfo, "markdown_table": format_markdown_table(pinfo["rows"])}
            else:
                output = run_optimizer_sweep(
                    arms,
                    cfg,
                    ds,
                    profile=profile,
                    verbose=verbose,
                    hf_sync=hf_sync,
                    hf_rel_prefix=f"sweeps/{task_id}",
                )
        elif task_type == "grandmaster_audit":
            from .svae_audit import run_grandmaster_audit

            output = run_grandmaster_audit(
                n_images=int(params.get("n_images", 64)),
                n_noise_per_type=int(params.get("n_noise_per_type", 16)),
                sigmas=tuple(float(s) for s in params.get("sigmas", (0.0, 0.1, 0.2, 0.5, 0.8, 1.0, 1.5, 2.0))),
                include_trajectory=bool(params.get("include_trajectory", True)),
                bench_batch_size=int(params.get("bench_batch_size", 32)),
                parity_speed_only=bool(params.get("parity_speed_only", False)),
                artifact_dir=os.path.join(results_dir, "audits", task_id),
                profile=profile,
                verbose=verbose,
            )
        elif task_type == "arch_speed_bench":
            from .bench_architectures import run_architecture_speed_benchmark

            output = run_architecture_speed_benchmark(params=params, profile=profile)
        elif task_type == "arch_train_bench":
            from .bench_architectures import run_architecture_convergence_benchmark

            output = run_architecture_convergence_benchmark(
                params=params,
                profile=profile,
                cache_dir=cache_dir,
            )
        elif task_type == "procrustes_e1_timing_sweep":
            from .bench_procrustes_distill import run_procrustes_e1_timing_and_sweep

            output = run_procrustes_e1_timing_and_sweep(
                params=params,
                profile=profile,
                cache_dir=cache_dir,
            )
        elif task_type == "procrustes_e2_e3_e4_distill":
            from .bench_procrustes_distill import run_procrustes_e2_e3_e4_distillation

            output = run_procrustes_e2_e3_e4_distillation(
                params=params,
                profile=profile,
                cache_dir=cache_dir,
            )
        else:
            raise ValueError(
                f"Unknown task type {task_type!r}. Supported: "
                "parity_gate, extreme_scale_gate, bench_fwd_bwd, bench_deep_methods, bench_medium_bwd, "
                "bench_svae_integration, bench_fast_whitening, bench_conditioning, bench_polar_vs_ns5, "
                "ortho_smoke, grandmaster_audit, arch_speed_bench, arch_train_bench, "
                "procrustes_e1_timing_sweep, procrustes_e2_e3_e4_distill, text_parity, text_sweep"
            )

        dt_s = time.perf_counter() - t0
        passed_flag = output.get("passed", True) if isinstance(output, dict) else True
        receipt["status"] = "ok" if passed_flag else "gate_failed"
        receipt["duration_s"] = round(dt_s, 3)
        receipt["output"] = output
        if verbose:
            tag = "OK" if receipt["status"] == "ok" else "GATE_FAILED"
            print(f"<<< [{tag}] {task_id} finished in {dt_s:.1f}s")
            if isinstance(output, dict) and "markdown_table" in output:
                print(output["markdown_table"])
    except KeyboardInterrupt:
        raise
    except BaseException as exc:
        dt_s = time.perf_counter() - t0
        receipt["status"] = "failed"
        receipt["duration_s"] = round(dt_s, 3)
        receipt["error_type"] = type(exc).__name__
        receipt["error_message"] = str(exc)
        receipt["traceback"] = traceback.format_exc()
        if verbose:
            print(f"<<< [FAILED - ISOLATED] {task_id} ({type(exc).__name__}: {exc}) after {dt_s:.1f}s — runtime preserved!")
    finally:
        mem = cleanup_gpu(synchronize=True)
        receipt["post_cleanup_mem_mb"] = mem
        _atomic_write_json(receipt_path, receipt)

    return receipt


def load_task_queue(source: Union[str, Sequence[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Load tasks from a Python list, a JSON string, or a path to a .json queue file."""
    if isinstance(source, str):
        stripped = source.strip()
        if stripped.startswith("[") or stripped.startswith("{"):
            parsed = json.loads(stripped)
        else:
            with open(source, "r", encoding="utf-8") as f:
                parsed = json.load(f)
        if isinstance(parsed, dict):
            return list(parsed.get("tasks", [parsed]))
        return list(parsed)
    return [dict(t) for t in source]


def _write_queue_status(results_dir: str, profile: GPUProfile, receipts: List[Dict[str, Any]]) -> Dict[str, Any]:
    summary_rows = [
        {
            "task_id": r["task_id"],
            "type": r["type"],
            "status": r["status"],
            "duration_s": r.get("duration_s", 0.0),
            "vram_after_mb": r.get("post_cleanup_mem_mb", {}).get("allocated_mb", 0.0),
            "note": r.get("error_message", "")[:60] if r["status"] == "failed" else (
                f"{r['output'].get('num_passed', '')}/{r['output'].get('num_passed', 0) + r['output'].get('num_failed', 0)} pass"
                if r["type"] == "parity_gate" and isinstance(r.get("output"), dict)
                else "ok"
            ),
        }
        for r in receipts
    ]
    md = format_markdown_table(summary_rows)
    payload = {
        "profile": profile.to_dict(),
        "rows": summary_rows,
        "receipts": receipts,
        "markdown_table": md,
    }
    _atomic_write_json(os.path.join(results_dir, "queue_status.json"), payload)
    with open(os.path.join(results_dir, "queue_status.md"), "w", encoding="utf-8") as f:
        f.write(f"# Task Queue Status ({profile.device_name})\n\n{md}\n")
    return payload


def run_task_queue(
    source: Union[str, Sequence[Dict[str, Any]]],
    *,
    results_dir: str = "/content/geolip_svd_results",
    cache_dir: str = "/content/geolip_svd_cache",
    profile: Optional[GPUProfile] = None,
    dataset_cache: Optional[Dict[str, ByteMemmapDataset]] = None,
    custom_handlers: Optional[Dict[str, Callable[[Dict[str, Any], GPUProfile], Dict[str, Any]]]] = None,
    hf_repo: Optional[str] = None,
    hf_token: Optional[str] = None,
    hf_session_id: Optional[str] = None,
    hf_private: bool = True,
    hf_sync: Optional[Any] = None,
    force: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run an entire queue of tasks with fault isolation, GPU cleanup, and live per-task HF sync."""
    from .hf_sync import HFResultsSync, hydrate_completed_from_hf

    profile = profile or detect_gpu_profile()
    configure_runtime_env(cache_root=cache_dir)
    os.makedirs(results_dir, exist_ok=True)
    tasks = load_task_queue(source)
    ds_cache = dataset_cache if dataset_cache is not None else {}

    eff_repo = hf_repo if hf_repo is not None else os.environ.get("GEOLIP_SVD_HF_REPO")
    syncer = hf_sync
    if syncer is None and eff_repo:
        syncer = HFResultsSync(
            repo_id=eff_repo,
            token=hf_token,
            tier=profile.tier,
            session_id=hf_session_id,
            private=hf_private,
            enabled=True,
            verbose=verbose,
        )

    def _tier_allowed(t: Dict[str, Any]) -> bool:
        allowed = t.get("tiers")
        return (not allowed) or (profile.tier in allowed)

    if not force and eff_repo:
        q_tids = [
            str(t.get("task_id") or _default_task_id(t))
            for t in tasks
            if t.get("enabled", True) is not False and _tier_allowed(t)
        ]
        hydrate_completed_from_hf(
            repo_id=eff_repo,
            tier=profile.tier,
            results_dir=results_dir,
            task_ids=q_tids,
            token=hf_token,
            verbose=verbose,
        )

    receipts: List[Dict[str, Any]] = []
    payload = _write_queue_status(results_dir, profile, receipts)
    q_json = os.path.join(results_dir, "queue_status.json")
    q_md = os.path.join(results_dir, "queue_status.md")

    for task in tasks:
        if task.get("enabled", True) is False:
            continue
        if not _tier_allowed(task):
            if verbose:
                tid_skip = str(task.get("task_id") or _default_task_id(task))
                print(f"[SKIP-TIER] {tid_skip} restricted to {task.get('tiers')} (current={profile.tier}).")
            continue
        r_path = os.path.join(results_dir, "tasks", f"{task.get('task_id') or _default_task_id(task)}.json")
        prev_mtime = os.path.getmtime(r_path) if os.path.exists(r_path) else -1.0
        r = run_task(
            task,
            results_dir=results_dir,
            cache_dir=cache_dir,
            profile=profile,
            dataset_cache=ds_cache,
            custom_handlers=custom_handlers,
            hf_sync=syncer,
            force=force,
            verbose=verbose,
        )
        new_mtime = os.path.getmtime(os.path.join(results_dir, "tasks", f"{r['task_id']}.json"))
        did_run = (new_mtime != prev_mtime)

        receipts.append(r)
        payload = _write_queue_status(results_dir, profile, receipts)

        if did_run and syncer is not None and getattr(syncer, "active", False):
            tid = r["task_id"]
            file_map = {
                os.path.join(results_dir, "tasks", f"{tid}.json"): f"tasks/{tid}.json",
                q_json: "queue_status.json",
                q_md: "queue_status.md",
            }
            out_dict = r.get("output")
            if isinstance(out_dict, dict):
                for art_p in out_dict.get("visual_artifacts") or []:
                    if isinstance(art_p, str) and os.path.exists(art_p):
                        file_map[art_p] = f"audits/{tid}/{os.path.basename(art_p)}"
            syncer.upload_files(
                file_map,
                commit_message=f"[{profile.tier}] task {tid} ({r['type']}): {r['status']}",
            )

    if verbose:
        print("\n=== QUEUE SUMMARY ===")
        print(payload["markdown_table"])
    return payload


def pull_and_reload(repo_dir: str = "/content/geolip-svd-triton", branch: str = "main") -> str:
    """Fast-forward pull latest repo code and hot-reload geolip_svd_triton without restarting GPU."""
    subprocess.run(["git", "-C", repo_dir, "fetch", "origin", branch], check=True)
    subprocess.run(["git", "-C", repo_dir, "checkout", branch], check=True)
    subprocess.run(["git", "-C", repo_dir, "pull", "--ff-only", "origin", branch], check=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-e", repo_dir, "--no-deps", "--no-build-isolation"],
        check=True,
    )
    for mod_name in [m for m in list(sys.modules) if m == "geolip_svd_triton" or m.startswith("geolip_svd_triton.")]:
        del sys.modules[mod_name]
    rev = subprocess.check_output(["git", "-C", repo_dir, "rev-parse", "--short", "HEAD"], text=True).strip()
    return rev


def _cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run one or more geolip-svd-triton JSON task queues in a clean subprocess.")
    parser.add_argument("--queue", nargs="+", required=True, help="One or more JSON task queue files.")
    parser.add_argument("--results-dir", default="/content/geolip_svd_results")
    parser.add_argument("--cache-dir", default="/content/geolip_svd_cache")
    parser.add_argument("--hf-repo", default="", help="HF dataset repo for live per-task/per-arm uploads (empty = local only).")
    parser.add_argument("--session-id", default=None)
    parser.add_argument("--public", action="store_true", help="Create HF dataset repo as public instead of private.")
    parser.add_argument("--force", action="store_true", help="Re-run even already-completed task_ids.")
    args = parser.parse_args()

    merged_tasks: List[Dict[str, Any]] = []
    for q_path in args.queue:
        if os.path.exists(q_path):
            merged_tasks.extend(load_task_queue(q_path))
        else:
            print(f"[WARN] Queue file not found, skipping: {q_path}")

    run_task_queue(
        merged_tasks,
        results_dir=args.results_dir,
        cache_dir=args.cache_dir,
        hf_repo=(args.hf_repo or None),
        hf_session_id=args.session_id,
        hf_private=(not args.public),
        force=args.force,
        verbose=True,
    )


if __name__ == "__main__":
    _cli()
