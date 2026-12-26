"""
svd_bench.py — Comprehensive GPU/CPU parity & throughput benchmark suite for Triton
forward/backward thin-SVD, Polar factor, Block-Jacobi (N=9..32), Hestenes conditioning,
and Newton-Schulz (NS_5) comparisons.

Designed to be called directly from Colab Notebook 01 (A100-40G, A100-80G, G4 Blackwell).
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence

import torch

from ..dispatch import batched_polar, batched_svd, newton_schulz_polar
from ..hardware import GPUProfile, cleanup_gpu, detect_gpu_profile, ieee_fp32_matmul


def _sync_time(fn, warmup: int = 5, iters: int = 20) -> float:
    """Return median latency in milliseconds."""
    is_cuda = torch.cuda.is_available()
    for _ in range(warmup):
        fn()
    if is_cuda:
        torch.cuda.synchronize()
    times: List[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        if is_cuda:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return times[len(times) // 2]


def run_forward_backward_benchmark(
    ns: Sequence[int] = (2, 3, 4, 6, 8, 12, 16, 24, 32),
    B: int = 512,
    M: int = 256,
    dtypes: Sequence[str] = ("fp32", "fp64"),
    warmup: int = 5,
    iters: int = 20,
) -> List[Dict[str, Any]]:
    """Benchmark Triton auto SVD vs torch.linalg.svd (forward-only, fwd+bwd, and Polar fwd+bwd)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results: List[Dict[str, Any]] = []

    for dt_name in dtypes:
        torch_dt = torch.float64 if dt_name == "fp64" else torch.float32
        for N in ns:
            if M < N:
                continue
            torch.manual_seed(1337 + N)
            A_base = torch.randn((B, M, N), device=device, dtype=torch_dt)
            dQ = torch.randn((B, M, N), device=device, dtype=torch_dt)

            # Accuracy parity check (forward + backward) under strict IEEE fp32/fp64 matmul
            with ieee_fp32_matmul(torch_dt == torch.float32):
                A_ref = A_base.clone().requires_grad_(True)
                U_r, S_r, Vh_r = torch.linalg.svd(A_ref, full_matrices=False)
                Q_r = U_r @ Vh_r
                (Q_r * dQ).sum().backward()
                g_ref = A_ref.grad.detach()

                A_our = A_base.clone().requires_grad_(True)
                U_o, S_o, Vh_o = batched_svd(A_our, method="auto", compute_dtype=dt_name, bwd_method="auto")
                Q_o = U_o @ Vh_o
                (Q_o * dQ).sum().backward()
                g_our = A_our.grad.detach()

                A_pol = A_base.clone().requires_grad_(True)
                Q_p = batched_polar(A_pol, method="auto", compute_dtype=dt_name, bwd_method="auto")
                (Q_p * dQ).sum().backward()
                g_pol = A_pol.grad.detach()

                recon_err = float(((U_o.detach() * S_o.detach().unsqueeze(1)) @ Vh_o.detach() - A_base).abs().max().item())
                orth_err = float(
                    (U_o.detach().transpose(1, 2) @ U_o.detach() - torch.eye(N, device=device, dtype=torch_dt)).abs().max().item()
                )
                svd_bwd_err = float((g_our - g_ref).abs().max().item() / (g_ref.abs().max().item() + 1e-12))
                pol_bwd_err = float((g_pol - g_ref).abs().max().item() / (g_ref.abs().max().item() + 1e-12))

            # Timing: forward-only
            t_torch_fwd = _sync_time(lambda: torch.linalg.svd(A_base, full_matrices=False), warmup=warmup, iters=iters)
            t_our_fwd = _sync_time(
                lambda: batched_svd(A_base, method="auto", compute_dtype=dt_name, differentiable=False),
                warmup=warmup,
                iters=iters,
            )

            # Timing: forward + backward (SVD)
            def _run_torch_fb():
                x = A_base.detach().requires_grad_(True)
                u, s, vh = torch.linalg.svd(x, full_matrices=False)
                ((u @ vh) * dQ).sum().backward()

            def _run_our_svd_fb():
                x = A_base.detach().requires_grad_(True)
                u, s, vh = batched_svd(x, method="auto", compute_dtype=dt_name, bwd_method="auto")
                ((u @ vh) * dQ).sum().backward()

            def _run_our_pol_fb():
                x = A_base.detach().requires_grad_(True)
                q = batched_polar(x, method="auto", compute_dtype=dt_name, bwd_method="auto")
                (q * dQ).sum().backward()

            t_torch_fb = _sync_time(_run_torch_fb, warmup=warmup, iters=iters)
            t_our_svd_fb = _sync_time(_run_our_svd_fb, warmup=warmup, iters=iters)
            t_our_pol_fb = _sync_time(_run_our_pol_fb, warmup=warmup, iters=iters)

            results.append(
                {
                    "dtype": dt_name,
                    "B": B,
                    "M": M,
                    "N": N,
                    "torch_fwd_ms": t_torch_fwd,
                    "triton_fwd_ms": t_our_fwd,
                    "fwd_speedup": t_torch_fwd / max(t_our_fwd, 1e-9),
                    "torch_fb_ms": t_torch_fb,
                    "triton_svd_fb_ms": t_our_svd_fb,
                    "triton_polar_fb_ms": t_our_pol_fb,
                    "svd_fb_speedup": t_torch_fb / max(t_our_svd_fb, 1e-9),
                    "polar_fb_speedup": t_torch_fb / max(t_our_pol_fb, 1e-9),
                    "recon_max_err": recon_err,
                    "orth_max_err": orth_err,
                    "svd_bwd_rel_err": svd_bwd_err,
                    "polar_bwd_rel_err": pol_bwd_err,
                }
            )
        cleanup_gpu(synchronize=True)

    return results


def run_conditioning_stress_test(
    kappas: Sequence[float] = (1e1, 1e2, 1e3, 1e4, 1e5, 1e6),
    B: int = 32,
    M: int = 128,
    N: int = 8,
) -> List[Dict[str, Any]]:
    """Compare fp32 Gram-Jacobi vs One-Sided Hestenes vs QR-Hestenes across condition numbers kappa(A)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: List[Dict[str, Any]] = []
    torch.manual_seed(7)

    for kappa in kappas:
        # Synthesize exact known singular values geometrically spaced from 1.0 to 1/kappa
        U_true = torch.linalg.qr(torch.randn((B, M, N), device=device, dtype=torch.float64)).Q
        V_true = torch.linalg.qr(torch.randn((B, N, N), device=device, dtype=torch.float64)).Q
        s_true = torch.logspace(0.0, -torch.log10(torch.tensor(kappa, dtype=torch.float64)).item(), N, device=device, dtype=torch.float64)
        A64 = torch.bmm(U_true * s_true.view(1, 1, N), V_true.transpose(1, 2))
        A32 = A64.to(torch.float32)

        row: Dict[str, Any] = {"kappa": float(kappa)}
        for method in ("auto", "hestenes", "qr_hestenes", "torch"):
            U, S, Vh = batched_svd(A32, method=method, compute_dtype="fp32", differentiable=False)
            s_min_rel = float((S.double()[:, -1] - s_true[-1]).abs().max().item() / s_true[-1].item())
            orth = float((U.double().transpose(1, 2) @ U.double() - torch.eye(N, device=device, dtype=torch.float64)).abs().max().item())
            row[f"{method}_smin_rel_err"] = s_min_rel
            row[f"{method}_orth_err"] = orth
        rows.append(row)
    return rows


def run_polar_vs_ns5_benchmark(
    shapes: Sequence[tuple[int, int]] = ((512, 512), (768, 768), (2048, 768), (1024, 1024)),
    block_ns: Sequence[int] = (8, 16, 32),
    warmup: int = 5,
    iters: int = 20,
) -> List[Dict[str, Any]]:
    """Compare Muon NS_5 vs Exact Full SVD Polar vs Block-Sliced Triton SVD Polar on real LM weight shapes."""
    from ..optim.svd_optim import _block_svd_polar_2d

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: List[Dict[str, Any]] = []
    torch.manual_seed(99)

    for M, N in shapes:
        G = torch.randn((M, N), device=device, dtype=torch.float32)
        # Reference exact polar in fp64
        U64, _, Vh64 = torch.linalg.svd(G.double(), full_matrices=False)
        Q_exact = (U64 @ Vh64).float()

        t_ns5 = _sync_time(lambda: newton_schulz_polar(G, steps=5), warmup=warmup, iters=iters)
        Q_ns5 = newton_schulz_polar(G, steps=5)
        cos_ns5 = float(torch.nn.functional.cosine_similarity(Q_ns5.flatten(), Q_exact.flatten(), dim=0).item())
        s_ns5 = torch.linalg.svdvals(Q_ns5.double())
        sv_spread_ns5 = float((s_ns5.max() / s_ns5.min().clamp_min(1e-12)).item())

        t_svd = _sync_time(lambda: batched_polar(G.unsqueeze(0), method="torch", compute_dtype="fp32", differentiable=False), warmup=warmup, iters=iters)

        entry: Dict[str, Any] = {
            "shape": f"{M}x{N}",
            "ns5_ms": t_ns5,
            "ns5_cos_vs_exact": cos_ns5,
            "ns5_sv_ratio": sv_spread_ns5,
            "full_svd_ms": t_svd,
        }
        for bn in block_ns:
            if min(M, N) % bn != 0:
                continue
            t_blk = _sync_time(
                lambda b=bn: _block_svd_polar_2d(G, block_n=b, svd_method="auto", compute_dtype="fp32"),
                warmup=warmup,
                iters=iters,
            )
            Q_blk = _block_svd_polar_2d(G, block_n=bn, svd_method="auto", compute_dtype="fp32")
            cos_blk = float(torch.nn.functional.cosine_similarity(Q_blk.flatten(), Q_exact.flatten(), dim=0).item())
            entry[f"blk{bn}_ms"] = t_blk
            entry[f"blk{bn}_cos_vs_exact"] = cos_blk
        rows.append(entry)
    return rows


def run_deep_method_shootout(
    ns: Sequence[int] = (6, 8, 12, 16, 24, 32, 48, 64),
    B: int = 256,
    M: int = 256,
    dtypes: Sequence[str] = ("fp32", "fp64"),
    warmup: int = 3,
    iters: int = 12,
) -> List[Dict[str, Any]]:
    """Head-to-head shootout of all SVD backends across N=6..64 to find optimal dispatch crossovers."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: List[Dict[str, Any]] = []

    for dt_name in dtypes:
        torch_dt = torch.float64 if dt_name == "fp64" else torch.float32
        for N in ns:
            if M < N:
                continue
            torch.manual_seed(3000 + N)
            A = torch.randn((B, M, N), device=device, dtype=torch_dt)
            _, S_ref, _ = torch.linalg.svd(A, full_matrices=False)
            t_torch = _sync_time(lambda: torch.linalg.svd(A, full_matrices=False), warmup=warmup, iters=iters)

            methods = ["block_jacobi", "qr_hestenes", "gram_eigh"]
            if N <= 8:
                methods = ["triton"] + methods
            if N <= 32:
                methods.append("hestenes")

            entry: Dict[str, Any] = {
                "dtype": dt_name,
                "B": B,
                "M": M,
                "N": N,
                "torch_ms": t_torch,
            }
            best_m, best_ms = "torch", t_torch
            for m in methods:
                try:
                    with ieee_fp32_matmul(torch_dt == torch.float32):
                        U, S, Vh = batched_svd(A, method=m, compute_dtype=dt_name, differentiable=False)
                        recon = float(((U * S.unsqueeze(1)) @ Vh - A).abs().max().item())
                        s_err = float((S - S_ref).abs().max().item())
                    t_m = _sync_time(
                        lambda meth=m: batched_svd(A, method=meth, compute_dtype=dt_name, differentiable=False),
                        warmup=warmup,
                        iters=iters,
                    )
                    entry[f"{m}_ms"] = t_m
                    entry[f"{m}_err"] = max(recon, s_err)
                    if t_m < best_ms:
                        best_ms = t_m
                        best_m = m
                except Exception as exc:
                    entry[f"{m}_ms"] = -1.0
                    entry[f"{m}_err"] = -1.0
                    entry[f"{m}_note"] = type(exc).__name__

            entry["winner"] = best_m
            entry["best_speedup"] = t_torch / max(best_ms, 1e-9)
            rows.append(entry)
        cleanup_gpu(synchronize=True)
    return rows


def format_markdown_table(rows: List[Dict[str, Any]], float_fmt: str = ".4g") -> str:
    if not rows:
        return "(no rows)"
    cols = []
    for r in rows:
        for k in r.keys():
            if k not in cols:
                cols.append(k)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = []
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            if isinstance(v, float):
                cells.append(format(v, float_fmt))
            else:
                cells.append(str(v))
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep] + body)
