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
from ..hardware import GPUProfile, cleanup_gpu, detect_gpu_profile, ieee_fp32_matmul, query_gpu_telemetry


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
    """Compare Muon NS_5 vs Polar Express vs Exact Full SVD Polar vs Block-Sliced Triton SVD Polar on real LM weight shapes."""
    from ..dispatch import polar_express_polar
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

        t_pe5 = _sync_time(lambda: polar_express_polar(G, steps=5, lower_bound=2e-3), warmup=warmup, iters=iters)
        Q_pe5 = polar_express_polar(G, steps=5, lower_bound=2e-3)
        cos_pe5 = float(torch.nn.functional.cosine_similarity(Q_pe5.flatten(), Q_exact.flatten(), dim=0).item())
        s_pe5 = torch.linalg.svdvals(Q_pe5.double())
        sv_spread_pe5 = float((s_pe5.max() / s_pe5.min().clamp_min(1e-12)).item())

        t_pe6 = _sync_time(lambda: polar_express_polar(G, steps=6, lower_bound=1e-3), warmup=warmup, iters=iters)
        Q_pe6 = polar_express_polar(G, steps=6, lower_bound=1e-3)
        cos_pe6 = float(torch.nn.functional.cosine_similarity(Q_pe6.flatten(), Q_exact.flatten(), dim=0).item())
        s_pe6 = torch.linalg.svdvals(Q_pe6.double())
        sv_spread_pe6 = float((s_pe6.max() / s_pe6.min().clamp_min(1e-12)).item())

        t_svd = _sync_time(lambda: batched_polar(G.unsqueeze(0), method="torch", compute_dtype="fp32", differentiable=False), warmup=warmup, iters=iters)

        entry: Dict[str, Any] = {
            "shape": f"{M}x{N}",
            "ns5_ms": t_ns5,
            "ns5_cos": cos_ns5,
            "ns5_sv_ratio": sv_spread_ns5,
            "pe5_ms": t_pe5,
            "pe5_cos": cos_pe5,
            "pe5_sv_ratio": sv_spread_pe5,
            "pe6_ms": t_pe6,
            "pe6_cos": cos_pe6,
            "pe6_sv_ratio": sv_spread_pe6,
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


def run_medium_bwd_benchmark(
    ns: Sequence[int] = (8, 12, 16, 24, 32, 48, 64),
    B: int = 256,
    M: int = 256,
    dtypes: Sequence[str] = ("fp32", "fp64"),
    warmup: int = 5,
    iters: int = 20,
) -> Dict[str, Any]:
    """Parity gate + speedup benchmark for fused Triton SVD & Polar backward across N=8..64."""
    from ..autograd import _backward_tall_dispatch, polar_backward_pytorch, svd_backward_pytorch
    from ..kernels import triton_medium_polar_bwd, triton_small_polar_bwd

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    for dt_name in dtypes:
        torch_dt = torch.float64 if dt_name == "fp64" else torch.float32
        tol = 1e-11 if dt_name == "fp64" else 2e-4
        for N in ns:
            if M < N:
                continue
            torch.manual_seed(5000 + N)
            A = torch.randn((B, M, N), device=device, dtype=torch_dt)
            U, S, Vh = batched_svd(A, method="auto", compute_dtype=dt_name, differentiable=False)
            dU = torch.randn_like(U)
            dS = torch.randn_like(S)
            dVh = torch.randn_like(Vh)
            dQ = torch.randn_like(U)

            dA_svd_pt = svd_backward_pytorch(U, S, Vh, dU, dS, dVh, compute_dtype=torch_dt)
            dA_pol_pt = polar_backward_pytorch(U, S, Vh, dQ, compute_dtype=torch_dt)

            use_triton = device.type == "cuda"
            bwd_m = "triton" if use_triton else "auto"
            dA_svd_tr = _backward_tall_dispatch(
                U, S, Vh, dU, dS, dVh,
                compute_dtype=torch_dt,
                bwd_method=bwd_m,
                block_m=64,
                gap_eps=None,
            )
            use_med_pol = (dt_name == "fp64" and N >= 7) or (dt_name == "fp32" and N >= 9)
            if use_triton and not use_med_pol:
                dA_pol_tr = triton_small_polar_bwd(U, S, Vh, dQ, compute_dtype=torch_dt, block_m=128)
                pol_fn = lambda: triton_small_polar_bwd(U, S, Vh, dQ, compute_dtype=torch_dt, block_m=128)
            elif use_triton:
                dA_pol_tr = triton_medium_polar_bwd(U, S, Vh, dQ, compute_dtype=torch_dt, block_m=64)
                pol_fn = lambda: triton_medium_polar_bwd(U, S, Vh, dQ, compute_dtype=torch_dt, block_m=64)
            else:
                dA_pol_tr = dA_pol_pt
                pol_fn = lambda: polar_backward_pytorch(U, S, Vh, dQ, compute_dtype=torch_dt)

            svd_err = float((dA_svd_tr - dA_svd_pt).abs().max().item() / (dA_svd_pt.abs().max().item() + 1e-12))
            pol_err = float((dA_pol_tr - dA_pol_pt).abs().max().item() / (dA_pol_pt.abs().max().item() + 1e-12))

            t_svd_pt = _sync_time(
                lambda: svd_backward_pytorch(U, S, Vh, dU, dS, dVh, compute_dtype=torch_dt),
                warmup=warmup,
                iters=iters,
            )
            t_svd_tr = _sync_time(
                lambda: _backward_tall_dispatch(
                    U, S, Vh, dU, dS, dVh,
                    compute_dtype=torch_dt,
                    bwd_method=bwd_m,
                    block_m=64,
                    gap_eps=None,
                ),
                warmup=warmup,
                iters=iters,
            )
            t_pol_pt = _sync_time(
                lambda: polar_backward_pytorch(U, S, Vh, dQ, compute_dtype=torch_dt),
                warmup=warmup,
                iters=iters,
            )
            t_pol_tr = _sync_time(pol_fn, warmup=warmup, iters=iters)

            ok = (svd_err < tol) and (pol_err < tol) and torch.isfinite(dA_svd_tr).all().item() and torch.isfinite(dA_pol_tr).all().item()
            entry = {
                "dtype": dt_name,
                "N": N,
                "status": "PASS" if ok else "FAIL",
                "svd_pt_ms": t_svd_pt,
                "svd_tr_ms": t_svd_tr,
                "svd_speedup": t_svd_pt / max(t_svd_tr, 1e-9),
                "svd_err": svd_err,
                "pol_pt_ms": t_pol_pt,
                "pol_tr_ms": t_pol_tr,
                "pol_speedup": t_pol_pt / max(t_pol_tr, 1e-9),
                "pol_err": pol_err,
            }
            rows.append(entry)
            if not ok:
                failures.append(entry)
        cleanup_gpu(synchronize=True)

    # Degenerate singular value check (s_i == s_j == 2.0) on N=16 and N=32 Polar Triton backward
    for deg_n in (16, 32):
        torch.manual_seed(700 + deg_n)
        U0 = torch.linalg.qr(torch.randn((4, 64, deg_n), device=device, dtype=torch.float64)).Q
        V0 = torch.linalg.qr(torch.randn((4, deg_n, deg_n), device=device, dtype=torch.float64)).Q
        A_deg = (2.0 * torch.bmm(U0, V0.transpose(1, 2))).float().detach().requires_grad_(True)
        Q_deg = batched_polar(A_deg, method="auto", compute_dtype="fp32", bwd_method="triton" if device.type == "cuda" else "auto")
        (Q_deg * torch.randn_like(Q_deg)).sum().backward()
        finite_ok = bool(A_deg.grad is not None and torch.isfinite(A_deg.grad).all().item())
        entry = {
            "dtype": "fp32_deg",
            "N": deg_n,
            "status": "PASS" if finite_ok else "FAIL",
            "svd_pt_ms": 0.0,
            "svd_tr_ms": 0.0,
            "svd_speedup": 1.0,
            "svd_err": 0.0,
            "pol_pt_ms": 0.0,
            "pol_tr_ms": 0.0,
            "pol_speedup": 1.0,
            "pol_err": 0.0,
        }
        rows.append(entry)
        if not finite_ok:
            failures.append(entry)

    return {
        "passed": len(failures) == 0,
        "num_passed": sum(1 for r in rows if r["status"] == "PASS"),
        "num_failed": len(failures),
        "failures": failures,
        "rows": rows,
        "markdown_table": format_markdown_table(rows),
    }


def run_svae_integration_benchmark(
    dtypes: Sequence[str] = ("fp64", "fp32"),
    warmup: int = 3,
    iters: int = 12,
) -> Dict[str, Any]:
    """End-to-end forward+backward speedup on real PatchSVAE & active ortho-layer shapes."""
    from ..ortho import OPLoRALinear, OrthogonalLinear, SpectralSVDBottleneck

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    regimes = [
        ("Freckles_D4", 2048, 48, 4),
        ("Depth8_D8", 512, 256, 8),
        ("Fresnel_small_D16", 512, 256, 16),
        ("Fresnel_base_D16", 2048, 256, 16),
        ("CV_cliff_D24", 512, 256, 24),
        ("Depth32_D32", 512, 256, 32),
    ]
    rows: List[Dict[str, Any]] = []

    for dt_name in dtypes:
        torch_dt = torch.float64 if dt_name == "fp64" else torch.float32
        for label, B, V, D in regimes:
            torch.manual_seed(9000 + D)
            A0 = torch.randn((B, V, D), device=device, dtype=torch.float32)
            # SVAE inputs are row-wise unit-sphere normalized (M on S^{D-1})
            A0 = torch.nn.functional.normalize(A0, dim=-1).to(torch_dt)
            dS_mask = torch.randn((B, D), device=device, dtype=torch_dt)
            dU_mask = torch.randn((B, V, D), device=device, dtype=torch_dt)

            def _torch_fb():
                x = A0.detach().requires_grad_(True)
                U, S, Vh = torch.linalg.svd(x, full_matrices=False)
                ((U * dU_mask).sum() + (S * dS_mask).sum()).backward()

            def _gram_pt_fb():
                x = A0.detach().requires_grad_(True)
                U, S, Vh = batched_svd(x, method="gram_eigh", compute_dtype=dt_name, bwd_method="pytorch")
                ((U * dU_mask).sum() + (S * dS_mask).sum()).backward()

            def _ours_fb():
                x = A0.detach().requires_grad_(True)
                U, S, Vh = batched_svd(x, method="auto", compute_dtype=dt_name, bwd_method="auto")
                ((U * dU_mask).sum() + (S * dS_mask).sum()).backward()

            t_torch = _sync_time(_torch_fb, warmup=warmup, iters=iters)
            t_gram_pt = _sync_time(_gram_pt_fb, warmup=warmup, iters=iters)
            t_ours = _sync_time(_ours_fb, warmup=warmup, iters=iters)

            rows.append({
                "regime": label,
                "shape": f"{B}x{V}x{D}",
                "dtype": dt_name,
                "torch_fb_ms": t_torch,
                "gram_ptbwd_fb_ms": t_gram_pt,
                "ours_triton_fb_ms": t_ours,
                "speedup_vs_torch": t_torch / max(t_ours, 1e-9),
                "speedup_vs_gram_pt": t_gram_pt / max(t_ours, 1e-9),
            })
        cleanup_gpu(synchronize=True)

    # Active ortho modules: SpectralSVDBottleneck & OrthogonalLinear F+B
    layer_rows: List[Dict[str, Any]] = []
    for D in (8, 16, 32):
        torch.manual_seed(9500 + D)
        x_in = torch.randn((8, 64, 256, D), device=device, dtype=torch.float32)
        mod_torch = SpectralSVDBottleneck(D=D, svd_method="torch", compute_dtype="fp32").to(device)
        mod_ours = SpectralSVDBottleneck(D=D, svd_method="auto", compute_dtype="fp32").to(device)

        def _spec_fb(m):
            xin = x_in.detach().requires_grad_(True)
            out, _, _ = m(xin)
            out.pow(2).mean().backward()

        t_t = _sync_time(lambda: _spec_fb(mod_torch), warmup=warmup, iters=iters)
        t_o = _sync_time(lambda: _spec_fb(mod_ours), warmup=warmup, iters=iters)
        layer_rows.append({
            "layer": f"SpectralSVDBottleneck(D={D}, 8x64x256)",
            "torch_fb_ms": t_t,
            "ours_fb_ms": t_o,
            "speedup": t_t / max(t_o, 1e-9),
        })

    for out_d in (8, 16, 32):
        torch.manual_seed(9600 + out_d)
        x_lin = torch.randn((32, 512), device=device, dtype=torch.float32)
        ol_t = OrthogonalLinear(512, out_d, svd_method="torch", compute_dtype="fp32").to(device)
        ol_o = OrthogonalLinear(512, out_d, svd_method="auto", compute_dtype="fp32").to(device)

        def _ol_fb(m):
            m.zero_grad(set_to_none=True)
            m(x_lin).pow(2).mean().backward()

        t_t = _sync_time(lambda: _ol_fb(ol_t), warmup=warmup, iters=iters)
        t_o = _sync_time(lambda: _ol_fb(ol_o), warmup=warmup, iters=iters)
        layer_rows.append({
            "layer": f"OrthogonalLinear(512->{out_d})",
            "torch_fb_ms": t_t,
            "ours_fb_ms": t_o,
            "speedup": t_t / max(t_o, 1e-9),
        })

    cleanup_gpu(synchronize=True)

    # Stage breakdown on Fresnel/Grandmaster PatchSVAE shape (2048 x 256 x 16)
    # Directly compares eager PyTorch gram_eigh, fused triton_gram_fwd + eigh, jacobi16, bjacobi16, and hjacobi16!
    from ..autograd import gram_eigh_svd_raw
    from ..kernels import (
        HAS_TRITON_GRAM_FWD,
        HAS_TRITON_HJACOBI,
        HAS_TRITON_JACOBI16,
        triton_bjacobi16_svd_fwd,
        triton_bjacobi32_svd_fwd,
        triton_hjacobi4_svd_fwd,
        triton_hjacobi8_svd_fwd,
        triton_hjacobi16_svd_fwd,
        triton_hjacobi32_svd_fwd,
        triton_jacobi16_svd_fwd,
        triton_medium_svd_bwd,
        triton_small_svd_bwd,
    )

    stage_rows: List[Dict[str, Any]] = []
    for dt_name in dtypes:
        torch_dt = torch.float64 if dt_name == "fp64" else torch.float32
        torch.manual_seed(9700)
        A_gm = torch.nn.functional.normalize(
            torch.randn((2048, 256, 16), device=device, dtype=torch.float32), dim=-1
        )
        t_eager_fwd = _sync_time(
            lambda: gram_eigh_svd_raw(A_gm, compute_dtype=torch_dt, use_triton=False),
            warmup=warmup,
            iters=iters,
        )
        t_triton_fwd = _sync_time(
            lambda: gram_eigh_svd_raw(A_gm, compute_dtype=torch_dt, use_triton=True),
            warmup=warmup,
            iters=iters,
        )
        G_gm = torch.bmm(A_gm.to(torch_dt).transpose(1, 2), A_gm.to(torch_dt))
        t_eigh_only = _sync_time(
            lambda: torch.linalg.eigh(G_gm),
            warmup=warmup,
            iters=iters,
        )
        U_gm, S_gm, Vh_gm = gram_eigh_svd_raw(A_gm, compute_dtype=torch_dt, use_triton=True)

        # Zero-cuSOLVER Circle-Tournament Jacobi-16 (Wave 14), Fused-M1 Butterfly-Jacobi-16 (Wave 18),
        # and 1-Swap Hypercube Gray-Code Jacobi-16 (Wave 18)
        t_jacobi16 = 0.0
        j16_s_err = 0.0
        j16_rec_err = 0.0
        j16_ok = False
        t_bj_nw1 = 0.0
        t_bj_nw2 = 0.0
        t_bj_nw4 = 0.0
        bj16_s_err = 0.0
        bj16_rec_err = 0.0
        t_hj_nw1 = 0.0
        t_hj_nw2 = 0.0
        hj16_s_err = 0.0
        hj16_rec_err = 0.0
        if HAS_TRITON_JACOBI16 and device.type == "cuda":
            res_j = triton_jacobi16_svd_fwd(A_gm, compute_dtype=torch_dt)
            if res_j is not None:
                Uj, Sj, Vhj = res_j
                j16_ok = bool(torch.isfinite(Uj).all() and torch.isfinite(Sj).all() and torch.isfinite(Vhj).all())
                j16_s_err = float((Sj.double() - S_gm.double()).abs().max().item())
                with ieee_fp32_matmul(True):
                    j16_rec_err = float(
                        (torch.bmm(Uj.double() * Sj.double().unsqueeze(1), Vhj.double()) - A_gm.double()).abs().max().item()
                    )
                t_jacobi16 = _sync_time(
                    lambda: triton_jacobi16_svd_fwd(A_gm, compute_dtype=torch_dt),
                    warmup=warmup,
                    iters=iters,
                )
            for nw_val, slot in ((1, "nw1"), (2, "nw2"), (4, "nw4")):
                res_bj = triton_bjacobi16_svd_fwd(A_gm, compute_dtype=torch_dt, num_warps=nw_val)
                if res_bj is not None:
                    Ubj, Sbj, Vhbj = res_bj
                    if nw_val == 1:
                        bj16_s_err = float((Sbj.double() - S_gm.double()).abs().max().item())
                        with ieee_fp32_matmul(True):
                            bj16_rec_err = float(
                                (torch.bmm(Ubj.double() * Sbj.double().unsqueeze(1), Vhbj.double()) - A_gm.double()).abs().max().item()
                            )
                    t_bj = _sync_time(
                        lambda nw=nw_val: triton_bjacobi16_svd_fwd(A_gm, compute_dtype=torch_dt, num_warps=nw),
                        warmup=warmup,
                        iters=iters,
                    )
                    if slot == "nw1":
                        t_bj_nw1 = t_bj
                    elif slot == "nw2":
                        t_bj_nw2 = t_bj
                    else:
                        t_bj_nw4 = t_bj
        t_hj_bm64_nw1 = 0.0
        t_hj_s2_nw1 = 0.0
        t_hj_alt_nw1 = 0.0
        t_hj_alt_nw2 = 0.0
        hj16_alt_rec_err = 0.0
        if HAS_TRITON_HJACOBI and device.type == "cuda":
            for nw_val, slot in ((1, "nw1"), (2, "nw2")):
                res_hj = triton_hjacobi16_svd_fwd(A_gm, compute_dtype=torch_dt, num_warps=nw_val)
                if res_hj is not None:
                    Uhj, Shj, Vhhj = res_hj
                    if nw_val == 1:
                        hj16_s_err = float((Shj.double() - S_gm.double()).abs().max().item())
                        with ieee_fp32_matmul(True):
                            hj16_rec_err = float(
                                (torch.bmm(Uhj.double() * Shj.double().unsqueeze(1), Vhhj.double()) - A_gm.double()).abs().max().item()
                            )
                    t_hj = _sync_time(
                        lambda nw=nw_val: triton_hjacobi16_svd_fwd(A_gm, compute_dtype=torch_dt, num_warps=nw),
                        warmup=warmup,
                        iters=iters,
                    )
                    if slot == "nw1":
                        t_hj_nw1 = t_hj
                    else:
                        t_hj_nw2 = t_hj
            # Head-to-head Spec1P (default True) vs 2-Pass Gram (spec_1pass=False) at matched clocks!
            for nw_val, slot in ((1, "nw1"), (2, "nw2")):
                try:
                    res_alt = triton_hjacobi16_svd_fwd(A_gm, compute_dtype=torch_dt, num_warps=nw_val, spec_1pass=False)
                    if res_alt is not None:
                        Ua, Sa, Vha = res_alt
                        if nw_val == 1:
                            with ieee_fp32_matmul(True):
                                hj16_alt_rec_err = float(
                                    (torch.bmm(Ua.double() * Sa.double().unsqueeze(1), Vha.double()) - A_gm.double()).abs().max().item()
                                )
                        t_alt = _sync_time(
                            lambda nw=nw_val: triton_hjacobi16_svd_fwd(
                                A_gm, compute_dtype=torch_dt, num_warps=nw, spec_1pass=False
                            ),
                            warmup=warmup,
                            iters=iters,
                        )
                        if slot == "nw1":
                            t_hj_alt_nw1 = t_alt
                        else:
                            t_hj_alt_nw2 = t_alt
                except Exception:
                    if slot == "nw1":
                        t_hj_alt_nw1 = -1.0
                    else:
                        t_hj_alt_nw2 = -1.0
            try:
                if triton_hjacobi16_svd_fwd(A_gm, compute_dtype=torch_dt, num_warps=1, block_m_override=64) is not None:
                    t_hj_bm64_nw1 = _sync_time(
                        lambda: triton_hjacobi16_svd_fwd(A_gm, compute_dtype=torch_dt, num_warps=1, block_m_override=64),
                        warmup=warmup,
                        iters=iters,
                    )
            except Exception:
                t_hj_bm64_nw1 = -1.0
            try:
                if triton_hjacobi16_svd_fwd(A_gm, compute_dtype=torch_dt, num_warps=1, num_stages=2) is not None:
                    t_hj_s2_nw1 = _sync_time(
                        lambda: triton_hjacobi16_svd_fwd(A_gm, compute_dtype=torch_dt, num_warps=1, num_stages=2),
                        warmup=warmup,
                        iters=iters,
                    )
            except Exception:
                t_hj_s2_nw1 = -1.0

        dU_gm = torch.randn_like(U_gm)
        dS_gm = torch.randn_like(S_gm)
        dVh_gm = torch.randn_like(Vh_gm)
        if device.type == "cuda":
            t_bwd_only = _sync_time(
                lambda: triton_medium_svd_bwd(U_gm, S_gm, Vh_gm, dU_gm, dS_gm, dVh_gm, compute_dtype=torch_dt),
                warmup=warmup,
                iters=iters,
            )
        else:
            from ..autograd import svd_backward_pytorch

            t_bwd_only = _sync_time(
                lambda: svd_backward_pytorch(U_gm, S_gm, Vh_gm, dU_gm, dS_gm, dVh_gm, compute_dtype=torch_dt),
                warmup=warmup,
                iters=iters,
            )
        stage_rows.append({
            "shape": "2048x256x16 (fp32 IO)",
            "compute_dtype": dt_name,
            "triton_gram_active": bool(HAS_TRITON_GRAM_FWD and device.type == "cuda"),
            "eager_fwd_ms": t_eager_fwd,
            "triton_fwd_ms": t_triton_fwd,
            "eigh_only_ms": t_eigh_only,
            "jacobi16_fwd_ms": t_jacobi16,
            "bjacobi16_nw1_ms": t_bj_nw1,
            "bjacobi16_nw2_ms": t_bj_nw2,
            "bjacobi16_nw4_ms": t_bj_nw4,
            "hjacobi16_nw1_ms": t_hj_nw1,
            "hjacobi16_nw2_ms": t_hj_nw2,
            "hjacobi16_2pass_nw1_ms": t_hj_alt_nw1,
            "hjacobi16_2pass_nw2_ms": t_hj_alt_nw2,
            "hjacobi16_bm64_nw1_ms": t_hj_bm64_nw1,
            "hjacobi16_s2_nw1_ms": t_hj_s2_nw1,
            "j16_vs_gram": (t_triton_fwd / max(t_jacobi16, 1e-9)) if j16_ok else 0.0,
            "bj16_rec_err": bj16_rec_err,
            "bj16_s_err": bj16_s_err,
            "hj16_rec_err": hj16_rec_err,
            "hj16_2pass_rec_err": hj16_alt_rec_err,
            "hj16_s_err": hj16_s_err,
            "triton_bwd_ms": t_bwd_only,
        })
        cleanup_gpu(synchronize=True)

    # Full-spectrum Wave 18 Hypercube Gray-Code Jacobi shootout across N = 4, 8, 16, 24, 32 (ZERO cuSOLVER!)
    hjacobi_rows: List[Dict[str, Any]] = []
    if HAS_TRITON_HJACOBI and device.type == "cuda":
        for dt_name in dtypes:
            torch_dt = torch.float64 if dt_name == "fp64" else torch.float32
            for label, B, V, D in regimes:
                if D <= 4:
                    h_meth = "hjacobi4"
                    h_fn = triton_hjacobi4_svd_fwd
                elif D <= 8:
                    h_meth = "hjacobi8"
                    h_fn = triton_hjacobi8_svd_fwd
                elif D <= 16:
                    h_meth = "hjacobi16"
                    h_fn = triton_hjacobi16_svd_fwd
                else:
                    h_meth = "hjacobi32"
                    h_fn = triton_hjacobi32_svd_fwd
                torch.manual_seed(9000 + D)
                A0 = torch.nn.functional.normalize(
                    torch.randn((B, V, D), device=device, dtype=torch.float32), dim=-1
                ).to(torch_dt)
                dS_mask = torch.randn((B, D), device=device, dtype=torch_dt)
                dU_mask = torch.randn((B, V, D), device=device, dtype=torch_dt)

                _, S_ref, _ = gram_eigh_svd_raw(A0, compute_dtype=torch_dt, use_triton=True)
                res_h = h_fn(A0, compute_dtype=torch_dt)
                if res_h is None:
                    from ..kernels.triton_hjacobi import _HJ_LAST_ERR
                    hjacobi_rows.append({
                        "regime": label, "shape": f"{B}x{V}x{D}", "dtype": dt_name,
                        "method": h_meth, "status": "FALLBACK",
                        "err": _HJ_LAST_ERR.get(f"{h_meth}_{dt_name}", ""),
                    })
                    continue
                Uh, Sh, Vhh = res_h
                h_s_err = float((Sh.double() - S_ref.double()).abs().max().item())
                with ieee_fp32_matmul(True):
                    h_rec_err = float(
                        (torch.bmm(Uh.double() * Sh.double().unsqueeze(1), Vhh.double()) - A0.double()).abs().max().item()
                    )

                def _auto_fb():
                    x = A0.detach().requires_grad_(True)
                    U, S, Vh = batched_svd(x, method="auto", compute_dtype=dt_name, bwd_method="auto")
                    ((U * dU_mask).sum() + (S * dS_mask).sum()).backward()

                def _hj_fb():
                    x = A0.detach().requires_grad_(True)
                    U, S, Vh = batched_svd(x, method=h_meth, compute_dtype=dt_name, bwd_method="auto")
                    ((U * dU_mask).sum() + (S * dS_mask).sum()).backward()

                # Boost-lock GPU SM clocks before per-regime timing so nw1/nw2/p1/p2 probes compare strictly same-clock
                _bw = torch.ones((1024, 1024), device=device, dtype=torch.float32)
                for _ in range(4):
                    _bw = torch.mm(_bw, _bw)
                torch.cuda.synchronize()
                del _bw

                t_auto_fb = _sync_time(_auto_fb, warmup=warmup, iters=iters)
                t_hj_fb = _sync_time(_hj_fb, warmup=warmup, iters=iters)
                t_nw1 = _sync_time(lambda: h_fn(A0, compute_dtype=torch_dt, num_warps=1), warmup=warmup, iters=iters) if D <= 16 else 0.0
                t_nw2 = _sync_time(lambda: h_fn(A0, compute_dtype=torch_dt, num_warps=2), warmup=warmup, iters=iters)
                t_nw4 = _sync_time(lambda: h_fn(A0, compute_dtype=torch_dt, num_warps=4), warmup=warmup, iters=iters) if D >= 16 else 0.0
                t_probe1 = 0.0
                t_probe2 = 0.0
                t_probe3 = 0.0
                p1_rec_err = 0.0
                if D == 4:
                    if dt_name == "fp64":
                        try:
                            res_p1 = h_fn(A0, compute_dtype=torch_dt, block_m_override=64)
                            if res_p1 is not None:
                                Up1, Sp1, Vhp1 = res_p1
                                p1_rec_err = float((torch.bmm(Up1.double() * Sp1.double().unsqueeze(1), Vhp1.double()) - A0.double()).abs().max().item())
                                t_probe1 = _sync_time(
                                    lambda: h_fn(A0, compute_dtype=torch_dt, block_m_override=64),
                                    warmup=warmup,
                                    iters=iters,
                                )
                        except Exception:
                            t_probe1 = -1.0
                        try:
                            if h_fn(A0, compute_dtype=torch_dt, block_m_override=64, use_fast_rsqrt=3) is not None:
                                t_probe2 = _sync_time(
                                    lambda: h_fn(A0, compute_dtype=torch_dt, block_m_override=64, use_fast_rsqrt=3),
                                    warmup=warmup,
                                    iters=iters,
                                )
                        except Exception:
                            t_probe2 = -1.0
                    else:
                        try:
                            if h_fn(A0, compute_dtype=torch_dt, block_m_override=32) is not None:
                                t_probe1 = _sync_time(
                                    lambda: h_fn(A0, compute_dtype=torch_dt, block_m_override=32),
                                    warmup=warmup,
                                    iters=iters,
                                )
                        except Exception:
                            t_probe1 = -1.0
                elif D == 8:
                    if dt_name == "fp64":
                        try:
                            res_p1 = h_fn(A0, compute_dtype=torch_dt, use_fast_rsqrt=3)
                            if res_p1 is not None:
                                Up1, Sp1, Vhp1 = res_p1
                                p1_rec_err = float((torch.bmm(Up1.double() * Sp1.double().unsqueeze(1), Vhp1.double()) - A0.double()).abs().max().item())
                                t_probe1 = _sync_time(
                                    lambda: h_fn(A0, compute_dtype=torch_dt, use_fast_rsqrt=3),
                                    warmup=warmup,
                                    iters=iters,
                                )
                        except Exception:
                            t_probe1 = -1.0
                        try:
                            if h_fn(A0, compute_dtype=torch_dt, use_fast_rsqrt=1) is not None:
                                t_probe2 = _sync_time(
                                    lambda: h_fn(A0, compute_dtype=torch_dt, use_fast_rsqrt=1),
                                    warmup=warmup,
                                    iters=iters,
                                )
                        except Exception:
                            t_probe2 = -1.0
                    else:
                        try:
                            if h_fn(A0, compute_dtype=torch_dt, num_stages=3) is not None:
                                t_probe1 = _sync_time(
                                    lambda: h_fn(A0, compute_dtype=torch_dt, num_stages=3),
                                    warmup=warmup,
                                    iters=iters,
                                )
                        except Exception:
                            t_probe1 = -1.0
                elif D == 16:
                    nw_def = 2 if B <= 1024 else 1
                    if dt_name == "fp64":
                        try:
                            res_p1 = h_fn(A0, compute_dtype=torch_dt, num_warps=nw_def, use_ruti=True)
                            if res_p1 is not None:
                                Up1, Sp1, Vhp1 = res_p1
                                p1_rec_err = float((torch.bmm(Up1.double() * Sp1.double().unsqueeze(1), Vhp1.double()) - A0.double()).abs().max().item())
                                t_probe1 = _sync_time(
                                    lambda: h_fn(A0, compute_dtype=torch_dt, num_warps=nw_def, use_ruti=True),
                                    warmup=warmup,
                                    iters=iters,
                                )
                        except Exception:
                            t_probe1 = -1.0
                        try:
                            if h_fn(A0, compute_dtype=torch_dt, num_warps=nw_def, num_stages=2) is not None:
                                t_probe2 = _sync_time(
                                    lambda: h_fn(A0, compute_dtype=torch_dt, num_warps=nw_def, num_stages=2),
                                    warmup=warmup,
                                    iters=iters,
                                )
                        except Exception:
                            t_probe2 = -1.0
                    else:
                        try:
                            if h_fn(A0, compute_dtype=torch_dt, num_warps=nw_def, num_stages=1) is not None:
                                t_probe1 = _sync_time(
                                    lambda: h_fn(A0, compute_dtype=torch_dt, num_warps=nw_def, num_stages=1),
                                    warmup=warmup,
                                    iters=iters,
                                )
                        except Exception:
                            t_probe1 = -1.0
                        try:
                            alt_ruti = (nw_def != 1)
                            if h_fn(A0, compute_dtype=torch_dt, num_warps=nw_def, use_ruti=alt_ruti) is not None:
                                t_probe2 = _sync_time(
                                    lambda: h_fn(A0, compute_dtype=torch_dt, num_warps=nw_def, use_ruti=alt_ruti),
                                    warmup=warmup,
                                    iters=iters,
                                )
                        except Exception:
                            t_probe2 = -1.0
                    try:
                        if HAS_TRITON_JACOBI16 and triton_bjacobi16_svd_fwd(A0, compute_dtype=torch_dt, num_warps=1) is not None:
                            t_probe3 = _sync_time(
                                lambda: triton_bjacobi16_svd_fwd(A0, compute_dtype=torch_dt, num_warps=1),
                                warmup=warmup,
                                iters=iters,
                            )
                    except Exception:
                        t_probe3 = -1.0
                elif D >= 24:
                    try:
                        if dt_name == "fp64":
                            res_p1 = h_fn(A0, compute_dtype=torch_dt, num_warps=2, block_m_override=64, num_stages=1)
                            if res_p1 is not None:
                                Up1, Sp1, Vhp1 = res_p1
                                p1_rec_err = float((torch.bmm(Up1.double() * Sp1.double().unsqueeze(1), Vhp1.double()) - A0.double()).abs().max().item())
                                t_probe1 = _sync_time(
                                    lambda: h_fn(A0, compute_dtype=torch_dt, num_warps=2, block_m_override=64, num_stages=1),
                                    warmup=warmup,
                                    iters=iters,
                                )
                        else:
                            res_p1 = h_fn(A0, compute_dtype=torch_dt, num_warps=2, block_m_override=64, num_stages=1)
                            if res_p1 is not None:
                                Up1, Sp1, Vhp1 = res_p1
                                p1_rec_err = float((torch.bmm(Up1.double() * Sp1.double().unsqueeze(1), Vhp1.double()) - A0.double()).abs().max().item())
                                t_probe1 = _sync_time(
                                    lambda: h_fn(A0, compute_dtype=torch_dt, num_warps=2, block_m_override=64, num_stages=1),
                                    warmup=warmup,
                                    iters=iters,
                                )
                    except Exception:
                        t_probe1 = -1.0
                    try:
                        if dt_name == "fp64":
                            if h_fn(A0, compute_dtype=torch_dt, num_warps=2, block_m_override=32, num_stages=2) is not None:
                                t_probe2 = _sync_time(
                                    lambda: h_fn(A0, compute_dtype=torch_dt, num_warps=2, block_m_override=32, num_stages=2),
                                    warmup=warmup,
                                    iters=iters,
                                )
                        else:
                            if h_fn(A0, compute_dtype=torch_dt, num_warps=2, block_m_override=64, num_stages=2) is not None:
                                t_probe2 = _sync_time(
                                    lambda: h_fn(A0, compute_dtype=torch_dt, num_warps=2, block_m_override=64, num_stages=2),
                                    warmup=warmup,
                                    iters=iters,
                                )
                    except Exception:
                        t_probe2 = -1.0
                hjacobi_rows.append({
                    "regime": label,
                    "shape": f"{B}x{V}x{D}",
                    "dtype": dt_name,
                    "method": h_meth,
                    "auto_fb_ms": t_auto_fb,
                    "hj_fb_ms": t_hj_fb,
                    "fb_speedup": t_auto_fb / max(t_hj_fb, 1e-9),
                    "fwd_nw1_ms": t_nw1,
                    "fwd_nw2_ms": t_nw2,
                    "fwd_nw4_ms": t_nw4,
                    "fwd_bj_p1_ms": t_probe1,
                    "fwd_bj_p2_ms": t_probe2,
                    "fwd_bj_p3_ms": t_probe3,
                    "p1_rec_err": p1_rec_err,
                    "rec_err": h_rec_err,
                    "s_err": h_s_err,
                })
            cleanup_gpu(synchronize=True)

    # CUDA-Graph captured F+B certification & true GPU-only latency (eliminates ~0.5ms Python dispatch floor!)
    cudagraph_rows: List[Dict[str, Any]] = []
    if device.type == "cuda":
        eager_lookup = {(r["dtype"], r["regime"]): r for r in rows}
        for dt_name in dtypes:
            torch_dt = torch.float64 if dt_name == "fp64" else torch.float32
            for label, B, V, D in regimes:
                torch.manual_seed(9000 + D)
                A_static = torch.nn.functional.normalize(
                    torch.randn((B, V, D), device=device, dtype=torch.float32), dim=-1
                ).to(torch_dt).detach().requires_grad_(True)
                dU_s = torch.randn((B, V, D), device=device, dtype=torch_dt)
                dS_s = torch.randn((B, D), device=device, dtype=torch_dt)
                ref_r = eager_lookup.get((dt_name, label), {})
                t_torch_ref = float(ref_r.get("torch_fb_ms", 0.0))
                t_eager_ref = float(ref_r.get("ours_triton_fb_ms", 0.0))
                try:
                    # Warmup on side stream before CUDAGraph capture (PyTorch requirement).
                    # For fp64 N=17..32, pre-warm hjacobi32 JIT once since method="auto" auto-routes
                    # stream capture away from cuSOLVER eigh (which forbids CUDAGraph capture).
                    s_cap = torch.cuda.Stream()
                    s_cap.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s_cap):
                        if dt_name == "fp64" and 17 <= D <= 32:
                            A_static.grad = None
                            u_w, s_w, _ = batched_svd(A_static, method="hjacobi32", compute_dtype=dt_name, bwd_method="auto")
                            ((u_w * dU_s).sum() + (s_w * dS_s).sum()).backward()
                        for _ in range(3):
                            A_static.grad = None
                            u_w, s_w, _ = batched_svd(A_static, method="auto", compute_dtype=dt_name, bwd_method="auto")
                            ((u_w * dU_s).sum() + (s_w * dS_s).sum()).backward()
                    torch.cuda.current_stream().wait_stream(s_cap)
                    torch.cuda.synchronize()

                    # Capture full forward + backward step into CUDAGraph
                    g = torch.cuda.CUDAGraph()
                    A_static.grad = None
                    with torch.cuda.graph(g):
                        u_g, s_g, _ = batched_svd(A_static, method="auto", compute_dtype=dt_name, bwd_method="auto")
                        ((u_g * dU_s).sum() + (s_g * dS_s).sum()).backward()
                    torch.cuda.synchronize()

                    # Verify captured replay produces finite gradients matching eager
                    g.replay()
                    torch.cuda.synchronize()
                    cg_finite = bool(A_static.grad is not None and torch.isfinite(A_static.grad).all().item())
                    # Goldilocks bounded fp32 GEMM boost snap: lifts idle -> active boost without tripping TDP throttle
                    _wa = torch.randn((2048, 2048), device=device, dtype=torch.float32) * 0.01
                    _wb = torch.randn((2048, 2048), device=device, dtype=torch.float32) * 0.01
                    _wc = torch.empty((2048, 2048), device=device, dtype=torch.float32)
                    _tel0 = query_gpu_telemetry()
                    _max_mhz = float(_tel0.get("max_sm_mhz", 0.0)) if _tel0 else 0.0
                    _target_mhz = (
                        (0.98 * _max_mhz if _max_mhz < 1410.0 else max(1410.0, 0.95 * _max_mhz))
                        if _max_mhz > 0.0
                        else 1410.0
                    )
                    for _attempt in range(3):
                        t_boost = time.perf_counter()
                        while time.perf_counter() - t_boost < 0.06:
                            for _ in range(4):
                                torch.mm(_wa, _wb, out=_wc)
                            torch.cuda.synchronize()
                        _tel = query_gpu_telemetry()
                        if _tel and _tel.get("sm_mhz", 0) >= _target_mhz:
                            break
                    del _wa, _wb, _wc
                    t_ramp = time.perf_counter()
                    while time.perf_counter() - t_ramp < 0.04:
                        for _ in range(8):
                            g.replay()
                        torch.cuda.synchronize()
                    t_cg = _sync_time(lambda: g.replay(), warmup=warmup, iters=max(iters, 20))
                    # Sample active SM boost clock mid-burst BEFORE cleanup_gpu() drops GPU to idle clock
                    for _ in range(16):
                        g.replay()
                    row_tel = query_gpu_telemetry()
                    torch.cuda.synchronize()
                    cudagraph_rows.append({
                        "regime": label,
                        "shape": f"{B}x{V}x{D}",
                        "dtype": dt_name,
                        "status": "PASS" if cg_finite else "NONFINITE",
                        "torch_fb_ms": t_torch_ref,
                        "eager_auto_fb_ms": t_eager_ref,
                        "cudagraph_fb_ms": t_cg,
                        "cg_vs_eager": t_eager_ref / max(t_cg, 1e-9),
                        "cg_vs_torch": t_torch_ref / max(t_cg, 1e-9),
                        "sm_mhz": int(row_tel["sm_mhz"]) if row_tel else 0,
                        "max_sm_mhz": int(row_tel["max_sm_mhz"]) if row_tel else 0,
                    })
                    del g
                except Exception as exc:
                    cudagraph_rows.append({
                        "regime": label,
                        "shape": f"{B}x{V}x{D}",
                        "dtype": dt_name,
                        "status": f"FAIL:{type(exc).__name__}",
                        "torch_fb_ms": t_torch_ref,
                        "eager_auto_fb_ms": t_eager_ref,
                        "cudagraph_fb_ms": -1.0,
                        "cg_vs_eager": 0.0,
                        "cg_vs_torch": 0.0,
                        "err": str(exc)[:120],
                    })
                cleanup_gpu(synchronize=True)

    # Compact Triton medium SVD backward occupancy tuning (Fresnel_base_D16 & Depth32_D32)
    bwd_tune_rows: List[Dict[str, Any]] = []
    if device.type == "cuda":
        for dt_name in dtypes:
            torch_dt = torch.float64 if dt_name == "fp64" else torch.float32
            cfgs = (
                [(32, 2, None), (32, 4, None), (64, 2, None), (64, 2, 2), (64, 4, None), (64, 4, 2), (128, 4, None)]
                if dt_name == "fp32"
                else [(32, 2, None), (32, 4, None), (32, 4, 2), (32, 8, None), (64, 4, None)]
            )
            for label, B_t, V_t, D_t in (("Fresnel_small_D16", 512, 256, 16), ("Fresnel_base_D16", 2048, 256, 16), ("Depth32_D32", 512, 256, 32)):
                torch.manual_seed(9800 + D_t)
                A_t = torch.nn.functional.normalize(
                    torch.randn((B_t, V_t, D_t), device=device, dtype=torch.float32), dim=-1
                ).to(torch_dt)
                U_t, S_t, Vh_t = batched_svd(A_t, method="auto", compute_dtype=dt_name, differentiable=False)
                dU_t = torch.randn_like(U_t)
                dS_t = torch.randn_like(S_t)
                dVh_t = torch.randn_like(Vh_t)
                row_t: Dict[str, Any] = {"regime": label, "shape": f"{B_t}x{V_t}x{D_t}", "dtype": dt_name}
                for bm_v, nw_v, st_v in cfgs:
                    if dt_name == "fp64" and D_t > 16 and bm_v > 32:
                        continue
                    key_s = f"bm{bm_v}_nw{nw_v}" + (f"_s{st_v}" if st_v is not None else "") + "_ms"
                    try:
                        t_ms = _sync_time(
                            lambda bmv=bm_v, nwv=nw_v, stv=st_v: triton_medium_svd_bwd(
                                U_t, S_t, Vh_t, dU_t, dS_t, dVh_t,
                                compute_dtype=torch_dt, num_warps=nwv, block_m_override=bmv, num_stages=stv,
                            ),
                            warmup=warmup,
                            iters=iters,
                        )
                        row_t[key_s] = t_ms
                    except Exception:
                        row_t[key_s] = -1.0
                if dt_name == "fp64":
                    try:
                        row_t["bm32_nw4_exactdiv_ms"] = _sync_time(
                            lambda: triton_medium_svd_bwd(
                                U_t, S_t, Vh_t, dU_t, dS_t, dVh_t,
                                compute_dtype=torch_dt, num_warps=4, block_m_override=32, use_fast_rcp=False,
                            ),
                            warmup=warmup,
                            iters=iters,
                        )
                    except Exception:
                        row_t["bm32_nw4_exactdiv_ms"] = -1.0
                # Wave 50 probe: num_stages=1 on tiled medium_bwd (tests reduced SMEM staging for higher CTA occupancy)
                try:
                    bm_s1 = 64 if (dt_name == "fp32" or (B_t > 1024 and D_t <= 16)) else 32
                    nw_s1 = (4 if D_t >= 32 else 2) if dt_name == "fp32" else 4
                    row_t["def_s1_ms"] = _sync_time(
                        lambda bmv=bm_s1, nwv=nw_s1: triton_medium_svd_bwd(
                            U_t, S_t, Vh_t, dU_t, dS_t, dVh_t,
                            compute_dtype=torch_dt, num_warps=nwv, block_m_override=bmv, num_stages=1,
                        ),
                        warmup=warmup,
                        iters=iters,
                    )
                except Exception:
                    row_t["def_s1_ms"] = -1.0
                bwd_tune_rows.append(row_t)
                cleanup_gpu(synchronize=True)

    # Small-N (N=4, N=8) register-resident Triton SVD backward occupancy tuning (num_warps=1/2/4 x bm=64/128)
    small_bwd_tune_rows: List[Dict[str, Any]] = []
    if device.type == "cuda":
        for dt_name in dtypes:
            torch_dt = torch.float64 if dt_name == "fp64" else torch.float32
            for label, B_t, V_t, D_t in (("Freckles_D4", 2048, 48, 4), ("Depth8_D8", 512, 256, 8)):
                torch.manual_seed(9850 + D_t)
                A_t = torch.nn.functional.normalize(
                    torch.randn((B_t, V_t, D_t), device=device, dtype=torch.float32), dim=-1
                ).to(torch_dt)
                U_t, S_t, Vh_t = batched_svd(A_t, method="auto", compute_dtype=dt_name, differentiable=False)
                dU_t = torch.randn_like(U_t)
                dS_t = torch.randn_like(S_t)
                dVh_t = torch.randn_like(Vh_t)
                row_s: Dict[str, Any] = {"regime": label, "shape": f"{B_t}x{V_t}x{D_t}", "dtype": dt_name}
                for bm_v, nw_v in ((64, 1), (64, 2), (64, 4), (128, 1), (128, 2), (128, 4)):
                    try:
                        t_ms = _sync_time(
                            lambda bmv=bm_v, nwv=nw_v: triton_small_svd_bwd(
                                U_t, S_t, Vh_t, dU_t, dS_t, dVh_t,
                                compute_dtype=torch_dt, num_warps=nwv, block_m_override=bmv,
                            ),
                            warmup=warmup,
                            iters=iters,
                        )
                        row_s[f"bm{bm_v}_nw{nw_v}_ms"] = t_ms
                    except Exception:
                        row_s[f"bm{bm_v}_nw{nw_v}_ms"] = -1.0
                if D_t in (4, 8):
                    for nw_m in (1, 2, 4):
                        try:
                            row_s[f"med_bm32_nw{nw_m}_ms"] = _sync_time(
                                lambda nwm=nw_m: triton_medium_svd_bwd(
                                    U_t, S_t, Vh_t, dU_t, dS_t, dVh_t,
                                    compute_dtype=torch_dt, num_warps=nwm, block_m_override=32,
                                ),
                                warmup=warmup,
                                iters=iters,
                            )
                        except Exception:
                            row_s[f"med_bm32_nw{nw_m}_ms"] = -1.0
                small_bwd_tune_rows.append(row_s)
                cleanup_gpu(synchronize=True)

    gpu_tel = query_gpu_telemetry()
    tel_line = (
        f"\n\n- GPU Telemetry at benchmark end: `SM {gpu_tel['sm_mhz']:.0f} / {gpu_tel['max_sm_mhz']:.0f} MHz`, "
        f"`{gpu_tel['temp_c']:.0f} C`, `{gpu_tel['power_w']:.1f} W`\n"
        if gpu_tel
        else ""
    )
    md = (
        format_markdown_table(rows)
        + tel_line
        + "\n\n### Fresnel/Grandmaster `2048x256x16` Stage Breakdown (`triton_gram_fwd` vs `bjacobi16` vs `hjacobi16`)\n\n"
        + format_markdown_table(stage_rows)
        + ("\n\n### Full-Spectrum Hypercube Gray-Code Jacobi (`N = 4..32`, ZERO cuSOLVER)\n\n" + format_markdown_table(hjacobi_rows) if hjacobi_rows else "")
        + ("\n\n### CUDA-Graph Captured SV-AE F+B (True GPU-Only Speed, Zero Python Dispatch Floor)\n\n" + format_markdown_table(cudagraph_rows) if cudagraph_rows else "")
        + ("\n\n### Triton Medium SVD Backward Occupancy Tuning (`block_m` x `num_warps`)\n\n" + format_markdown_table(bwd_tune_rows) if bwd_tune_rows else "")
        + ("\n\n### Triton Small-N SVD Backward Occupancy Tuning (`block_m` x `num_warps`)\n\n" + format_markdown_table(small_bwd_tune_rows) if small_bwd_tune_rows else "")
        + "\n\n### Active Ortho Layers (FP32 F+B)\n\n"
        + format_markdown_table(layer_rows)
    )
    return {
        "passed": all(r.get("status") == "PASS" for r in cudagraph_rows) if cudagraph_rows else True,
        "gpu_telemetry": gpu_tel,
        "rows": rows,
        "stage_rows": stage_rows,
        "hjacobi_rows": hjacobi_rows,
        "cudagraph_rows": cudagraph_rows,
        "bwd_tune_rows": bwd_tune_rows,
        "small_bwd_tune_rows": small_bwd_tune_rows,
        "layer_rows": layer_rows,
        "markdown_table": md,
    }


def run_extreme_scale_and_degenerate_gate(
    ns: Sequence[int] = (3, 4, 8, 16, 32),
    dtypes: Sequence[str] = ("fp32", "fp64"),
    B: int = 16,
    M: int = 64,
) -> Dict[str, Any]:
    """Verify overflow/underflow-proof forward+backward across 10^(+-20) (fp32) & 10^(+-100) (fp64),
    zero matrices, exact singular-value degeneracy through BOTH batched_svd and batched_polar,
    and CUDA-Graph guard latch + selective cuSOLVER repair."""
    from ..autograd import certify_or_repair_svd

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    for dt_name in dtypes:
        torch_dt = torch.float64 if dt_name == "fp64" else torch.float32
        scales = (1e-100, 1.0, 1e100) if dt_name == "fp64" else (1e-20, 1.0, 1e20)
        rel_tol = 1e-10 if dt_name == "fp64" else 1e-3

        for N in ns:
            torch.manual_seed(8800 + N)
            U_base, _ = torch.linalg.qr(torch.randn((B, M, N), device=device, dtype=torch.float64))
            V_base, _ = torch.linalg.qr(torch.randn((B, N, N), device=device, dtype=torch.float64))
            s_base = torch.linspace(2.0, 0.5, N, device=device, dtype=torch.float64).unsqueeze(0).expand(B, N)
            A_unit = torch.bmm(U_base * s_base.unsqueeze(1), V_base.transpose(1, 2)).to(torch_dt)
            W_q = torch.randn((B, M, N), device=device, dtype=torch_dt)

            # Reference unit-scale Polar gradient (note: Q(c*A) = Q(A) => dQ/d(c*A) = (1/c) * dQ/dA)
            A_ref = A_unit.detach().clone().requires_grad_(True)
            with ieee_fp32_matmul(dt_name == "fp32"):
                U_r, S_r, Vh_r = torch.linalg.svd(A_ref, full_matrices=False)
                ((torch.bmm(U_r, Vh_r) * W_q).sum()).backward()
            grad_unit_ref = A_ref.grad.detach()

            for sc in scales:
                A_sc = (A_unit * sc).detach().requires_grad_(True)
                U_s, S_s, Vh_s = batched_svd(A_sc, method="auto", compute_dtype=dt_name, bwd_method="auto")
                with ieee_fp32_matmul(dt_name == "fp32"):
                    recon_rel = float(
                        ((torch.bmm(U_s * S_s.unsqueeze(1), Vh_s) - A_sc).abs().max().item())
                        / (A_sc.abs().max().item() + 1e-300)
                    )
                    (torch.bmm(U_s, Vh_s) * W_q).sum().backward()
                g_svd = A_sc.grad.detach()
                svd_grad_rel = float(
                    (g_svd * sc - grad_unit_ref).abs().max().item()
                    / (grad_unit_ref.abs().max().item() + 1e-300)
                )

                A_pol = (A_unit * sc).detach().requires_grad_(True)
                with ieee_fp32_matmul(dt_name == "fp32"):
                    Q_p = batched_polar(A_pol, method="auto", compute_dtype=dt_name, bwd_method="auto")
                    (Q_p * W_q).sum().backward()
                g_pol = A_pol.grad.detach()
                pol_grad_rel = float(
                    (g_pol * sc - grad_unit_ref).abs().max().item()
                    / (grad_unit_ref.abs().max().item() + 1e-300)
                )

                ok = (
                    torch.isfinite(g_svd).all().item()
                    and torch.isfinite(g_pol).all().item()
                    and recon_rel < rel_tol
                    and svd_grad_rel < rel_tol
                    and pol_grad_rel < rel_tol
                )
                entry = {
                    "case": f"{dt_name}_N{N}_scale_{sc:.0e}",
                    "status": "PASS" if ok else "FAIL",
                    "recon_rel": recon_rel,
                    "svd_grad_rel": svd_grad_rel,
                    "pol_grad_rel": pol_grad_rel,
                }
                rows.append(entry)
                if not ok:
                    failures.append(entry)

            # Exact degenerate spectrum s_i == s_j == 2.0 via BOTH batched_svd(U@Vh) AND batched_polar!
            A_deg = (2.0 * torch.bmm(U_base, V_base.transpose(1, 2))).to(torch_dt)
            A_d1 = A_deg.detach().clone().requires_grad_(True)
            with ieee_fp32_matmul(dt_name == "fp32"):
                U_d, S_d, Vh_d = batched_svd(A_d1, method="auto", compute_dtype=dt_name, bwd_method="auto")
                (torch.bmm(U_d, Vh_d) * W_q).sum().backward()
            A_d2 = A_deg.detach().clone().requires_grad_(True)
            with ieee_fp32_matmul(dt_name == "fp32"):
                Q_d = batched_polar(A_d2, method="auto", compute_dtype=dt_name, bwd_method="auto")
                (Q_d * W_q).sum().backward()
            deg_diff = float(
                (A_d1.grad - A_d2.grad).abs().max().item()
                / (A_d2.grad.abs().max().item() + 1e-12)
            )
            ok_deg = (
                torch.isfinite(A_d1.grad).all().item()
                and torch.isfinite(A_d2.grad).all().item()
                and deg_diff < rel_tol
            )
            entry_deg = {
                "case": f"{dt_name}_N{N}_degenerate_svd_vs_polar",
                "status": "PASS" if ok_deg else "FAIL",
                "recon_rel": 0.0,
                "svd_grad_rel": deg_diff,
                "pol_grad_rel": 0.0,
            }
            if not ok_deg:
                with torch.no_grad():
                    eye_n = torch.eye(N, device=device, dtype=torch_dt).unsqueeze(0)
                    rec_d = float((torch.bmm(U_d * S_d.unsqueeze(1), Vh_d) - A_deg).abs().max().item())
                    q_d_err = float((torch.bmm(U_d, Vh_d) - Q_d).abs().max().item())
                    utu_d = float((torch.bmm(U_d.transpose(1, 2), U_d) - eye_n).abs().max().item())
                    vtv_d = float((torch.bmm(Vh_d, Vh_d.transpose(1, 2)) - eye_n).abs().max().item())
                    entry_deg["detail"] = {
                        "rec_d": rec_d,
                        "q_diff": q_d_err,
                        "utu": utu_d,
                        "vtv": vtv_d,
                        "s_min": float(S_d.min().item()),
                        "s_max": float(S_d.max().item()),
                        "g1_max": float(A_d1.grad.abs().max().item()),
                        "g2_max": float(A_d2.grad.abs().max().item()),
                        "vh_bad": Vh_d[int((torch.bmm(U_d, Vh_d) - Q_d).abs().amax(dim=(1, 2)).argmax().item())].tolist(),
                        "uTa_bad": (torch.bmm(U_d.transpose(1, 2), A_deg) * 0.5)[int((torch.bmm(U_d, Vh_d) - Q_d).abs().amax(dim=(1, 2)).argmax().item())].tolist(),
                    }
            rows.append(entry_deg)
            if not ok_deg:
                failures.append(entry_deg)

    # Zero-matrix check: dU + dVh must give exact 0 (zero NaNs), and combined dU + dS + dVh must be finite
    A_zero = torch.zeros((4, 32, 8), device=device, dtype=torch.float32, requires_grad=True)
    Uz, Sz, Vhz = batched_svd(A_zero, method="auto", compute_dtype="fp32")
    (Uz.sum() + Vhz.sum()).backward()
    zero_uv_ok = bool(torch.isfinite(A_zero.grad).all().item() and (A_zero.grad == 0).all().item())
    A_zero2 = torch.zeros((4, 32, 8), device=device, dtype=torch.float32, requires_grad=True)
    Uz2, Sz2, Vhz2 = batched_svd(A_zero2, method="auto", compute_dtype="fp32")
    (Uz2.sum() + Sz2.sum() + Vhz2.sum()).backward()
    zero_ok = zero_uv_ok and bool(torch.isfinite(A_zero2.grad).all().item())
    rows.append({"case": "fp32_N8_zero_matrix", "status": "PASS" if zero_ok else "FAIL", "recon_rel": 0.0, "svd_grad_rel": 0.0, "pol_grad_rel": 0.0})
    if not zero_ok:
        failures.append(rows[-1])

    # Mixed healthy + ill-conditioned batch guard-latch + selective repair
    torch.manual_seed(1234)
    A_mix = torch.randn((16, 64, 8), device=device, dtype=torch.float32)
    U_ill, _ = torch.linalg.qr(torch.randn((1, 64, 8), device=device, dtype=torch.float64))
    V_ill, _ = torch.linalg.qr(torch.randn((1, 8, 8), device=device, dtype=torch.float64))
    s_ill = torch.logspace(0.0, -5.0, 8, device=device, dtype=torch.float64).unsqueeze(0)
    A_mix[5] = torch.bmm(U_ill * s_ill.unsqueeze(1), V_ill.transpose(1, 2)).squeeze(0).float()
    guard = torch.zeros((), dtype=torch.bool, device=device)
    U_m, S_m, Vh_m = batched_svd(A_mix, method="auto", compute_dtype="fp32", differentiable=False, guard=guard, repair_bad=True)
    with ieee_fp32_matmul(True):
        err_row5 = float(((U_m[5] * S_m[5].unsqueeze(0)) @ Vh_m[5] - A_mix[5]).abs().max().item())
    guard_ok = bool(guard.item()) and (err_row5 < 1e-4)
    rows.append({"case": "fp32_N8_guard_latch_and_repair", "status": "PASS" if guard_ok else "FAIL", "recon_rel": err_row5, "svd_grad_rel": 0.0, "pol_grad_rel": 0.0})
    if not guard_ok:
        failures.append(rows[-1])

    # Zero-kernel-fallback certification for Jacobi-16 (Wave 14), Butterfly-Jacobi-16 (Wave 16/18),
    # and full-spectrum Hypercube Gray-Code Jacobi N=3..32 (Wave 18/19/26)!
    from ..kernels import HAS_TRITON_HJACOBI, HAS_TRITON_JACOBI16
    from ..kernels import triton_jacobi_eigh as _tje
    from ..kernels.triton_hjacobi import _HJ4_OK, _HJ8_OK, _HJ16_OK, _HJ32_OK, _HJ_LAST_ERR

    hj_ok_map = {
        "hjacobi4": _HJ4_OK,
        "hjacobi8": _HJ8_OK,
        "hjacobi16": _HJ16_OK,
        "hjacobi32": _HJ32_OK,
    }

    cert_specs = []
    if device.type == "cuda" and HAS_TRITON_JACOBI16:
        cert_specs.extend([("jacobi16", 16), ("bjacobi16", 16), ("bjacobi32", 24), ("bjacobi32", 32)])
    if device.type == "cuda" and HAS_TRITON_HJACOBI:
        cert_specs.extend([
            ("hjacobi4", 3),
            ("hjacobi4", 4),
            ("hjacobi8", 4),
            ("hjacobi8", 8),
            ("hjacobi16", 16),
            ("hjacobi32", 24),
            ("hjacobi32", 32),
        ])

    for j_meth, j_n in cert_specs:
        for dt_name in dtypes:
            torch_dt = torch.float64 if dt_name == "fp64" else torch.float32
            j_scales = (1e-100, 1.0, 1e100) if dt_name == "fp64" else (1e-20, 1.0, 1e20)
            j_tol = 1e-10 if dt_name == "fp64" else 1e-3
            torch.manual_seed(8900 + j_n)
            U_b, _ = torch.linalg.qr(torch.randn((B, M, j_n), device=device, dtype=torch.float64))
            V_b, _ = torch.linalg.qr(torch.randn((B, j_n, j_n), device=device, dtype=torch.float64))
            s_b = torch.linspace(2.0, 0.5, j_n, device=device, dtype=torch.float64).unsqueeze(0).expand(B, j_n)
            A_u = torch.bmm(U_b * s_b.unsqueeze(1), V_b.transpose(1, 2)).to(torch_dt)
            W_q = torch.randn((B, M, j_n), device=device, dtype=torch_dt)
            A_ref = A_u.detach().clone().requires_grad_(True)
            with ieee_fp32_matmul(dt_name == "fp32"):
                Ur, _, Vhr = torch.linalg.svd(A_ref, full_matrices=False)
                (torch.bmm(Ur, Vhr) * W_q).sum().backward()
            g_ref_j = A_ref.grad.detach()
            for sc in j_scales:
                A_sc = (A_u * sc).detach().requires_grad_(True)
                with ieee_fp32_matmul(dt_name == "fp32"):
                    Uj, Sj, Vhj = batched_svd(A_sc, method=j_meth, compute_dtype=dt_name, bwd_method="auto")
                    rec_j = float(
                        ((torch.bmm(Uj * Sj.unsqueeze(1), Vhj) - A_sc).abs().max().item())
                        / (A_sc.abs().max().item() + 1e-300)
                    )
                    (torch.bmm(Uj, Vhj) * W_q).sum().backward()
                gs_j = float((A_sc.grad * sc - g_ref_j).abs().max().item() / (g_ref_j.abs().max().item() + 1e-300))
                A_p = (A_u * sc).detach().requires_grad_(True)
                with ieee_fp32_matmul(dt_name == "fp32"):
                    Qp = batched_polar(A_p, method=j_meth, compute_dtype=dt_name, bwd_method="auto")
                    (Qp * W_q).sum().backward()
                gp_j = float((A_p.grad * sc - g_ref_j).abs().max().item() / (g_ref_j.abs().max().item() + 1e-300))
                native_ok = True
                if j_meth in hj_ok_map:
                    native_ok = hj_ok_map[j_meth].get(torch_dt) is True
                elif j_meth == "bjacobi32":
                    native_ok = (_tje._BJACOBI32_FP64_OK if torch_dt == torch.float64 else _tje._BJACOBI32_FP32_OK) is True
                ok_j = (
                    native_ok
                    and torch.isfinite(A_sc.grad).all().item()
                    and torch.isfinite(A_p.grad).all().item()
                    and rec_j < j_tol
                    and gs_j < j_tol
                    and gp_j < j_tol
                )
                entry_j: Dict[str, Any] = {
                    "case": f"{j_meth}_{dt_name}_N{j_n}_scale_{sc:.0e}",
                    "status": "PASS" if ok_j else "FAIL",
                    "recon_rel": rec_j,
                    "svd_grad_rel": gs_j,
                    "pol_grad_rel": gp_j,
                }
                if not native_ok:
                    entry_j["fallback_err"] = _HJ_LAST_ERR.get(f"{j_meth}_{dt_name}", _HJ_LAST_ERR.get(f"{j_meth}_polar_{dt_name}", "fallback"))
                rows.append(entry_j)
                if not ok_j:
                    failures.append(entry_j)
            # Zero matrix check
            A_z = torch.zeros((4, max(32, j_n), j_n), device=device, dtype=torch_dt, requires_grad=True)
            Uzj, Szj, Vhzj = batched_svd(A_z, method=j_meth, compute_dtype=dt_name)
            (Uzj.sum() + Vhzj.sum()).backward()
            if j_meth in hj_ok_map:
                native_ok_z = hj_ok_map[j_meth].get(torch_dt) is True
            elif j_meth == "bjacobi32":
                native_ok_z = (_tje._BJACOBI32_FP64_OK if torch_dt == torch.float64 else _tje._BJACOBI32_FP32_OK) is True
            else:
                native_ok_z = True
            ok_z = native_ok_z and bool(torch.isfinite(A_z.grad).all().item() and (A_z.grad == 0).all().item())
            z_row: Dict[str, Any] = {"case": f"{j_meth}_{dt_name}_N{j_n}_zero", "status": "PASS" if ok_z else "FAIL", "recon_rel": 0.0, "svd_grad_rel": 0.0, "pol_grad_rel": 0.0}
            if not native_ok_z:
                z_row["fallback_err"] = _HJ_LAST_ERR.get(f"{j_meth}_{dt_name}", "fallback")
            rows.append(z_row)
            if not ok_z:
                failures.append(rows[-1])

    cleanup_gpu(synchronize=True)
    return {
        "passed": len(failures) == 0,
        "num_passed": sum(1 for r in rows if r["status"] == "PASS"),
        "num_failed": len(failures),
        "failures": failures,
        "rows": rows,
        "markdown_table": format_markdown_table(rows),
    }


def run_fast_whitening_benchmark(
    buckets: Sequence[Tuple[str, int, int, int]] = (
        ("small45m_attn", 24, 640, 640),
        ("small45m_mlp", 18, 1792, 640),
        ("med85m_attn", 32, 768, 768),
        ("med85m_mlp", 24, 2048, 768),
        ("large150m_attn", 36, 1024, 1024),
        ("large150m_mlp", 27, 2816, 1024),
    ),
    spectral_gamma: float = -0.10,
    refresh_interval: int = 8,
    warmup: int = 4,
    iters: int = 15,
) -> Dict[str, Any]:
    """Benchmark fast inverse-spectral whitening operators vs exact batched eigh on real LM shape buckets."""
    from ..dispatch import newton_schulz_polar, polar_express_polar, spectral_express_polar
    from ..optim.svd_optim import compute_spectral_direction_batched

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: List[Dict[str, Any]] = []

    def _cos(a: Tensor, b: Tensor) -> float:
        return float(
            ((a * b).sum(dim=(1, 2)) / (a.flatten(1).norm(dim=-1) * b.flatten(1).norm(dim=-1) + 1e-12)).mean().item()
        )

    for label, B, M, N in buckets:
        torch.manual_seed(7700 + N)
        # Build realistic power-law spectrum (kappa ~ 316) mimicking LM momentum matrices
        U_r, _ = torch.linalg.qr(torch.randn((B, M, N), device=device, dtype=torch.float32))
        V_r, _ = torch.linalg.qr(torch.randn((B, N, N), device=device, dtype=torch.float32))
        s_r = torch.logspace(0.0, -2.5, N, device=device, dtype=torch.float32).unsqueeze(0).expand(B, N)
        X = torch.bmm(U_r * s_r.unsqueeze(1), V_r.transpose(1, 2)).contiguous()

        ref = compute_spectral_direction_batched(X, mode="spectral_power", spectral_gamma=spectral_gamma)
        t_eigh = _sync_time(
            lambda: compute_spectral_direction_batched(X, mode="spectral_power", spectral_gamma=spectral_gamma),
            warmup=warmup,
            iters=iters,
        )

        # 1) spectral_express Hybrid (bf16 PE_6 + fused Triton fp32 P_8(H))
        dt_hyb = "bf16" if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else "fp32"
        out_hyb = compute_spectral_direction_batched(
            X, mode="spectral_express", ns_steps=6, polar_lower_bound=2e-3, spectral_gamma=spectral_gamma, compute_dtype=dt_hyb
        ).float()
        # Verify fused Triton Chebyshev (deg=2, 4, 8, 12) AND fused Triton Polar ops match PyTorch references on CUDA
        if device.type == "cuda" and label == buckets[0][0]:
            for deg_chk, plo_chk, dt_chk, cdt_chk in [
                (2, 1e-3, torch.float16, torch.float16),
                (4, 1e-3, torch.float16, torch.float16),
                (8, 1e-3, torch.bfloat16, torch.float32),
                (12, 3e-4, torch.float32, torch.float32),
            ]:
                out_tr = spectral_express_polar(
                    X, spectral_gamma=spectral_gamma, steps=6, lower_bound=2e-3, poly_lo=plo_chk, poly_deg=deg_chk,
                    compute_dtype=dt_chk, cheb_dtype=cdt_chk, use_triton_cheb=True,
                ).float()
                out_pt = spectral_express_polar(
                    X, spectral_gamma=spectral_gamma, steps=6, lower_bound=2e-3, poly_lo=plo_chk, poly_deg=deg_chk,
                    compute_dtype=dt_chk, cheb_dtype=torch.float32, use_triton_cheb=False,
                ).float()
                cheb_cos = _cos(out_tr, out_pt)
                assert cheb_cos > 0.999, f"Fused Triton Chebyshev deg={deg_chk} parity cos too low: {cheb_cos:.6f}"
            q_ops = polar_express_polar(X, steps=6, compute_dtype=torch.float16, use_triton_ops=True, diag_bmm=True).float()
            q_no = polar_express_polar(X, steps=6, compute_dtype=torch.float16, use_triton_ops=False, diag_bmm=False).float()
            assert _cos(q_ops, q_no) > 0.9999, f"Fused Triton Polar ops + diag_bmm cosine drift: {_cos(q_ops, q_no):.6f}"
            s_rms = spectral_express_polar(
                X, spectral_gamma=spectral_gamma, steps=5, poly_deg=8, compute_dtype=torch.float16, cheb_dtype=torch.float16,
                absorb_final_step="auto", target_rms=0.2,
            ).float()
            s_rms_val = float(s_rms.reshape(X.shape[0], -1).pow(2).mean(dim=-1).sqrt().mean().item())
            assert abs(s_rms_val - 0.2) < 5e-3, f"Fused target_rms=0.2 exit drift: {s_rms_val:.5f}"
        t_hyb = _sync_time(
            lambda: compute_spectral_direction_batched(
                X, mode="spectral_express", ns_steps=6, polar_lower_bound=2e-3, spectral_gamma=spectral_gamma, compute_dtype=dt_hyb
            ),
            warmup=warmup,
            iters=iters,
        )
        cos_hyb = _cos(out_hyb, ref)

        dt_pe = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        cheb_h = torch.float16 if device.type == "cuda" else torch.float32
        dt_f16 = torch.float16 if device.type == "cuda" else torch.float32

        # Wave 19: Zero-extra-GEMM degree-2 & 2-GEMM degree-4 FP16 Spectral Express (with diag_bmm=True default!)
        out_pe5_d2 = spectral_express_polar(
            X, spectral_gamma=spectral_gamma, steps=5, lower_bound=2e-3, poly_lo=1e-3, poly_deg=2,
            compute_dtype=dt_f16, cheb_dtype=cheb_h, absorb_final_step="auto",
        ).float()
        t_pe5_d2 = _sync_time(
            lambda: spectral_express_polar(
                X, spectral_gamma=spectral_gamma, steps=5, lower_bound=2e-3, poly_lo=1e-3, poly_deg=2,
                compute_dtype=dt_f16, cheb_dtype=cheb_h, absorb_final_step="auto",
            ),
            warmup=warmup,
            iters=iters,
        )
        cos_pe5_d2 = _cos(out_pe5_d2, ref)

        out_pe5_d4 = spectral_express_polar(
            X, spectral_gamma=spectral_gamma, steps=5, lower_bound=2e-3, poly_lo=1e-3, poly_deg=4,
            compute_dtype=dt_f16, cheb_dtype=cheb_h, absorb_final_step="auto",
        ).float()
        t_pe5_d4 = _sync_time(
            lambda: spectral_express_polar(
                X, spectral_gamma=spectral_gamma, steps=5, lower_bound=2e-3, poly_lo=1e-3, poly_deg=4,
                compute_dtype=dt_f16, cheb_dtype=cheb_h, absorb_final_step="auto",
            ),
            warmup=warmup,
            iters=iters,
        )
        cos_pe5_d4 = _cos(out_pe5_d4, ref)

        out_pe6_d4 = spectral_express_polar(
            X, spectral_gamma=spectral_gamma, steps=6, lower_bound=1e-3, poly_lo=1e-3, poly_deg=4,
            compute_dtype=dt_f16, cheb_dtype=cheb_h, absorb_final_step="auto",
        ).float()
        t_pe6_d4 = _sync_time(
            lambda: spectral_express_polar(
                X, spectral_gamma=spectral_gamma, steps=6, lower_bound=1e-3, poly_lo=1e-3, poly_deg=4,
                compute_dtype=dt_f16, cheb_dtype=cheb_h, absorb_final_step="auto",
            ),
            warmup=warmup,
            iters=iters,
        )
        cos_pe6_d4 = _cos(out_pe6_d4, ref)

        # Standard deg=8 & deg=12 100% FP16 Spectral Express (now with default diag_bmm=True!)
        out_pe5_f16 = spectral_express_polar(
            X, spectral_gamma=spectral_gamma, steps=5, lower_bound=2e-3, poly_lo=1e-3, poly_deg=8,
            compute_dtype=dt_f16, cheb_dtype=cheb_h, absorb_final_step="auto",
        ).float()
        t_pe5_f16 = _sync_time(
            lambda: spectral_express_polar(
                X, spectral_gamma=spectral_gamma, steps=5, lower_bound=2e-3, poly_lo=1e-3, poly_deg=8,
                compute_dtype=dt_f16, cheb_dtype=cheb_h, absorb_final_step="auto",
            ),
            warmup=warmup,
            iters=iters,
        )
        cos_pe5_f16 = _cos(out_pe5_f16, ref)

        out_pe6_f16 = spectral_express_polar(
            X, spectral_gamma=spectral_gamma, steps=6, lower_bound=2e-3, poly_lo=1e-3, poly_deg=8,
            compute_dtype=dt_f16, cheb_dtype=cheb_h, absorb_final_step="auto",
        ).float()
        t_pe6_f16 = _sync_time(
            lambda: spectral_express_polar(
                X, spectral_gamma=spectral_gamma, steps=6, lower_bound=2e-3, poly_lo=1e-3, poly_deg=8,
                compute_dtype=dt_f16, cheb_dtype=cheb_h, absorb_final_step="auto",
            ),
            warmup=warmup,
            iters=iters,
        )
        cos_pe6_f16 = _cos(out_pe6_f16, ref)

        out_d12_f16 = spectral_express_polar(
            X, spectral_gamma=spectral_gamma, steps=6, lower_bound=1e-3, poly_lo=3e-4, poly_deg=12,
            compute_dtype=dt_f16, cheb_dtype=cheb_h, absorb_final_step="auto",
        ).float()
        t_d12_f16 = _sync_time(
            lambda: spectral_express_polar(
                X, spectral_gamma=spectral_gamma, steps=6, lower_bound=1e-3, poly_lo=3e-4, poly_deg=12,
                compute_dtype=dt_f16, cheb_dtype=cheb_h, absorb_final_step="auto",
            ),
            warmup=warmup,
            iters=iters,
        )
        cos_d12_f16 = _cos(out_d12_f16, ref)

        # Pure Polar Express FP16 & BF16 + Muon NS_5 / NS_6 / NS_8 + native wide-layout baselines
        X_w = X.transpose(1, 2).contiguous()
        if device.type == "cuda" and label == buckets[0][0]:
            w_check = compute_spectral_direction_batched(
                X_w, mode="spectral_express", ns_steps=6, polar_lower_bound=1e-3, poly_deg=8, poly_lo=1e-3,
                spectral_gamma=spectral_gamma, compute_dtype="fp16", cheb_dtype="fp16", rms_normalize=True,
            ).float()
            t_check = compute_spectral_direction_batched(
                X, mode="spectral_express", ns_steps=6, polar_lower_bound=1e-3, poly_deg=8, poly_lo=1e-3,
                spectral_gamma=spectral_gamma, compute_dtype="fp16", cheb_dtype="fp16", rms_normalize=True,
            ).float().transpose(1, 2)
            assert _cos(w_check, t_check) > 0.9999, f"Wide 1D vs tall 2D parity drift: {_cos(w_check, t_check):.6f}"
        t_pe6_d8_wide_f16 = _sync_time(
            lambda: spectral_express_polar(
                X_w, spectral_gamma=spectral_gamma, steps=6, lower_bound=1e-3, poly_lo=1e-3, poly_deg=8,
                compute_dtype=dt_f16, cheb_dtype=cheb_h, absorb_final_step="auto", target_rms=0.2,
            ),
            warmup=warmup,
            iters=iters,
        )
        t_pe5_pol_f16 = _sync_time(
            lambda: polar_express_polar(X, steps=5, compute_dtype=dt_f16, schatten8_norm=True),
            warmup=warmup,
            iters=iters,
        )
        t_pe6_pol_f16 = _sync_time(
            lambda: polar_express_polar(X, steps=6, compute_dtype=dt_f16, schatten8_norm=True),
            warmup=warmup,
            iters=iters,
        )
        t_pe5 = _sync_time(
            lambda: polar_express_polar(X, steps=5, compute_dtype=dt_pe, schatten8_norm=True),
            warmup=warmup,
            iters=iters,
        )
        t_pe6 = _sync_time(
            lambda: polar_express_polar(X, steps=6, compute_dtype=dt_pe, schatten8_norm=True),
            warmup=warmup,
            iters=iters,
        )
        t_ns5 = _sync_time(
            lambda: newton_schulz_polar(X, steps=5, compute_dtype=dt_pe),
            warmup=warmup,
            iters=iters,
        )
        t_ns6_wide = _sync_time(
            lambda: newton_schulz_polar(X_w, steps=6, compute_dtype=dt_pe, target_rms=0.2),
            warmup=warmup,
            iters=iters,
        )
        t_ns8 = _sync_time(
            lambda: newton_schulz_polar(X, steps=8, compute_dtype=dt_pe),
            warmup=warmup,
            iters=iters,
        )
        t_ns8_wide = _sync_time(
            lambda: newton_schulz_polar(X_w, steps=8, compute_dtype=dt_pe, target_rms=0.2),
            warmup=warmup,
            iters=iters,
        )

        rows.append({
            "bucket": f"{label} ({B}x{M}x{N})",
            "eigh_ms": t_eigh,
            "pe5_d2_fp16_ms": t_pe5_d2,
            "pe5_d2_fp16_cos": cos_pe5_d2,
            "pe5_d4_fp16_ms": t_pe5_d4,
            "pe5_d4_fp16_cos": cos_pe5_d4,
            "pe6_d4_fp16_ms": t_pe6_d4,
            "pe6_d4_fp16_cos": cos_pe6_d4,
            "pe5_d8_fp16_ms": t_pe5_f16,
            "pe5_d8_fp16_cos": cos_pe5_f16,
            "pe6_d8_fp16_ms": t_pe6_f16,
            "pe6_d8_wide_rms": t_pe6_d8_wide_f16,
            "pe6_d8_fp16_cos": cos_pe6_f16,
            "pe6_d12_fp16_ms": t_d12_f16,
            "pe6_d12_fp16_cos": cos_d12_f16,
            "pe5_pol_fp16": t_pe5_pol_f16,
            "pe6_pol_fp16": t_pe6_pol_f16,
            "hyb_ms": t_hyb,
            "hyb_cos": cos_hyb,
            "pe5_bf16": t_pe5,
            "pe6_bf16": t_pe6,
            "ns5_bf16": t_ns5,
            "ns6_wide_rms": t_ns6_wide,
            "ns8_bf16": t_ns8,
            "ns8_wide_rms": t_ns8_wide,
        })
        cleanup_gpu(synchronize=True)

    return {
        "passed": True,
        "spectral_gamma": spectral_gamma,
        "rows": rows,
        "markdown_table": format_markdown_table(rows),
    }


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
