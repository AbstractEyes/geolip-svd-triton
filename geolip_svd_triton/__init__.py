"""
geolip_svd_triton — Fused Triton Thin-SVD & Polar Forward/Backward, Deep-N SVD Kernels,
Differentiable Orthogonal Modules, and SVD Text Optimizer Crucible.
"""

from __future__ import annotations

from .autograd import (
    PolarFactorFunction,
    ThinSVDFunction,
    certify_or_repair_svd,
    gram_eigh_polar_raw,
    gram_eigh_svd_raw,
    polar_backward_pytorch,
    svd_backward_pytorch,
    torch_svd_safe,
)
from .dispatch import (
    batched_polar,
    batched_procrustes,
    batched_svd,
    newton_schulz_invsqrt,
    newton_schulz_polar,
    polar,
    polar_express_coeffs,
    polar_express_polar,
    spectral_express_coeffs,
    spectral_express_polar,
    spectral_rational_coeffs,
    spectral_rational_polar,
    svd,
)
from .hardware import (
    GPUProfile,
    cleanup_gpu,
    configure_runtime_env,
    detect_gpu_profile,
    get_amp_dtype,
    ieee_fp32_matmul,
)
from .optim import (
    NorMuonNS8,
    SVDTextOptimizer,
    VALID_MODES,
    calibrate_lr_for_parity,
    compute_spectral_direction,
    effective_rank,
    measure_readout_and_last_block_health,
    measure_step1_update_rms,
    partition_model_params,
    partition_text_model_params,
)
from .hf_sync import (
    DEFAULT_HF_RESULTS_REPO,
    HFResultsSync,
    fetch_hf_text,
    list_hf_tree,
    make_session_id,
    poll_latest_results,
    resolve_hf_token,
)
from .bench_architectures import (
    run_architecture_convergence_benchmark,
    run_architecture_speed_benchmark,
)
from .ortho import CayleyLinear, OPLoRALinear, OrthogonalConv2d, OrthogonalLinear, SpectralSVDBottleneck
from .svae_audit import run_grandmaster_audit
from .task_runner import load_task_queue, pull_and_reload, run_task, run_task_queue

__version__ = "0.2.0"

__all__ = [
    "__version__",
    # Core differentiable SVD & Polar API
    "svd",
    "batched_svd",
    "polar",
    "batched_polar",
    "batched_procrustes",
    "newton_schulz_polar",
    "polar_express_coeffs",
    "polar_express_polar",
    "spectral_express_coeffs",
    "spectral_express_polar",
    "spectral_rational_coeffs",
    "spectral_rational_polar",
    "newton_schulz_invsqrt",
    "ThinSVDFunction",
    "PolarFactorFunction",
    "certify_or_repair_svd",
    "svd_backward_pytorch",
    "polar_backward_pytorch",
    "gram_eigh_svd_raw",
    "gram_eigh_polar_raw",
    "torch_svd_safe",
    # Orthogonal / Spectral modules
    "OrthogonalLinear",
    "OrthogonalConv2d",
    "CayleyLinear",
    "OPLoRALinear",
    "SpectralSVDBottleneck",
    # SVD Text Optimizer & Diagnostics
    "NorMuonNS8",
    "SVDTextOptimizer",
    "VALID_MODES",
    "partition_model_params",
    "partition_text_model_params",
    "compute_spectral_direction",
    "effective_rank",
    "measure_step1_update_rms",
    "calibrate_lr_for_parity",
    "measure_readout_and_last_block_health",
    # Hardware & Colab hygiene
    "GPUProfile",
    "detect_gpu_profile",
    "get_amp_dtype",
    "ieee_fp32_matmul",
    "cleanup_gpu",
    "configure_runtime_env",
    # Continual fault-isolated task feeder & HF results sync
    "load_task_queue",
    "run_task",
    "run_task_queue",
    "pull_and_reload",
    "DEFAULT_HF_RESULTS_REPO",
    "HFResultsSync",
    "make_session_id",
    "resolve_hf_token",
    "list_hf_tree",
    "fetch_hf_text",
    "poll_latest_results",
    "run_grandmaster_audit",
    "run_architecture_speed_benchmark",
    "run_architecture_convergence_benchmark",
]
