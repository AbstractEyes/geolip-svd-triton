# geolip-svd-triton

Experimental Triton SVD forward/backward kernel laboratory, deep-width (`N = 2..32+`) orthogonalization primitives, and an SVD text-model optimizer crucible built for reusable Colab A100-40GB, A100-80GB, and G4 (RTX PRO 6000 Blackwell) sessions.

This repository isolates experimental Triton SVD backward kernels, extended-width Jacobi / Hestenes solvers, and spectral optimizers so `geolip-core` and `geolip-svae` stay stable while new kernels are benchmarked and promoted.

---

## What Is Inside

### 1. Fused Triton Forward & Analytic Backward (`N = 2..8`) + Deep-`N` Solvers (`N = 9..32+`)
- **Register-Resident Thin-SVD Forward & Backward (`N = 2..8`)**:
  - Upgraded from static-shape codegen to **runtime `M` and runtime `JACOBI_ITERS`** (compile once per `N` across arbitrary row counts) with dtype-aware `fp64` (`EPS=1e-30`, `S_MIN=1e-15`) and `fp32` tolerances.
  - **Fused Analytic Thin-SVD Backward (`_svd{N}_bwd_kernel`)**: Giles/Townsend reverse-mode formula with Lorentzian gap broadening $F_{ij} = \frac{s_j^2 - s_i^2}{(s_j^2 - s_i^2)^2 + \varepsilon_{\text{gap}}^2}$ fused into two register-resident $M$-passes (`C_U = U^T dU`, then `dA = U (K - C_U Sigma^{-1}) V^T + dU (Sigma^{-1} V^T)`).
  - **Fused Singularity-Free Polar Backward (`_polar{N}_bwd_kernel`)**: For the exact polar factor $Q = U V^T$, substituting $\bar{U} = \bar{Q} V$ and $\bar{V} = \bar{Q}^T U$ cancels $(s_j - s_i)/(s_j^2 - s_i^2) = 1 / (s_i + s_j)$:
    $$K_{\text{pol}}[i, j] = \frac{B_{ij} - B_{ji}}{\max(s_i + s_j, s_{\min})}, \quad B = U^T \bar{Q} V, \quad \bar{A} = U (K_{\text{pol}} - B \Sigma^{-1}) V^T + \bar{Q} (V \Sigma^{-1} V^T)$$
    Gradients remain exact and finite even at exact singular-value degeneracy ($s_i = s_j$).
- **Deep-`N` Block-Jacobi (`N = 9..32/64`)**: L1-vectorized Triton Jacobi eigensolver (`_block_jacobi_eigh_kernel`) using runtime `N` and `JACOBI_ITERS` (single compile per `BLOCK_N`), avoiding cuSOLVER batched small-matrix launch overhead.
- **Conditioning-Preserving One-Sided Hestenes Jacobi & Thin-QR Hybrid (`triton_hestenes.py`)**: Rotates $W = A^T$ directly without forming $G = A^T A$, preserving condition numbers up to $\kappa(A) \sim 10^6$ in `fp32` where Gram-matrix solvers square $\kappa$ and lose small singular values.

### 2. Differentiable Orthogonal & Spectral Modules (`geolip_svd_triton/ortho.py`)
- `OrthogonalLinear`: Strictly orthogonal linear layer via singularity-free `PolarFactorFunction`.
- `CayleyLinear`: Differentiable $SO(d)$ layer $Q = (I + A)^{-1}(I - A)$ with live autograd through skew-symmetric parameters (eval-only caching).
- `OPLoRALinear`: Double-sided top-$k$ SVD orthogonal-projection LoRA ($\Delta W = \frac{\alpha}{r} P_L B A P_R$, zero-born on `lora_B`, verifiable `subspace_leak() == 0`).
- `SpectralSVDBottleneck`: Differentiable SVAE-style spectral bottleneck supporting 3D `(B, V, D)` and 4D `(B, N_patches, V, D)` inputs.

### 3. SVD Text Optimizer Crucible (`geolip_svd_triton/optim/` & `text_bench/`)
- `SVDTextOptimizer` supports **7 comparable modes** on identical parameter partitions:
  1. `adamw` — pure AdamW baseline
  2. `muon_ns5` — canonical quintic Newton-Schulz (`NS_5`) orthogonalization
  3. `polar_svd` — exact polar factor $Q = U V^T$ via SVD
  4. `block_svd_polar` — column-block batched Triton thin-SVD Polar (`block_n ∈ {4, 8, 16, 32}`)
  5. `spectral_power` — fractional singular-value shaping $U \operatorname{diag}((S / s_{\max})^\gamma) V^T$
  6. `spectral_clip` — smooth spectral normalization $U \operatorname{diag}(S / \sqrt{S^2 + (\tau s_{\text{rms}})^2}) V^T$
  7. `subspace_svd` — top-$r$ deterministic subspace polar orthogonalization powered by narrow Triton SVD + damped orthogonal residual
- **Audited Optimizer & Baseline Hygiene Built-In**:
  - Output readouts (`lm_head`), token embeddings, 1D norms, biases, and gates automatically route to AdamW (preventing rank-1 readout collapse).
  - Clean RoPE + SwiGLU Transformer LM testbed with **QK-RMSNorm** and **strict FP32 attention logits**.
  - **Step-1 RMS update-norm parity calibration** (`parity.py`) to eliminate hidden effective-LR confounds across modes.
  - Telemetry tracks exact byte-level `val_bpb`, throughput (`tok/s`), `readout_spectral_norm`, `last_block_erank`, and `last_block_pc1_share`.

### 4. Drive-Free, Continual Task-Feeder Colab Notebooks (`notebooks/` & `tasks/`)
Designed so a single live Colab GPU stays alive across endless experiments without Google Drive mounts or runtime restarts:
- **Zero-implosion task queue (`task_runner.py`)**: Feed tasks inline (`INLINE_TASKS = [...]`), as a JSON string, or via repo-backed queues ([`tasks/kernel_lab_queue.json`](tasks/kernel_lab_queue.json), [`tasks/text_crucible_queue.json`](tasks/text_crucible_queue.json)). Every task runs in an isolated `try/except/finally` sandbox with `cleanup_gpu()`, so a failing gate or OOM records its error receipt and never crashes the notebook.
- **Live Hugging Face Hub sync (`hf_sync.py`)**: Automatically uploads receipts in 1 atomic commit per completed task/arm to `AbstractPhil/geolip-svd-triton-runs` (private dataset repo, using Colab Secret `HF_TOKEN` or env `HF_TOKEN`), mirrored to `<gpu_tier>/latest/` so results can be polled live with `python -m geolip_svd_triton.hf_sync poll`.
- [`notebooks/01_svd_triton_kernel_lab.ipynb`](notebooks/01_svd_triton_kernel_lab.ipynb): Live IEEE `fp32`/`fp64` parity gates (`N = 2..32`), throughput sweeps, conditioning stress test ($\kappa \in [10^1, 10^6]$), and Polar vs `NS_5` LM-shape benchmarks.
- [`notebooks/02_svd_text_optimizer_crucible.ipynb`](notebooks/02_svd_text_optimizer_crucible.ipynb): Local NVMe byte-level `memmap` cache (WikiText-103 / WikiText-2 / local file / synthetic), step-1 RMS parity table, and resumable multi-arm sweep with full VRAM teardown between arms.

| Colab GPU Tier | Architecture | VRAM | Auto LM Preset | Micro-Batch × Grad-Accum | Effective Batch | AMP |
|---|---|---|---|---|---|---|
| **G4 (RTX PRO 6000 Blackwell)** | `sm_120` | 96 GB | `small_45m` | `64 × 1` @ `seq=512` | `32,768 tok/step` | `bf16` |
| **A100-80GB** | `sm_80` | 80 GB | `small_45m` | `64 × 1` @ `seq=512` | `32,768 tok/step` | `bf16` |
| **A100-40GB** | `sm_80` | 40 GB | `small_45m` | `32 × 2` @ `seq=512` | `32,768 tok/step` | `bf16` |
| **L4 / RTX 4090** | `sm_89` | 24 GB | `small_45m` | `16 × 4` @ `seq=512` | `32,768 tok/step` | `bf16` |
| **T4** | `sm_75` | 16 GB | `nano_15m` | `8 × 8` @ `seq=512` | `32,768 tok/step` | `fp16` |

---

## Quick Start

```bash
git clone https://github.com/AbstractEyes/geolip-svd-triton.git
cd geolip-svd-triton
pip install -e . --no-deps
```

```python
import torch
from geolip_svd_triton import svd, polar, SVDTextOptimizer, detect_gpu_profile

print(detect_gpu_profile().summary())

A = torch.randn(512, 256, 8, device="cuda", dtype=torch.float32, requires_grad=True)
U, S, Vh = svd(A, method="auto", compute_dtype="fp32")
Q = polar(A, method="auto", compute_dtype="fp32")
(Q.sum() + S.sum()).backward()
```

### Run Tests

```bash
pytest -v
```

---

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
