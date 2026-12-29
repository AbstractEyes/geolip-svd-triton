# geolip-svd-triton (`v0.2.1`)

Fused Triton forward and analytic backward thin-SVD & Polar kernels (`N = 2..32`, `fp32` and `fp64`, zero `cuSOLVER`), Singular-Value Autoencoder (`SV-AE`) acceleration, **`1,399×`-faster Triton-initialized `OPLoRALinear`**, differentiable `OrthogonalConv2d` / `OrthogonalLinear` / `SpectralSVDBottleneck`, and the universal **`NorMuonNS8`** (+ opt-in **`Norm-Matched Triton-SAMuon-16`**) optimizer for Transformers, ViTs, DiTs, Diffusion UNets, ResNets, ConvNeXt, and LoRA.

Parity-certified (`146 / 146` extreme-scale & exact-degenerate gates, `85 / 85` unit tests) and benchmarked directly on `NVIDIA A100-SXM4-80GB` and `A100-40GB` GPUs.

---

## Headline Benchmarks (`NVIDIA A100-SXM4-80GB`)

### 1. Standard & Geometric Architecture Benchmarks (Live GPU Speed, Parity & Training)

#### A. Vision, Conv, and Diffusion Convergence (`CIFAR-10`, Matched Budgets, `0` Non-Finite Steps)

| Model & Task | `AdamW` | Canonical `Muon NS_5` | **`NorMuonNS8`** | **`NorMuonNS8` + `Triton-SAMuon-16`** | Key Gain |
|---|---|---|---|---|---|
| **`ResNet-18`** (`11.2M`, `19` `Conv2d` layers, `1,200`s) | `80.20%` (`erank 7.47`) | — | **`88.75%`** (`erank 15.72`) | **`89.23%`** (`erank 17.06`) | **`+9.03%` acc**, **`2.26×` fewer steps**, `2.28×` rank |
| **`ViT-Small`** (`14.2M`, Patch-4 8L, `1,200`s) | `60.90%` (`36.2 ms`) | `65.60%` (`40.3 ms`) | **`69.87%`** (`43.9 ms`) | **`71.98%`** (`52.1 ms`) | **`+11.08%` acc**, **`1.50×` faster wall-clock** vs `AdamW` |
| **`Diffusion UNet2D`** (`6.94M`, Conv+Attn, `1,000`s) | `27.765 dB` (`0.02834`) | — | **`27.932 dB`** (`0.02727`) | **`27.952 dB`** (`0.02715`) | **`+0.187 dB` (`-4.21%` MSE)**, **`1.63×` fewer steps** |

#### B. `OPLoRALinear` — `1,399×` Faster Init, `260×` Less Forgetting, Half the New-Task Error

| Benchmark (`A100-80GB`) | Standard LoRA + `AdamW` | Exact SVD `OPLoRA` + `AdamW` | **Triton `fast_init` `OPLoRA` + `AdamW`** | **Triton `fast_init` + `polar_a` `OPLoRA` + `NorMuonNS8`** |
|---|---:|---:|---:|---:|
| **`d = 4096, top_k = 16` Init** *(8B LLM shape)* | — | `3,581.2 ms` / layer | **`2.56 ms` (`1,399×` faster!)** | **`2.56 ms`** (`0.99999` overlap, `0.0` birth) |
| **`d = 4096, top_k = 32` Init** | — | `3,685.1 ms` / layer | **`4.71 ms` (`782×` faster!)** | **`4.71 ms`** (`0.99998` overlap, `0.0` leak) |
| **`d = 4096` Runtime F+B** | `1.193 ms` | `1.282 ms` (`+7.5%`) | `1.282 ms` (`+7.5%`) | `2.107 ms` (**`1.30×`** faster than PyTorch SVD polar) |
| **4-Layer `d = 1024` Continual Task B MSE** | `0.017835` | `0.009484` (`-46.8%`) | `0.009941` (`-44.3%`) | **`0.008995` (`-49.6%` — HALF the error!)** |
| **4-Layer `d = 1024` Task A Forgetting (RMS)** | `0.144820` (`2.08%`) | `0.000476` (`0.007%`) | `0.000555` (`0.008%`) | **`0.000556` (`260×` less forgetting!)** |
| **Max Protected Subspace Leak** | `3.224%` | **`0.0`** | **`0.0`** | **`0.0`** |

#### C. Differentiable Geometric & Orthogonal Layers (Triton F+B vs PyTorch `torch.linalg.svd`)

| Module / Shape | Triton F+B | PyTorch SVD F+B | **Speedup** | Orth / Parity Err |
|---|---:|---:|---:|---:|
| **`SpectralSVDBottleneck`** (`B=512, V=128, D=4..32`) | **`1.58–1.64 ms`** | `179.5–551.1 ms` | **`110.7× → 336.4×`** | `3.6e-4..7.2e-4` |
| **`BatchedProcrustes`** (`B=512, M=128, N=4..32`) | **`0.69–1.01 ms`** | `1.02–1.79 ms` | **`1.45×–1.97×`** | `9.0e-6..3.4e-5` (`N>=8`) |
| **`OrthogonalConv2d`** (`K <= 32`: `1×1` & grouped `3×3`) | **`1.09–1.24 ms`** | `1.57–1.99 ms` | **`1.28×–1.61×`** | `8.3e-5..1.38e-4` |
| **`OrthogonalLinear`** (`256×8` .. `512×32`) | **`0.99–1.30 ms`** | `1.37–1.93 ms` | **`1.17×–1.64×`** | `5.1e-5..1.06e-4` |

---

### 2. Flagship `321.8M` & `154.7M` Text LM Scaling (`WikiText-103`, `131.1M` Tokens, `4,000` Steps)

| Model & Budget | Optimizer | `val_bpb` | `Δ vs AdamW` | Tok / Wall vs `AdamW` | `erank` | `step_ms` | Peak VRAM |
|---|---|---:|---:|---|---:|---:|---:|
| **`321.8M` × `131.1M` tok** | **`NorMuonNS8` (`wd=0.08, β2=0.99`)** | **`1.18495`** | **`-0.07739`** | **`1.60×` / `1.47×`** | `210.4` | `1,152 ms` | `10.71 GB` |
| **`321.8M` × `131.1M` tok** | **`Triton-SAMuon-16` + `NorMuonNS8` (`β2=0.95`)** | **`1.18680`** | **`-0.07554`** | **`1.63×` / `1.48×`** | **`225.1`** | `1,166 ms` | **`10.56 GB`** |
| **`321.8M` × `131.1M` tok** | `Triton-SAMuon-16` + `NorMuonNS8` (`β2=0.99`) | `1.18756` | `-0.07478` | `1.61×` / `1.47×` | **`225.9`** | `1,167 ms` | `10.57 GB` |
| **`321.8M` × `131.1M` tok** | `NorMuonNS8` (`wd=0.08, β2=0.95`) | `1.18927` | `-0.07307` | `1.60×` / `1.48×` | `211.2` | `1,144 ms` | `10.57 GB` |
| **`321.8M` × `131.1M` tok** | Canonical `Muon` (`NS_5, wd=0.01`) | `1.20584` | `-0.05651` | `1.53×` / `1.45×` | `185.9` | `1,119 ms` | `10.70 GB` |
| **`321.8M` × `131.1M` tok** | Canonical `AdamW` (`lr=0.0006, wd=0.10`) | `1.26234` | `0.00000` | `1.00×` / `1.00×` | `147.4` | `1,062 ms` | `11.76 GB` |
| **`154.7M` × `131.1M` tok** | **`NorMuonNS8` (`wd=0.08, β2=0.95`)** *(2-seed: `1.20502`)* | **`1.20281`** | **`-0.07118`** | **`1.55×` / `1.50×`** | `171.6` | `665 ms` | **`5.93 GB`** |
| **`154.7M` × `131.1M` tok** | Canonical `AdamW` (`lr=0.0006, wd=0.10`) | `1.27399` | `0.00000` | `1.00×` / `1.00×` | `121.3` | `643 ms` | `6.55 GB` |

- **Cross-scale punchline:** Our **`154.7M`** model with `NorMuonNS8` (`1.20281`, `5.93 GB` VRAM) beats both **`321.8M` `AdamW` (`1.26234`, `-0.05953 bpb`, `-5.83 GB` VRAM)** and **`321.8M` Canonical `Muon` (`1.20584`, `-0.00303 bpb`, `-4.77 GB` VRAM)** on identical `131.1M` tokens.
- **Exact `β2 × Triton-SAMuon-16` recipe:** Plain `NorMuonNS8` (`samuon=False`) is the `#1` lowest-loss choice (`β2=0.95` under `~200M`, `β2=0.99` at `≥ 300M`). Whenever you opt into `samuon=True` (for maximum feature rank `erank 225+` or vision/diffusion gains), pair it with **`normuon_beta2=0.95`** (not `0.99`, where slow variance EMA + singular damping over-damps the cosine tail by `+0.00261 bpb`).

---

### 3. Fused Triton Thin-SVD Forward + Backward (`SV-AE` & `Grandmaster v30`, CUDAGraph, Zero `cuSOLVER`)

| Workload (`B × V × D`) | Best `fp64` CG | `fp64` Speedup vs PyTorch | Best `fp32` CG | `fp32` Speedup vs PyTorch | Quality / Parity |
|---|---:|---:|---:|---:|---|
| `Freckles_D4` (`2048 × 48 × 4`) | **`90.7 µs`** | **`9,637×`** | **`58.2 µs`** | **`12,277×`** | Exact (`146/146` PASS) |
| `Depth8_D8` (`512 × 256 × 8`) | **`191.9 µs`** | **`1,743×`** | **`96.4 µs`** | **`2,729×`** | Exact (`146/146` PASS) |
| `Fresnel_small_D16` (`512 × 256 × 16`) | **`285.6 µs`** | **`1,714×`** | **`169.9 µs`** | **`2,146×`** | Exact (`146/146` PASS) |
| `Fresnel_base_D16` (`2048 × 256 × 16`) | **`983.2 µs`** | **`1,983×`** | **`455.9 µs`** | **`3,181×`** | Exact (`146/146` PASS) |
| `CV_cliff_D24` (`512 × 256 × 24`) | **`1.0815 ms`** | **`575×`** | **`513.8 µs`** | **`862×`** | Exact (`146/146` PASS) |
| `Depth32_D32` (`512 × 256 × 32`) | **`1.2200 ms`** | **`602×`** | **`562.5 µs`** | **`935×`** | Exact (`146/146` PASS) |
| **`Grandmaster v30`** (`32 img × 64 patch` full F+B) | **`7.26 ms`** (`2.53 ms` fwd) | **`257.8×`** | **`7.04 ms`** (`2.52 ms` fwd) | **`265.6×`** | **`ΔPSNR = 0.00000 dB`** (`29.32 dB`, `SSIM 0.8876`) |

See the complete public benchmark write-up (including honest failure cases and per-architecture guidance) in [`docs/RELEASE_ARTICLE_v0.2.1.md`](docs/RELEASE_ARTICLE_v0.2.1.md).

---

## Quick Start & Ecosystem Wiring

### Install
```bash
pip install git+https://github.com/AbstractEyes/geolip-svd-triton.git@v0.2.1
```

Or install directly as an optional accelerator across the GeoLIP / GeoFractal ecosystem:
```bash
pip install "geolip-svae[triton-svd]"    # Auto-accelerates PatchSVAE / Grandmaster (D=2..32 F+B)
pip install "geolip-core[triton-svd]"    # Auto-accelerates geolip_core.linalg.batched_svd & batched_procrustes
pip install "geofractal[triton-svd]"     # Enables build_core_imprint3d_normuon_optimizer for UnifiedFlowDiT
```

### 1. Drop-In `NorMuonNS8` for Transformers, ViTs, ResNets, ConvNeXt, & Diffusion UNets
```python
from geolip_svd_triton import NorMuonNS8

# Auto-routes interior 2D weights & dense Conv1d/2d/3d kernels -> NorMuon NS_8
# Protects RGB stems, depthwise convs, LayerScale gamma, embeddings, norms, heads, and lora_B -> AdamW
opt = NorMuonNS8.from_model(model, lr=3e-3, adamw_lr=6e-4, matrix_wd=0.08)

# Wide >= 300M language models (lowest validation loss):
opt_300m = NorMuonNS8.from_model(model, lr=3e-3, adamw_lr=6e-4, matrix_wd=0.08, normuon_beta2=0.99)

# Vision / Diffusion / Maximum Feature Rank (erank 225+): pair samuon=True with normuon_beta2=0.95
opt_vis = NorMuonNS8.from_model(
    model, lr=5e-3, adamw_lr=1e-3, matrix_wd=0.05, normuon_beta2=0.95, samuon=True
)
```

### 2. Fast Zero-Forgetting `OPLoRALinear` (`1,399×` Faster Init at `d = 4096`)
```python
import torch.nn as nn
from geolip_svd_triton import NorMuonNS8, OPLoRALinear

adapter = OPLoRALinear(
    base_linear,
    rank=16,
    top_k=32,
    fast_init=True,   # Triton randomized top-k SVD (~2.6-4.7 ms vs ~3.6 s exact SVD at d=4096)
    polar_a=True,     # Singularity-free Triton polar orthogonalization on projected lora_A
)
# Routes lora_A -> NorMuon NS_8 (wd=0.0) and zero-born lora_B -> AdamW (wd=0.0)
opt = NorMuonNS8.from_model(adapter, lr=6e-3, adamw_lr=2e-3, matrix_wd=0.0, readout_wd=0.0)
```

### 3. Drop-In Differentiable Thin-SVD, Polar & `OrthogonalConv2d` (`N = 2..32`, `fp32` / `fp64`)
```python
import torch
from geolip_svd_triton import OrthogonalConv2d, batched_procrustes, polar, svd

A = torch.randn(512, 256, 16, device="cuda", dtype=torch.float32, requires_grad=True)
U, S, Vh = svd(A, method="auto", compute_dtype="fp64")  # Fused Triton forward + analytic backward
Q = polar(A, method="auto", compute_dtype="fp32")       # Singularity-free backward even at s_i == s_j
conv = OrthogonalConv2d(256, 32, kernel_size=1).cuda()  # Exact polar 1x1 / grouped conv (1.28x-1.61x faster)
```

### Run Unit Tests
```bash
pytest -q
```

---

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
