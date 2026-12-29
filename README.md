# geolip-svd-triton (`v0.2.2`)

Fused Triton forward and analytic backward thin-SVD & Polar kernels (`N = 2..32`, `fp32` and `fp64`, zero `cuSOLVER`), Singular-Value Autoencoder (`SV-AE`) acceleration, **`1,399×`-faster Triton-initialized `OPLoRALinear`**, **Procrustes Whitening & Relational SVD Distillation** (`350.7×` pure top-$k$ SVD / `210.1×` crash-proof online loss / `10.4×` live training step), differentiable `OrthogonalConv2d` / `OrthogonalLinear` / `SpectralSVDBottleneck`, and the universal **`NorMuonNS8`** (+ opt-in **`Norm-Matched Triton-SAMuon-16`**) optimizer for Transformers, ViTs, DiTs, Diffusion UNets, ResNets, ConvNeXt, and LoRA.

- **Public Validation & Raw Telemetry Archive:** [`AbstractPowered/geolip-svd-triton-benchmarks`](https://huggingface.co/datasets/AbstractPowered/geolip-svd-triton-benchmarks) (33 raw `A100-SXM4-80GB` / `A100-40GB` JSON logs + runnable `verify_claims.py` + SHA-256 checksums)
- **Official Release Manifest:** [`AbstractPowered/manifests`](https://huggingface.co/datasets/AbstractPowered/manifests) (`releases/geolip-svd-triton-benchmarks/release.json`)
- **Full Benchmark Article:** [`docs/RELEASE_ARTICLE_v0.2.2.md`](docs/RELEASE_ARTICLE_v0.2.2.md)
- **Verification Gates:** `146 / 146` extreme-scale & exact-degenerate parity gates, `89 / 89` unit tests, `0` non-finite steps across all live GPU runs.

---

## Headline Benchmarks (`NVIDIA A100-SXM4-80GB`)

### 1. Procrustes Whitening & Relational SVD Distillation (`v0.2.2`)

#### A. Verified GPU Speedups (Offline Top-$k$ Fit, Online Loss F+B, Live Training Step, and `SV-AE` Gauge Distillation)

| Workload (`A100-SXM4-80GB`) | Baseline | **`geolip-svd-triton v0.2.2`** | **Speedup** | Stability / Quality |
|---|---:|---:|---:|---|
| **Offline Cross-Cov SVD** ($D=2048, N=4096, k=16/32$) | `638.80 ms` (`fp64` full SVD) | **`1.82 ms` / `3.01 ms`** | **`350.7×` / `212.0×`** | Exact top-$k$ cross-covariance subspace |
| **Offline Full Whitened Fit** ($D=2048, N=4096$) | `716.22 ms` | **`97.38 ms`** ($k=16$) | **`7.36×`** | Amdahl-bounded by two $2048^2$ `eigh` whiteners; **`228×`** better R@1 than random-$P$ (`57.10%` vs `0.25%`) |
| **Online Procrustes Loss F+B** ($D=1024, B=256$) | `525.52 ms` (legacy `fp64`) | **`2.50 ms`** (`WBlock-16` Diff) | **`210.1×`** | **100% finite** at $s_i = s_j$ (raw `fp32` SVD = `NaN`) |
| **Online `WR-SVD` Loss F+B** ($D=1024, B=256$) | `95.55 ms` (PyTorch SVD) | **`3.23 ms`** (`WR-SVD` Triton) | **`29.56×`** | Flat `3.15–3.23 ms` across $D = 128..1024$ |
| **Live CIFAR-10 Training Step** ($D=512, B=128$) | `162.36 ms` (`147.60 ms` loss) | **`15.69 ms`** (`1.96 ms` loss) | **`10.4×` step / `75×` loss** | Wins `2/2` seeds vs `InfoNCE` (`84.29% ± 0.02%` vs `84.05% ± 0.18%`), beats stop-grad (`83.86%`) |
| **`SV-AE` Orientation Loss F+B** ($B=512, V=64, D=4..32$) | `366.4–1,036.9 ms` | **`5.07–5.17 ms`** | **`70.9× → 201.2×`** | Exact **`0.0`** $\pm v$ sign-flip error; **`+0.350 dB`** PSNR (`-7.7%` MSE) vs naive `-0.385 dB` |

#### B. Shrinkage Fractional Whitening & Heterogeneous Consensus Findings (Strict Disjoint Out-of-Sample Evaluation)

- **Cross-architecture alignment rescue (`ResNet-18 → ViT-Small`, `512 → 384`, `20k` fit / `10k` held-out test):** Shrinkage $\lambda = 0.10$ rescued full whitening ($\alpha = 1.0$) from tail-noise collapse (**`22.75% → 38.30%` R@1**, `+15.55` pts, `3.91×` over unwhitened `9.80%`, null `0.05%`). On twin `ResNet-18`, shrunk full whitening hit **`99.90%` R@1 / `100.0%` R@5**.
- **Breaking the consensus rank ceiling (`ResNet-18 + ViT-Small + ConvNeXt` → `2.93M` student):** `build_relational_svd_spectrum_consensus` lifted 3-architecture target effective rank **`3.59×`** (`11.31 → 40.58`), hit exact isotropy (`self_cos = -0.0004`), exact zero frame drift (`frame_gap = -0.0002` vs running-mean GPA `+0.0962`), `99.75%` post-rotation R@1, and `#1` multi-teacher linear probe (`80.44%`). *(Honest caveat: all equal-weight 3-teacher averages trailed the best single teacher `ResNet-18` `86.41%` because `ViT-Small` `68.80%` and `ConvNeXt` `68.14%` were ~20 points weaker than `ResNet-18` `88.17%`.)*

---

### 2. Standard & Geometric Architecture Benchmarks (`CIFAR-10` & Shape Sweep)

#### A. Vision, Conv, and Diffusion Convergence (`CIFAR-10`, Matched Budgets, `0` Non-Finite Steps)

| Model & Task | `AdamW` | Canonical `Muon NS_5` | **`NorMuonNS8`** | **`NorMuonNS8` + `Triton-SAMuon-16`** | Key Gain |
|---|---|---|---|---|---|
| **`ResNet-18`** (`11.2M`, `19` `Conv2d` layers, `1,200`s) | `80.20%` (`erank 7.47`) | — | **`88.75%`** (`erank 15.72`) | **`89.23%`** (`erank 17.06`) | **`+9.03%` acc**, **`2.26×` fewer steps**, `2.28×` rank |
| **`ViT-Small`** (`14.2M`, Patch-4 8L, `1,200`s) | `60.90%` (`36.2 ms`) | `65.60%` (`40.3 ms`) | **`69.87%`** (`43.9 ms`) | **`71.98%`** (`52.1 ms`) | **`+11.08%` acc**, **`1.50×` faster wall-clock** vs `AdamW` |
| **`Diffusion UNet2D`** (`6.94M`, Conv+Attn, `1,000`s) | `27.765 dB` (`0.02834`) | — | **`27.932 dB`** (`0.02727`) | **`27.952 dB`** (`0.02715`) | **`+0.187 dB` (`-4.21%` MSE)**, **`1.63×` fewer steps** |

#### B. `OPLoRALinear` — `1,399×` Faster Init, `260×` Less Forgetting, Half the New-Task Error

| Benchmark (`A100-80GB`) | Standard LoRA + `AdamW` | Exact SVD `OPLoRA` + `AdamW` | **Triton `fast_init` `OPLoRA` + `AdamW`** | **Triton `fast_init` + `polar_a` `OPLoRA` + `NorMuonNS8`** |
|---|---:|---:|---:|---:|
| **`d = 4096, top_k = 16` Init** *(8B LLM shape)* | — | `3,581.2 ms` / layer | **`2.56 ms` (`1,399×` faster)** | **`2.56 ms`** (`0.99999` overlap, `0.0` birth) |
| **`d = 4096, top_k = 32` Init** | — | `3,685.1 ms` / layer | **`4.71 ms` (`782×` faster)** | **`4.71 ms`** (`0.99998` overlap, `0.0` leak) |
| **`d = 4096` Runtime F+B** | `1.193 ms` | `1.282 ms` (`+7.5%`) | `1.282 ms` (`+7.5%`) | `2.107 ms` (**`1.30×`** faster than PyTorch SVD polar) |
| **4-Layer `d = 1024` Continual Task B MSE** | `0.017835` | `0.009484` (`-46.8%`) | `0.009941` (`-44.3%`) | **`0.008995` (`-49.6%` — half the error)** |
| **4-Layer `d = 1024` Task A Forgetting (RMS)** | `0.144820` (`2.08%`) | `0.000476` (`0.007%`) | `0.000555` (`0.008%`) | **`0.000556` (`260×` less forgetting)** |
| **Max Protected Subspace Leak** | `3.224%` | **`0.0`** | **`0.0`** | **`0.0`** |

#### C. Differentiable Geometric & Orthogonal Layers (Triton F+B vs PyTorch `torch.linalg.svd`)

| Module / Shape | Triton F+B | PyTorch SVD F+B | **Speedup** | Orth / Parity Err |
|---|---:|---:|---:|---:|
| **`SpectralSVDBottleneck`** (`B=512, V=128, D=4..32`) | **`1.58–1.64 ms`** | `179.5–551.1 ms` | **`110.7× → 336.4×`** | `3.6e-4..7.2e-4` |
| **`BatchedProcrustes`** (`B=512, M=128, N=4..32`) | **`0.69–1.01 ms`** | `1.02–1.79 ms` | **`1.45×–1.97×`** | `9.0e-6..3.4e-5` (`N>=8`) |
| **`OrthogonalConv2d`** (`K <= 32`: `1×1` & grouped `3×3`) | **`1.09–1.24 ms`** | `1.57–1.99 ms` | **`1.28×–1.61×`** | `8.3e-5..1.38e-4` |
| **`OrthogonalLinear`** (`256×8` .. `512×32`) | **`0.99–1.30 ms`** | `1.37–1.93 ms` | **`1.17×–1.64×`** | `5.1e-5..1.06e-4` |

---

### 3. Flagship `321.8M` & `154.7M` Text LM Scaling (`WikiText-103`, `131.1M` Tokens, `4,000` Steps)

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

- **Cross-scale result:** `154.7M` `NorMuonNS8` (`1.20281`, `5.93 GB` VRAM) beats both `321.8M` `AdamW` (`1.26234`, `-0.05953 bpb`, `-5.83 GB` VRAM) and `321.8M` Canonical `Muon` (`1.20584`, `-0.00303 bpb`, `-4.77 GB` VRAM) on identical tokens.
- **Exact `β2 × Triton-SAMuon-16` recipe:** Plain `NorMuonNS8` (`samuon=False`) is the `#1` lowest-loss choice (`β2=0.95` under `~200M`, `β2=0.99` at `≥ 300M`). Pair `samuon=True` strictly with **`normuon_beta2=0.95`** (stacking it on `β2=0.99` over-damps the cosine tail by `+0.00261 bpb`).

---

### 4. Fused Triton Thin-SVD Forward + Backward (`SV-AE` & `Grandmaster v30`, CUDAGraph, Zero `cuSOLVER`)

Measured on `NVIDIA A100-SXM4-80GB` and independently replicated on a fresh A100-80GB card (`146 / 146` extreme-scale & exact-degenerate parity gates passing):

| Workload (`B × V × D`) | `fp64` CG (Wave53 / Fresh Cert) | `fp64` Speedup vs PyTorch | `fp32` CG (Wave53 / Fresh Cert) | `fp32` Speedup vs PyTorch | Quality / Parity |
|---|---:|---:|---:|---:|---|
| `Freckles_D4` (`2048 × 48 × 4`) | **`90.7 µs`** / `91.3 µs` | **`9,637×`** / `9,560×` | **`58.5 µs`** / **`58.4 µs`** | **`12,221×`** / `12,217×` | Exact (`146/146` PASS) |
| `Depth8_D8` (`512 × 256 × 8`) | **`192.3 µs`** / `193.1 µs` | **`1,743×`** / `1,729×` | **`96.4 µs`** / `97.2 µs` | **`2,729×`** / `2,691×` | Exact (`146/146` PASS) |
| `Fresnel_small_D16` (`512 × 256 × 16`) | `286.8 µs` / **`286.1 µs`** | **`1,710×`** / `1,697×` | `172.7 µs` / **`170.6 µs`** | `2,108×` / **`2,134×`** | Exact (`146/146` PASS) |
| `Fresnel_base_D16` (`2048 × 256 × 16`) | **`983.3 µs`** / `985.2 µs` | **`1,983×`** / `1,976×` | **`456.3 µs`** / `456.6 µs` | **`3,181×`** / `3,169×` | Exact (`146/146` PASS) |
| `CV_cliff_D24` (`512 × 256 × 24`) | `1.092 ms` / **`1.082 ms`** | `567×` / **`575×`** | **`513.8 µs`** / `517.4 µs` | **`862×`** / `856×` | Exact (`146/146` PASS) |
| `Depth32_D32` (`512 × 256 × 32`) | `1.235 ms` / **`1.222 ms`** | `599×` / **`602×`** | `563.3 µs` / **`562.5 µs`** | **`935×`** / `933×` | Exact (`146/146` PASS) |
| **`Grandmaster v30`** (`32 img × 64 patch` F+B) | **`7.26 ms`** / `7.27 ms` | **`257.4×`** / `257.2×` | `7.05 ms` / **`7.04 ms`** | `264.8×` / **`265.5×`** | **`ΔPSNR = 0.00000 dB`** (`29.325 dB`, `SSIM 0.8876`) |

---

## Quick Start & Ecosystem Wiring

### Install
```bash
pip install git+https://github.com/AbstractEyes/geolip-svd-triton.git@v0.2.2
```

Or install as an optional accelerator across the GeoLIP / GeoFractal ecosystem:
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

### 2. Crash-Proof Procrustes Whitening & Relational SVD Distillation
```python
from geolip_svd_triton import (
    OnlineWhitenedBlockProcrustesLoss,
    OrientationTensorRelationalLoss,
    WhitenedRelationalSVDLoss,
    build_relational_svd_spectrum_consensus,
    fit_whitened_procrustes,
    infonce_distill_loss,
)

# 1. Offline shrinkage-whitened Procrustes alignment (fast Triton top-k or exact fp64)
alignment = fit_whitened_procrustes(X_src_fit, Y_tgt_fit, alpha=1.0, lam=0.10, fast_topk=True, top_k=32)

# 2. Online differentiable Procrustes loss (singularity-free in fp32, 75x faster than fp64 SVD)
wblock_loss = OnlineWhitenedBlockProcrustesLoss(dim=512, block_size=16, alpha=0.5, lam=0.05).cuda()
wr_svd_loss = WhitenedRelationalSVDLoss(dim=512, alpha=0.5, lam=0.05, top_k=16).cuda()
loss = infonce_distill_loss(z_student, z_teacher) + 0.1 * wblock_loss(z_student, z_teacher)

# 3. Spectrum-preserving multi-teacher consensus (pinned reference frame, zero frame drift)
consensus = build_relational_svd_spectrum_consensus(teacher_feats_fit, ref_idx=0, alpha=0.5, lam=0.05)

# 4. Exact +/-v gauge-invariant SV-AE distillation (71x-201x faster at B=512)
svae_loss = OrientationTensorRelationalLoss(latent_dim=16).cuda()
```

### 3. Fast Zero-Forgetting `OPLoRALinear` (`1,399×` Faster Init at `d = 4096`)
```python
from geolip_svd_triton import NorMuonNS8, OPLoRALinear

adapter = OPLoRALinear(base_linear, rank=16, top_k=32, fast_init=True, polar_a=True)
opt = NorMuonNS8.from_model(adapter, lr=6e-3, adamw_lr=2e-3, matrix_wd=0.0, readout_wd=0.0)
```

### 4. Drop-In Differentiable Thin-SVD, Polar & `OrthogonalConv2d` (`N = 2..32`, `fp32` / `fp64`)
```python
import torch
from geolip_svd_triton import OrthogonalConv2d, polar, svd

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

## License & Citation

Apache License 2.0 — see [`LICENSE`](LICENSE) and [`CITATION.cff`](CITATION.cff).
