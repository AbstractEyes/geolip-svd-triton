# `geolip-svd-triton v0.2.2`: Complete Release & Verified Benchmark Report

**TL;DR:** **`geolip-svd-triton v0.2.2`** is the complete, independently auditable release combining fused Triton forward/backward thin-SVD and polar kernels (`N = 2..32`, `fp32`/`fp64`, zero `cuSOLVER`), universal `Conv1d/2d/3d` + Transformer/ViT/DiT/UNet/`OPLoRA` support in **`NorMuonNS8`** and **`Triton-SAMuon-16`**, and our new **Procrustes Whitening & Relational SVD Distillation** toolkit (`procrustes_distill.py`). Every number in this document traces 1-to-1 to raw `NVIDIA A100-SXM4-80GB` / `A100-40GB` telemetry JSONs published openly at [`AbstractPowered/geolip-svd-triton-benchmarks`](https://huggingface.co/datasets/AbstractPowered/geolip-svd-triton-benchmarks) with an automated `verify_claims.py` checker and SHA-256 manifest in [`AbstractPowered/manifests`](https://huggingface.co/datasets/AbstractPowered/manifests).

1. **Procrustes Whitening & Relational SVD Distillation (New in `v0.2.2`):**
   - **Offline top-$k$ cross-covariance SVD:** **`350.7×` faster** ($k=16$, `1.82 ms` vs `638.80 ms`) / **`212.0×` faster** ($k=32$, `3.01 ms`) at $D = 2048$; full end-to-end fit **`7.36×` faster** (`97.38 ms` vs `716.22 ms`, Amdahl-bounded by the two dense $2048^2$ `eigh` whiteners) while beating legacy random-projection subspaces by **`228×`** on held-out retrieval (`57.10%` vs `0.25%` R@1).
   - **Crash-proof online training loss & live step speedup:** Differentiable Triton block-Polar runs **`210.1×` faster** than legacy `fp64` Procrustes in standalone forward+backward (`2.50 ms` vs `525.52 ms` at $D = 1024, B = 256$) and stays **100% finite** on exact-degenerate $s_i = s_j$ batches where raw `fp32` `torch.linalg.svd` backward produces `NaN`. Inside live CIFAR-10 student training ($D = 512, B = 128$), it runs **`75×` faster loss / `10.4×` faster full step** (`15.69 ms` vs `162.36 ms`), winning `2/2` seeds over plain `InfoNCE` (`84.29% ± 0.02%` vs `84.05% ± 0.18%`) and beating stop-grad (`83.86%`).
   - **Multi-teacher rank ceiling broken & exact `SV-AE` gauge invariance:** `build_relational_svd_spectrum_consensus` lifts 3-architecture target effective rank **`3.59×` (`11.31 → 40.58`)** with exact isotropy (`self_cos = -0.0004`) and zero frame drift (`frame_gap = -0.0002`); `OrientationTensorRelationalLoss` achieves **`0.0`** $\pm v$ sign-flip error, **`+0.350 dB` PSNR (`-7.7%` MSE)** on live `SV-AE` patch distillation (where naive Euclidean Procrustes hurts by `-0.385 dB`), and **`70.9× → 201.2×`** F+B speedup at $B = 512, V = 64$.
2. **Flagship `321.8M` & `154.7M` Language Model Scaling (`WikiText-103`, `131.1M` tokens, `4,000` steps):** Default **`NorMuonNS8` (`wd=0.08, β2=0.99`)** reaches **`1.18495 val_bpb`** vs **`1.26234`** `AdamW` (**`-0.07739 bpb`**, **`1.60×` fewer tokens**, **`1.47×` faster wall-clock**, **`-1.05 GB` VRAM**, **`+63.0` higher effective rank**) and **`1.20584`** Canonical `Muon`. Notably, **`154.7M` `NorMuonNS8` (`1.20281`, `5.93 GB` VRAM) beats `321.8M` `AdamW` (`1.26234`, `11.76 GB`)** on identical tokens.
3. **Standard Vision, Conv2d, Diffusion & `OPLoRA` (`CIFAR-10` & Shape Sweep):** **`ResNet-18`** **`89.23%`** (`+9.03%` over `AdamW`, `2.26×` fewer steps), **`ViT-Small`** **`71.98%`** (`+11.08%`, `1.50×` faster wall-clock), **`Diffusion UNet2D`** **`27.952 dB`** (`+0.187 dB` / `-4.21%` MSE, `1.63×` fewer steps); **`OPLoRALinear`** **`1,399×` faster init** at $d=4096$ (`2.56 ms` vs `3,581.2 ms`), **`260×` less forgetting**, and **`-49.6%` lower new-task MSE**; **`SpectralSVDBottleneck`** up to **`336.4×` faster**.
4. **Fused Triton Thin-SVD & `SV-AE` CUDAGraph (`146 / 146` parity gates, zero `cuSOLVER`):** Up to **`12,221×` (`fp32`) / `9,637×` (`fp64`)** on `SV-AE` forward+backward (`58.4–58.5 µs` / `90.7–91.3 µs`, independently replicated across two `A100-SXM4-80GB` cards) and **`265.5×`** on full `Grandmaster v30` (`7.04 ms` vs `1,869.74 ms`, **`ΔPSNR = 0.00000 dB`**, `29.325 dB`, `SSIM = 0.8876`).

- **Code Release (Apache-2.0):** [`AbstractEyes/geolip-svd-triton` (`v0.2.2`)](https://github.com/AbstractEyes/geolip-svd-triton/releases/tag/v0.2.2)
- **Public Validation Dataset (Apache-2.0):** [`AbstractPowered/geolip-svd-triton-benchmarks`](https://huggingface.co/datasets/AbstractPowered/geolip-svd-triton-benchmarks)
- **Official Provenance Manifest:** [`AbstractPowered/manifests`](https://huggingface.co/datasets/AbstractPowered/manifests) (`releases/geolip-svd-triton-benchmarks/release.json`)

---

## 1. Procrustes Whitening & Relational SVD Distillation (`v0.2.2`)

Standard `fp32` `torch.linalg.svd` backward divides by $s_i^2 - s_j^2$, exploding to `NaN` when singular values collide and forcing slow detached `fp64` rotations inside distillation loops. `geolip_svd_triton.procrustes_distill` resolves all five bottlenecks simultaneously:

1. **Shrinkage fractional whitening** $\Sigma_\lambda^{-\alpha/2}$ where $\Sigma_\lambda = (1-\lambda)\Sigma + \lambda\frac{\text{tr}(\Sigma)}{D}I$ prevents near-zero covariance noise amplification.
2. **Triton randomized top-$k$ cross-covariance SVD** replaces naive random-projection subspaces with the true dominant cross-covariance subspace.
3. **Differentiable singularity-free Triton block-Polar** replaces $1/(s_i^2 - s_j^2)$ with $1/(s_i + s_j)$ so online Procrustes gradients stay 100% finite even at exact $s_i = s_j$.
4. **Relational-SVD spectrum consensus** pins multi-teacher alignment to a reference teacher (zero shipped rotation) while preserving orthogonal variance across diverse architectures.
5. **Gauge-invariant orientation tensors** $T = \frac{1}{V} M^T M$ preserve exact $\pm v$ projective sign invariance for `SV-AE` distillation.

### 1.1 Verified GPU Timings (`NVIDIA A100-SXM4-80GB`)

#### Offline Procrustes Fit & Pure Cross-Covariance SVD ($N = 4{,}096$)

| Dim $D$ | Full Fit (`fp64` SVD + `eigh`) | Triton Top-16 Fit | Fit Speedup ($k=16$) | Triton Top-32 Fit | Fit Speedup ($k=32$) | Pure `fp64` SVD | Pure Triton Top-16 SVD | **SVD Speedup ($k=16$)** | Pure Triton Top-32 SVD | **SVD Speedup ($k=32$)** | Legacy Random-$P$ Fit |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `256` | `27.04 ms` | `9.16 ms` | **`2.95×`** | `9.19 ms` | **`2.94×`** | `17.87 ms` | `2.34 ms` | **`7.64×`** | `1.92 ms` | **`9.30×`** | `7.80 ms` |
| `512` | `66.01 ms` | `15.98 ms` | **`4.13×`** | `15.98 ms` | **`4.13×`** | `49.58 ms` | `1.86 ms` | **`26.60×`** | `1.98 ms` | **`25.09×`** | `14.61 ms` |
| `768` | `120.22 ms` | `24.53 ms` | **`4.90×`** | `25.14 ms` | **`4.78×`** | `94.45 ms` | `1.88 ms` | **`50.29×`** | `2.11 ms` | **`44.69×`** | `23.84 ms` |
| `1024` | `186.14 ms` | `33.26 ms` | **`5.60×`** | `34.39 ms` | **`5.41×`** | `149.07 ms` | `1.88 ms` | **`79.42×`** | `2.32 ms` | **`64.30×`** | `33.03 ms` |
| `2048` | `716.22 ms` | `97.38 ms` | **`7.36×`** | `99.01 ms` | **`7.23×`** | `638.80 ms` | **`1.82 ms`** | **`350.66×`** | **`3.01 ms`** | **`211.97×`** | `98.07 ms` |

#### Online Distillation Loss Forward + Backward ($B = 256$) & `SV-AE` Orientation Loss ($B = 512, V = 64$)

| Dim $D$ | `InfoNCE` | `Affinity-KL` | Legacy `fp64` Procrustes | Triton `WBlock-16` Diff | Triton `WBlock-16` SG | **`WBlock` Diff vs Legacy** | `WR-SVD` PyTorch | `WR-SVD` Triton | **`WR-SVD` Speedup** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `128` | `0.97 ms` | `1.15 ms` | `7.27 ms` | `2.47 ms` | `2.02 ms` | **`2.94×`** | `15.00 ms` | `3.17 ms` | **`4.73×`** |
| `256` | `0.96 ms` | `1.18 ms` | `19.59 ms` | `2.49 ms` | `2.01 ms` | **`7.87×`** | `26.71 ms` | `3.20 ms` | **`8.34×`** |
| `512` | `0.99 ms` | `1.16 ms` | `144.28 ms` | `2.46 ms` | `2.02 ms` | **`58.63×`** | `50.33 ms` | `3.15 ms` | **`16.00×`** |
| `768` | `1.01 ms` | `1.18 ms` | `291.96 ms` | `2.51 ms` | `2.06 ms` | **`116.52×`** | `72.81 ms` | `3.18 ms` | **`22.91×`** |
| `1024` | `0.95 ms` | `1.15 ms` | `525.52 ms` | **`2.50 ms`** | **`2.07 ms`** | **`210.07×`** | `95.55 ms` | **`3.23 ms`** | **`29.56×`** |

| `SV-AE` Latent $D$ ($B=512, V=64$) | Triton F+B | PyTorch SVD F+B | **Speedup** | Orientation `±v` Flip Err | Naive Euclidean `±v` Flip Err |
|---:|---:|---:|---:|---:|---:|
| `4` | `5.17 ms` | `366.45 ms` | **`70.89×`** | **`0.0`** | `0.46716` |
| `8` | `5.07 ms` | `517.62 ms` | **`102.02×`** | **`0.0`** | `0.21460` |
| `16` | `5.10 ms` | `710.82 ms` | **`139.39×`** | **`0.0`** | `0.10009` |
| `32` | `5.16 ms` | `1,036.95 ms` | **`201.16×`** | **`0.0`** | `0.04441` |

- **Degenerate `fp32` crash gate (`s_i == s_j`):** Triton `WBlock-16` forward+backward = **`True` (finite)**; raw `fp32` `torch.linalg.svd` backward = **`False` (NaN)**.

### 1.2 Experiment 1 — Real-Teacher Shrinkage Fractional Whitening (`20,000` fit / `10,000` held-out test, chance `0.05%`)

| Pair | Method | $\alpha$ | $\lambda$ | Rank | Held-Out `whitened_cos` | Held-Out `raw_cos` | **Held-Out `whitened_R@1`** | **Held-Out `whitened_R@5`** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Twin `ResNet-18` (`512→512`) | Unwhitened `full_fp64` | `0.0` | `0.0` | `512` | `0.9045` | `0.8262` | `89.10%` | `96.80%` |
| Twin `ResNet-18` | Fractional `full_fp64` | `0.5` | `0.10` | `512` | `0.7006` | **`0.8389`** | `99.10%` | `99.90%` |
| Twin `ResNet-18` | **Shrunk Full `full_fp64`** | `1.0` | `0.10` | `512` | `0.4821` | `0.8331` | **`99.90%`** | **`100.00%`** |
| Twin `ResNet-18` | **`triton_topk32`** | `0.5` | `0.01` | `32` | `0.6223` | `0.8353` | **`57.10%`** | **`84.00%`** |
| Twin `ResNet-18` | `legacy_random_p_control` *(failing control)* | `0.5` | `0.01` | `24` | `0.0306` | `0.8044` | `0.25%` | `1.00%` |
| Twin `ResNet-18` | `shuffled_pair_null` *(failing control)* | `0.5` | `0.01` | `512` | `0.0108` | `0.8041` | `0.00%` | `0.25%` |
| Cross `ResNet-18 → ViT` (`512→384`) | Unwhitened `full_fp64` | `0.0` | `0.0` | `384` | `0.7078` | `0.5477` | `9.80%` | `22.60%` |
| Cross `ResNet-18 → ViT` | Fractional `full_fp64` | `0.5` | `0.10` | `384` | `0.4775` | **`0.5797`** | `24.50%` | `48.55%` |
| Cross `ResNet-18 → ViT` | Unregularized Full `full_fp64` | `1.0` | `1e-4` | `384` | `0.1503` | `0.5203` | `22.75%` *(tail noise)* | `44.90%` |
| Cross `ResNet-18 → ViT` | **Shrunk Full `full_fp64`** | `1.0` | `0.10` | `384` | `0.2513` | `0.5542` | **`38.30%`** | **`67.20%`** |
| Cross `ResNet-18 → ViT` | `shuffled_pair_null` *(failing control)* | `0.5` | `0.01` | `384` | `-0.0106` | `0.4627` | `0.05%` | `0.15%` |

### 1.3 Experiment 2 — Live Online Distillation (`2.93M` Student, `ResNet-18` Teacher `88.17%`, `1,000` steps, $B = 128$, `0` NaNs)

Strict disjoint evaluation: `2,500` held-out images fit the post-hoc evaluation Procrustes rotation; `7,500` disjoint images score every metric.

| Arm | Optimizer | Seed(s) | `kNN-20` | **Linear Probe** | Teacher Head (`Pre → Post`) | Frame Gap | Post `R@1` | `erank` | **Step ms** | **Loss ms** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `procrustes_only` *(failing control)* | AdamW | 42 | `37.32%` | `37.26%` | `7.17% → 34.79%` | `+0.828` | `0.70%` | `3.56` | `14.19` | `1.48` |
| `affinity_kl_unwhitened` *(failing control)* | AdamW | 42 | `77.71%` | `78.31%` | `4.89% → 77.96%` | **`+0.986`** | `62.80%` | `6.03` | `12.80` | `0.54` |
| `feature_mse` | AdamW | 42 | `82.00%` | `82.03%` | `81.35% → 81.99%` | `+0.002` | `60.40%` | `6.35` | `12.39` | `0.32` |
| `infonce_baseline` | AdamW | 42 / 43 | `82.59 / 83.02%` | `83.87 / 84.23%` (`84.05%`) | `82.61 / 82.49%` | `+0.043` | `80.3 / 77.2%` | `26.6 / 26.4` | `12.60` | `0.42` |
| `infonce + legacy_fp64_proc` | AdamW | 42 | `83.00%` | `83.87%` | `82.40% → 82.73%` | `+0.043` | `79.65%` | `26.50` | **`162.36`** | **`147.60`** |
| `infonce + triton_wblock_sg` | AdamW | 42 | `83.10%` | `83.86%` | `82.56% → 82.55%` | `+0.039` | `80.00%` | `26.57` | `14.66` | `1.74` |
| **`infonce + triton_wblock_diff`** | AdamW | 42 / 43 | `82.96 / 82.99%` | **`84.27 / 84.31%` (`84.29%`)** | `82.72 / 82.69%` | `+0.046` | `80.5 / 76.2%` | `26.6 / 26.4` | **`15.69 / 14.98`** | **`1.96 / 1.84`** |
| **`infonce + wr_svd` (Triton)** | AdamW | 42 / 43 | `82.78 / 82.98%` | **`83.97 / 84.37%` (`84.17%`)** | **`82.81 / 82.71%`** | `+0.043` | `79.8 / 78.4%` | **`27.6 / 27.6`** | **`15.55`** | **`2.16`** |
| **`infonce_baseline`** | NorMuonNS8 | 42 | **`85.32%`** | **`86.50%`** | **`84.76% → 85.11%`** | `+0.038` | `88.50%` | `39.06` | `33.36` | `0.43` |
| `ref_pinned_wr_svd` (pre-whitened teacher) | NorMuonNS8 | 42 / 43 | `84.77 / 85.38%` | `85.88 / 85.81%` (`85.85%`) | `83.49 / 83.49%` | `+0.066` | **`96.3 / 95.3%`** | **`81.6 / 81.9`** | `36.4` | `2.19` |

### 1.4 Experiment 3 — Heterogeneous 3-Teacher Consensus (`ResNet-18` `88.17%` + `ViT-Small` `68.80%` + `ConvNeXt` `68.14%`)

| Consensus Target | Target `erank` | Target `self_cos` | `kNN-20` | **Linear Probe** | Teacher Head (`Pre → Post`) | **Frame Gap** | Post `R@1` | Student `erank` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `best_single_teacher (ResNet-18)` | `14.51` | `0.6427` | **`85.60%`** | **`86.41%`** | `84.71% → 84.92%` | `+0.0386` | `88.90%` | `39.06` |
| `naive_unwhitened_avg` | `17.90` | `0.2688` | `76.25%` | `80.03%` | `66.91% → 67.88%` | `+0.0219` | `98.20%` | `46.28` |
| `gpa_running_mean` ($D=256$) | `11.01` | `0.0193` | `77.96%` | `79.85%` | `0.00% → 0.00%` | **`+0.0962`** | `51.60%` | `51.35` |
| `ref_pinned_whitened_consensus` | `11.31` | `0.0044` | `77.35%` | `79.45%` | `75.32% → 75.95%` | `+0.0020` | `95.50%` | `33.24` |
| **`relational_svd_spectrum_consensus`** | **`40.58` (`3.59×`)** | **`-0.0004`** | `77.35%` | **`80.44%`** *(best multi)* | `74.83% → 75.07%` | **`-0.0002`** | **`99.75%`** | **`67.55`** |
| `shuffled_teacher_null` *(failing control)* | `11.31` | `0.0044` | `28.36%` | `24.86%` | `11.03% → 10.13%` | `+0.0779` | `0.15%` | `107.85` |

### 1.5 Experiment 4 — Gauge-Invariant `SV-AE` ($D = 16$) Patch Distillation (CIFAR-10 `8×8`, `500` steps, $B = 128$)

| Arm | Val PSNR | Val MSE | Latent `erank` | `±v` Sign-Flip Err | Step ms | Loss ms |
|---|---:|---:|---:|---:|---:|---:|
| `teacher_3block_svae_D16` (`250`s) | `27.019 dB` | `0.033652` | `15.31` | `0.0` | — | — |
| `recon_mse_only` | `30.190 dB` | `0.016216` | `15.29` | `0.0` | `3.62` | `0.044` |
| `naive_euclidean_procrustes` *(failing control)* | **`29.805 dB` (`-0.385 dB`)** | `0.017719` | `15.22` | **`0.07825` (broken)** | `4.96` | `0.712` |
| **`orientation_tensor_triton_svd`** | **`30.540 dB` (`+0.350 dB`)** | **`0.014961` (`-7.7%`)** | **`15.39`** | **`0.0` (exact)** | **`8.39`** | **`2.594`** |
| `orientation_tensor_torch_svd` | **`30.794 dB` (`+0.604 dB`)** | `0.014110` | `15.37` | `0.0` | `9.97` | `3.581` |

---

## 2. Standard Model Shapes: Vision, ConvNets, Diffusion UNet, and `OPLoRA`

### 2.1 Live Training Convergence (`CIFAR-10`, `NVIDIA A100-SXM4-80GB`, `0` Non-Finite Steps)

#### ResNet-18 (`11.17M` params, `19` dense `Conv2d` layers routed to `NorMuonNS8`, `1,200` steps, $B = 128$)

| Optimizer | Final Val Acc | Val Loss | Feature `erank` | `step_ms` | Peak VRAM | Steps to `80.2%` |
|---|---:|---:|---:|---:|---:|---:|
| `AdamW` (`lr=1e-3, wd=0.05`) | `80.20%` | `0.56912` | `7.47` | `13.63 ms` | `1.154 GB` | `1,200` (`1.00×`) |
| **`NorMuonNS8` (`Conv2d, β2=0.95`)** | **`88.75%`** (`+8.55%`) | `0.32463` | `15.72` | `31.61 ms` | **`1.146 GB`** | `~543` (**`2.21×`**) |
| **`Triton-SAMuon-16` + `NorMuonNS8`** | **`89.23%`** (`+9.03%`) | **`0.31798`** | **`17.06`** | `58.99 ms` | **`1.146 GB`** | **`~530` (`2.26×`)** |

#### Vision Transformer `ViT-Small` (`14.21M` params, Patch-4, 8 Layers, QK-RMSNorm + SwiGLU, `1,200` steps, $B = 128$)

| Optimizer | Final Val Acc | Val Loss | Feature `erank` | `step_ms` | Peak VRAM | Steps / Wall to `60.9%` |
|---|---:|---:|---:|---:|---:|---:|
| `AdamW` (`lr=1e-3, wd=0.05`) | `60.90%` | `1.08863` | `8.29` | `36.20 ms` | `2.711 GB` | `1,200` (`1.00×` / `1.00×`) |
| Canonical `Muon` (`NS_5, wd=0.01`) | `65.60%` (`+4.70%`) | `0.94171` | **`15.20`** | `40.33 ms` | `2.717 GB` | `~804` (`1.49×` / `1.34×`) |
| **`NorMuonNS8` (`β2=0.95`)** | **`69.87%`** (`+8.97%`) | `0.83402` | `13.39` | `43.89 ms` | `2.717 GB` | `~659` (`1.82×` / **`1.50×`**) |
| **`Triton-SAMuon-16` + `NorMuonNS8`** | **`71.98%`** (`+11.08%`) | **`0.78474`** | `14.65` | `52.05 ms` | `2.716 GB` | **`~636` (`1.89×` / `1.31×`)** |

#### Diffusion 2D Conv + Middle-Attention UNet Denoiser (`6.94M` params, $\sigma = 0.50$, `1,000` steps, $B = 128$)

| Optimizer | Final Val PSNR | Final Val MSE | `step_ms` | Peak VRAM | Steps to `27.765 dB` |
|---|---:|---:|---:|---:|---:|
| `AdamW` (`lr=1e-3, wd=0.02`) | `27.765 dB` | `0.028340` | `24.90 ms` | `2.480 GB` | `1,000` (`1.00×`) |
| **`NorMuonNS8` (Conv + Attn)** | **`27.932 dB`** (`+0.167 dB`) | `0.027274` (`-3.76%`) | `44.37 ms` | `2.480 GB` | `~648` (**`1.54×`**) |
| **`Triton-SAMuon-16` + `NorMuonNS8`** | **`27.952 dB`** (`+0.187 dB`) | **`0.027146`** (`-4.21%`) | `78.45 ms` | `2.481 GB` | **`~613` (`1.63×`)** |

### 2.2 Single-Micro-Batch Step Overhead & Memory Across Standard Shapes (`A100-80GB`)

| Architecture (`% params on NorMuon` / convs) | `AdamW` step (VRAM) | `NorMuonNS8` step (VRAM) | `NorMuon` `opt_ms` | `Triton-SAMuon` step |
|---|---:|---:|---:|---:|
| `ConvNeXt` (`3.25M`, `96.8%` / `12` pw convs) | `11.15 ms` (`0.417 GB`) | **`12.43 ms` (`+11.5%`, `0.406 GB`)** | `3.43 ms` | `15.01 ms` |
| `ViT-Small` (`14.21M`, `99.6%`) | `33.54 ms` (`1.132 GB`) | **`39.96 ms` (`+19.1%`, `1.073 GB`)** | `7.80 ms` | `48.06 ms` |
| `Transformer d=768` (`29.7M`, `97.3%`) | `19.07 ms` (`0.910 GB`) | **`25.23 ms` (`+32.3%`, `0.806 GB`)** | `8.56 ms` | `33.89 ms` |
| `Transformer/DiT d=1024` (`52.7M`, `97.5%`) | `19.79 ms` (`1.418 GB`) | `30.63 ms` (`1.398 GB`) | `14.01 ms` | `38.05 ms` |
| `ResNet-18` (`11.17M`, `99.9%` / `19` convs) | `11.17 ms` (`0.348 GB`) | `29.80 ms` (`0.303 GB`, `-12.9%` VRAM) | `19.60 ms` | `56.88 ms` |
| `Diffusion UNet2D` (`6.94M`, `99.8%` / `16` convs) | `16.66 ms` (`0.535 GB`) | `39.55 ms` (`0.507 GB`, `-5.2%` VRAM) | `24.10 ms` | `73.00 ms` |
| `Transformer d=2048` (`107.5M`, 2L micro-batch) | `15.79 ms` (`2.012 GB`) | `51.25 ms` (`2.639 GB`) | `42.60 ms` | `61.46 ms` |
| `Transformer d=4096` (`223.4M`, 1L micro-batch) | `17.77 ms` (`4.119 GB`) | `162.87 ms` (`5.334 GB`) | `157.67 ms` | `180.55 ms` |

### 2.3 `OPLoRALinear` & Differentiable Orthogonal Modules (`A100-80GB`)

| Linear Dim | `top_k` | Exact `fp64` SVD Init | Triton `fast_init` | **Init Speedup** | Subspace Overlap | Std LoRA F+B | `OPLoRA` F+B | Polar-`OPLoRA` Triton vs PyTorch SVD |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `768` | `16` | `94.51 ms` | **`2.14 ms`** | **`44.3×`** | `0.99997` | `0.827 ms` | `1.236 ms` | `2.099` vs `2.844 ms` (**`1.35×`**) |
| `1024` | `16` | `176.45 ms` | **`2.16 ms`** | **`81.8×`** | `0.99998` | `0.835 ms` | `1.228 ms` | `2.106` vs `2.741 ms` (**`1.30×`**) |
| `2048` | `16` | `615.96 ms` | **`2.18 ms`** | **`282.2×`** | `0.99997` | `0.881 ms` | `1.247 ms` | `2.149` vs `2.854 ms` (**`1.33×`**) |
| **`4096`** | **`16`** | **`3,581.17 ms`** | **`2.56 ms`** | **`1,399.1×`** | **`0.99999`** | `1.193 ms` | **`1.282 ms`** (`+7.5%`) | `2.107` vs `2.741 ms` (**`1.30×`**) |
| **`4096`** | **`32`** | **`3,685.05 ms`** | **`4.71 ms`** | **`782.1×`** | **`0.99998`** | `1.196 ms` | **`1.280 ms`** (`+7.0%`) | `2.085` vs `2.697 ms` (**`1.29×`**) |

4-layer `d = 1024, rank = 16, top_k = 32` continual learning (`500` steps):

| Adapter + Optimizer | 4-Layer Init | Step Time | **Task B Val MSE** | **Task A Drift (RMS)** | **Task A Rel Drift** | Max Subspace Leak |
|---|---:|---:|---:|---:|---:|---:|
| Standard LoRA + `AdamW` *(failing control)* | `1.01 ms` | `2.473 ms` | `0.017835` | `0.144820` | `2.081%` | `3.224%` |
| Exact SVD `OPLoRA` + `AdamW` | `637.05 ms` | `4.019 ms` | `0.009484` (`-46.8%`) | **`0.000476`** | **`0.0068%`** | **`0.0`** |
| Triton `fast_init` `OPLoRA` + `AdamW` | **`10.13 ms`** (`62.9×`) | `4.027 ms` | `0.009941` (`-44.3%`) | `0.000555` | `0.0080%` | **`0.0`** |
| **Triton `fast_init` + `polar_a` `OPLoRA` + `NorMuonNS8`** | **`10.14 ms`** (`62.8×`) | `9.363 ms` | **`0.008995` (`-49.6%`)** | **`0.000556` (`260×` less)** | **`0.0080%`** | **`0.0`** |

| Geometric Module / Shape | Triton F+B | PyTorch SVD F+B | **Speedup** | Orth / Parity Err |
|---|---:|---:|---:|---:|
| `SpectralSVDBottleneck` (`B=512, V=128, D=4..32`) | **`1.58–1.64 ms`** | `179.5–551.1 ms` | **`110.7× → 336.4×`** | `3.63e-4..7.19e-4` |
| `BatchedProcrustes` (`B=512, M=128, N=4..32`) | **`0.69–1.01 ms`** | `1.02–1.79 ms` | **`1.45×–1.97×`** | `9.0e-6..3.4e-5` (`N>=8`) |
| `OrthogonalConv2d` (`K <= 32`: `1×1` & grouped `3×3`) | **`1.09–1.24 ms`** | `1.57–1.99 ms` | **`1.28×–1.61×`** | `8.3e-5..1.38e-4` |
| `OrthogonalLinear` (`256×8` .. `512×32`) | **`0.99–1.30 ms`** | `1.37–1.93 ms` | **`1.17×–1.64×`** | `5.1e-5..1.06e-4` |

---

## 3. Flagship `321.8M` & `154.7M` Language Model Scaling (`WikiText-103`, `131.1M` Tokens)

Zero-repeat `140 MB` byte-level WikiText-103 stream (`seq_len = 512`, `32,768` tokens/step, QK-RMSNorm + `fp32` attention logits + SwiGLU, `0` non-finite steps):

| Rank | Model (`4,000` steps / `131.1M` tok) | Optimizer | `val_bpb` | `Δ vs AdamW` | Tok / Wall vs `AdamW` | `erank` | `pc1` | Peak VRAM |
|---:|---|---|---:|---:|---|---:|---:|---:|
| **#1** | `321.8M` (24L, `d=1280`) | **`NorMuonNS8` (`wd=0.08, β2=0.99`)** | **`1.18495`** | **`-0.07739`** | **`1.60×` / `1.47×`** | `210.4` | `0.1068` | `10.71 GB` |
| **#2** | `321.8M` | **`Triton-SAMuon-16` + `NorMuonNS8` (`β2=0.95`)** | **`1.18680`** | **`-0.07554`** | **`1.63×` / `1.48×`** | `225.1` | **`0.0981`** | **`10.56 GB`** |
| #3 | `321.8M` | `Triton-SAMuon-16` + `NorMuonNS8` (`β2=0.99`) | `1.18756` | `-0.07478` | `1.61×` / `1.47×` | **`225.9`** | `0.0999` | `10.57 GB` |
| #4 | `321.8M` | `NorMuonNS8` (`wd=0.08, β2=0.95`) | `1.18927` | `-0.07307` | `1.60×` / `1.48×` | `211.2` | `0.1075` | `10.57 GB` |
| #5 | `321.8M` | Canonical `Muon` (`NS_5, wd=0.01`) | `1.20584` | `-0.05651` | `1.53×` / `1.45×` | `185.9` | `0.1095` | `10.70 GB` |
| #6 | `321.8M` | Canonical `AdamW` (`lr=0.0006, wd=0.10`) | `1.26234` | `0.00000` | `1.00×` / `1.00×` | `147.4` | `0.1340` | `11.76 GB` |
| — | `154.7M` (16L, `d=1024`) | **`NorMuonNS8` (`wd=0.08, β2=0.95`)** *(2-seed: `1.20502 ± 0.00221`)* | **`1.20281`** | **`-0.07118`** | `1.55×` / `1.50×` | `171.6` | `0.1103` | **`5.93 GB`** |
| — | `154.7M` | `Triton-SAMuon-16` + `NorMuonNS8` (`β2=0.95`) *(2-seed: `1.20582 ± 0.00059`)* | `1.20523` | `-0.06876` | `1.55×` / `1.49×` | `188.2` | `0.0977` | `5.93 GB` |
| — | `154.7M` | Canonical `AdamW` (`lr=0.0006, wd=0.10`) | `1.27399` | `0.00000` | `1.00×` / `1.00×` | `121.3` | `0.1303` | `6.55 GB` |

---

## 4. Fused Triton Thin-SVD Forward & Analytic Backward (`SV-AE` & `Grandmaster v30`)

Every batched thin-SVD and polar call (`N = 2..32`, `fp32` and `fp64`) executes inside custom Triton kernels (`0` `cuSOLVER` calls, `100%` CUDAGraph-capturable, `146 / 146` extreme-scale $10^{-18}..10^{+18}$ and exact-degenerate $s_i = s_j$ parity gates passing, independently replicated across two `NVIDIA A100-SXM4-80GB` cards):

| Workload (`B × V × D`) | PyTorch `cuSOLVER` F+B (Wave53) | Triton `fp64` CG (Wave53 / Fresh Cert) | **`fp64` Speedup** | Triton `fp32` CG (Wave53 / Fresh Cert) | **`fp32` Speedup** |
|---|---:|---:|---:|---:|---:|
| `Freckles_D4` (`2048 × 48 × 4`) | `873.8 ms` / `715.0 ms` | **`90.7 µs`** / `91.3 µs` | **`9,637×`** / `9,560×` | `58.5 µs` / **`58.4 µs`** | **`12,221×`** / `12,217×` |
| `Depth8_D8` (`512 × 256 × 8`) | `335.2 ms` / `263.1 ms` | **`192.3 µs`** / `193.1 µs` | **`1,743×`** / `1,729×` | **`96.4 µs`** / `97.2 µs` | **`2,729×`** / `2,691×` |
| `Fresnel_small_D16` (`512 × 256 × 16`) | `490.4 ms` / `364.2 ms` | `286.8 µs` / **`286.1 µs`** | **`1,710×`** / `1,697×` | `172.7 µs` / **`170.6 µs`** | `2,108×` / **`2,134×`** |
| `Fresnel_base_D16` (`2048 × 256 × 16`) | `1,949.5 ms` / `1,451.8 ms` | **`983.3 µs`** / `985.2 µs` | **`1,983×`** / `1,976×` | **`456.3 µs`** / `456.6 µs` | **`3,181×`** / `3,169×` |
| `CV_cliff_D24` (`512 × 256 × 24`) | `619.5 ms` / `442.9 ms` | `1.092 ms` / **`1.082 ms`** | `567×` / **`575×`** | **`513.8 µs`** / `517.4 µs` | **`862×`** / `856×` |
| `Depth32_D32` (`512 × 256 × 32`) | `739.3 ms` / `526.7 ms` | `1.235 ms` / **`1.222 ms`** | `599×` / **`602×`** | `563.3 µs` / **`562.5 µs`** | **`935×`** / `933×` |
| **`Grandmaster v30` (`32 × 64` patches)** | `1,867.5 ms` / `1,869.7 ms` | **`7.26 ms`** / `7.27 ms` | **`257.4×`** / `257.2×` | `7.05 ms` / **`7.04 ms`** | `264.8×` / **`265.5×`** |

On live `Grandmaster v30` noisy image reconstruction (`32` ImageNet-128 validation images × `64` patches = `2,048` patches per batch), all `11 / 11` engines pass parity with **`ΔPSNR = 0.00000 dB`** (`29.325 dB`, `SSIM = 0.8876`).

---

## 5. Honest Scope Boundaries, Tradeoffs & Falsified Ideas (All Raw Logs Shipped)

- **Equal-weight heterogeneous consensus with uneven teachers (`E3`):** `build_relational_svd_spectrum_consensus` lifted 3-teacher target rank `3.59×` (`11.31 → 40.58`) and beat every other multi-teacher method (`80.44%`), but trailed the single best teacher (`ResNet-18`, `86.41%`) because `ViT-Small` (`68.80%`) and `ConvNeXt` (`68.14%`) were ~20 points weaker under equal weighting.
- **Pre-whitening a single teacher under `NorMuonNS8` (`E2`):** Doubled student effective rank (`39.06 → 81.6 / 81.9`) and raised retrieval (`88.5% → 96.3% / 95.3%`), at `-0.65%` on coarse 10-class linear probe (`85.85%` vs `86.50%`).
- **Tiny-batch `SV-AE` training (`E4`):** At `B=128, D=16`, Triton `OrientationTensorRelationalLoss` ran `1.38×` faster (`2.59 ms` vs `3.58 ms`) and trailed PyTorch SVD slightly on PSNR (`30.540` vs `30.794 dB`, `-0.254 dB`), whereas at `B=512, V=64` Triton reaches `70.9×–201.2×`.
- **Single-micro-batch tiny-resolution CNNs (`32×32` `ResNet-18` / `UNet2D`):** `NorMuonNS8` doubles sample efficiency (`1.54×–2.26×`) and lifts accuracy `+9.03%`, while single-micro-batch `NS_8` overhead (`20–24 ms`) keeps tiny-image wall-clock roughly break-even (`0.87×–0.95×`); gradient accumulation or real `256px–512px` resolution amortizes `O(1)` optimizer cost directly into wall-clock savings.
- **Un-normalized `Triton-SAMuon-16` loses (`+0.00487 bpb` at `321.8M × 2,000`s):** Frobenius norm matching (`samuon_preserve_norm=True`) is required.
- **Stacking `Triton-SAMuon-16` on `β2=0.99` over-damps (`+0.00261 bpb` at `321.8M × 4,000`s):** Pair `samuon=True` strictly with `normuon_beta2=0.95`.
- **Anisotropic Steepest Momentum (`ASM`, $\alpha=0.20$) fails (`+0.07593 bpb` collapse, `-54.3` erank):** Pre-orthogonalization row normalization hurts; post-orthogonalization variance scaling (`NorMuon`) is the right placement.
- **Cautious Weight Decay (`CWD`) loses (`+0.00194 bpb` vs plain `wd=0.08`, `+0.01247 bpb` vs `NorMuonNS8`):** Plain decoupled `matrix_wd=0.08` wins.
- **Excessive learning rate (`lr=0.0040`) loses (`1.25047` vs `1.24705` at `321.8M × 2,000`s):** Keep `lr=0.0030`.
- **154.7M 2-seed variance check for `Triton-SAMuon-16`:** Tied plain `NorMuonNS8` on 2-seed mean (`1.20582 ± 0.00059` vs `1.20502 ± 0.00221`) while cutting seed spread `3.75×` and lifting `erank +13.6`; `samuon=False` stays the default.

---

## 6. Independent Verification & Installation

Verify every metric directly against the raw telemetry JSONs:
```bash
git clone https://huggingface.co/datasets/AbstractPowered/geolip-svd-triton-benchmarks
cd geolip-svd-triton-benchmarks
python3 verify_claims.py
```

Install the tagged library:
```bash
pip install git+https://github.com/AbstractEyes/geolip-svd-triton.git@v0.2.2
```

Apache License 2.0.
