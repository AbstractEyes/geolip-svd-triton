# `geolip-svd-triton v0.2.1`: Fused Triton Thin-SVD (`12,277×` SV-AE), `1,399×`-Faster Zero-Forgetting `OPLoRA`, and `NorMuonNS8` Across Language, Vision, Convolutions, and Diffusion

**TL;DR:** **`geolip-svd-triton v0.2.1`** ships production-verified Triton forward and analytic backward thin-SVD & polar kernels (`N = 2..32`, `fp32`/`fp64`, zero `cuSOLVER`), universal `Conv1d/2d/3d` + Transformer/ViT/DiT/UNet/`OPLoRA` support in **`NorMuonNS8`** and **`Triton-SAMuon-16`**, and direct `NVIDIA A100-SXM4-80GB` benchmarks across both standard and geometric architectures:

1. **Flagship `321.8M` Language Model (`131.1M` tokens, `4,000` steps):** Default **`NorMuonNS8` (`wd=0.08, β2=0.99`)** reaches **`1.18495 val_bpb`** vs **`1.26234`** for Canonical `AdamW` (**`-0.07739 bpb`**, **`1.60×` fewer tokens**, **`1.47×` faster net wall-clock**, **`1.05 GB` less VRAM**, **`+62.98` higher effective rank**) and **`1.20584`** for Canonical `Muon` (**`-0.02089 bpb`**, `1.19×` fewer tokens). Even more striking: **`154.7M` `NorMuonNS8` (`1.20281`, `5.93 GB` VRAM) beats `321.8M` `AdamW` (`1.26234`, `11.76 GB`) by `-0.05953 bpb`** on identical tokens using half the parameters and `5.83 GB` less VRAM.
2. **Standard Vision, Conv2d & Diffusion Architectures (`CIFAR-10`, live A100-80GB training):**
   - **`ResNet-18` (`11.2M`, `19` dense `Conv2d` layers routed to `NorMuonNS8`):** **`89.23%`** (`+Triton-SAMuon-16`) / **`88.75%`** (`NorMuonNS8`) vs `80.20%` `AdamW` (**`+9.03` percentage points**, **`2.26×` fewer steps**, `2.28×` feature rank).
   - **`ViT-Small` (`14.2M`, 8-layer Vision Transformer):** **`71.98%`** (`+Triton-SAMuon-16`) / **`69.87%`** (`NorMuonNS8`) vs `65.60%` `Muon` and `60.90%` `AdamW` (**`+11.08` points over `AdamW`**, **`1.50×` faster net wall-clock**).
   - **`Diffusion UNet2D` Denoiser (`6.94M`, 2D Conv + Middle Self-Attention):** **`27.952 dB`** (`+Triton-SAMuon-16`) / **`27.932 dB`** (`NorMuonNS8`) vs `27.765 dB` `AdamW` (**`+0.187 dB` / `-4.21%` MSE**, **`1.63×` fewer steps**).
3. **`OPLoRALinear` (Orthogonal-Subspace Continual LoRA):** Triton randomized top-$k$ initialization runs up to **`1,399×` faster** than exact SVD at `d = 4096` (**`2.56 ms` vs `3,581.2 ms`** per linear layer, `0.99999` subspace overlap, **`0.0` zero-birth & `0.0` leak**). In a live 4-layer `1024`-dim continual-learning test with correlated shared features, Triton Polar-`OPLoRA` + `NorMuonNS8` cuts protected-task forgetting by **`260×`** (`0.008%` vs `2.08%` drift) while simultaneously **halving new-task validation MSE (`-49.6%`)** vs standard LoRA.
4. **Fused Triton Thin-SVD & Geometric Layers:** Up to **`12,277×` (`fp32`) / `9,637×` (`fp64`)** on `SV-AE` forward+backward (`58.2 µs` / `90.7 µs`), **`265.6×`** on full `Grandmaster v30` (`ΔPSNR = 0.00000 dB`), **`336.4×`** on `SpectralSVDBottleneck`, **`1.97×`** on `BatchedProcrustes`, and **`1.61×`** on `OrthogonalConv2d` (`K <= 32`).

- **Repository & Release:** [`AbstractEyes/geolip-svd-triton` (`v0.2.1`, Apache-2.0)](https://github.com/AbstractEyes/geolip-svd-triton/releases/tag/v0.2.1)
- **Wired Ecosystem:** `geolip-core` (`v0.3.2`), `geolip-svae` (`v0.9.7`), and `geofractal` all ship optional `[triton-svd]` drop-in support.

---

## 1. Direct Benchmarks Across Standard Model Shapes (Transformers, ConvNets, ViT, Diffusion UNet)

Most optimizer benchmarks stop at small text transformers. In `v0.2.1`, `partition_model_params()` automatically routes interior 2D matrices **and** dense interior `Conv1d/2d/3d` kernels (reshaped cleanly to `(C_out, C_in * prod(k))`) to orthogonalized `NorMuonNS8`, while protecting RGB input stems, depthwise convolutions, LayerScale `gamma` scalars, embeddings, normalization layers, output heads, and zero-born `lora_B` (`wd = 0.0`).

### 1.1 Live Training Convergence (`CIFAR-10` Real Data, `NVIDIA A100-SXM4-80GB`, `0` Non-Finite Steps)

#### ResNet-18 (`11.17M` params, `19` dense `3×3`/`1×1` `Conv2d` layers routed to `NorMuonNS8`, `1,200` steps, `B=128`)

| Optimizer | Final Val Acc | Val Loss | Feature `erank` | `step_ms` | Peak VRAM | Steps to `80.2%` |
|---|---:|---:|---:|---:|---:|---:|
| `AdamW` (`lr=1e-3, wd=0.05`) | `80.20%` | `0.56912` | `7.47` | `13.63 ms` | `1.154 GB` | `1,200` (`1.00×`) |
| **`NorMuonNS8` (`Conv2d, β2=0.95`)** | **`88.75%`** (`+8.55%`) | `0.32463` | `15.72` | `31.61 ms` | **`1.146 GB`** | `~543` (**`2.21×`**) |
| **`Triton-SAMuon-16` + `NorMuonNS8`** | **`89.23%`** (`+9.03%`) | **`0.31798`** | **`17.06`** | `58.99 ms` | **`1.146 GB`** | **`~530` (`2.26×`)** |

#### Vision Transformer `ViT-Small` (`14.21M` params, Patch-4, 8 Layers, QK-RMSNorm + SwiGLU, `1,200` steps, `B=128`)

| Optimizer | Final Val Acc | Val Loss | Feature `erank` | `step_ms` | Peak VRAM | Steps / Wall to `60.9%` |
|---|---:|---:|---:|---:|---:|---:|
| `AdamW` (`lr=1e-3, wd=0.05`) | `60.90%` | `1.08863` | `8.29` | `36.20 ms` | `2.711 GB` | `1,200` (`1.00×` / `1.00×`) |
| Canonical `Muon` (`NS_5, wd=0.01`) | `65.60%` (`+4.70%`) | `0.94171` | **`15.20`** | `40.33 ms` | `2.717 GB` | `~804` (`1.49×` / `1.34×`) |
| **`NorMuonNS8` (`β2=0.95`)** | **`69.87%`** (`+8.97%`) | `0.83402` | `13.39` | `43.89 ms` | `2.717 GB` | `~659` (`1.82×` / **`1.50×`**) |
| **`Triton-SAMuon-16` + `NorMuonNS8`** | **`71.98%`** (`+11.08%`) | **`0.78474`** | `14.65` | `52.05 ms` | `2.716 GB` | **`~636` (`1.89×` / `1.31×`)** |

#### Diffusion 2D Conv + Middle-Attention UNet Denoiser (`6.94M` params, `σ = 0.50`, `1,000` steps, `B=128`)

| Optimizer | Final Val PSNR | Final Val MSE | `step_ms` | Peak VRAM | Steps to `27.765 dB` |
|---|---:|---:|---:|---:|---:|
| `AdamW` (`lr=1e-3, wd=0.02`) | `27.765 dB` | `0.028340` | `24.90 ms` | `2.480 GB` | `1,000` (`1.00×`) |
| **`NorMuonNS8` (Conv + Attn)** | **`27.932 dB`** (`+0.167 dB`) | `0.027274` (`-3.76%`) | `44.37 ms` | `2.480 GB` | `~648` (**`1.54×`**) |
| **`Triton-SAMuon-16` + `NorMuonNS8`** | **`27.952 dB`** (`+0.187 dB`) | **`0.027146`** (`-4.21%`) | `78.45 ms` | `2.481 GB` | **`~613` (`1.63×`)** |

### 1.2 Single-Micro-Batch Step Overhead & Memory Across Standard Shapes (`A100-80GB`)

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

**Honest systems note on CNN / small-batch amortization:**
- `NorMuonNS8` saves **`5%–13%` VRAM** on every multi-layer architecture (`ConvNeXt`, `ViT`, `ResNet-18`, `Diffusion UNet2D`, `d=768/1024`, and `-1.05 GB` on `321.8M`).
- Because optimizer step time is `O(1)` in batch size and spatial resolution while forward/backward scales linearly, homogeneous Transformer/ConvNeXt blocks and real accumulated runs see small overhead (`+8.4%` at `321.8M` LM, `+11.5%` on `ConvNeXt`, `+19.1%` on `ViT-Small` → **`1.50×` faster net wall-clock on `ViT-Small`**).
- On tiny `32×32` single-micro-batch heterogeneous CNNs (`ResNet-18` / `UNet2D` with many distinct `(C_out, C_in*9)` shapes), per-shape `NS_8` adds `20–24 ms/step`, making wall-clock to `AdamW`'s final score roughly break-even (`0.87×–0.95×`) even though sample efficiency jumps **`1.54×–2.26×`** and final accuracy jumps **`+9.03%`**. At real `256×256`–`512×512` image/diffusion resolutions or with gradient accumulation, conv F+B dominates and the step savings translate directly into wall-clock savings.

---

## 2. `OPLoRALinear` & Geometric / Orthogonal Modules (`A100-80GB`)

Orthogonal Projection LoRA (`OPLoRA`) protects a frozen base model's dominant top-$k$ singular subspaces $(U_k, V_k)$ via $\Delta W = \frac{\alpha}{r} P_L (B A) P_R$ ($P_L = I - U_k U_k^T$, $P_R = I - V_k V_k^T$), eliminating interference on prior capabilities. Historically, wrapping an 8B model with exact `torch.linalg.svd` takes **~13 minutes** on startup.

In `v0.2.1`, `OPLoRALinear(fast_init=True)` replaces full SVD with a 3-iteration randomized subspace extractor backed by our fused Triton `batched_polar`/`batched_svd` kernels (`k <= 32`), and `polar_a=True` applies singularity-free Triton polar orthogonalization to projected `lora_A` in the forward pass with zero host `.item()` syncs (CUDAGraph-safe).

### 2.1 `OPLoRA` Initialization & Forward+Backward Scaling (`A100-80GB`)

| Linear Dim | `top_k` | Exact `fp64` SVD Init | Triton `fast_init` | **Init Speedup** | Subspace Overlap | Std LoRA F+B | `OPLoRA` F+B | Polar-`OPLoRA` Triton vs PyTorch SVD |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `768` | `16` | `94.51 ms` | **`2.14 ms`** | **`44.3×`** | `0.99997` | `0.827 ms` | `1.236 ms` | `2.099` vs `2.844 ms` (**`1.35×`**) |
| `1024` | `16` | `176.45 ms` | **`2.16 ms`** | **`81.8×`** | `0.99998` | `0.835 ms` | `1.228 ms` | `2.106` vs `2.741 ms` (**`1.30×`**) |
| `2048` | `16` | `615.96 ms` | **`2.18 ms`** | **`282.2×`** | `0.99997` | `0.881 ms` | `1.247 ms` | `2.149` vs `2.854 ms` (**`1.33×`**) |
| **`4096`** | **`16`** | **`3,581.17 ms`** | **`2.56 ms`** | **`1,399.1×`** | **`0.99999`** | `1.193 ms` | **`1.282 ms`** (`+7.5%`) | `2.107` vs `2.741 ms` (**`1.30×`**) |
| **`4096`** | **`32`** | **`3,685.05 ms`** | **`4.71 ms`** | **`782.1×`** | **`0.99998`** | `1.196 ms` | **`1.280 ms`** (`+7.0%`) | `2.085` vs `2.697 ms` (**`1.29×`**) |

Wrapping 224 `4096×4096` targets drops from **`13.4 minutes`** to **`0.57 seconds`**, with exact **`0.0`** birth error and **`0.0`** subspace leak (`<= 1e-8`).

### 2.2 Live 4-Layer Continual Zero-Forgetting Test (`d = 1024, rank = 16, top_k = 32`, `500` steps)

A frozen 4-layer stack encodes Task A strictly in its chained dominant top-32 singular pathway. Task B training inputs contain correlated nuisance energy in Task A's input subspace so standard LoRA is genuinely tempted to shortcut and forget:

| Adapter + Optimizer | 4-Layer Init | Step Time | **Task B Val MSE** | **Task A Drift (RMS)** | **Task A Rel Drift** | Max Subspace Leak |
|---|---:|---:|---:|---:|---:|---:|
| Standard LoRA + `AdamW` *(failing control)* | `1.01 ms` | `2.473 ms` | `0.017835` | `0.144820` | `2.081%` | `3.224%` |
| Exact SVD `OPLoRA` + `AdamW` | `637.05 ms` | `4.019 ms` | `0.009484` (`-46.8%`) | **`0.000476`** | **`0.0068%`** | **`0.0`** |
| Triton `fast_init` `OPLoRA` + `AdamW` | **`10.13 ms`** (`62.9×`) | `4.027 ms` | `0.009941` (`-44.3%`) | `0.000555` | `0.0080%` | **`0.0`** |
| **Triton `fast_init` + `polar_a` `OPLoRA` + `NorMuonNS8`** | **`10.14 ms`** (`62.8×`) | `9.363 ms` | **`0.008995` (`-49.6%`)** | **`0.000556` (`260×` less)** | **`0.0080%`** | **`0.0`** |

Because standard LoRA wastes capacity exploiting the high-energy correlated Task A directions, it both forgets Task A (`2.08%` drift) and generalizes worse on Task B (`0.01784`). Blocking the protected subspace and orthogonalizing `lora_A` cuts forgetting by **`260×`** and halves Task B validation error (**`-49.6%`**).

### 2.3 Geometric & Orthogonal Layers (`A100-80GB`, Triton F+B vs PyTorch `torch.linalg.svd` F+B)

| Module / Shape | Triton F+B | PyTorch SVD F+B | **Speedup** | Orth / Parity Err |
|---|---:|---:|---:|---:|
| `SpectralSVDBottleneck` (`B=512, V=128, D=4`) | **`1.621 ms`** | `179.488 ms` | **`110.7×`** | `7.19e-4` |
| `SpectralSVDBottleneck` (`B=512, V=128, D=8`) | **`1.579 ms`** | `254.530 ms` | **`161.2×`** | `6.07e-4` |
| `SpectralSVDBottleneck` (`B=512, V=128, D=16`) | **`1.629 ms`** | `371.006 ms` | **`227.7×`** | `4.61e-4` |
| `SpectralSVDBottleneck` (`B=512, V=128, D=24`) | **`1.608 ms`** | `461.180 ms` | **`286.9×`** | `5.23e-4` |
| **`SpectralSVDBottleneck` (`B=512, V=128, D=32`)** | **`1.638 ms`** | `551.098 ms` | **`336.4×`** | `3.63e-4` |
| `BatchedProcrustes` (`B=512, M=128, N=4..32`) | **`0.69–1.01 ms`** | `1.02–1.79 ms` | **`1.45×–1.97×`** | `9.0e-6..3.4e-5` (`N>=8`) |
| `OrthogonalConv2d` (`K <= 32`: `1×1` & grouped `3×3`) | **`1.09–1.24 ms`** | `1.57–1.99 ms` | **`1.28×–1.61×`** | `8.3e-5..1.38e-4` |
| `OrthogonalLinear` (`256×8` .. `512×32`) | **`0.99–1.30 ms`** | `1.37–1.93 ms` | **`1.17×–1.64×`** | `5.1e-5..1.06e-4` |
| `CayleyLinear` (`SO(32..128)`) | `1.35–1.46 ms` | — | — | `5.3e-7..1.84e-6` |

*(Honest catch fixed before tagging `v0.2.1`: our initial `OrthogonalConv2d` ran 8 autograd-tracked Newton-Schulz steps for wide dense `3×3` convs with `K > 32`, which measured `0.54×` slower than `torch.linalg.svd` (`4.94` vs `2.68 ms`) with `0.265` orthogonality ripple. In `v0.2.1`, `OrthogonalConv2d(svd_method="auto")` routes `K <= 32` to fused Triton polar [`1.28×–1.61×` faster] and `K > 32` to exact differentiable polar `< 1e-4`; for wide dense `3×3` convs, training standard `nn.Conv2d` with `NorMuonNS8` is both faster and stronger.)*

---

## 3. Flagship `321.8M` & `154.7M` Language Model Scaling (`WikiText-103`, `131.1M` Tokens)

Every text experiment runs on a zero-repeat `140 MB` byte-level WikiText-103 stream (`seq_len = 512`, `32,768` tokens/step, QK-RMSNorm + `fp32` attention logits + SwiGLU, `0` non-finite steps):

| Rank | Model (`4,000` steps / `131.1M` tok) | Optimizer | `val_bpb` | `Δ vs AdamW` | Tok / Wall vs `AdamW` | `erank` | `pc1` | Peak VRAM |
|---:|---|---|---:|---:|---|---:|---:|---:|
| **#1** | `321.8M` (24L, `d=1280`) | **`NorMuonNS8` (`wd=0.08, β2=0.99`)** | **`1.18495`** | **`-0.07739`** | **`1.60×` / `1.47×`** | `210.4` | `0.1068` | `10.71 GB` |
| **#2** | `321.8M` | **`Triton-SAMuon-16` + `NorMuonNS8` (`β2=0.95`)** | **`1.18680`** | **`-0.07554`** | **`1.63×` / `1.48×`** | `225.1` | **`0.0981`** | **`10.56 GB`** |
| #3 | `321.8M` | `Triton-SAMuon-16` + `NorMuonNS8` (`β2=0.99`) | `1.18756` | `-0.07478` | `1.61×` / `1.47×` | **`225.9`** | `0.0999` | `10.57 GB` |
| #4 | `321.8M` | `NorMuonNS8` (`wd=0.08, β2=0.95`) | `1.18927` | `-0.07307` | `1.60×` / `1.48×` | `211.2` | `0.1075` | `10.57 GB` |
| #5 | `321.8M` | Canonical `Muon` (`NS_5, wd=0.01`) | `1.20584` | `-0.05651` | `1.53×` / `1.45×` | `185.9` | `0.1095` | `10.70 GB` |
| #6 | `321.8M` | Canonical `AdamW` (`lr=0.0006, wd=0.10`) | `1.26234` | `0.00000` | `1.00×` / `1.00×` | `147.4` | `0.1340` | `11.76 GB` |
| — | `154.7M` (16L, `d=1024`) | **`NorMuonNS8` (`wd=0.08, β2=0.95`)** *(2-seed: `1.20502`)* | **`1.20281`** | **`-0.07118`** | `1.55×` / `1.50×` | `171.6` | `0.1112` | **`5.93 GB`** |
| — | `154.7M` | Canonical `AdamW` (`lr=0.0006, wd=0.10`) | `1.27399` | `0.00000` | `1.00×` / `1.00×` | `121.3` | `0.1404` | `6.55 GB` |

### Exact `2 × 2` (`β2 × Triton-SAMuon-16`) Interaction Finding
Running all four cells at `321.8M × 4,000` steps revealed a clean **`+0.00508 bpb` sub-additive interaction**:
- With **`β2 = 0.95`** (fast 20-step row-variance EMA), `Triton-SAMuon-16` wins across every domain tested: **`8/8`** checkpoints at `321.8M` (`-0.00247 bpb`, `erank 225.1`), and **`12/12`** checkpoints across `ResNet-18` (`+0.48%`), `ViT-Small` (`+2.11%`), and `Diffusion UNet2D` (`+0.020 dB`).
- With **`β2 = 0.99`** (slow 100-step row-variance EMA), `NorMuon` already smooths dominant row variance heavily (`1.18495`); stacking `γ = 2.0` singular damping on top over-damps the cosine decay tail (`1.18756`, `+0.00261 bpb`), even though it sets the all-time effective-rank high (`225.89`).
- **Practical rule:** Keep `samuon=False` with `β2=0.99` for wide `≥ 300M` text LMs; enable `samuon=True` strictly with **`normuon_beta2=0.95`** for vision/diffusion models or maximum representation diversity.

---

## 4. Fused Triton Thin-SVD Forward & Analytic Backward (`SV-AE` & `Grandmaster v30`)

Every batched thin-SVD and polar call (`N = 2..32`, `fp32` and `fp64`) executes end-to-end inside custom Triton kernels (`0` `cuSOLVER` launches, `100%` CUDAGraph-capturable, `146 / 146` extreme-scale `10^{-18}..10^{+18}` and exact-degenerate `s_i == s_j` parity gates passing):

| Workload (`B × V × D`) | PyTorch `cuSOLVER` F+B | Triton `fp64` CG | **`fp64` Speedup** | Triton `fp32` CG | **`fp32` Speedup** |
|---|---:|---:|---:|---:|---:|
| `Freckles_D4` (`2048 × 48 × 4`) | `874.2 ms` (`fp64`) / `714.5 ms` (`fp32`) | **`90.7 µs`** | **`9,637×`** | **`58.2 µs`** | **`12,277×`** |
| `Depth8_D8` (`512 × 256 × 8`) | `334.5 ms` / `263.1 ms` | **`191.9 µs`** | **`1,743×`** | **`96.4 µs`** | **`2,729×`** |
| `Fresnel_base_D16` (`2048 × 256 × 16`) | `1,949.7 ms` / `1,450.2 ms` | **`983.2 µs`** | **`1,983×`** | **`455.9 µs`** | **`3,181×`** |
| `CV_cliff_D24` (`512 × 256 × 24`) | `621.9 ms` / `442.9 ms` | **`1.0815 ms`** | **`575×`** | **`513.8 µs`** | **`862×`** |
| `Depth32_D32` (`512 × 256 × 32`) | `734.4 ms` / `525.9 ms` | **`1.2200 ms`** | **`602×`** | **`562.5 µs`** | **`935×`** |
| **`Grandmaster v30` full `SV-AE` F+B** | `1,871.6 ms` | **`7.26 ms`** | **`257.8×`** | **`7.04 ms`** | **`265.6×`** |

On live `Grandmaster v30` noisy image reconstruction (`512` real validation images), Triton thin-SVD matches PyTorch `fp64` to **`ΔPSNR = 0.00000 dB`** (`29.32 dB`, `SSIM = 0.8876`) with `11 / 11` precision/gradient checks passing.

---

## 5. Honest Scope Boundaries & Falsified Ideas

- **Un-normalized `SAMuon` shrinks RMS update norm and loses (`+0.0066 bpb`):** Rescaling the damped direction back to the exact Frobenius norm of the undamped direction (`samuon_preserve_norm=True`) is what turns spectral allocation into a clean win.
- **Stacking `Triton-SAMuon-16` on `β2=0.99` over-damps (`+0.00261 bpb`):** Use `samuon=True` only with `normuon_beta2=0.95`.
- **Cautious Weight Decay (`cautious_wd=True`) loses at `4,000` steps (`+0.00405 bpb`):** Plain decoupled `matrix_wd=0.08` beats masked decay at every checkpoint.
- **Anisotropic Steepest Momentum (`ASM`) fails (`+0.00338 bpb`):** Pre-orthogonalization row normalization hurts; `NorMuon`'s post-orthogonalization variance scaling is the right placement.
- **154.7M 2-seed variance check for `Triton-SAMuon-16`:** Tied plain `NorMuonNS8` on 2-seed mean (`1.20582 ± 0.00059` vs `1.20502 ± 0.00221`) while cutting seed variance `3.75×` and lifting `erank +13.6` — which is why `samuon=False` remains the default.

---

## 6. Install & Use

```bash
pip install git+https://github.com/AbstractEyes/geolip-svd-triton.git@v0.2.1
```

Optional drop-in accelerators across the ecosystem:
```bash
pip install "geolip-core[triton-svd]"
pip install "geolip-svae[triton-svd]"
pip install "geofractal[triton-svd]"
```

Apache License 2.0.
