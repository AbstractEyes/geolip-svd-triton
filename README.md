# geolip-svd-triton (`v0.2.0`)

Fused Triton forward and analytic backward thin-SVD & Polar kernels (`N = 2..32`, `fp32` and `fp64`, zero `cuSOLVER`), Singular-Value Autoencoder (`SV-AE`) acceleration, differentiable orthogonal layers, and the certified **`NorMuonNS8`** (+ opt-in **`Norm-Matched Triton-SAMuon-16`**) optimizer suite.

Built, parity-certified (`146 / 146` extreme-scale & exact-degenerate gates, `81 / 81` unit tests), and benchmarked on `NVIDIA A100-SXM4-80GB` and `A100-40GB` GPUs.

---

## Headline Benchmarks (`NVIDIA A100-SXM4-80GB`)

### 1. Fused Triton Thin-SVD Forward + Backward (`SV-AE` & `Grandmaster v30`, CUDAGraph, Zero `cuSOLVER`)

| Workload (`B × V × D`) | Best `fp64` CG | `fp64` Speedup vs PyTorch | Best `fp32` CG | `fp32` Speedup vs PyTorch | Quality / Parity |
|---|---:|---:|---:|---:|---|
| `Freckles_D4` (`2048 × 48 × 4`) | **`90.7 µs`** | **`9,637×`** | **`58.2 µs`** | **`12,277×`** | Exact (`146/146` PASS) |
| `Depth8_D8` (`512 × 256 × 8`) | **`191.9 µs`** | **`1,743×`** | **`96.4 µs`** | **`2,729×`** | Exact (`146/146` PASS) |
| `Fresnel_small_D16` (`512 × 256 × 16`) | **`285.6 µs`** | **`1,714×`** | **`169.9 µs`** | **`2,146×`** | Exact (`146/146` PASS) |
| `Fresnel_base_D16` (`2048 × 256 × 16`) | **`983.2 µs`** | **`1,983×`** | **`455.9 µs`** | **`3,181×`** | Exact (`146/146` PASS) |
| `CV_cliff_D24` (`512 × 256 × 24`) | **`1.0815 ms`** | **`575×`** | **`513.8 µs`** | **`862×`** | Exact (`146/146` PASS) |
| `Depth32_D32` (`512 × 256 × 32`) | **`1.2200 ms`** | **`602×`** | **`562.5 µs`** | **`935×`** | Exact (`146/146` PASS) |
| **`Grandmaster v30`** (`32 img × 64 patch` full F+B) | **`7.26 ms`** (`2.53 ms` fwd) | **`257.8×`** | **`7.04 ms`** (`2.52 ms` fwd) | **`265.6×`** | **`ΔPSNR = 0.00000 dB`** (`29.32 dB`, `SSIM 0.8876`) |

### 2. Text LM Optimizer Scaling (`WikiText-103`, `140 MB` Zero-Repeat Byte Stream, `32,768 tok/step`)

| Model & Budget | Optimizer | `val_bpb` | `Δ vs Muon NS_5` | Token / Wall Speedup | `erank` | `step_ms` | Peak VRAM |
|---|---|---:|---:|---|---:|---:|---:|
| **`321.8M` × `131.1M` tok** (`4,000`s) | **`NorMuon NS_8 (wd=0.08, β2=0.99)`** | **`1.18495`** | **`-0.02089`** | `1.194×` / `1.160×` | `210.4` | `1,152 ms` | `10.71 GB` |
| **`321.8M` × `131.1M` tok** (`4,000`s) | **`Triton-SAMuon-16` + `NorMuon NS_8 (0.08, 0.95)`** | **`1.18680`** | **`-0.01904`** | **`1.216×` / `1.167×`** | **`225.1`** | `1,166 ms` | **`10.56 GB`** |
| **`321.8M` × `131.1M` tok** (`4,000`s) | `NorMuon NS_8 (wd=0.08, β2=0.95)` | `1.18927` | `-0.01656` | `1.189×` / `1.163×` | `211.2` | `1,144 ms` | `10.57 GB` |
| **`321.8M` × `131.1M` tok** (`4,000`s) | Canonical `Muon NS_5 (wd=0.01)` | `1.20584` | `0.00000` | `1.000×` / `1.000×` | `185.9` | `1,119 ms` | `10.70 GB` |
| **`154.7M` × `131.1M` tok** (`4,000`s) | **`NorMuon NS_8 (wd=0.08, β2=0.95)`** *(2-seed: `1.20502`)* | **`1.20281`** | **`-0.02202`** | `1.15×` / `1.10×` | `171.6` | `665 ms` | **`5.93 GB`** |
| **`154.7M` × `131.1M` tok** (`4,000`s) | `Triton-SAMuon-16` + `NorMuon NS_8` *(2-seed: `1.20582`)* | `1.20523` *(s43)* | `-0.01960` | — | **`188.2`** | `658 ms` | **`5.93 GB`** |
| **`154.7M` × `131.1M` tok** (`4,000`s) | Published `NorMuon NS_5 (wd=0.01)` | `1.21587` | `-0.00896` | — | `167.0` | `635 ms` | `5.93 GB` |
| **`154.7M` × `131.1M` tok** (`4,000`s) | Canonical `Muon NS_5 (wd=0.01)` | `1.22483` | `0.00000` | `1.000×` / `1.000×` | `158.5` | `634 ms` | `5.93 GB` |
| **`154.7M` × `131.1M` tok** (`4,000`s) | Canonical `AdamW (lr=0.0006)` | `1.27399` | `+0.04916` | — | `121.3` | `643 ms` | `6.55 GB` |

- **Cross-scale milestone:** At identical `131.1M` tokens, a **`154.7M` model with `NorMuon NS_8` (`1.20281`) beats a `2.08×` larger `321.8M` model trained with Canonical `Muon NS_5` (`1.20584`)** while running **`1.68×` faster** and using **`4.77 GB` less VRAM**.
- **Pure `NS_8` vs `NS_5` doubles with scale:** At matched `wd=0.01` inside `NorMuon`, moving from 5 to 8 Newton-Schulz iterations widens from `-0.00740 bpb` at `154.7M` to **`-0.01514 bpb` at `321.8M`** (`2.05×` wider at `2.08×` parameters).
- **`3.89×` faster spectral allocation:** Our fused Triton `hjacobi16` randomized-SVD implementation of Norm-Matched `Triton-SAMuon-16` adds only **`+1.90%` (`+21.8 ms`)** step time and **`0.00 GB` VRAM** at `321.8M` (vs `+7.4%` for sequential `torch.svd_lowrank`), sweeping **`8 / 8`** checkpoints at `321.8M` (`-0.00247 bpb`, `erank 225.11`, `pc1 0.0981`).

See the full write-up with mechanistic findings and falsified dead ends in [`docs/RELEASE_ARTICLE_v0.2.0.md`](docs/RELEASE_ARTICLE_v0.2.0.md).

---

## Quick Start & Ecosystem Wiring

### Install
```bash
pip install git+https://github.com/AbstractEyes/geolip-svd-triton.git@v0.2.0
```

Or install directly as an optional accelerator in the wired GeoLIP / GeoFractal ecosystem:
```bash
pip install "geolip-svae[triton-svd]"    # Auto-accelerates PatchSVAE / Grandmaster (D=2..32 F+B)
pip install "geolip-core[triton-svd]"    # Auto-accelerates geolip_core.linalg.batched_svd & batched_procrustes
pip install "geofractal[triton-svd]"     # Enables build_core_imprint3d_normuon_optimizer for UnifiedFlowDiT
```

### 1. Drop-In Differentiable Thin-SVD & Polar (`N = 2..32`, `fp32` / `fp64`)
```python
import torch
from geolip_svd_triton import svd, polar, batched_procrustes

A = torch.randn(512, 256, 16, device="cuda", dtype=torch.float32, requires_grad=True)
U, S, Vh = svd(A, method="auto", compute_dtype="fp64")  # Fused Triton forward + analytic backward
Q = polar(A, method="auto", compute_dtype="fp32")       # Singularity-free backward even at s_i == s_j
(Q.sum() + S.sum()).backward()
```

### 2. Drop-In `NorMuonNS8` Optimizer (Text LMs & DiTs)
```python
from geolip_svd_triton import NorMuonNS8

# Auto-partitions interior 2D weights -> NorMuon NS_8, readouts/embeddings/norms/biases -> AdamW
opt = NorMuonNS8.from_model(model, lr=3e-3, adamw_lr=6e-4, matrix_wd=0.08)

# Wide >= 300M models: opt into Norm-Matched Triton-SAMuon-16 (+1.9% step time, 0 extra VRAM) + beta2=0.99
opt_wide = NorMuonNS8.from_model(
    model, lr=3e-3, adamw_lr=6e-4, matrix_wd=0.08, normuon_beta2=0.99, samuon=True
)
```

Also directly accepts standard PyTorch parameter groups using `"muon": True/False` (matching `geofractal.model.unified_flow_dit.build_core_imprint3d_param_groups`):
```python
from geofractal.model.unified_flow_dit import build_core_imprint3d_normuon_optimizer

opt, stats = build_core_imprint3d_normuon_optimizer(
    model, trunk_lr=1e-4, imprint3d_lr=2e-4, muon_lr_ratio=3.0, weight_decay=0.08
)
```

### 3. Orthogonal Modules & Continual Colab Worker
- **Modules (`geolip_svd_triton/ortho.py`):** `OrthogonalLinear`, `CayleyLinear`, `OPLoRALinear`, `SpectralSVDBottleneck`.
- **Zero-Drive Colab Worker (`notebooks/00_colab_worker.ipynb`):** 2-cell repo poller with fresh subprocess isolation and atomic Hugging Face dataset receipt syncing (`hf_sync.py`).

### Run Unit Tests
```bash
pytest -q
```

---

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
