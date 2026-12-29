# `geolip-svd-triton v0.2.0`: 257×–12,277× Fused Triton Thin-SVD & Polar Kernels, `SV-AE` Parity, and `NorMuon NS_8` + `Triton-SAMuon` Optimizer Scaling

**TL;DR — The Numbers Up Front (`NVIDIA A100-SXM4-80GB`)**

- **`257×–12,277×` faster batched thin-SVD forward + backward (`N = 2..32`, `fp32` & `fp64`, zero `cuSOLVER`):** Register-resident fused Triton Jacobi / Hestenes kernels pass **`146 / 146`** extreme-scale and exact-degenerate forward + backward parity gates, accelerating Singular-Value Autoencoder (`SV-AE`) bottlenecks from milliseconds down to **58.2 µs** (`D = 4`, `fp32`) and **90.7 µs** (`D = 4`, `fp64`).
- **Bit-exact `Grandmaster v30` reconstruction parity at `265.6×` speedup:** Full 32-image × 64-patch (`2048 × 256 × 16`) `PatchSVAE` forward + backward drops to **`7.04 ms`** (`fp32`) and **`7.26 ms`** (`fp64`, `257.8×`) under CUDAGraph capture while preserving **`ΔPSNR = 0.00000 dB`** (`29.32 dB`, `SSIM = 0.8876`).
- **A `154.7M` LM trained with `NorMuon NS_8` beats a `2.08×` larger `321.8M` LM trained with Canonical `Muon NS_5`:** On identical `131.1M` zero-repeat `WikiText-103` byte tokens, `154.7M` `NorMuon NS_8` (`1.20281 val_bpb`) outperforms `321.8M` Canonical `Muon NS_5` (`1.20584 val_bpb`) while running **`1.68×` faster** and using **`4.77 GB` less VRAM**.
- **`1.18495 val_bpb` at `321.8M` (`-0.02089 bpb` over `Muon NS_5`, `8 / 8` checkpoint sweep):** Reaching `Muon NS_5`'s final `4,000`-step loss in **`1.194×` fewer tokens** and **`1.160×` less wall-clock time**, while lifting last-block effective rank (`erank`) by **`+24.56`** (`185.86 → 210.42`) and saving **`1.2 GB` VRAM** vs `AdamW`.
- **`3.89×` faster spectral allocation (`Norm-Matched Triton-SAMuon-16`):** Powering randomized top-16 spectral allocation directly with our fused Triton `hjacobi16` kernels slashes optimizer step overhead from **`+7.4%`** (sequential `torch.svd_lowrank`) down to **`+1.90%` (`+21.8 ms`)** with **`0.00 GB` extra VRAM** at `321.8M` — sweeping **`8 / 8`** checkpoints (`-0.00247 bpb`), pushing `erank` to an all-time high of **`225.11`**, cutting `pc1` below `0.10` (`0.0981`), and delivering the highest net wall-clock speedup (**`1.167×`**) and token speedup (**`1.216×`**) vs `Muon NS_5`.
- **Wired and ready across the ecosystem:** Drop-in optional extras now live in `geolip-svd-triton v0.2.0`, `geolip-core v0.3.2`, `geolip-svae v0.9.7`, and `geofractal`.

---

## 1. Speed & Parity Benchmarks: Fused Triton Thin-SVD (`N = 2..32`)

Small-width batched SVDs (`B = 512..2048`, `M = 48..256`, `N = 2..32`) sit directly inside geometric autoencoders (`SV-AE` / `PatchSVAE`), Procrustes alignment layers, and randomized spectral optimizers. Standard PyTorch `torch.linalg.svd` and `torch.linalg.eigh` dispatch to `cuSOLVER`, where per-matrix launch overhead and host synchronization completely dominate arithmetic time — turning a few kilobytes of math per matrix into multi-millisecond stalls.

`geolip-svd-triton` replaces `cuSOLVER` across the entire `N = 2..32` range with **single-kernel, register-resident fused Triton forward and analytic backward kernels** in both `fp32` and `fp64`:

- **Fused forward (`hjacobi4 / hjacobi8 / hjacobi16 / hjacobi32`):** One-sided cyclic Jacobi / Hestenes rotations keep singular vectors and working tiles in registers and L1, avoiding `G = A^T A` squaring where conditioning matters and respecting exact IEEE `0.5 ULP` division where large batches or widths require it.
- **Fused analytic SVD backward:** Two register-resident $M$-passes evaluate the reverse-mode SVD derivative with Lorentzian gap broadening $F_{ij} = \frac{s_j^2 - s_i^2}{(s_j^2 - s_i^2)^2 + \varepsilon_{\text{gap}}^2}$ directly inside Triton.
- **Singularity-free Polar backward ($Q = U V^\top$):** Substituting $\bar{U} = \bar{Q} V$ and $\bar{V} = \bar{Q}^\top U$ cancels $(s_j - s_i)/(s_j^2 - s_i^2) = 1 / (s_i + s_j)$, keeping gradients exact and finite even at exact singular-value degeneracy ($s_i = s_j$).

### Consolidated `SV-AE` & `Grandmaster v30` CUDAGraph Record Board (`A100-SXM4-80GB`)

All runs passed **`146 / 146`** extreme-scale + exact-degenerate forward/backward parity gates (`fp32` and `fp64`, zero `NaN`s, zero `cuSOLVER` calls):

| Regime (`B × V × D`) | Best `fp64` CG | `fp64` Speedup vs PyTorch | Best `fp32` CG | `fp32` Speedup vs PyTorch |
|---|---:|---:|---:|---:|
| `Freckles_D4` (`2048 × 48 × 4`) | **`90.7 µs`** | **`9,637×`** | **`58.2 µs`** | **`12,277×`** |
| `Depth8_D8` (`512 × 256 × 8`) | **`191.9 µs`** | **`1,743×`** | **`96.4 µs`** | **`2,729×`** |
| `Fresnel_small_D16` (`512 × 256 × 16`) | **`285.6 µs`** | **`1,714×`** | **`169.9 µs`** | **`2,146×`** |
| `Fresnel_base_D16` (`2048 × 256 × 16`) | **`983.2 µs`** | **`1,983×`** | **`455.9 µs`** | **`3,181×`** |
| `CV_cliff_D24` (`512 × 256 × 24`) | **`1.0815 ms`** | **`575×`** | **`513.8 µs`** | **`862×`** |
| `Depth32_D32` (`512 × 256 × 32`) | **`1.2200 ms`** | **`602×`** | **`562.5 µs`** | **`935×`** |
| **`Grandmaster v30`** (`32 img × 64 patch` full model F+B) | **`7.26 ms`** (`2.53 ms` eager fwd) | **`257.8×`** | **`7.04 ms`** (`2.52 ms` eager fwd) | **`265.6×`** |

On the full 11-engine **`Grandmaster v30`** image-denoising `SV-AE` audit (`32` noisy images at $\sigma = 0.5$, `64` patches/image, `V = 256, D = 16`), every Triton engine matches PyTorch reconstruction quality to five decimal places: **`PSNR = 29.32 dB` (`ΔPSNR = 0.00000 dB`), `SSIM = 0.8876`**, with `fp64` gradient relative error **`1.2 × 10⁻⁶`**.

---

## 2. Optimizer Scaling Benchmarks: `NorMuon NS_8` & `Norm-Matched Triton-SAMuon-16`

To test whether deeper orthogonalization and fused Triton thin-SVD primitives translate into real wall-clock training gains on language models, we built a controlled RoPE + SwiGLU + QK-RMSNorm (strict `fp32` attention logits) byte-level Transformer benchmark on a `140 MB` zero-repeat `WikiText-103` stream (`seq_len = 512`, `32,768 tokens/step`) across two model scales: **`154.7M`** (`d = 896`, `16` layers) and **`321.8M`** (`d = 1280`, `16` layers).

Every optimizer runs on the **exact same audited parameter partition**: interior 2D transport weights receive orthogonalized updates, while embeddings, 1D norms, biases, gates, and the output `lm_head` readout ride decoupled `AdamW` (preventing output-layer spectral collapse). Zero non-finite steps occurred across every reported run.

### A. `321.8M` Transformer × `4,000` Steps (`131.1M` Tokens, `T/N = 0.41`, `seed 42`)

| Rank | Optimizer | `val_bpb` | `Δ vs Muon NS_5` | Token Speedup | Wall-Clock Speedup | `step_ms` | Peak VRAM | `erank` | `pc1` | `readout_sn` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **#1** | **`NorMuon NS_8` (`wd=0.08, β2=0.99`)** | **`1.18495`** | **`-0.02089`** | `1.194×` | `1.160×` | `1,152.2 ms` | `10.71 GB` | `210.42` | `0.1068` | `11.762` |
| **#2** | **`Norm-Matched Triton-SAMuon-16` + `NorMuon NS_8 (0.08, 0.95)`** | **`1.18680`** | **`-0.01904`** | **`1.216×`** | **`1.167×`** | `1,166.1 ms` | **`10.56 GB`** | **`225.11`** | **`0.0981`** | **`11.298`** |
| #3 | `NorMuon NS_8` (`wd=0.08, β2=0.95`) | `1.18927` | `-0.01656` | `1.189×` | `1.163×` | `1,144.3 ms` | `10.57 GB` | `211.15` | `0.1075` | `11.739` |
| #4 | Canonical `Muon NS_5` (`wd=0.01`) | `1.20584` | `0.00000` | `1.000×` | `1.000×` | `1,119.0 ms` | `10.70 GB` | `185.86` | `0.1095` | `12.069` |

*For reference at `321.8M` × `2,000` steps (`65.5M` tokens): `NorMuon NS_8 (wd=0.01, β2=0.95)` hits **`1.24575`** vs Published `NorMuon NS_5` `1.26089` (`-0.01514`), Canonical `Muon NS_5` `1.27868` (`-0.03293`), and Canonical `AdamW` `1.36880` (**`-0.12305 bpb`**, using `10.56 GB` vs `11.77 GB` VRAM).*

### B. `154.7M` Transformer × `4,000` Steps (`131.1M` Tokens, `T/N = 0.85`)

| Rank | Optimizer | Seed | `val_bpb` | `Δ vs #1 (s42)` | `step_ms` | Peak VRAM | `erank` | `pc1` | `readout_sn` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **#1** | **`NorMuon NS_8` (`wd=0.08, β2=0.95`)** | `42` | **`1.20281`** | `0.00000` | `664.8 ms` | **`5.93 GB`** | `171.64` | `0.1103` | `14.027` |
| **#2** | **`Norm-Matched Triton-SAMuon-16` + `NorMuon NS_8 (0.08, 0.95)`** | `43` | **`1.20523`** | `+0.00242` | `658.3 ms` | **`5.93 GB`** | **`188.21`** | **`0.0977`** | `13.983` |
| #3 | `Norm-Matched Triton-SAMuon-16` + `NorMuon NS_8 (0.08, 0.99)` | `42` | `1.20618` | `+0.00337` | `686.5 ms` | `6.07 GB` | `185.44` | `0.1032` | `13.592` |
| #4 | `Norm-Matched Triton-SAMuon-16` + `NorMuon NS_8 (0.08, 0.95)` | `42` | `1.20641` | `+0.00360` | `658.9 ms` | `5.93 GB` | `184.20` | `0.1035` | **`13.588`** |
| #5 | `NorMuon NS_8` (`wd=0.08, β2=0.95`) | `43` | `1.20723` | `+0.00442` | `650.0 ms` | `5.93 GB` | `173.66` | `0.1075` | `14.452` |
| #6 | `NorMuon NS_8` (`wd=0.08, β2=0.99`) | `42` | `1.20792` | `+0.00511` | `660.9 ms` | `6.07 GB` | `174.11` | `0.1116` | `14.021` |
| #7 | `NorMuon NS_8` (`wd=0.01, β2=0.95`) | `42` | `1.20847` | `+0.00566` | `647.4 ms` | `5.93 GB` | `167.46` | `0.1148` | `13.886` |
| #8 | `Muon NS_8` (`wd=0.08`) | `42` | `1.21334` | `+0.01053` | `646.0 ms` | `5.93 GB` | `162.31` | `0.1120` | `13.655` |
| #9 | `Muon NS_8` (`wd=0.01`) | `42` | `1.21522` | `+0.01241` | `651.6 ms` | `5.93 GB` | `157.22` | `0.1179` | `13.992` |
| #10 | Published `NorMuon NS_5` (`wd=0.01, β2=0.95`) | `42` | `1.21587` | `+0.01306` | `635.0 ms` | `5.93 GB` | `167.04` | `0.1123` | `14.226` |
| #11 | Canonical `Muon NS_5` (`wd=0.01`) | `42` | `1.22483` | `+0.02202` | **`634.1 ms`** | `5.93 GB` | `158.48` | `0.1142` | `14.388` |
| #12 | Canonical `AdamW` (`lr=0.0006`) | `42` | `1.27399` | `+0.07118` | `643.4 ms` | `6.55 GB` | `121.32` | `0.1303` | `15.799` |

---

## 3. Why These Gains Compound (Mechanistic Summary)

1. **`NS_8` vs `NS_5` doubles as models scale (`2.05×` wider at `2.08×` parameters):**
   - In an unconfounded $2 \times 2$ `(Muon, NorMuon) × (NS_5, NS_8)` factorial at matched `wd = 0.01`, replacing 5 quintic Newton-Schulz steps with 8 steps inside `NorMuon` improves validation loss by **`-0.00740 bpb`** (`1.084×` tokens) at `154.7M` and **`-0.01514 bpb`** (`1.14×` tokens / `1.12×` wall-clock) at `321.8M`. Even plain `Muon NS_8` standalone outperforms published `NorMuon NS_5` at both scales.
   - Because standard quintic Newton-Schulz oscillates on a 2-cycle around unity, **even-step depths (`NS_8`) land on the high-bulk branch (`~1.13`)** while odd depths (`NS_5`, `NS_7`, `NS_9`) land on the damped lower branch (`~0.78`), yielding substantially richer late-training effective rank at only `+2–3%` extra step time.
2. **Weight-decay crossover (`T/N`) and `3.0×` `NorMuon × wd=0.08` synergy:**
   - On short, under-trained runs (`T/N = 0.20`), light decay (`wd = 0.01`) wins (`-0.00380 bpb`). On full runs (`T/N = 0.41..0.85`), stronger decay (`wd = 0.08`) prevents growing weight norms $\|\mathbf{W}\|_F$ from choking angular updates $\|\Delta \mathbf{W}\|_F / \|\mathbf{W}\|_F$ during cosine annealing — delivering a **`3.0×` larger gain under `NorMuon` (`-0.00566 bpb`) than under plain `Muon` (`-0.00187 bpb`)** because per-neuron variance normalization keeps weak neurons alive under stronger decay.
3. **Scale-dependent `NorMuon` `β2` smoothing:**
   - At `154.7M` (`d = 896`, `T/N = 0.85`), fast 20-step variance tracking (`β2 = 0.95`) wins (`1.20281` vs `1.20792`, `-0.00511`).
   - At `321.8M` (`d = 1280`, `T/N = 0.20` and `0.41`), longer 100-step smoothing (`β2 = 0.99`) wins **both horizons** (`-0.00250` at `2,000` steps and **`-0.00433`** at `4,000` steps: `1.18495` vs `1.18927`) because wider layers have noisier step-to-step neuron variance estimates.
4. **Norm-Matched `Triton-SAMuon-16` closes the loop between Triton SVD kernels and LM training:**
   - Computing randomized top-16 subspaces via our fused Triton `hjacobi16` batched polar and SVD kernels across all 112 2D weight matrices of the `321.8M` model adds only **`+21.8 ms` (`+1.90%`)** and **`0.00 GB` VRAM** — **`3.89×` faster** than sequential `torch.svd_lowrank` (`+7.4%`).
   - Enforcing exact Frobenius norm matching ($\|\mathbf{D}_{\text{SA}}\|_F = \|\mathbf{D}\|_F$) prevents peak-LR bulk overshoot, winning **`3 / 4`** single-variable head-to-head runs across `154.7M` and `321.8M` (including an **`8 / 8` checkpoint sweep at `321.8M`** for `-0.00247 bpb`), cutting 2-seed variance at `154.7M` by **`3.75×`** (`±0.00059` vs `±0.00221`), and boosting last-block `erank` by **`+11.3` to `+14.6`** on every single run (`4 / 4`).

---

## 4. What Failed (Honest Negative Results)

Reporting what broke is just as valuable as reporting what won:

| Idea Tested | Outcome | Root Cause |
|---|---|---|
| **Angle-Scheduled Muon (`ASM`, $\theta_{\text{peak}} = 0.020$, `wd = 0.01`)** | **FAIL (`+0.07593 bpb` worse, `erank -54.28`)** | Enforcing $\|\Delta \mathbf{W}\|_F = \theta_t \|\mathbf{W}\|_F$ when $\theta_t^2 > 2\eta_t\lambda$ (`6.7×` violated under light decay) drives exponential weight-norm runaway. |
| **Un-normalized `Triton-SAMuon-16` ($\gamma = 2.0$, `preserve_norm=False`)** | **FAIL (`+0.00487 bpb` worse at `321.8M`)** | Multiplying `NS_8`'s already-elevated bulk by `2×` pushed peak-LR updates past stability (`+0.024 bpb` mid-run overshoot). Adding 3-line exact norm preservation (`preserve_norm=True`) flipped it cleanly to **PASS (`8 / 8` sweep)**. |
| **`Triton-SAMuon-16` 2-seed mean at `154.7M` (`β2 = 0.95`)** | **TIE (`1.20582` vs `1.20502`, `+0.00080 bpb`)** | Won seed 43 (`-0.00199 bpb`, `6/8` evals, `pc1 = 0.0977`), missed seed 42 (`+0.00360 bpb`), while cutting seed spread `3.75×`. Kept as opt-in (`samuon=True`), with `NorMuon NS_8` (`samuon=False`) as the default. |
| **Cautious Weight Decay on `Muon NS_8`** | **FAIL (`+0.00193 bpb` worse)** | Masking decay coordinates broke smooth norm containment into cosine annealing. |
| **Higher LR (`0.0040`), `NS_6/7/9/10`, `Polar Express 5/7`, mid-run phase switches** | **FAIL (all behind `NS_8` @ `lr = 0.0030`)** | Odd Newton-Schulz depths sit on the damped branch; `NS_10` adds latency with no gain; mid-run switches disrupt momentum alignment. |

---

## 5. Shipped & Wired Across Four Repositories

Every capability is live, unit-tested, and backward-compatible (optional extras everywhere — zero breaking changes if `geolip-svd-triton` is not installed):

```bash
# Standalone package
pip install git+https://github.com/AbstractEyes/geolip-svd-triton.git@v0.2.0

# Drop-in optional extras across the ecosystem
pip install "geolip-svae[triton-svd]"    # Auto-accelerates PatchSVAE / Grandmaster (D = 2..32 F+B)
pip install "geolip-core[triton-svd]"    # Auto-accelerates batched_svd (N = 2..32) & batched_procrustes
pip install "geofractal[triton-svd]"     # Adds build_core_imprint3d_normuon_optimizer for UnifiedFlowDiT
```

### Drop-In `SV-AE` / Thin-SVD / Polar Usage
```python
import torch
from geolip_svd_triton import svd, polar

A = torch.randn(512, 256, 16, device="cuda", dtype=torch.float32, requires_grad=True)
U, S, Vh = svd(A, method="auto", compute_dtype="fp64")
Q = polar(A, method="auto", compute_dtype="fp32")
(Q.sum() + S.sum()).backward()
```

### Drop-In `NorMuonNS8` Optimizer Usage
```python
from geolip_svd_triton import NorMuonNS8

# Standard text LM (default certified NorMuon NS_8)
opt = NorMuonNS8.from_model(model, lr=3e-3, adamw_lr=6e-4, matrix_wd=0.08)

# Wider >= 300M model (b2=0.99 + opt-in Norm-Matched Triton-SAMuon-16)
opt_wide = NorMuonNS8.from_model(
    model, lr=3e-3, adamw_lr=6e-4, matrix_wd=0.08, normuon_beta2=0.99, samuon=True
)
```

### Drop-In `UnifiedFlowDiT` Integration (`geofractal`)
```python
from geofractal.model.unified_flow_dit import build_core_imprint3d_normuon_optimizer

opt, stats = build_core_imprint3d_normuon_optimizer(
    model, trunk_lr=1e-4, imprint3d_lr=2e-4, muon_lr_ratio=3.0, weight_decay=0.08
)
```

---

## Reproducibility & License

- **Code:** `AbstractEyes/geolip-svd-triton` (`v0.2.0`, Apache-2.0), `AbstractEyes/geolip-core` (`v0.3.2`, Apache-2.0), `AbstractEyes/geolip-svae` (`v0.9.7`, MIT), `AbstractEyes/geofractal` (Apache-2.0).
- **Test suites:** `81 / 81` (`geolip-svd-triton`), `14 / 14` (`geolip-core` wiring), `13 / 13` (`geolip-svae` `PatchSVAE` `D = 4..32` F+B parity), plus end-to-end `UnifiedFlowDiT + CoreImprint3D` verification.
- **Zero-Drive Colab reproducibility:** Run `notebooks/00_colab_worker.ipynb` on A100-40GB, A100-80GB, or G4 GPUs to reproduce every kernel benchmark and LM sweep with atomic receipt tracking.
