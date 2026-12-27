"""
svae_audit.py — Forensic Recon-Quality Parity & Triton-SVD Benchmark for PatchSVAE / Grandmaster (v30).

Self-contained, strictly read-only audit suite for Hugging Face `AbstractPhil/geolip-SVAE`
checkpoints (Fresnel v12, Johanna v16, Grandmaster v30 + epoch trajectory). Reproduces
the canonical `geolip_svae` PatchSVAE forward/decode math with `strict=True` weight loading
and requires zero external repo installs inside Colab workers.

Audits performed:
  1. Checkpoint metadata & per-module weight drift (v16 Johanna -> v30 Grandmaster,
     and v12 Fresnel <-> v30 Grandmaster across ep05 / ep25 / best(ep44) / ep50).
  2. Spectral cross-attention per-mode alpha profiles (alpha_0..alpha_15).
  3. Real ImageNet-128 clean & noisy denoising quality curve (sigma in {0, 0.1, 0.2,
     0.5, 0.8, 1.0, 1.5, 2.0} + Cell-14 mixed noise): true [0,1] RGB PSNR, SSIM,
     edge sharpness ratio, high-frequency FFT retention, and 16x16 patch-seam ratio
     comparing Grandmaster (1-pass & multi-pass), Johanna, and Fresnel.
  4. 6-way mechanistic bottleneck decomposition at sigma=0.5 & 1.0 (full GM vs
     cross-attention ablated S_orig vs oracle S vs oracle (U,Vt)).
  5. 16-noise-type response & energy survival (does Grandmaster reconstruct or suppress
     pure noise?).
  6. Procrustes basis alignment (U_gm vs U_fresnel vs U_johanna) & zero-shot cross-wiring.
  7. Canonical U5 projective-axis codebook probe on RP^(D-1) (antipodal pairs, n_axes,
     mean projective angle, uniform baseline deviation, is_projective_clean).
  8. Unified Drop-In Triton / Factored D=16 SVD **Recon-Quality Parity + Speed Gate**
     inside real v30_grandmaster: compares torch_svd_fp64, gram_eigh_fp64,
     triton_factored_fp64, torch_svd_fp32, and triton_factored_fp32 on BOTH
     denoised image quality parity (PSNR, dPSNR, SSIM, dSSIM, sharpness, seam ratio,
     pixel max diff, encoder gradient rel err) AND end-to-end fwd / F+B wall-clock
     speedup at Cell-14 training batch size (B=32, 128x128 -> 2048x256x16).
"""

from __future__ import annotations

import math
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .benchmarks import format_markdown_table
from .dispatch import batched_svd
from .hardware import GPUProfile, cleanup_gpu, detect_gpu_profile, ieee_fp32_matmul


HF_SVAE_REPO = "AbstractPhil/geolip-SVAE"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

NOISE_NAMES: Dict[int, str] = {
    0: "gaussian",
    1: "uniform",
    2: "uniform_scaled",
    3: "poisson",
    4: "pink",
    5: "brown",
    6: "salt_pepper",
    7: "sparse",
    8: "block",
    9: "gradient",
    10: "checkerboard",
    11: "mixed",
    12: "structural",
    13: "cauchy",
    14: "exponential",
    15: "laplace",
}


# ---------------------------------------------------------------------------
# Self-contained PatchSVAE mirror (bit-exact state_dict compatibility)
# ---------------------------------------------------------------------------

def _extract_patches(images: torch.Tensor, patch_size: int = 16) -> Tuple[torch.Tensor, int, int]:
    B, C, H, W = images.shape
    gh, gw = H // patch_size, W // patch_size
    p = images.reshape(B, C, gh, patch_size, gw, patch_size)
    p = p.permute(0, 2, 4, 1, 3, 5)
    return p.reshape(B, gh * gw, C * patch_size * patch_size), gh, gw


def _stitch_patches(patches: torch.Tensor, gh: int, gw: int, patch_size: int = 16, channels: int = 3) -> torch.Tensor:
    B = patches.shape[0]
    p = patches.reshape(B, gh, gw, channels, patch_size, patch_size)
    return p.permute(0, 3, 1, 4, 2, 5).reshape(B, channels, gh * patch_size, gw * patch_size)


class AuditBoundarySmooth(nn.Module):
    def __init__(self, channels: int = 3, mid: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, mid, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(mid, channels, 3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class AuditSpectralCrossAttention(nn.Module):
    def __init__(self, D: int, n_heads: int = 4, max_alpha: float = 0.2, alpha_init: float = -2.0):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = D // n_heads
        self.max_alpha = max_alpha
        self.qkv = nn.Linear(D, 3 * D)
        self.out_proj = nn.Linear(D, D)
        self.norm = nn.LayerNorm(D)
        self.scale = self.head_dim ** -0.5
        self.alpha_logits = nn.Parameter(torch.full((D,), alpha_init))

    @property
    def alpha(self) -> torch.Tensor:
        return self.max_alpha * torch.sigmoid(self.alpha_logits)

    def forward(self, S: torch.Tensor) -> torch.Tensor:
        B, N, D = S.shape
        S_n = self.norm(S)
        qkv = self.qkv(S_n).reshape(B, N, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(B, N, D)
        gate = torch.tanh(self.out_proj(out))
        return S * (1.0 + self.alpha.unsqueeze(0).unsqueeze(0) * gate)


class AuditPatchSVAE(nn.Module):
    """Exact state-dict mirror of `geolip_svae.model.PatchSVAE` with pluggable SVD engine."""

    def __init__(
        self,
        V: int = 256,
        D: int = 16,
        ps: int = 16,
        hidden: int = 768,
        depth: int = 4,
        n_cross: int = 2,
        n_heads: Optional[int] = None,
        smooth_mid: Optional[int] = None,
        channels: int = 3,
        svd_engine: str = "gram_eigh_fp64",
    ):
        super().__init__()
        self.matrix_v = V
        self.D = D
        self.patch_size = ps
        self.channels = channels
        self.patch_dim = channels * ps * ps
        self.mat_dim = V * D
        self.svd_engine = svd_engine

        if n_heads is None:
            n_heads = 2 if D <= 8 else min(4, D)
        if smooth_mid is None:
            smooth_mid = 16 if ps >= 16 else 8

        self.enc_in = nn.Linear(self.patch_dim, hidden)
        self.enc_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden),
                    nn.Linear(hidden, hidden),
                    nn.GELU(),
                    nn.Linear(hidden, hidden),
                )
                for _ in range(depth)
            ]
        )
        self.enc_out = nn.Linear(hidden, self.mat_dim)
        nn.init.orthogonal_(self.enc_out.weight)

        self.dec_in = nn.Linear(self.mat_dim, hidden)
        self.dec_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden),
                    nn.Linear(hidden, hidden),
                    nn.GELU(),
                    nn.Linear(hidden, hidden),
                )
                for _ in range(depth)
            ]
        )
        self.dec_out = nn.Linear(hidden, self.patch_dim)
        self.cross_attn = nn.ModuleList([AuditSpectralCrossAttention(D, n_heads=n_heads) for _ in range(n_cross)])
        self.boundary_smooth = AuditBoundarySmooth(channels=channels, mid=smooth_mid)

    def _run_svd(self, M: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        eng = self.svd_engine
        if eng == "gram_eigh_fp64":
            with torch.amp.autocast("cuda", enabled=False):
                A_d = M.double()
                G = torch.bmm(A_d.transpose(1, 2), A_d)
                G.diagonal(dim1=-2, dim2=-1).add_(1e-12)
                evals, Vmat = torch.linalg.eigh(G)
                evals = evals.flip(-1)
                Vmat = Vmat.flip(-1)
                S_d = torch.sqrt(evals.clamp(min=1e-24))
                U_d = torch.bmm(A_d, Vmat) / S_d.unsqueeze(1).clamp(min=1e-16)
                Vh_d = Vmat.transpose(-2, -1).contiguous()
            return U_d.to(M.dtype), S_d.to(M.dtype), Vh_d.to(M.dtype)
        elif eng == "torch_svd_fp64":
            with torch.amp.autocast("cuda", enabled=False):
                U_d, S_d, Vh_d = torch.linalg.svd(M.double(), full_matrices=False)
            return U_d.to(M.dtype), S_d.to(M.dtype), Vh_d.to(M.dtype)
        elif eng == "torch_svd_fp32":
            with torch.amp.autocast("cuda", enabled=False):
                U, S, Vh = torch.linalg.svd(M.float(), full_matrices=False)
            return U.to(M.dtype), S.to(M.dtype), Vh.to(M.dtype)
        elif eng == "triton_factored_fp64":
            bm = "triton" if M.is_cuda else "auto"
            return batched_svd(M, method="gram_eigh", compute_dtype="fp64", bwd_method=bm)
        elif eng == "triton_factored_fp32":
            bm = "triton" if M.is_cuda else "auto"
            return batched_svd(M, method="gram_eigh", compute_dtype="fp32", bwd_method=bm)
        elif eng == "triton_jacobi16_fp64":
            bm = "triton" if M.is_cuda else "auto"
            return batched_svd(M, method="jacobi16", compute_dtype="fp64", bwd_method=bm)
        elif eng == "triton_jacobi16_fp32":
            bm = "triton" if M.is_cuda else "auto"
            return batched_svd(M, method="jacobi16", compute_dtype="fp32", bwd_method=bm)
        elif eng == "triton_bjacobi16_fp64":
            bm = "triton" if M.is_cuda else "auto"
            return batched_svd(M, method="bjacobi16", compute_dtype="fp64", bwd_method=bm)
        elif eng == "triton_bjacobi16_fp32":
            bm = "triton" if M.is_cuda else "auto"
            return batched_svd(M, method="bjacobi16", compute_dtype="fp32", bwd_method=bm)
        elif eng == "triton_hjacobi16_fp64":
            bm = "triton" if M.is_cuda else "auto"
            return batched_svd(M, method="hjacobi16", compute_dtype="fp64", bwd_method=bm)
        elif eng == "triton_hjacobi16_fp32":
            bm = "triton" if M.is_cuda else "auto"
            return batched_svd(M, method="hjacobi16", compute_dtype="fp32", bwd_method=bm)
        else:
            raise ValueError(f"Unknown svd_engine: {eng!r}")

    def encode_patches(self, patches: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, N, _ = patches.shape
        h = F.gelu(self.enc_in(patches.reshape(B * N, -1)))
        for blk in self.enc_blocks:
            h = h + blk(h)
        M = F.normalize(self.enc_out(h).reshape(B * N, self.matrix_v, self.D), dim=-1)
        U, S, Vt = self._run_svd(M)
        U = U.reshape(B, N, self.matrix_v, self.D)
        S = S.reshape(B, N, self.D)
        Vt = Vt.reshape(B, N, self.D, self.D)
        M = M.reshape(B, N, self.matrix_v, self.D)
        S_coord = S
        for layer in self.cross_attn:
            S_coord = layer(S_coord)
        return {"U": U, "S_orig": S, "S": S_coord, "Vt": Vt, "M": M}

    def decode_patches(self, U: torch.Tensor, S: torch.Tensor, Vt: torch.Tensor) -> torch.Tensor:
        B, N, V, D = U.shape
        M_hat = torch.bmm(U.reshape(B * N, V, D) * S.reshape(B * N, 1, D), Vt.reshape(B * N, D, D))
        h = F.gelu(self.dec_in(M_hat.reshape(B * N, -1)))
        for blk in self.dec_blocks:
            h = h + blk(h)
        return self.dec_out(h).reshape(B, N, -1)

    def decode_from_svd(self, U: torch.Tensor, S: torch.Tensor, Vt: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
        patches = self.decode_patches(U, S, Vt)
        img = _stitch_patches(patches, gh, gw, self.patch_size, channels=self.channels)
        return self.boundary_smooth(img)

    def forward(self, images: torch.Tensor) -> Dict[str, Any]:
        patches, gh, gw = _extract_patches(images, self.patch_size)
        svd = self.encode_patches(patches)
        recon = self.decode_from_svd(svd["U"], svd["S"], svd["Vt"], gh, gw)
        return {"recon": recon, "svd": svd}


def _download_hf_model_file(
    repo_id: str,
    hf_file: str,
    token: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> str:
    tok = token or os.environ.get("HF_TOKEN") or os.environ.get("HF_WRITE_TOKEN") or None
    try:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(repo_id=repo_id, filename=hf_file, repo_type="model", token=tok)
    except ImportError:
        import urllib.request

        root = cache_dir or os.path.join(os.environ.get("TMPDIR", "/tmp"), "geolip_svae_audit_cache")
        dest = os.path.join(root, repo_id.replace("/", "__"), hf_file)
        if os.path.exists(dest) and os.path.getsize(dest) > 1024:
            return dest
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        url = f"https://huggingface.co/{repo_id}/resolve/main/{hf_file}"
        headers = {"Authorization": f"Bearer {tok}"} if tok else {}
        req = urllib.request.Request(url, headers=headers)
        tmp = dest + ".part"
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out_f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out_f.write(chunk)
        os.replace(tmp, dest)
        return dest


def load_svae_checkpoint_from_hf(
    hf_file: str,
    device: torch.device,
    repo_id: str = HF_SVAE_REPO,
    token: Optional[str] = None,
    svd_engine: str = "gram_eigh_fp64",
) -> Tuple[AuditPatchSVAE, Dict[str, Any]]:
    local_path = _download_hf_model_file(repo_id=repo_id, hf_file=hf_file, token=token)
    ckpt = torch.load(local_path, map_location="cpu", weights_only=False)
    cfg = dict(ckpt.get("config", {}))
    model = AuditPatchSVAE(
        V=int(cfg.get("V", 256)),
        D=int(cfg.get("D", 16)),
        ps=int(cfg.get("patch_size", 16)),
        hidden=int(cfg.get("hidden", 768)),
        depth=int(cfg.get("depth", 4)),
        n_cross=int(cfg.get("n_cross_layers", 2)),
        n_heads=cfg.get("n_heads", None),
        smooth_mid=cfg.get("smooth_mid", None),
        channels=int(cfg.get("channels", 3)),
        svd_engine=svd_engine,
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model = model.to(device).eval()
    meta = {
        "hf_file": hf_file,
        "epoch": ckpt.get("epoch"),
        "val_recon": ckpt.get("val_recon"),
        "val_clean_recon": ckpt.get("val_clean_recon"),
        "val_mse": ckpt.get("val_mse"),
        "test_mse": ckpt.get("test_mse"),
        "config": cfg,
        "n_params": int(sum(p.numel() for p in model.parameters())),
    }
    return model, meta


# ---------------------------------------------------------------------------
# True [0, 1] RGB Reconstruction Quality Metrics (PSNR, SSIM, Sharpness, HF, Seams)
# ---------------------------------------------------------------------------

def denorm_imagenet_01(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x * std + mean).clamp(0.0, 1.0)


def compute_psnr_01(pred01: torch.Tensor, ref01: torch.Tensor) -> float:
    mse = float(F.mse_loss(pred01.float(), ref01.float()).item())
    if mse <= 1e-12:
        return 120.0
    return float(10.0 * math.log10(1.0 / mse))


def compute_ssim_01(pred01: torch.Tensor, ref01: torch.Tensor, window: int = 7) -> float:
    x = pred01.float()
    y = ref01.float()
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    pad = window // 2
    mu_x = F.avg_pool2d(x, window, stride=1, padding=pad)
    mu_y = F.avg_pool2d(y, window, stride=1, padding=pad)
    sig_x = (F.avg_pool2d(x * x, window, stride=1, padding=pad) - mu_x * mu_x).clamp(min=0.0)
    sig_y = (F.avg_pool2d(y * y, window, stride=1, padding=pad) - mu_y * mu_y).clamp(min=0.0)
    sig_xy = F.avg_pool2d(x * y, window, stride=1, padding=pad) - mu_x * mu_y
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sig_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x + sig_y + c2)
    return float((num / den).mean().item())


def compute_sharpness_ratio(pred01: torch.Tensor, ref01: torch.Tensor) -> float:
    """Mean spatial gradient ratio (1.0 = matched edge sharpness; <1 blurry, >1 noisy/ringing)."""
    def _grad(t: torch.Tensor) -> float:
        tf = t.float()
        dx = (tf[:, :, :, 1:] - tf[:, :, :, :-1]).abs().mean()
        dy = (tf[:, :, 1:, :] - tf[:, :, :-1, :]).abs().mean()
        return float((dx + dy).item() * 0.5)

    return _grad(pred01) / max(_grad(ref01), 1e-8)


def compute_high_freq_ratio(pred01: torch.Tensor, ref01: torch.Tensor, cutoff: float = 0.15) -> float:
    """RMS radial high-frequency FFT amplitude ratio (r > cutoff of Nyquist)."""
    def _hf(t: torch.Tensor) -> float:
        gray = t.float().mean(dim=1)
        F2 = torch.fft.rfft2(gray)
        H, W = gray.shape[-2], gray.shape[-1]
        fy = torch.fft.fftfreq(H, device=t.device).unsqueeze(-1)
        fx = torch.fft.rfftfreq(W, device=t.device).unsqueeze(0)
        mask = torch.sqrt(fx * fx + fy * fy) > cutoff
        return float(F2.abs()[:, mask].pow(2).mean().item())

    return math.sqrt(_hf(pred01) / max(_hf(ref01), 1e-12))


def compute_patch_seam_ratio(img01: torch.Tensor, patch_size: int = 16) -> float:
    """Ratio of mean pixel jump across patch boundaries vs interior pixel jumps (1.0 = seamless)."""
    tf = img01.float()
    H, W = tf.shape[-2], tf.shape[-1]
    dx = (tf[:, :, :, 1:] - tf[:, :, :, :-1]).abs()  # width W-1; seam at index ps-1, 2*ps-1, ...
    dy = (tf[:, :, 1:, :] - tf[:, :, :-1, :]).abs()
    seam_x = [i for i in range(patch_size - 1, W - 1, patch_size)]
    seam_y = [i for i in range(patch_size - 1, H - 1, patch_size)]
    if not seam_x or not seam_y:
        return 1.0
    int_x = [i for i in range(W - 1) if i not in seam_x]
    int_y = [i for i in range(H - 1) if i not in seam_y]
    seam_val = 0.5 * (float(dx[:, :, :, seam_x].mean().item()) + float(dy[:, :, seam_y, :].mean().item()))
    int_val = 0.5 * (float(dx[:, :, :, int_x].mean().item()) + float(dy[:, :, int_y, :].mean().item()))
    return seam_val / max(int_val, 1e-8)


def recon_quality_metrics(pred_norm: torch.Tensor, ref_norm: torch.Tensor, patch_size: int = 16) -> Dict[str, float]:
    pred01 = denorm_imagenet_01(pred_norm)
    ref01 = denorm_imagenet_01(ref_norm)
    return {
        "norm_mse": round(float(F.mse_loss(pred_norm.float(), ref_norm.float()).item()), 6),
        "rgb_l1": round(float((pred01 - ref01).abs().mean().item()), 5),
        "psnr_db": round(compute_psnr_01(pred01, ref01), 3),
        "ssim": round(compute_ssim_01(pred01, ref01), 5),
        "sharpness_ratio": round(compute_sharpness_ratio(pred01, ref01), 4),
        "hf_ratio": round(compute_high_freq_ratio(pred01, ref01), 4),
        "seam_ratio": round(compute_patch_seam_ratio(pred01, patch_size=patch_size), 4),
    }


# ---------------------------------------------------------------------------
# Geometric & Codebook Metrics (exact mirrors of geolip-svae)
# ---------------------------------------------------------------------------

def effective_rank_svae(S: torch.Tensor) -> torch.Tensor:
    p = S / (S.sum(dim=-1, keepdim=True) + 1e-8)
    p = p.clamp(min=1e-8)
    return (-(p * p.log()).sum(dim=-1)).exp()


def cayley_menger_vol2(points: torch.Tensor) -> torch.Tensor:
    B, N, _ = points.shape
    pts = points.double()
    gram = torch.bmm(pts, pts.transpose(1, 2))
    norms = torch.diagonal(gram, dim1=1, dim2=2)
    d2 = F.relu(norms.unsqueeze(2) + norms.unsqueeze(1) - 2.0 * gram)
    cm = torch.zeros(B, N + 1, N + 1, device=points.device, dtype=torch.float64)
    cm[:, 0, 1:] = 1.0
    cm[:, 1:, 0] = 1.0
    cm[:, 1:, 1:] = d2
    k = N - 1
    sign = (-1.0) ** (k + 1)
    fact = math.factorial(k)
    return sign * torch.linalg.det(cm) / ((2 ** k) * (fact ** 2))


def cv_of_matrix(emb: torch.Tensor, n_samples: int = 200, seed: int = 42) -> float:
    if emb.dim() != 2 or emb.shape[0] < 5:
        return 0.0
    pool = min(int(emb.shape[0]), 512)
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.stack([torch.randperm(pool, generator=g)[:5] for _ in range(n_samples)]).to(emb.device)
    vol2 = cayley_menger_vol2(emb[:pool][idx])
    valid = vol2 > 1e-20
    if int(valid.sum().item()) < 10:
        return 0.0
    vols = vol2[valid].sqrt()
    return float((vols.std() / (vols.mean() + 1e-8)).item())


def _canonicalize_sign(v: torch.Tensor) -> torch.Tensor:
    for k in range(v.shape[0]):
        if v[k].abs() > 1e-6:
            return -v if v[k] < 0 else v
    return v


def probe_u5_projective_codebook(
    M_batches: torch.Tensor,
    threshold: float = -0.9,
    uniform_samples: int = 2048,
    seed: int = 0,
) -> Dict[str, Any]:
    """Canonical U5 projective-axis codebook probe on RP^(D-1)."""
    M_mean = M_batches.detach().float().cpu().mean(dim=0)  # [V, D]
    V, D = int(M_mean.shape[0]), int(M_mean.shape[1])
    row_norms = M_mean.norm(dim=1)
    unit = M_mean / row_norms.unsqueeze(1).clamp_min(1e-12)
    cosines = unit @ unit.T
    cosines.fill_diagonal_(1.0)

    claimed = [False] * V
    pairs: List[Tuple[int, int]] = []
    candidates = []
    for i in range(V):
        best_j = int(cosines[i].argmin())
        best_cos = float(cosines[i, best_j])
        if best_cos < threshold:
            candidates.append((best_cos, i, best_j))
    candidates.sort()
    for _c, i, j in candidates:
        if claimed[i] or claimed[j]:
            continue
        if int(cosines[j].argmin()) == i or float(cosines[j, i]) < threshold:
            pairs.append((min(i, j), max(i, j)))
            claimed[i] = True
            claimed[j] = True
    unpaired = [i for i in range(V) if not claimed[i]]

    reps = []
    for i, j in pairs:
        merged = unit[i] - unit[j]
        merged = merged / merged.norm().clamp_min(1e-12)
        reps.append(_canonicalize_sign(merged))
    for i in unpaired:
        reps.append(_canonicalize_sign(unit[i].clone()))
    axes = torch.stack(reps, dim=0)

    a_unit = axes / axes.norm(dim=1, keepdim=True).clamp_min(1e-12)
    a_cos = (a_unit @ a_unit.T).clamp(-1.0, 1.0)
    a_ang = torch.acos(a_cos.abs())
    iu = torch.triu_indices(axes.shape[0], axes.shape[0], offset=1)
    obs_angle = float(a_ang[iu[0], iu[1]].mean().item())

    g = torch.Generator().manual_seed(seed)
    pts = torch.randn(uniform_samples, D, generator=g)
    pts = pts / pts.norm(dim=1, keepdim=True).clamp_min(1e-12)
    u_cos = (pts @ pts.T).clamp(-1.0, 1.0)
    u_ang = torch.acos(u_cos.abs())
    iu_u = torch.triu_indices(uniform_samples, uniform_samples, offset=1)
    unif_angle = float(u_ang[iu_u[0], iu_u[1]].mean().item())

    dev = obs_angle - unif_angle
    return {
        "V": V,
        "D": D,
        "n_axes": int(axes.shape[0]),
        "n_pairs": len(pairs),
        "n_unpaired": len(unpaired),
        "pair_frac": round(2.0 * len(pairs) / max(V, 1), 4),
        "mean_agg_row_norm": round(float(row_norms.mean().item()), 4),
        "min_cosine_median": round(float(cosines.min(dim=1).values.median().item()), 4),
        "mean_projective_angle": round(obs_angle, 5),
        "uniform_baseline": round(unif_angle, 5),
        "deviation": round(dev, 5),
        "is_projective_clean": bool(abs(dev) < 0.05),
    }


def batched_procrustes_align(A: torch.Tensor, B: torch.Tensor) -> Tuple[torch.Tensor, float, float]:
    A_d = A.double()
    B_d = B.double()
    M = torch.bmm(A_d.transpose(1, 2), B_d)
    U, _, Vh = torch.linalg.svd(M)
    R = torch.bmm(U, Vh)
    diff = torch.bmm(A_d, R) - B_d
    rel_err = float((diff.norm(dim=(1, 2)) / (B_d.norm(dim=(1, 2)) + 1e-12)).mean().item())
    eye = torch.eye(A.shape[-1], device=A.device, dtype=torch.float64).unsqueeze(0)
    r_dist = float((R - eye).norm(dim=(1, 2)).mean().item())
    return R.to(A.dtype), rel_err, r_dist


# ---------------------------------------------------------------------------
# Weight Drift & Alpha Profile Audits
# ---------------------------------------------------------------------------

def _module_group(key: str) -> str:
    if key.startswith("enc_in"):
        return "enc_in"
    if key.startswith("enc_blocks"):
        parts = key.split(".")
        return f"enc_blocks.{parts[1]}" if len(parts) > 1 else "enc_blocks"
    if key.startswith("enc_out"):
        return "enc_out"
    if key.startswith("cross_attn"):
        parts = key.split(".")
        return f"cross_attn.{parts[1]}" if len(parts) > 1 else "cross_attn"
    if key.startswith("dec_in"):
        return "dec_in"
    if key.startswith("dec_blocks"):
        parts = key.split(".")
        return f"dec_blocks.{parts[1]}" if len(parts) > 1 else "dec_blocks"
    if key.startswith("dec_out"):
        return "dec_out"
    if key.startswith("boundary_smooth"):
        return "boundary_smooth"
    return "other"


def compute_weight_drift(model_a: nn.Module, model_b: nn.Module) -> Dict[str, Any]:
    sd_a = model_a.state_dict()
    sd_b = model_b.state_dict()
    groups: Dict[str, Dict[str, float]] = {}
    summary_buckets: Dict[str, Dict[str, float]] = {
        "encoder_total": {"diff2": 0.0, "a2": 0.0, "b2": 0.0, "dot": 0.0},
        "cross_attn_total": {"diff2": 0.0, "a2": 0.0, "b2": 0.0, "dot": 0.0},
        "decoder_total": {"diff2": 0.0, "a2": 0.0, "b2": 0.0, "dot": 0.0},
        "boundary_total": {"diff2": 0.0, "a2": 0.0, "b2": 0.0, "dot": 0.0},
        "all_params": {"diff2": 0.0, "a2": 0.0, "b2": 0.0, "dot": 0.0},
    }

    for k, wa in sd_a.items():
        if k not in sd_b or not wa.is_floating_point():
            continue
        a = wa.detach().double().reshape(-1)
        b = sd_b[k].detach().double().reshape(-1)
        diff2 = float((b - a).pow(2).sum().item())
        a2 = float(a.pow(2).sum().item())
        b2 = float(b.pow(2).sum().item())
        dot = float((a * b).sum().item())

        grp = _module_group(k)
        g_acc = groups.setdefault(grp, {"diff2": 0.0, "a2": 0.0, "b2": 0.0, "dot": 0.0})
        g_acc["diff2"] += diff2
        g_acc["a2"] += a2
        g_acc["b2"] += b2
        g_acc["dot"] += dot

        if grp.startswith("enc"):
            bk = "encoder_total"
        elif grp.startswith("cross_attn"):
            bk = "cross_attn_total"
        elif grp.startswith("dec"):
            bk = "decoder_total"
        elif grp.startswith("boundary"):
            bk = "boundary_total"
        else:
            bk = None
        for target_bk in ([bk, "all_params"] if bk else ["all_params"]):
            summary_buckets[target_bk]["diff2"] += diff2
            summary_buckets[target_bk]["a2"] += a2
            summary_buckets[target_bk]["b2"] += b2
            summary_buckets[target_bk]["dot"] += dot

    def _finalize(acc: Dict[str, float]) -> Dict[str, float]:
        l2_diff = math.sqrt(max(acc["diff2"], 0.0))
        na = math.sqrt(max(acc["a2"], 1e-30))
        nb = math.sqrt(max(acc["b2"], 1e-30))
        return {
            "rel_l2": round(l2_diff / na, 5),
            "cos_sim": round(acc["dot"] / (na * nb), 5),
            "l2_diff": round(l2_diff, 4),
            "norm_a": round(na, 4),
            "norm_b": round(nb, 4),
        }

    return {
        "by_module": {k: _finalize(v) for k, v in groups.items()},
        "summary": {k: _finalize(v) for k, v in summary_buckets.items()},
    }


def extract_alpha_profile(model: AuditPatchSVAE) -> Dict[str, Any]:
    layers = []
    for idx, layer in enumerate(model.cross_attn):
        a = layer.alpha.detach().float().cpu().tolist()
        layers.append(
            {
                "layer": idx,
                "mean": round(float(np.mean(a)), 5),
                "std": round(float(np.std(a)), 5),
                "min": round(float(np.min(a)), 5),
                "max": round(float(np.max(a)), 5),
                "argmax_mode": int(np.argmax(a)),
                "values": [round(float(x), 5) for x in a],
            }
        )
    return {"layers": layers}


# ---------------------------------------------------------------------------
# Noise & Real Image Datasets (exact Cell-14 & diagnostic.py definitions)
# ---------------------------------------------------------------------------

def _pink_noise(shape: Tuple[int, ...], gen: torch.Generator) -> torch.Tensor:
    w = torch.randn(shape, generator=gen)
    S = torch.fft.rfft2(w)
    h, ww = shape[-2], shape[-1]
    fy = torch.fft.fftfreq(h).unsqueeze(-1).expand(-1, ww // 2 + 1)
    fx = torch.fft.rfftfreq(ww).unsqueeze(0).expand(h, -1)
    return torch.fft.irfft2(S / torch.sqrt(fx ** 2 + fy ** 2).clamp(min=1e-8), s=(h, ww))


def _brown_noise(shape: Tuple[int, ...], gen: torch.Generator) -> torch.Tensor:
    w = torch.randn(shape, generator=gen)
    S = torch.fft.rfft2(w)
    h, ww = shape[-2], shape[-1]
    fy = torch.fft.fftfreq(h).unsqueeze(-1).expand(-1, ww // 2 + 1)
    fx = torch.fft.rfftfreq(ww).unsqueeze(0).expand(h, -1)
    return torch.fft.irfft2(S / (fx ** 2 + fy ** 2).clamp(min=1e-8), s=(h, ww))


def generate_16_noise(noise_type: int, n: int, s: int = 128, seed: int = 42) -> torch.Tensor:
    rng = np.random.RandomState(seed + noise_type)
    gen = torch.Generator().manual_seed(seed + noise_type * 101)
    imgs = []
    for _ in range(n):
        if noise_type == 0:
            img = torch.randn((3, s, s), generator=gen)
        elif noise_type == 1:
            img = torch.rand((3, s, s), generator=gen) * 2.0 - 1.0
        elif noise_type == 2:
            img = (torch.rand((3, s, s), generator=gen) - 0.5) * 4.0
        elif noise_type == 3:
            lam = float(rng.uniform(0.5, 20.0))
            img = torch.poisson(torch.full((3, s, s), lam), generator=gen) / lam - 1.0
        elif noise_type == 4:
            img = _pink_noise((3, s, s), gen)
            img = img / (img.std() + 1e-8)
        elif noise_type == 5:
            img = _brown_noise((3, s, s), gen)
            img = img / (img.std() + 1e-8)
        elif noise_type == 6:
            r = torch.rand((3, s, s), generator=gen)
            img = torch.where(r > 0.5, torch.full((3, s, s), 2.0), torch.full((3, s, s), -2.0))
            img = img + torch.randn((3, s, s), generator=gen) * 0.1
        elif noise_type == 7:
            img = torch.randn((3, s, s), generator=gen) * (torch.rand((3, s, s), generator=gen) > 0.9).float() * 3.0
        elif noise_type == 8:
            b = int(rng.randint(2, 16))
            sm = torch.randn((3, s // b + 1, s // b + 1), generator=gen)
            img = F.interpolate(sm.unsqueeze(0), size=s, mode="nearest").squeeze(0)
        elif noise_type == 9:
            gy = torch.linspace(-2, 2, s).unsqueeze(1).expand(s, s)
            gx = torch.linspace(-2, 2, s).unsqueeze(0).expand(s, s)
            a = float(rng.uniform(0, 2 * math.pi))
            img = (math.cos(a) * gx + math.sin(a) * gy).unsqueeze(0).expand(3, -1, -1)
            img = img + torch.randn((3, s, s), generator=gen) * 0.5
        elif noise_type == 10:
            cs = int(rng.randint(2, 16))
            cy = torch.arange(s) // cs
            cx = torch.arange(s) // cs
            checker = ((cy.unsqueeze(1) + cx.unsqueeze(0)) % 2).float() * 2.0 - 1.0
            img = checker.unsqueeze(0).expand(3, -1, -1) + torch.randn((3, s, s), generator=gen) * 0.3
        elif noise_type == 11:
            alpha = float(rng.uniform(0.2, 0.8))
            img = alpha * torch.randn((3, s, s), generator=gen) + (1.0 - alpha) * (
                torch.rand((3, s, s), generator=gen) * 2.0 - 1.0
            )
        elif noise_type == 12:
            img = torch.zeros(3, s, s)
            h2 = s // 2
            img[:, :h2, :h2] = torch.randn((3, h2, h2), generator=gen)
            img[:, :h2, h2:] = torch.rand((3, h2, h2), generator=gen) * 2.0 - 1.0
            img[:, h2:, :h2] = _pink_noise((3, h2, h2), gen) / 2.0
            r = torch.rand((3, h2, h2), generator=gen)
            img[:, h2:, h2:] = torch.where(r > 0.5, torch.ones(3, h2, h2), -torch.ones(3, h2, h2))
        elif noise_type == 13:
            img = torch.tan(math.pi * (torch.rand((3, s, s), generator=gen) - 0.5)).clamp(-3.0, 3.0)
        elif noise_type == 14:
            u = torch.rand((3, s, s), generator=gen).clamp(min=1e-7, max=1.0 - 1e-7)
            img = -torch.log(1.0 - u) - 1.0
        elif noise_type == 15:
            u = torch.rand((3, s, s), generator=gen) - 0.5
            img = -torch.sign(u) * torch.log1p(-2.0 * u.abs().clamp(max=0.499999))
        else:
            img = torch.randn((3, s, s), generator=gen)
        imgs.append(img.clamp(-4.0, 4.0))
    return torch.stack(imgs)


def cell14_random_noise(images: torch.Tensor, seed: int = 1234) -> torch.Tensor:
    B, C, H, W = images.shape
    gen = torch.Generator(device=images.device).manual_seed(seed)
    sigma = torch.empty((B, 1, 1, 1), device=images.device).uniform_(0.05, 1.5, generator=gen)
    noise = torch.randn(images.shape, device=images.device, dtype=images.dtype, generator=gen) * sigma
    sp_mask = torch.rand((B,), device=images.device, generator=gen) < 0.2
    if sp_mask.any():
        sc = int(sp_mask.sum().item())
        sp = torch.where(
            torch.rand((sc, C, H, W), device=images.device, generator=gen) > 0.5,
            torch.full((sc, C, H, W), 2.0, device=images.device),
            torch.full((sc, C, H, W), -2.0, device=images.device),
        ) * sigma[sp_mask] * 0.3
        noise[sp_mask] = noise[sp_mask] + sp
    return (images + noise).clamp(-4.0, 4.0)


def load_real_eval_images(n: int = 64, img_size: int = 128) -> Tuple[torch.Tensor, str]:
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    def _pil_to_tensor(pil_img) -> torch.Tensor:
        pil_img = pil_img.convert("RGB")
        if pil_img.size != (img_size, img_size):
            pil_img = pil_img.resize((img_size, img_size))
        arr = np.asarray(pil_img, dtype=np.float32) / 255.0
        t = torch.from_numpy(arr).permute(2, 0, 1)
        return (t - mean) / std

    for ds_id, split in [
        ("benjamin-paine/imagenet-1k-128x128", "validation"),
        ("zh-plus/tiny-imagenet", "valid"),
    ]:
        try:
            from datasets import load_dataset

            ds = load_dataset(ds_id, split=split, streaming=True)
            imgs = []
            for sample in ds:
                imgs.append(_pil_to_tensor(sample["image"]))
                if len(imgs) >= n:
                    break
            if len(imgs) >= min(n, 16):
                return torch.stack(imgs), f"{ds_id}:{split} (n={len(imgs)})"
        except Exception:
            continue

    gen = torch.Generator().manual_seed(777)
    imgs = []
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, img_size), torch.linspace(-1, 1, img_size), indexing="ij")
    for _ in range(n):
        f1, f2 = float(torch.rand(1, generator=gen) * 4 + 1), float(torch.rand(1, generator=gen) * 4 + 1)
        p1, p2 = float(torch.rand(1, generator=gen) * 6.28), float(torch.rand(1, generator=gen) * 6.28)
        base = torch.stack(
            [
                0.5 + 0.35 * torch.sin(f1 * xx + p1) * torch.cos(f2 * yy),
                0.5 + 0.35 * torch.cos(f2 * xx + p2),
                0.5 + 0.35 * torch.sin((f1 + f2) * 0.5 * (xx + yy) + p1),
            ],
            dim=0,
        ).clamp(0.0, 1.0)
        imgs.append((base - mean) / std)
    return torch.stack(imgs), f"synthetic_structured_fallback (n={n})"


@torch.no_grad()
def _batched_eval(model: AuditPatchSVAE, imgs: torch.Tensor, device: torch.device, bs: int = 16) -> Dict[str, torch.Tensor]:
    recons, Us, Ss, S_origs, Vts, Ms = [], [], [], [], [], []
    for i in range(0, imgs.shape[0], bs):
        batch = imgs[i : i + bs].to(device)
        out = model(batch)
        recons.append(out["recon"].cpu())
        Us.append(out["svd"]["U"].cpu())
        Ss.append(out["svd"]["S"].cpu())
        S_origs.append(out["svd"]["S_orig"].cpu())
        Vts.append(out["svd"]["Vt"].cpu())
        Ms.append(out["svd"]["M"].cpu())
    return {
        "recon": torch.cat(recons, dim=0),
        "U": torch.cat(Us, dim=0),
        "S": torch.cat(Ss, dim=0),
        "S_orig": torch.cat(S_origs, dim=0),
        "Vt": torch.cat(Vts, dim=0),
        "M": torch.cat(Ms, dim=0),
    }


def _spectral_stats(out: Dict[str, torch.Tensor], cv_seed: int = 42) -> Dict[str, float]:
    S = out["S"]
    S_orig = out["S_orig"]
    D = S.shape[-1]
    S_mean = S.mean(dim=(0, 1))
    erank = float(effective_rank_svae(S.reshape(-1, D)).mean().item())
    s_delta = float((S - S_orig).abs().mean().item())
    M_flat = out["M"].reshape(-1, out["M"].shape[-2], D)
    cvs = [cv_of_matrix(M_flat[i], n_samples=150, seed=cv_seed + i) for i in range(min(8, M_flat.shape[0]))]
    return {
        "S0": round(float(S_mean[0].item()), 4),
        "SD": round(float(S_mean[-1].item()), 4),
        "ratio": round(float((S_mean[0] / (S_mean[-1] + 1e-8)).item()), 4),
        "erank": round(erank, 4),
        "S_delta": round(s_delta, 5),
        "CV": round(float(np.mean(cvs)), 5),
    }


# ---------------------------------------------------------------------------
# Unified Recon-Quality Parity + Triton / Factored D=16 SVD Speed Benchmark
# ---------------------------------------------------------------------------

def _bench_triton_recon_parity_and_speed(
    gm_model: AuditPatchSVAE,
    real_imgs: torch.Tensor,
    noisy_s05: torch.Tensor,
    noisy_s10: torch.Tensor,
    device: torch.device,
    batch_size: int = 32,
    warmup: int = 3,
    iters: int = 10,
) -> Dict[str, Any]:
    """Evaluate BOTH real-image denoising recon parity (PSNR, SSIM, sharpness, seams, grad)
    AND live wall-clock speed (fwd & F+B at Cell-14 B=32) across all SVD engines.
    """
    orig_engine = gm_model.svd_engine
    eval_n = min(32, real_imgs.shape[0])
    clean_sub = real_imgs[:eval_n]
    n05_sub = noisy_s05[:eval_n]
    n10_sub = noisy_s10[:eval_n]

    # Build a B=batch_size timing tensor from real noisy images
    reps = (batch_size + n05_sub.shape[0] - 1) // n05_sub.shape[0]
    x_bench = n05_sub.repeat(reps, 1, 1, 1)[:batch_size].to(device)
    x_grad = n05_sub[:4].to(device)
    y_grad = clean_sub[:4].to(device)

    def _grad_probe(engine: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Measure deterministic IEEE-FP32 recon, S, isolated SVD dM grad, and e2e encoder grad.

        cuDNN Conv2d backward (BoundarySmooth) uses non-deterministic atomicAdd on CUDA and A100
        TF32 rounds sign-flipped U @ diag(S) @ Vt by ~7e-4, which otherwise causes even
        torch_svd_fp64 vs itself to show ~2e-4 gradient jitter. We isolate deterministic IEEE-FP32
        strictly inside the gradient parity probe (speed timing runs in full production mode).
        """
        gm_model.svd_engine = engine
        gm_model.train()
        gm_model.zero_grad(set_to_none=True)
        prev_det = torch.backends.cudnn.deterministic
        prev_bench = torch.backends.cudnn.benchmark
        try:
            if device.type == "cuda":
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
            with ieee_fp32_matmul(True):
                # 1) Full end-to-end training gradient (enc_out.weight.grad)
                out = gm_model(x_grad)
                loss = F.mse_loss(out["recon"], y_grad)
                loss.backward()
                g_enc = gm_model.enc_out.weight.grad.detach().clone()
                rec_det = out["recon"].detach().clone()
                s_det = out["svd"]["S"].detach().clone()

                # 2) Isolated SVD backward gradient dM on real encoder output M (zero downstream noise)
                # Uses non-trivial spectral modulation S_i * S_gate (mirroring SpectralCrossAttention)
                # so off-diagonal factored sum-difference VJP coupling is fully load-bearing.
                M_in = out["svd"]["M"].detach().reshape(-1, gm_model.matrix_v, gm_model.D).clone().requires_grad_(True)
                U_i, S_i, Vt_i = gm_model._run_svd(M_in)
                gen_w = torch.Generator(device="cpu").manual_seed(9991)
                W_m = torch.randn(M_in.shape, generator=gen_w).to(device=M_in.device, dtype=M_in.dtype)
                W_s = torch.randn(S_i.shape, generator=gen_w).to(device=S_i.device, dtype=S_i.dtype)
                S_gate = 1.0 + 0.15 * torch.tanh(W_s)
                M_mod = torch.bmm(U_i * (S_i * S_gate).unsqueeze(1), Vt_i)
                ((M_mod * W_m).sum() + (S_i * W_s).sum()).backward()
                g_svd = M_in.grad.detach().clone()
        finally:
            if device.type == "cuda":
                torch.backends.cudnn.deterministic = prev_det
                torch.backends.cudnn.benchmark = prev_bench
        return rec_det, s_det, g_svd, g_enc

    from .kernels import HAS_TRITON_HJACOBI, HAS_TRITON_JACOBI16

    engines = ["torch_svd_fp64", "gram_eigh_fp64", "triton_factored_fp64", "torch_svd_fp32", "triton_factored_fp32"]
    if device.type == "cuda" and HAS_TRITON_JACOBI16:
        engines = [
            "torch_svd_fp64",
            "gram_eigh_fp64",
            "triton_factored_fp64",
            "triton_jacobi16_fp64",
            "triton_bjacobi16_fp64",
            *(["triton_hjacobi16_fp64"] if HAS_TRITON_HJACOBI else []),
            "torch_svd_fp32",
            "triton_factored_fp32",
            "triton_jacobi16_fp32",
            "triton_bjacobi16_fp32",
            *(["triton_hjacobi16_fp32"] if HAS_TRITON_HJACOBI else []),
        ]
    ref_r_g, ref_S_g, ref_svd_grad, ref_grad = _grad_probe("torch_svd_fp64")

    # Eval recon quality on real noisy images for reference engine
    gm_model.eval()
    gm_model.svd_engine = "torch_svd_fp64"
    ref_out05 = _batched_eval(gm_model, n05_sub, device)
    ref_out10 = _batched_eval(gm_model, n10_sub, device)
    ref_m05 = recon_quality_metrics(ref_out05["recon"], clean_sub)
    ref_m10 = recon_quality_metrics(ref_out10["recon"], clean_sub)

    rows: List[Dict[str, Any]] = []
    timings_fwd: Dict[str, float] = {}
    timings_fb: Dict[str, float] = {}
    saved_recons_s05: Dict[str, torch.Tensor] = {}

    for eng in engines:
        r_g, s_g, g_svd, g_e = _grad_probe(eng)
        recon_max_diff = float((r_g - ref_r_g).abs().max().item())
        s_max_diff = float((s_g - ref_S_g).abs().max().item())
        svd_grad_rel = float((g_svd - ref_svd_grad).abs().max().item() / (ref_svd_grad.abs().max().item() + 1e-12))
        grad_rel_err = float((g_e - ref_grad).abs().max().item() / (ref_grad.abs().max().item() + 1e-12))

        gm_model.eval()
        gm_model.svd_engine = eng
        out05 = _batched_eval(gm_model, n05_sub, device)
        out10 = _batched_eval(gm_model, n10_sub, device)
        saved_recons_s05[eng] = out05["recon"]
        m05 = recon_quality_metrics(out05["recon"], clean_sub)
        m10 = recon_quality_metrics(out10["recon"], clean_sub)

        d_psnr05 = abs(m05["psnr_db"] - ref_m05["psnr_db"])
        d_ssim05 = abs(m05["ssim"] - ref_m05["ssim"])
        d_psnr10 = abs(m10["psnr_db"] - ref_m10["psnr_db"])
        is_fp64 = "fp64" in eng
        parity_ok = (
            d_psnr05 < (1e-3 if is_fp64 else 1e-2)
            and d_ssim05 < (1e-4 if is_fp64 else 1e-3)
            and d_psnr10 < (1e-3 if is_fp64 else 1e-2)
            and svd_grad_rel < (1e-4 if is_fp64 else 5e-3)
            and grad_rel_err < (1e-4 if is_fp64 else 5e-3)
        )

        # Inference fwd timing (B=batch_size, normal production CUDA mode)
        with torch.no_grad():
            for _ in range(warmup):
                _ = gm_model(x_bench)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = gm_model(x_bench)
            if device.type == "cuda":
                torch.cuda.synchronize()
            fwd_ms = (time.perf_counter() - t0) * 1000.0 / iters

        # Training F+B timing (B=batch_size, normal production CUDA mode)
        gm_model.train()
        for _ in range(warmup):
            gm_model.zero_grad(set_to_none=True)
            gm_model(x_bench)["recon"].pow(2).mean().backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            gm_model.zero_grad(set_to_none=True)
            gm_model(x_bench)["recon"].pow(2).mean().backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
        fb_ms = (time.perf_counter() - t0) * 1000.0 / iters

        # CUDA-Graph captured end-to-end PatchSVAE F+B timing on pure-Triton engines (zero cuSOLVER!)
        cg_fb_ms = -1.0
        cg_speedup = 0.0
        if device.type == "cuda" and eng.startswith("triton_"):
            try:
                x_static = x_bench.detach().clone()
                s_cap = torch.cuda.Stream()
                s_cap.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s_cap):
                    for _ in range(3):
                        gm_model.zero_grad(set_to_none=False)
                        gm_model(x_static)["recon"].pow(2).mean().backward()
                torch.cuda.current_stream().wait_stream(s_cap)
                torch.cuda.synchronize()

                g_gm = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_gm):
                    gm_model.zero_grad(set_to_none=False)
                    gm_model(x_static)["recon"].pow(2).mean().backward()
                torch.cuda.synchronize()
                for _ in range(warmup):
                    g_gm.replay()
                torch.cuda.synchronize()
                t0_cg = time.perf_counter()
                cg_iters = max(iters, 15)
                for _ in range(cg_iters):
                    g_gm.replay()
                torch.cuda.synchronize()
                cg_fb_ms = (time.perf_counter() - t0_cg) * 1000.0 / cg_iters
                cg_speedup = timings_fb["torch_svd_fp64"] / max(cg_fb_ms, 1e-6)
                del g_gm, x_static
            except Exception:
                cg_fb_ms = -1.0
                cg_speedup = 0.0

        timings_fwd[eng] = fwd_ms
        timings_fb[eng] = fb_ms
        rows.append(
            {
                "svd_engine": eng,
                "fwd_ms": round(fwd_ms, 2),
                "fb_ms": round(fb_ms, 2),
                "fb_speedup": round(timings_fb["torch_svd_fp64"] / max(fb_ms, 1e-6), 2),
                "cg_fb_ms": round(cg_fb_ms, 2) if cg_fb_ms > 0 else None,
                "cg_speedup": round(cg_speedup, 2) if cg_fb_ms > 0 else None,
                "psnr_s05": m05["psnr_db"],
                "dPSNR_s05": round(d_psnr05, 5),
                "ssim_s05": m05["ssim"],
                "psnr_s10": m10["psnr_db"],
                "sharp_s05": m05["sharpness_ratio"],
                "seam_s10": m10["seam_ratio"],
                "recon_diff": float(f"{recon_max_diff:.2e}"),
                "svd_grad_rel": float(f"{svd_grad_rel:.2e}"),
                "grad_rel": float(f"{grad_rel_err:.2e}"),
                "parity": "PASS" if parity_ok else "FAIL",
            }
        )

    gm_model.svd_engine = orig_engine
    gm_model.zero_grad(set_to_none=True)
    gm_model.eval()
    return {
        "batch_size": batch_size,
        "n_patches": batch_size * 64,
        "eval_images": eval_n,
        "all_parity_pass": all(r["parity"] == "PASS" for r in rows),
        "rows": rows,
        "_recons_s05": saved_recons_s05,
    }


def _save_recon_visual_grid(
    out_path: str,
    columns: Sequence[Tuple[str, torch.Tensor]],
    n_rows: int = 4,
) -> Optional[str]:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return None
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    pad, header_h, sz = 4, 24, 128
    n_rows = min(n_rows, columns[0][1].shape[0])
    W = len(columns) * (sz + pad) + pad
    H = header_h + n_rows * (sz + pad) + pad
    canvas = Image.new("RGB", (W, H), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    for ci, (title, tens_norm) in enumerate(columns):
        x0 = pad + ci * (sz + pad)
        draw.text((x0 + 3, 5), title[:19], fill=(235, 235, 240))
        img01 = denorm_imagenet_01(tens_norm[:n_rows].cpu())
        for ri in range(n_rows):
            y0 = header_h + pad + ri * (sz + pad)
            arr = (img01[ri].permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
            canvas.paste(Image.fromarray(arr), (x0, y0))
    canvas.save(out_path)
    return out_path


# ---------------------------------------------------------------------------
# Master Grandmaster v30 Audit Entrypoint
# ---------------------------------------------------------------------------

def run_grandmaster_audit(
    *,
    n_images: int = 64,
    n_noise_per_type: int = 16,
    sigmas: Sequence[float] = (0.0, 0.1, 0.2, 0.5, 0.8, 1.0, 1.5, 2.0),
    include_trajectory: bool = True,
    bench_batch_size: int = 32,
    parity_speed_only: bool = False,
    artifact_dir: Optional[str] = None,
    profile: Optional[GPUProfile] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run complete recon-quality parity + Triton D=16 audit on `v30_grandmaster` vs `v16` & `v12`."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    profile = profile or detect_gpu_profile()

    if parity_speed_only:
        if verbose:
            print(f"[GRANDMASTER AUDIT] Fast Parity + Triton D=16 Speed Gate on {device}...")
        grandmaster, g_meta = load_svae_checkpoint_from_hf("v30_grandmaster/checkpoints/best.pt", device)
        real_imgs, dataset_label = load_real_eval_images(n=min(n_images, 32), img_size=128)
        g05 = torch.Generator().manual_seed(2026 + 500)
        g10 = torch.Generator().manual_seed(2026 + 1000)
        noisy_s05 = (real_imgs + torch.randn(real_imgs.shape, generator=g05) * 0.5).clamp(-4.0, 4.0)
        noisy_s10 = (real_imgs + torch.randn(real_imgs.shape, generator=g10) * 1.0).clamp(-4.0, 4.0)
        triton_bench = _bench_triton_recon_parity_and_speed(
            grandmaster,
            real_imgs=real_imgs,
            noisy_s05=noisy_s05,
            noisy_s10=noisy_s10,
            device=device,
            batch_size=bench_batch_size,
        )
        triton_bench.pop("_recons_s05", None)
        md = (
            f"# Grandmaster (`v30_grandmaster`) Recon-Quality Parity + Triton-SVD Speed Gate ({profile.device_name})\n\n"
            f"- Dataset: `{dataset_label}`\n\n"
            + format_markdown_table(triton_bench["rows"])
        )
        return {
            "passed": bool(triton_bench["all_parity_pass"]),
            "dataset": dataset_label,
            "checkpoints": {"v30_grandmaster": g_meta},
            "triton_grandmaster_bench": triton_bench,
            "markdown_table": md,
        }

    if verbose:
        print(f"[GRANDMASTER AUDIT] Loading Fresnel v12, Johanna v16, Grandmaster v30 on {device}...")

    fresnel, f_meta = load_svae_checkpoint_from_hf("v12_imagenet128/checkpoints/best.pt", device)
    johanna, j_meta = load_svae_checkpoint_from_hf("v16_johanna_omega/checkpoints/best.pt", device)
    grandmaster, g_meta = load_svae_checkpoint_from_hf("v30_grandmaster/checkpoints/best.pt", device)

    # 1. Weight drift & trajectory
    drift_j_to_gm = compute_weight_drift(johanna, grandmaster)
    drift_f_to_gm = compute_weight_drift(fresnel, grandmaster)
    drift_f_to_j = compute_weight_drift(fresnel, johanna)

    trajectory_rows: List[Dict[str, Any]] = []
    if include_trajectory:
        for label, hf_file in [
            ("ep05", "v30_grandmaster/checkpoints/epoch_0005.pt"),
            ("ep25", "v30_grandmaster/checkpoints/epoch_0025.pt"),
            ("best_ep44", "v30_grandmaster/checkpoints/best.pt"),
            ("ep50", "v30_grandmaster/checkpoints/epoch_0050.pt"),
        ]:
            if label == "best_ep44":
                m_t, meta_t = grandmaster, g_meta
            else:
                m_t, meta_t = load_svae_checkpoint_from_hf(hf_file, device)
            dj = compute_weight_drift(johanna, m_t)["summary"]
            df = compute_weight_drift(fresnel, m_t)["summary"]
            trajectory_rows.append(
                {
                    "ckpt": label,
                    "epoch": meta_t.get("epoch"),
                    "saved_val_noisy": meta_t.get("val_recon"),
                    "saved_val_clean": meta_t.get("val_clean_recon"),
                    "enc_drift_from_v16": dj["encoder_total"]["rel_l2"],
                    "xattn_drift_from_v16": dj["cross_attn_total"]["rel_l2"],
                    "dec_drift_from_v16": dj["decoder_total"]["rel_l2"],
                    "bnd_drift_from_v16": dj["boundary_total"]["rel_l2"],
                    "all_drift_from_v16": dj["all_params"]["rel_l2"],
                    "enc_cos_v16": dj["encoder_total"]["cos_sim"],
                    "dec_cos_v16": dj["decoder_total"]["cos_sim"],
                    "all_cos_v12": df["all_params"]["cos_sim"],
                }
            )
            if label != "best_ep44":
                del m_t
        cleanup_gpu()

    # 2. Alpha profiles
    alpha_profiles = {
        "v12_fresnel": extract_alpha_profile(fresnel),
        "v16_johanna": extract_alpha_profile(johanna),
        "v30_grandmaster": extract_alpha_profile(grandmaster),
    }

    # 3. Real images clean + Gaussian sigma curve + true RGB quality metrics (PSNR/SSIM/sharpness/HF/seams)
    if verbose:
        print(f"[GRANDMASTER AUDIT] Loading {n_images} real 128x128 validation images...")
    real_imgs, dataset_label = load_real_eval_images(n=n_images, img_size=128)
    f_clean = _batched_eval(fresnel, real_imgs, device)
    j_clean = _batched_eval(johanna, real_imgs, device)
    g_clean = _batched_eval(grandmaster, real_imgs, device)

    clean_spectral_summary = {
        "v12_fresnel": {**recon_quality_metrics(f_clean["recon"], real_imgs), **_spectral_stats(f_clean)},
        "v16_johanna": {
            **recon_quality_metrics(j_clean["recon"], real_imgs),
            "mse_vs_fresnel": round(float(F.mse_loss(j_clean["recon"], f_clean["recon"]).item()), 6),
            **_spectral_stats(j_clean),
        },
        "v30_grandmaster": {
            **recon_quality_metrics(g_clean["recon"], real_imgs),
            "mse_vs_fresnel": round(float(F.mse_loss(g_clean["recon"], f_clean["recon"]).item()), 6),
            "omega_mse_vs_fresnel": round(float(F.mse_loss(g_clean["S"], f_clean["S"]).item()), 6),
            **_spectral_stats(g_clean),
        },
    }

    sigma_rows: List[Dict[str, Any]] = []
    cached_noisy: Dict[float, Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]] = {}
    for sig in sigmas:
        sig_f = float(sig)
        if sig_f == 0.0:
            noisy = real_imgs
            g_out, j_out, f_n_out = g_clean, j_clean, f_clean
        else:
            gen = torch.Generator().manual_seed(2026 + int(round(sig_f * 1000)))
            noisy = (real_imgs + torch.randn(real_imgs.shape, generator=gen) * sig_f).clamp(-4.0, 4.0)
            g_out = _batched_eval(grandmaster, noisy, device)
            j_out = _batched_eval(johanna, noisy, device)
            f_n_out = _batched_eval(fresnel, noisy, device)
        if sig_f in (0.2, 0.5, 1.0, 1.5):
            cached_noisy[sig_f] = (noisy, g_out, j_out)

        m_in = recon_quality_metrics(noisy, real_imgs)
        m_gm = recon_quality_metrics(g_out["recon"], real_imgs)
        m_j = recon_quality_metrics(j_out["recon"], real_imgs)
        m_f = recon_quality_metrics(f_n_out["recon"], real_imgs)
        gm_vs_fresnel = float(F.mse_loss(g_out["recon"], f_clean["recon"]).item())
        gm_omega_mse = float(F.mse_loss(g_out["S"], f_clean["S"]).item())
        g_spec = _spectral_stats(g_out)
        sigma_rows.append(
            {
                "sigma": sig_f,
                "in_psnr": m_in["psnr_db"] if sig_f > 0 else 120.0,
                "in_ssim": m_in["ssim"] if sig_f > 0 else 1.0,
                "gm_norm_mse": m_gm["norm_mse"],
                "gm_vs_fresnel": round(gm_vs_fresnel, 5),
                "gm_psnr": m_gm["psnr_db"],
                "psnr_gain": round(m_gm["psnr_db"] - m_in["psnr_db"], 2) if sig_f > 0 else 0.0,
                "gm_ssim": m_gm["ssim"],
                "gm_sharp": m_gm["sharpness_ratio"],
                "gm_hf": m_gm["hf_ratio"],
                "gm_seam": m_gm["seam_ratio"],
                "johanna_psnr": m_j["psnr_db"],
                "fresnel_psnr": m_f["psnr_db"],
                "gm_omega_mse": round(gm_omega_mse, 6),
                "gm_erank": g_spec["erank"],
            }
        )

    # Cell-14 exact mixed random_noise distribution
    noisy_c14 = cell14_random_noise(real_imgs.to(device), seed=1234).cpu()
    g_c14 = _batched_eval(grandmaster, noisy_c14, device)
    c14_metrics = {
        "input": recon_quality_metrics(noisy_c14, real_imgs),
        "grandmaster": recon_quality_metrics(g_c14["recon"], real_imgs),
        "gm_vs_fresnel": round(float(F.mse_loss(g_c14["recon"], f_clean["recon"]).item()), 5),
        "gm_omega_mse_vs_fresnel": round(float(F.mse_loss(g_c14["S"], f_clean["S"]).item()), 6),
        **_spectral_stats(g_c14),
    }

    # Iterative multi-pass stability (k = 1, 2, 3, 5) at sigma = 0.5 and 1.0
    multipass_rows: List[Dict[str, Any]] = []
    gm_2pass_recons: Dict[float, torch.Tensor] = {}
    for sig_f in (0.5, 1.0):
        cur = cached_noisy[sig_f][0]
        for k in range(1, 6):
            cur = _batched_eval(grandmaster, cur, device)["recon"]
            if k == 2:
                gm_2pass_recons[sig_f] = cur
            if k in (1, 2, 3, 5):
                mk = recon_quality_metrics(cur, real_imgs)
                multipass_rows.append(
                    {
                        "sigma": sig_f,
                        "passes": k,
                        "psnr_db": mk["psnr_db"],
                        "ssim": mk["ssim"],
                        "sharpness": mk["sharpness_ratio"],
                        "hf_ratio": mk["hf_ratio"],
                        "seam_ratio": mk["seam_ratio"],
                        "norm_mse": mk["norm_mse"],
                    }
                )

    # 4. 6-way mechanistic bottleneck decomposition at sigma = 0.5 & 1.0
    decomp_rows: List[Dict[str, Any]] = []
    no_xattn_recon_s05 = None
    gh = gw = 128 // 16
    sub_n = min(32, real_imgs.shape[0])
    with torch.no_grad():
        clean_sub = real_imgs[:sub_n]
        for sig_f in (0.5, 1.0):
            _, g_o, _ = cached_noisy[sig_f]
            r_full = g_o["recon"][:sub_n]
            r_no_x = grandmaster.decode_from_svd(
                g_o["U"][:sub_n].to(device), g_o["S_orig"][:sub_n].to(device), g_o["Vt"][:sub_n].to(device), gh, gw
            ).cpu()
            if sig_f == 0.5:
                no_xattn_recon_s05 = r_no_x
            r_gm_cS = grandmaster.decode_from_svd(
                g_o["U"][:sub_n].to(device), g_clean["S"][:sub_n].to(device), g_o["Vt"][:sub_n].to(device), gh, gw
            ).cpu()
            r_f_cS = grandmaster.decode_from_svd(
                g_o["U"][:sub_n].to(device), f_clean["S"][:sub_n].to(device), g_o["Vt"][:sub_n].to(device), gh, gw
            ).cpu()
            r_gm_cUV = grandmaster.decode_from_svd(
                g_clean["U"][:sub_n].to(device), g_o["S"][:sub_n].to(device), g_clean["Vt"][:sub_n].to(device), gh, gw
            ).cpu()
            r_f_cUV_gmS = fresnel.decode_from_svd(
                f_clean["U"][:sub_n].to(device), g_o["S"][:sub_n].to(device), f_clean["Vt"][:sub_n].to(device), gh, gw
            ).cpu()
            for variant, pred in [
                ("GM(noisy) full 1-pass", r_full),
                ("GM(noisy) NO cross-attn (S_orig)", r_no_x),
                ("GM(noisy U,Vt) + GM(clean S)", r_gm_cS),
                ("GM(noisy U,Vt) + Fresnel(clean S)", r_f_cS),
                ("GM(clean U,Vt) + GM(noisy S)", r_gm_cUV),
                ("Fresnel(clean U,Vt) + GM(noisy S)", r_f_cUV_gmS),
            ]:
                mq = recon_quality_metrics(pred, clean_sub)
                decomp_rows.append({"sigma": sig_f, "variant": variant, **mq})

    # 5. Pure 16-Noise-Type Battery (reconstruction vs suppression)
    noise16_rows: List[Dict[str, Any]] = []
    pure_gauss_for_u5 = None
    for ntype in range(16):
        n_imgs = generate_16_noise(ntype, n=n_noise_per_type, s=128, seed=42)
        if ntype == 0:
            pure_gauss_for_u5 = n_imgs
        g_n = _batched_eval(grandmaster, n_imgs, device)
        j_n = _batched_eval(johanna, n_imgs, device)
        in_rms = float(n_imgs.pow(2).mean().sqrt().item())
        gm_rms = float(g_n["recon"].pow(2).mean().sqrt().item())
        noise16_rows.append(
            {
                "type": NOISE_NAMES[ntype],
                "gm_mse_vs_input": round(float(F.mse_loss(g_n["recon"], n_imgs).item()), 5),
                "gm_mse_vs_zero": round(float(g_n["recon"].pow(2).mean().item()), 5),
                "gm_energy_ratio": round(gm_rms / max(in_rms, 1e-8), 4),
                "johanna_mse_vs_input": round(float(F.mse_loss(j_n["recon"], n_imgs).item()), 5),
                "gm_erank": round(float(effective_rank_svae(g_n["S"].reshape(-1, 16)).mean().item()), 3),
                "gm_S_delta": round(float((g_n["S"] - g_n["S_orig"]).abs().mean().item()), 4),
            }
        )

    # 6. Procrustes Basis Alignment & Raw Cross-Wiring
    p_sub = min(16, real_imgs.shape[0])
    U_f_sub = f_clean["U"][:p_sub].reshape(-1, 256, 16).to(device)
    U_j_c_sub = j_clean["U"][:p_sub].reshape(-1, 256, 16).to(device)
    U_g_c_sub = g_clean["U"][:p_sub].reshape(-1, 256, 16).to(device)

    procrustes_rows: List[Dict[str, Any]] = []
    for pair_name, Ua, Ub in [
        ("GM(clean) -> Fresnel(clean)", U_g_c_sub, U_f_sub),
        ("GM(clean) -> Johanna(clean)", U_g_c_sub, U_j_c_sub),
        ("Johanna(clean) -> Fresnel(clean)", U_j_c_sub, U_f_sub),
    ]:
        _, rel_e, r_dist = batched_procrustes_align(Ua, Ub)
        procrustes_rows.append(
            {"pair": pair_name, "procrustes_rel_err": round(rel_e, 5), "mean_R_minus_I": round(r_dist, 4)}
        )

    for sig_f in (0.5, 1.0):
        _, g_o, j_o = cached_noisy[sig_f]
        U_gn = g_o["U"][:p_sub].reshape(-1, 256, 16).to(device)
        U_jn = j_o["U"][:p_sub].reshape(-1, 256, 16).to(device)
        for pair_name, Ua, Ub in [
            (f"GM(sig={sig_f}) -> Fresnel(clean)", U_gn, U_f_sub),
            (f"GM(sig={sig_f}) -> Johanna(sig={sig_f})", U_gn, U_jn),
            (f"Johanna(sig={sig_f}) -> Fresnel(clean)", U_jn, U_f_sub),
        ]:
            _, rel_e, r_dist = batched_procrustes_align(Ua, Ub)
            procrustes_rows.append(
                {"pair": pair_name, "procrustes_rel_err": round(rel_e, 5), "mean_R_minus_I": round(r_dist, 4)}
            )

    cross_wire_rows: List[Dict[str, Any]] = []
    with torch.no_grad():
        for tag, g_src, j_src in [
            ("clean", g_clean, j_clean),
            ("sigma=0.5", cached_noisy[0.5][1], cached_noisy[0.5][2]),
        ]:
            imgs_sub = real_imgs[:p_sub]
            rec_g_to_f = fresnel.decode_from_svd(
                g_src["U"][:p_sub].to(device), g_src["S"][:p_sub].to(device), g_src["Vt"][:p_sub].to(device), gh, gw
            ).cpu()
            rec_j_to_g = grandmaster.decode_from_svd(
                j_src["U"][:p_sub].to(device), j_src["S"][:p_sub].to(device), j_src["Vt"][:p_sub].to(device), gh, gw
            ).cpu()
            rec_f_to_g = grandmaster.decode_from_svd(
                f_clean["U"][:p_sub].to(device), f_clean["S"][:p_sub].to(device), f_clean["Vt"][:p_sub].to(device), gh, gw
            ).cpu()
            for wiring, pred in [
                ("GM_enc -> Fresnel_dec (raw)", rec_g_to_f),
                ("Johanna_enc -> GM_dec (raw)", rec_j_to_g),
                ("Fresnel_enc -> GM_dec (raw)", rec_f_to_g),
            ]:
                mq = recon_quality_metrics(pred, imgs_sub)
                cross_wire_rows.append({"condition": tag, "wiring": wiring, "psnr_db": mq["psnr_db"], "ssim": mq["ssim"], "norm_mse": mq["norm_mse"]})

    # 7. U5 Projective Codebook Probe (RP^15) on BOTH clean ImageNet & pure Gaussian noise
    assert pure_gauss_for_u5 is not None
    f_gauss = _batched_eval(fresnel, pure_gauss_for_u5, device)
    j_gauss = _batched_eval(johanna, pure_gauss_for_u5, device)
    g_gauss = _batched_eval(grandmaster, pure_gauss_for_u5, device)

    u5_rows: List[Dict[str, Any]] = []
    for name, cal_name, M_src in [
        ("v12_fresnel", "imagenet128_clean", f_clean["M"]),
        ("v16_johanna", "imagenet128_clean", j_clean["M"]),
        ("v30_grandmaster", "imagenet128_clean", g_clean["M"]),
        ("v12_fresnel", "gaussian_noise", f_gauss["M"]),
        ("v16_johanna", "gaussian_noise", j_gauss["M"]),
        ("v30_grandmaster", "gaussian_noise", g_gauss["M"]),
    ]:
        res = probe_u5_projective_codebook(M_src.reshape(-1, 256, 16))
        u5_rows.append({"model": name, "calibration": cal_name, **res})

    # Free Fresnel & Johanna before live Triton recon-parity + F+B benchmark
    del fresnel, johanna
    cleanup_gpu()

    # 8. Unified Recon-Quality Parity + Speed Gate across SVD engines inside real v30_grandmaster
    if verbose:
        print(f"[GRANDMASTER AUDIT] Running Recon-Quality Parity + Triton D=16 Speed Gate (B={bench_batch_size})...")
    triton_bench = _bench_triton_recon_parity_and_speed(
        grandmaster,
        real_imgs=real_imgs,
        noisy_s05=cached_noisy[0.5][0],
        noisy_s10=cached_noisy[1.0][0],
        device=device,
        batch_size=bench_batch_size,
    )
    recons_s05 = triton_bench.pop("_recons_s05")

    # Save visual comparison grid PNG if artifact_dir provided
    visual_artifacts: List[str] = []
    if artifact_dir:
        grid_path = os.path.join(artifact_dir, "grandmaster_v30_recon_parity.png")
        cols = [
            ("Original", real_imgs),
            ("Fresnel clean", f_clean["recon"]),
            ("Noisy s=0.5", cached_noisy[0.5][0]),
            ("GM torch fp64", recons_s05["torch_svd_fp64"]),
            ("GM Triton fp64", recons_s05["triton_factored_fp64"]),
            ("GM Triton fp32", recons_s05["triton_factored_fp32"]),
            ("GM 2-pass s=0.5", gm_2pass_recons[0.5]),
            ("GM NO xattn", no_xattn_recon_s05),
            ("Noisy s=1.0", cached_noisy[1.0][0]),
            ("GM 1-pass s=1.0", cached_noisy[1.0][1]["recon"]),
            ("GM 2-pass s=1.0", gm_2pass_recons[1.0]),
        ]
        saved_png = _save_recon_visual_grid(grid_path, cols, n_rows=4)
        if saved_png:
            visual_artifacts.append(saved_png)

    md_sections = [
        f"# Grandmaster (`v30_grandmaster`) Recon-Quality Parity & Triton-SVD Audit ({profile.device_name})",
        f"- Dataset: `{dataset_label}`",
        "## Drop-In Triton / Factored `D=16` SVD — Recon-Quality Parity + Speed Gate (`B=32`, Real Noisy Images)",
        format_markdown_table(triton_bench["rows"]),
        "## Real ImageNet-128 Denoising Quality Curve (PSNR / SSIM / Sharpness / HF / 16x16 Seam Ratio)",
        format_markdown_table(sigma_rows),
        "## 6-Way Mechanistic Bottleneck Decomposition (`sigma=0.5 & 1.0`)",
        format_markdown_table(decomp_rows),
        "## Iterative Multi-Pass Stability (`k=1, 2, 3, 5`)",
        format_markdown_table(multipass_rows),
        "## Weight Drift Trajectory (`v16_johanna_omega` -> `v30_grandmaster`)",
        format_markdown_table(trajectory_rows) if trajectory_rows else "(skipped)",
        "## Pure 16-Noise-Type Response",
        format_markdown_table(noise16_rows),
        "## Procrustes Basis Alignment",
        format_markdown_table(procrustes_rows),
        "## Raw Cross-Wiring Swaps",
        format_markdown_table(cross_wire_rows),
        "## U5 Projective Codebook Probe (`RP^15`, `V=256, D=16`)",
        format_markdown_table(u5_rows),
    ]

    return {
        "passed": bool(triton_bench["all_parity_pass"]),
        "dataset": dataset_label,
        "visual_artifacts": visual_artifacts,
        "checkpoints": {"v12_fresnel": f_meta, "v16_johanna": j_meta, "v30_grandmaster": g_meta},
        "weight_drift": {
            "v16_to_v30": drift_j_to_gm,
            "v12_to_v30": drift_f_to_gm,
            "v12_to_v16": drift_f_to_j,
        },
        "trajectory_rows": trajectory_rows,
        "alpha_profiles": alpha_profiles,
        "clean_spectral_summary": clean_spectral_summary,
        "sigma_rows": sigma_rows,
        "cell14_mixed_noise": c14_metrics,
        "decomp_rows": decomp_rows,
        "multipass_rows": multipass_rows,
        "noise16_rows": noise16_rows,
        "procrustes_rows": procrustes_rows,
        "cross_wire_rows": cross_wire_rows,
        "u5_codebook_rows": u5_rows,
        "triton_grandmaster_bench": triton_bench,
        "markdown_table": "\n\n".join(md_sections),
    }
