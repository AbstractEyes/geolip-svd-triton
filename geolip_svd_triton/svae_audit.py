"""
svae_audit.py — Forensic Audit & Triton-SVD Benchmark for PatchSVAE / Grandmaster (v30).

Self-contained, strictly read-only audit suite for Hugging Face `AbstractPhil/geolip-SVAE`
checkpoints (Fresnel v12, Johanna v16, Grandmaster v30 + epoch trajectory). Reproduces
the canonical `geolip_svae` PatchSVAE forward/decode math with `strict=True` weight loading
and requires zero external repo installs inside Colab workers.

Audits performed:
  1. Checkpoint metadata & per-module weight drift (v16 Johanna -> v30 Grandmaster,
     and v12 Fresnel <-> v30 Grandmaster across ep05 / ep25 / best(ep44) / ep50).
  2. Spectral cross-attention per-mode alpha profiles (alpha_0..alpha_15).
  3. Clean & noisy ImageNet-128 denoising curve (sigma in {0, 0.1, 0.2, 0.5, 0.8, 1.0,
     1.5, 2.0} + Cell-14 mixed noise), comparing Fresnel, Johanna, and Grandmaster.
  4. 16-noise-type response & energy survival (does Grandmaster reconstruct or suppress
     pure noise?) plus iterative multi-pass stability (k = 1, 2, 3, 5).
  5. Procrustes basis alignment (U_gm vs U_fresnel vs U_johanna) & zero-shot cross-wiring
     tests (Grandmaster/Johanna encoder -> Fresnel/Grandmaster decoder).
  6. Canonical U5 projective-axis codebook probe on RP^(D-1) (antipodal pairs, n_axes,
     mean projective angle, uniform baseline deviation, is_projective_clean).
  7. Live drop-in Triton / factored D=16 SVD parity & end-to-end F+B speedup on real
     v30_grandmaster at Cell-14 training batch size (B=32, 128x128 -> 2048x256x16).
"""

from __future__ import annotations

import math
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .benchmarks import format_markdown_table
from .dispatch import batched_svd
from .hardware import GPUProfile, cleanup_gpu, detect_gpu_profile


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
    """Canonical U5 projective-axis codebook probe on RP^(D-1).

    Args:
        M_batches: `[N_total, V, D]` row-normalized encoder outputs (aggregated by mean).
    """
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

    # Observed mean projective angle
    a_unit = axes / axes.norm(dim=1, keepdim=True).clamp_min(1e-12)
    a_cos = (a_unit @ a_unit.T).clamp(-1.0, 1.0)
    a_ang = torch.acos(a_cos.abs())
    iu = torch.triu_indices(axes.shape[0], axes.shape[0], offset=1)
    obs_angle = float(a_ang[iu[0], iu[1]].mean().item())

    # Uniform RP^(D-1) baseline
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
    """Compute orthogonal R minimizing ||A @ R - B||_F in fp64.

    Args:
        A, B: `[N, M, D]`
    Returns:
        R `[N, D, D]` (same dtype as A), mean rel residual, mean ||R - I||_F.
    """
    A_d = A.double()
    B_d = B.double()
    M = torch.bmm(A_d.transpose(1, 2), B_d)  # [N, D, D]
    U, _, Vh = torch.linalg.svd(M)
    R = torch.bmm(U, Vh)  # minimizes ||A @ R - B||_F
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
    """Compare state_dict parameters between reference `model_a` and `model_b`."""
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
        rel = l2_diff / na
        cos = acc["dot"] / (na * nb)
        return {
            "rel_l2": round(rel, 5),
            "cos_sim": round(cos, 5),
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
    """Exact Cell-14 Grandmaster noise corruption (sigma ~ U[0.05, 1.5] + 20% salt-pepper)."""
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
    """Load real ImageNet-128 validation images (streaming); fallback to TinyImageNet/synthetic."""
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

    # Deterministic structured synthetic fallback (never crashes offline)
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


def _psnr_from_norm_mse(mse_norm: float) -> float:
    """Approximate pixel-space [0,1] PSNR from ImageNet-normalized MSE (mean std ~ 0.226)."""
    pix_mse = mse_norm * (0.226 ** 2)
    if pix_mse <= 1e-12:
        return 120.0
    return float(10.0 * math.log10(1.0 / pix_mse))


def _spectral_stats(out: Dict[str, torch.Tensor], cv_seed: int = 42) -> Dict[str, float]:
    S = out["S"]
    S_orig = out["S_orig"]
    D = S.shape[-1]
    S_mean = S.mean(dim=(0, 1))
    erank = float(effective_rank_svae(S.reshape(-1, D)).mean().item())
    s_delta = float((S - S_orig).abs().mean().item())
    # Sample CV over 8 representative patches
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
# Triton / Factored D=16 SVD Parity & Speedup inside Real Grandmaster
# ---------------------------------------------------------------------------

def _bench_triton_inside_grandmaster(
    gm_model: AuditPatchSVAE,
    device: torch.device,
    batch_size: int = 32,
    warmup: int = 3,
    iters: int = 10,
) -> Dict[str, Any]:
    """Compare real Grandmaster (128x128, B=32 -> 2048x256x16) across SVD backends (fwd+bwd)."""
    x = torch.randn((batch_size, 3, 128, 128), device=device, dtype=torch.float32)

    # Parity check on B=4 (exact gradient comparison vs torch.linalg.svd fp64)
    x_par = x[:4].clone()

    def _run_one_fb(engine: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gm_model.svd_engine = engine
        gm_model.zero_grad(set_to_none=True)
        out = gm_model(x_par)
        loss = out["recon"].pow(2).mean()
        loss.backward()
        g_enc = gm_model.enc_out.weight.grad.detach().clone()
        return out["recon"].detach().clone(), out["svd"]["S"].detach().clone(), g_enc

    orig_engine = gm_model.svd_engine
    gm_model.train()
    ref_recon, ref_S, ref_grad = _run_one_fb("torch_svd_fp64")

    engines = ["torch_svd_fp64", "gram_eigh_fp64", "triton_factored_fp64", "torch_svd_fp32", "triton_factored_fp32"]
    rows: List[Dict[str, Any]] = []
    timings: Dict[str, float] = {}

    for eng in engines:
        r_e, s_e, g_e = _run_one_fb(eng)
        recon_diff = float((r_e - ref_recon).abs().max().item())
        s_diff = float((s_e - ref_S).abs().max().item())
        grad_rel = float((g_e - ref_grad).abs().max().item() / (ref_grad.abs().max().item() + 1e-12))

        gm_model.svd_engine = eng
        for _ in range(warmup):
            gm_model.zero_grad(set_to_none=True)
            gm_model(x)["recon"].pow(2).mean().backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            gm_model.zero_grad(set_to_none=True)
            gm_model(x)["recon"].pow(2).mean().backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / iters
        timings[eng] = ms
        rows.append(
            {
                "svd_engine": eng,
                "fb_ms": round(ms, 2),
                "speedup_vs_torch_fp64": round(timings["torch_svd_fp64"] / max(ms, 1e-6), 2),
                "recon_max_diff": float(f"{recon_diff:.2e}"),
                "S_max_diff": float(f"{s_diff:.2e}"),
                "enc_grad_rel_err": float(f"{grad_rel:.2e}"),
            }
        )

    gm_model.svd_engine = orig_engine
    gm_model.zero_grad(set_to_none=True)
    gm_model.eval()
    return {"batch_size": batch_size, "n_patches": batch_size * 64, "rows": rows}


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
    profile: Optional[GPUProfile] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run the complete forensic audit on `v30_grandmaster` vs `v16_johanna_omega` & `v12_imagenet128`."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    profile = profile or detect_gpu_profile()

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

    # 3. Real images clean + Gaussian sigma curve + Cell-14 mixed noise
    if verbose:
        print(f"[GRANDMASTER AUDIT] Loading {n_images} real 128x128 validation images...")
    real_imgs, dataset_label = load_real_eval_images(n=n_images, img_size=128)
    f_clean = _batched_eval(fresnel, real_imgs, device)
    j_clean = _batched_eval(johanna, real_imgs, device)
    g_clean = _batched_eval(grandmaster, real_imgs, device)

    clean_spectral_summary = {
        "v12_fresnel": {
            "mse_vs_orig": round(float(F.mse_loss(f_clean["recon"], real_imgs).item()), 6),
            **_spectral_stats(f_clean),
        },
        "v16_johanna": {
            "mse_vs_orig": round(float(F.mse_loss(j_clean["recon"], real_imgs).item()), 6),
            "mse_vs_fresnel": round(float(F.mse_loss(j_clean["recon"], f_clean["recon"]).item()), 6),
            **_spectral_stats(j_clean),
        },
        "v30_grandmaster": {
            "mse_vs_orig": round(float(F.mse_loss(g_clean["recon"], real_imgs).item()), 6),
            "mse_vs_fresnel": round(float(F.mse_loss(g_clean["recon"], f_clean["recon"]).item()), 6),
            "omega_mse_vs_fresnel": round(float(F.mse_loss(g_clean["S"], f_clean["S"]).item()), 6),
            **_spectral_stats(g_clean),
        },
    }

    sigma_rows: List[Dict[str, Any]] = []
    cached_noisy_outs: Dict[float, Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]] = {}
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
        if sig_f in (0.5, 1.0):
            cached_noisy_outs[sig_f] = (g_out, j_out)

        in_mse = float(F.mse_loss(noisy, real_imgs).item())
        gm_vs_clean = float(F.mse_loss(g_out["recon"], real_imgs).item())
        gm_vs_fresnel = float(F.mse_loss(g_out["recon"], f_clean["recon"]).item())
        j_vs_clean = float(F.mse_loss(j_out["recon"], real_imgs).item())
        f_vs_clean = float(F.mse_loss(f_n_out["recon"], real_imgs).item())
        gm_omega_mse = float(F.mse_loss(g_out["S"], f_clean["S"]).item())
        psnr_in = _psnr_from_norm_mse(in_mse) if sig_f > 0 else 120.0
        psnr_gm = _psnr_from_norm_mse(gm_vs_clean)
        g_spec = _spectral_stats(g_out)
        sigma_rows.append(
            {
                "sigma": sig_f,
                "input_mse": round(in_mse, 5),
                "gm_vs_clean": round(gm_vs_clean, 5),
                "gm_vs_fresnel": round(gm_vs_fresnel, 5),
                "psnr_gm_db": round(psnr_gm, 2),
                "psnr_gain_db": round(psnr_gm - psnr_in, 2) if sig_f > 0 else 0.0,
                "johanna_vs_clean": round(j_vs_clean, 5),
                "fresnel_vs_clean": round(f_vs_clean, 5),
                "gm_omega_mse": round(gm_omega_mse, 6),
                "gm_erank": g_spec["erank"],
                "gm_S_delta": g_spec["S_delta"],
            }
        )

    # Cell-14 exact mixed random_noise distribution
    noisy_c14 = cell14_random_noise(real_imgs.to(device), seed=1234).cpu()
    g_c14 = _batched_eval(grandmaster, noisy_c14, device)
    c14_metrics = {
        "input_mse": round(float(F.mse_loss(noisy_c14, real_imgs).item()), 5),
        "gm_vs_clean": round(float(F.mse_loss(g_c14["recon"], real_imgs).item()), 5),
        "gm_vs_fresnel": round(float(F.mse_loss(g_c14["recon"], f_clean["recon"]).item()), 5),
        "gm_omega_mse_vs_fresnel": round(float(F.mse_loss(g_c14["S"], f_clean["S"]).item()), 6),
        **_spectral_stats(g_c14),
    }

    # Iterative multi-pass stability (k = 1, 2, 3, 5) at sigma = 0.5 and 1.0
    multipass_rows: List[Dict[str, Any]] = []
    for sig_f in (0.5, 1.0):
        gen = torch.Generator().manual_seed(2026 + int(round(sig_f * 1000)))
        cur = (real_imgs + torch.randn(real_imgs.shape, generator=gen) * sig_f).clamp(-4.0, 4.0)
        for k in range(1, 6):
            cur = _batched_eval(grandmaster, cur, device)["recon"]
            if k in (1, 2, 3, 5):
                m_c = float(F.mse_loss(cur, real_imgs).item())
                m_f = float(F.mse_loss(cur, f_clean["recon"]).item())
                multipass_rows.append(
                    {
                        "sigma": sig_f,
                        "passes": k,
                        "gm_vs_clean": round(m_c, 5),
                        "gm_vs_fresnel": round(m_f, 5),
                        "psnr_db": round(_psnr_from_norm_mse(m_c), 2),
                    }
                )

    # 4. Pure 16-Noise-Type Battery (reconstruction vs suppression)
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

    # 5. Procrustes Basis Alignment & Zero-Shot Cross-Wiring (on first 16 real images -> 1024 patches)
    sub_n = min(16, real_imgs.shape[0])
    U_f_sub = f_clean["U"][:sub_n].reshape(-1, 256, 16).to(device)
    U_j_c_sub = j_clean["U"][:sub_n].reshape(-1, 256, 16).to(device)
    U_g_c_sub = g_clean["U"][:sub_n].reshape(-1, 256, 16).to(device)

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
        g_o, j_o = cached_noisy_outs[sig_f]
        U_gn = g_o["U"][:sub_n].reshape(-1, 256, 16).to(device)
        U_jn = j_o["U"][:sub_n].reshape(-1, 256, 16).to(device)
        for pair_name, Ua, Ub in [
            (f"GM(sig={sig_f}) -> Fresnel(clean)", U_gn, U_f_sub),
            (f"GM(sig={sig_f}) -> Johanna(sig={sig_f})", U_gn, U_jn),
            (f"Johanna(sig={sig_f}) -> Fresnel(clean)", U_jn, U_f_sub),
        ]:
            _, rel_e, r_dist = batched_procrustes_align(Ua, Ub)
            procrustes_rows.append(
                {"pair": pair_name, "procrustes_rel_err": round(rel_e, 5), "mean_R_minus_I": round(r_dist, 4)}
            )

    # Zero-shot cross-wiring test (clean & sigma=0.5)
    cross_wire_rows: List[Dict[str, Any]] = []
    gh = gw = 128 // 16
    with torch.no_grad():
        for tag, g_src, j_src in [
            ("clean", g_clean, j_clean),
            ("sigma=0.5", cached_noisy_outs[0.5][0], cached_noisy_outs[0.5][1]),
        ]:
            imgs_sub = real_imgs[:sub_n].to(device)
            # Raw swaps (no rotation)
            rec_g_to_f = fresnel.decode_from_svd(
                g_src["U"][:sub_n].to(device), g_src["S"][:sub_n].to(device), g_src["Vt"][:sub_n].to(device), gh, gw
            )
            rec_j_to_g = grandmaster.decode_from_svd(
                j_src["U"][:sub_n].to(device), j_src["S"][:sub_n].to(device), j_src["Vt"][:sub_n].to(device), gh, gw
            )
            rec_f_to_g = grandmaster.decode_from_svd(
                f_clean["U"][:sub_n].to(device), f_clean["S"][:sub_n].to(device), f_clean["Vt"][:sub_n].to(device), gh, gw
            )
            # Omega-only transplant: Fresnel (U_f, Vt_f) + Grandmaster S
            rec_gmS_fUV = fresnel.decode_from_svd(
                f_clean["U"][:sub_n].to(device), g_src["S"][:sub_n].to(device), f_clean["Vt"][:sub_n].to(device), gh, gw
            )
            # Grandmaster (U_gm, Vt_gm) + Fresnel clean S (tests whether basis or S limits denoising)
            rec_fS_gmUV = grandmaster.decode_from_svd(
                g_src["U"][:sub_n].to(device), f_clean["S"][:sub_n].to(device), g_src["Vt"][:sub_n].to(device), gh, gw
            )
            cross_wire_rows.extend(
                [
                    {"condition": tag, "wiring": "GM_enc -> Fresnel_dec (raw)", "mse_vs_clean": round(float(F.mse_loss(rec_g_to_f, imgs_sub).item()), 5)},
                    {"condition": tag, "wiring": "Johanna_enc -> GM_dec (raw)", "mse_vs_clean": round(float(F.mse_loss(rec_j_to_g, imgs_sub).item()), 5)},
                    {"condition": tag, "wiring": "Fresnel_enc -> GM_dec (raw)", "mse_vs_clean": round(float(F.mse_loss(rec_f_to_g, imgs_sub).item()), 5)},
                    {"condition": tag, "wiring": "Fresnel(U,Vt) + GM(S) -> Fresnel_dec", "mse_vs_clean": round(float(F.mse_loss(rec_gmS_fUV, imgs_sub).item()), 5)},
                    {"condition": tag, "wiring": "GM(U,Vt) + Fresnel(S) -> GM_dec", "mse_vs_clean": round(float(F.mse_loss(rec_fS_gmUV, imgs_sub).item()), 5)},
                ]
            )

    # 6. U5 Projective Codebook Probe (RP^15) on BOTH clean ImageNet & pure Gaussian noise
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
        # Average across patches then across images -> [N_total_patches, V, D]
        res = probe_u5_projective_codebook(M_src.reshape(-1, 256, 16))
        u5_rows.append({"model": name, "calibration": cal_name, **res})

    # Free Fresnel & Johanna before Triton F+B peak-batch benchmark
    del fresnel, johanna
    cleanup_gpu()

    # 7. Real Grandmaster Triton / Factored D=16 SVD F+B benchmark
    if verbose:
        print(f"[GRANDMASTER AUDIT] Benchmarking Triton/Factored D=16 SVD inside live v30_grandmaster (B={bench_batch_size})...")
    triton_bench = _bench_triton_inside_grandmaster(grandmaster, device=device, batch_size=bench_batch_size)

    md_sections = [
        f"# Grandmaster (`v30_grandmaster`) Forensic Audit ({profile.device_name})",
        f"- Dataset: `{dataset_label}`",
        "## Weight Drift Trajectory (`v16_johanna_omega` -> `v30_grandmaster`)",
        format_markdown_table(trajectory_rows) if trajectory_rows else "(skipped)",
        "## Gaussian Denoising Curve (ImageNet-128)",
        format_markdown_table(sigma_rows),
        "## Iterative Multi-Pass Stability",
        format_markdown_table(multipass_rows),
        "## Pure 16-Noise-Type Response",
        format_markdown_table(noise16_rows),
        "## Procrustes Basis Alignment",
        format_markdown_table(procrustes_rows),
        "## Zero-Shot Cross-Wiring Ablation",
        format_markdown_table(cross_wire_rows),
        "## U5 Projective Codebook Probe (`RP^15`, `V=256, D=16`)",
        format_markdown_table(u5_rows),
        "## Drop-In Triton / Factored `D=16` SVD Benchmark Inside Real `v30_grandmaster`",
        format_markdown_table(triton_bench["rows"]),
    ]

    return {
        "passed": True,
        "dataset": dataset_label,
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
        "multipass_rows": multipass_rows,
        "noise16_rows": noise16_rows,
        "procrustes_rows": procrustes_rows,
        "cross_wire_rows": cross_wire_rows,
        "u5_codebook_rows": u5_rows,
        "triton_grandmaster_bench": triton_bench,
        "markdown_table": "\n\n".join(md_sections),
    }
