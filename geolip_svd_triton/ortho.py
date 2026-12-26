"""
ortho.py — Differentiable orthogonalization, Cayley SO(d), Spectral-SVD, and OPLoRA
modules powered by fused Triton SVD forward & backward.

Fixes known traps audited in geolip-core & chicken-run:
  - OrthogonalLinear: uses singularity-free PolarFactorFunction (Q = U V^T) so weights
    stay strictly orthogonal (Q^T Q = I or Q Q^T = I) with smooth gradients even when
    singular values are degenerate (s_i == s_j).
  - CayleyLinear: fixes geolip-core's AlignCayley zero-gradient bug (where forward read
    a no_grad cached buffer), keeping Q = (I + A)^{-1}(I - A) in SO(d) fully differentiable.
  - OPLoRALinear: double-sided top-k SVD orthogonal-projection LoRA
    (P_L = I - U_k U_k^T, P_R = I - V_k V_k^T) proving rho_k = 0 interference on base
    dominant subspaces, zero-born on lora_B with bias=False.
  - SpectralSVDBottleneck: drop-in differentiable PatchSVAE-style spectral block using
    ThinSVDFunction (row sphere-norm -> fp64/fp32 Triton SVD -> bounded alpha attention).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .dispatch import polar, svd


class OrthogonalLinear(nn.Module):
    """Linear layer whose effective weight matrix W_orth = Polar(W) = U V^T is strictly orthogonal.

    Supports tall, square, and wide shapes; optionally applies a learned scalar gain per output.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        learned_gain: bool = False,
        svd_method: str = "auto",
        compute_dtype: str = "fp32",
        bwd_method: str = "auto",
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.svd_method = svd_method
        self.compute_dtype = compute_dtype
        self.bwd_method = bwd_method

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.orthogonal_(self.weight)
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.gain = nn.Parameter(torch.ones(out_features)) if learned_gain else None

    def orthogonal_weight(self) -> Tensor:
        return polar(
            self.weight,
            method=self.svd_method,
            compute_dtype=self.compute_dtype,
            bwd_method=self.bwd_method,
        )

    def forward(self, x: Tensor) -> Tensor:
        W = self.orthogonal_weight()
        if self.gain is not None:
            W = W * self.gain.unsqueeze(-1)
        return F.linear(x, W, self.bias)


class CayleyLinear(nn.Module):
    """Differentiable SO(d) orthogonal transform via the Cayley map Q = (I + A)^{-1}(I - A).

    A = U - U^T is strictly skew-symmetric, guaranteeing Q^T Q = I and det(Q) = +1.
    Unlike geolip-core's cached AlignCayley, forward() solves cleanly in the autograd graph
    so A_upper always receives exact gradients during training (with optional eval caching).
    """

    def __init__(self, dim: int, init_scale: float = 0.01):
        super().__init__()
        self.dim = dim
        n_params = dim * (dim - 1) // 2
        self.a_upper = nn.Parameter(torch.randn(n_params) * init_scale)
        iu = torch.triu_indices(dim, dim, offset=1)
        self.register_buffer("iu0", iu[0], persistent=False)
        self.register_buffer("iu1", iu[1], persistent=False)
        self._eval_cache: Optional[Tensor] = None

    def rotation_matrix(self) -> Tensor:
        if not self.training and self._eval_cache is not None and self._eval_cache.device == self.a_upper.device:
            return self._eval_cache
        dt = torch.float64 if self.a_upper.dtype == torch.float64 else torch.float32
        A = torch.zeros((self.dim, self.dim), device=self.a_upper.device, dtype=dt)
        vals = self.a_upper.to(dt)
        A[self.iu0, self.iu1] = vals
        A = A - A.transpose(0, 1)
        I = torch.eye(self.dim, device=self.a_upper.device, dtype=dt)
        Q = torch.linalg.solve(I + A, I - A).to(self.a_upper.dtype)
        if not self.training:
            self._eval_cache = Q.detach()
        return Q

    def train(self, mode: bool = True):
        if mode:
            self._eval_cache = None
        return super().train(mode)

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.rotation_matrix())


class OPLoRALinear(nn.Module):
    """Double-sided top-k SVD Orthogonal Projection LoRA (zero interference on frozen base subspace).

    Wraps a frozen nn.Linear(W_0) and enforces:
        Delta W = (alpha / r) * P_L @ (B @ A) @ P_R
    where P_L = I - U_k U_k^T and P_R = I - V_k V_k^T project out the base layer's
    dominant top-k left/right singular subspaces. Zero-born on B (exact 0.0 delta at birth).
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 16,
        alpha: float = 16.0,
        energy_threshold: float = 0.80,
        top_k: Optional[int] = None,
    ):
        super().__init__()
        self.base = base_layer
        for p in self.base.parameters():
            p.requires_grad_(False)

        out_f, in_f = base_layer.weight.shape
        self.rank = rank
        self.scale = float(alpha) / float(rank)

        # Compute exact fp64 SVD of base weight to extract top-k protected subspaces
        with torch.no_grad():
            W64 = base_layer.weight.detach().to(torch.float64)
            U, S, Vh = torch.linalg.svd(W64, full_matrices=False)
            if top_k is None:
                energy = (S * S).cumsum(0) / (S * S).sum().clamp_min(1e-30)
                k = int(torch.searchsorted(energy, torch.tensor(energy_threshold, dtype=torch.float64, device=S.device)).item()) + 1
                k = max(1, min(k, min(out_f, in_f) - 1))
            else:
                k = max(0, min(int(top_k), min(out_f, in_f)))
            self.k_protected = k
            self.register_buffer("U_k", U[:, :k].to(torch.float32).contiguous())
            self.register_buffer("V_k", Vh[:k, :].transpose(0, 1).to(torch.float32).contiguous())

        # Trainable FP32 LoRA factors: Kaiming A, strict zero-born B
        self.lora_A = nn.Parameter(torch.empty((rank, in_f), dtype=torch.float32, device=base_layer.weight.device))
        self.lora_B = nn.Parameter(torch.zeros((out_f, rank), dtype=torch.float32, device=base_layer.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def projected_factors(self) -> Tuple[Tensor, Tensor]:
        """Return P_L @ B and A @ P_R cleanly without materializing full (out_f x out_f) projectors."""
        if self.k_protected == 0:
            return self.lora_B, self.lora_A
        from .hardware import ieee_fp32_matmul

        U_k = self.U_k.to(self.lora_B.dtype)
        V_k = self.V_k.to(self.lora_A.dtype)
        with ieee_fp32_matmul(True):
            B_proj = self.lora_B - U_k @ (U_k.transpose(0, 1) @ self.lora_B)
            A_proj = self.lora_A - (self.lora_A @ V_k) @ V_k.transpose(0, 1)
        return B_proj, A_proj

    def subspace_leak(self) -> float:
        """Verify ||U_k^T DeltaW V_k||_F / (||DeltaW||_F + eps) == 0."""
        from .hardware import ieee_fp32_matmul

        with torch.no_grad(), ieee_fp32_matmul(True):
            B_proj, A_proj = self.projected_factors()
            dW = self.scale * (B_proj @ A_proj)
            leak = (self.U_k.transpose(0, 1) @ dW @ self.V_k).norm().item()
            return leak / (dW.norm().item() + 1e-12)

    def forward(self, x: Tensor) -> Tensor:
        base_out = self.base(x)
        if self.lora_B.abs().max().item() == 0.0 and not self.training:
            return base_out
        B_proj, A_proj = self.projected_factors()
        x_f = x.to(A_proj.dtype)
        delta = F.linear(F.linear(x_f, A_proj), B_proj) * self.scale
        return base_out + delta.to(base_out.dtype)


class SpectralSVDBottleneck(nn.Module):
    """Differentiable SVAE-style spectral bottleneck using fused Triton SVD forward + backward.

    Maps input (B, N_patches, V, D) -> row sphere-norm -> thin SVD (U, S, Vh) ->
    bounded multiplicative singular-value modulation -> U diag(S') Vh.
    """

    def __init__(
        self,
        D: int,
        max_alpha: float = 0.2,
        alpha_init: float = -2.0,
        svd_method: str = "auto",
        compute_dtype: str = "fp64",
        bwd_method: str = "auto",
    ):
        super().__init__()
        self.D = D
        self.max_alpha = max_alpha
        self.svd_method = svd_method
        self.compute_dtype = compute_dtype
        self.bwd_method = bwd_method

        self.norm = nn.LayerNorm(D)
        self.mod_proj = nn.Linear(D, D)
        self.alpha_logits = nn.Parameter(torch.full((D,), alpha_init))

    def forward(self, M: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """Args: M (B, V, D). Returns: (M_recomposed, S_orig, S_mod)."""
        M_sphere = F.normalize(M, dim=-1)
        U, S, Vh = svd(
            M_sphere,
            method=self.svd_method,
            compute_dtype=self.compute_dtype,
            bwd_method=self.bwd_method,
        )
        alpha = self.max_alpha * torch.sigmoid(self.alpha_logits)
        gate = torch.tanh(self.mod_proj(self.norm(S)))
        S_mod = S * (1.0 + alpha * gate)
        M_out = torch.matmul(U * S_mod.unsqueeze(-2), Vh)
        return M_out, S, S_mod
