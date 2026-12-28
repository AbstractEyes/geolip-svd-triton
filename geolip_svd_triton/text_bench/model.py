"""
model.py — Clean causal Transformer LM testbed for SVD / Polar / Muon optimizer experiments.

Enforces baseline hygiene rules:
  - Mandatory QK-RMSNorm on every attention head
  - Strict FP32 attention logits (preventing bf16 softmax instability)
  - Rotary positional embeddings (RoPE)
  - SwiGLU feed-forward network (bias=False)
  - Untied token embeddings and output readout (`lm_head`) so optimizer partitioning
    cleanly separates interior 2D transport matrices from readouts & embeddings
  - `return_hidden=True` exposes final post-norm activations for effective-rank & PC1 diagnostics
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass(frozen=True)
class TextLMConfig:
    vocab_size: int = 256
    d_model: int = 640
    n_layers: int = 10
    n_heads: int = 10
    d_ff: int = 1792
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    qk_norm: bool = True
    fp32_attn_logits: bool = True
    norm_eps: float = 1e-6

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


LM_PRESETS: Dict[str, TextLMConfig] = {
    "tiny_cpu": TextLMConfig(
        vocab_size=256,
        d_model=128,
        n_layers=3,
        n_heads=4,
        d_ff=352,
        max_seq_len=256,
    ),
    "nano_15m": TextLMConfig(
        vocab_size=256,
        d_model=512,
        n_layers=6,
        n_heads=8,
        d_ff=1408,
        max_seq_len=1024,
    ),
    "small_45m": TextLMConfig(
        vocab_size=256,
        d_model=640,
        n_layers=10,
        n_heads=10,
        d_ff=1792,
        max_seq_len=1024,
    ),
    "med_85m": TextLMConfig(
        vocab_size=256,
        d_model=768,
        n_layers=12,
        n_heads=12,
        d_ff=2048,
        max_seq_len=1024,
    ),
    "large_150m": TextLMConfig(
        vocab_size=256,
        d_model=1024,
        n_layers=12,
        n_heads=16,
        d_ff=2816,
        max_seq_len=1024,
    ),
    "xl_320m": TextLMConfig(
        vocab_size=256,
        d_model=1280,
        n_layers=16,
        n_heads=20,
        d_ff=3520,
        max_seq_len=1024,
    ),
}


def get_lm_config(preset: str, **overrides: Any) -> TextLMConfig:
    if preset not in LM_PRESETS:
        raise ValueError(f"Unknown LM preset {preset!r}; choose from {list(LM_PRESETS.keys())}")
    base = LM_PRESETS[preset].to_dict()
    base.update({k: v for k, v in overrides.items() if v is not None})
    return TextLMConfig(**base)


class RMSNorm(nn.Module):
    """Root-mean-square layer normalization with fp32 variance accumulation."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rms).to(x.dtype) * self.weight


class RotaryEmbedding(nn.Module):
    """Standard fp32 Rotary Positional Embedding (RoPE)."""

    def __init__(self, head_dim: int, max_seq_len: int = 2048, theta: float = 10000.0):
        super().__init__()
        assert head_dim % 2 == 0, f"RoPE head_dim must be even, got {head_dim}"
        self.head_dim = head_dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        self.register_buffer("cos_cached", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", freqs.sin()[None, None, :, :], persistent=False)

    def apply(self, x: Tensor) -> Tensor:
        """Apply RoPE to (B, H, T, Dh)."""
        T = x.shape[2]
        if T > self.cos_cached.shape[2]:
            self._build_cache(T)
        cos = self.cos_cached[:, :, :T, :]
        sin = self.sin_cached[:, :, :T, :]
        x_f = x.float()
        x1 = x_f[..., 0::2]
        x2 = x_f[..., 1::2]
        out1 = x1 * cos - x2 * sin
        out2 = x1 * sin + x2 * cos
        out = torch.stack((out1, out2), dim=-1).flatten(-2)
        return out.to(x.dtype)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with QK-RMSNorm and strict FP32 attention logits."""

    def __init__(self, cfg: TextLMConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.fp32_attn_logits = cfg.fp32_attn_logits

        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps) if cfg.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps) if cfg.qk_norm else nn.Identity()

    def forward(self, x: Tensor, rope: RotaryEmbedding) -> Tensor:
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q = rope.apply(self.q_norm(q))
        k = rope.apply(self.k_norm(k))

        if self.fp32_attn_logits:
            # Strict FP32 attention logits prevent bf16 softmax blowup on baselines
            with torch.amp.autocast("cuda", enabled=False):
                y = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=True)
            y = y.to(x.dtype)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(y)


class SwiGLUMLP(nn.Module):
    """SwiGLU MLP block with separate gate, up, and down 2D projections."""

    def __init__(self, cfg: TextLMConfig):
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: TextLMConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.mlp_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.mlp = SwiGLUMLP(cfg)

    def forward(self, x: Tensor, rope: RotaryEmbedding) -> Tensor:
        x = x + self.attn(self.attn_norm(x), rope)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class TextLM(nn.Module):
    """Byte-level (or arbitrary-vocab) causal Transformer LM for SVD optimizer benchmarking."""

    def __init__(self, cfg: TextLMConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.rope = RotaryEmbedding(cfg.d_model // cfg.n_heads, max_seq_len=cfg.max_seq_len, theta=cfg.rope_theta)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        res_scale = 1.0 / math.sqrt(2.0 * max(self.cfg.n_layers, 1))
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                std = 0.02 * res_scale if (name.endswith("o_proj") or name.endswith("w_down")) else 0.02
                nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)

    def forward(
        self,
        idx: Tensor,
        targets: Optional[Tensor] = None,
        return_hidden: bool = False,
    ) -> Tuple[Tensor, ...]:
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x, self.rope)
        h = self.final_norm(x)
        logits = self.lm_head(h)

        loss: Optional[Tensor] = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))

        if return_hidden:
            return logits, loss, h
        return logits, loss

    def count_parameters(self) -> Dict[str, int]:
        from ..optim.svd_optim import partition_text_model_params

        parts = partition_text_model_params(self)
        return {
            "total": sum(p.numel() for p in self.parameters()),
            "matrix_2d": sum(p.numel() for _, p in parts["matrix_2d"]),
            "adamw_decay": sum(p.numel() for _, p in parts["adamw_decay"]),
            "adamw_nodecay": sum(p.numel() for _, p in parts["adamw_nodecay"]),
        }


def build_text_lm(preset: str = "small_45m", seed: int = 42, **overrides: Any) -> TextLM:
    """Deterministically seed RNG BEFORE creating the model so every arm starts from identical weights."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    cfg = get_lm_config(preset, **overrides)
    return TextLM(cfg)
