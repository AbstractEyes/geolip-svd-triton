"""
svd_optim.py — Experimental SVD / Polar / Muon / Spectral-Shaped Optimizer for Text Models.

Built strictly around the audited GeoLIP / Beatrix / Diffusion optimizer laws:
  1. Never orthogonalize output readouts (`lm_head`), token/pos embeddings, 1D norms,
     biases, or zero-born gates — route them automatically to AdamW (preventing the
     final-layer rank-1 confidence-dial collapse documented in final_layer_direction.md).
  2. Support clean, head-to-head comparison across 7 modes on identical parameter groups:
       - 'adamw':           Pure AdamW baseline (all groups AdamW)
       - 'muon_ns5':        Canonical Muon (quintic Newton-Schulz NS_5 polar approx)
       - 'polar_svd':       Exact Polar factor Q = U V^T via full SVD
       - 'block_svd_polar': Block-sliced fused Triton thin-SVD Polar (block_n in {4, 8, 16, 32})
       - 'spectral_power':  Fractional spectral shaping U diag((S / s_max)^gamma) V^T
       - 'spectral_clip':   Soft spectral floor/clamping U diag(tanh(S / tau)) V^T (or S / sqrt(S^2 + tau^2))
       - 'subspace_svd':    Top-r thin-SVD subspace orthogonalization + damped residual
  3. Aspect-ratio RMS normalization (`rms_scale = sqrt(max(1.0, M / N))` or `rms_match=True`)
     so rectangular QKV/MLP matrices match update RMS norm cleanly.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch
from torch import Tensor
from torch.optim import Optimizer

from ..dispatch import batched_polar, batched_svd, newton_schulz_polar, svd

VALID_MODES = (
    "adamw",
    "muon_ns5",
    "polar_svd",
    "block_svd_polar",
    "block_spectral_power",
    "block_spectral_clip",
    "spectral_power",
    "spectral_clip",
    "subspace_svd",
)


def partition_text_model_params(
    model: torch.nn.Module,
    exclude_residual_readout: bool = False,
    extra_adamw_substrings: Tuple[str, ...] = (),
) -> Dict[str, List[Tuple[str, torch.nn.Parameter]]]:
    """Split model parameters into orthogonalizable interior 2D matrices vs AdamW readout/1D groups.

    Routing rule (per audited final_layer_direction.md + F12):
      - `matrix_2d`:     interior 2D weight matrices (Q/K/V, attention/MLP transport)
      - `adamw_decay`:   output readout heads (`lm_head`, `head`, `classifier`, optional `out_proj`/`c_proj`)
      - `adamw_nodecay`: embeddings (`embed`, `wte`, `wpe`), norms, biases, 1D/scalar gates, codebooks
    """
    matrix_2d: List[Tuple[str, torch.nn.Parameter]] = []
    adamw_decay: List[Tuple[str, torch.nn.Parameter]] = []
    adamw_nodecay: List[Tuple[str, torch.nn.Parameter]] = []

    # 1D params (all norms, biases, scalar/vector gates, alpha_logits) automatically hit p.ndim < 2.
    # For 2D+ tensors, keep embeddings/codebooks/anchors/rotary tables out of orthogonalized transport,
    # while allowing 2D MLP projections like `w_gate` / `gate_proj` to stay in `matrix_2d`.
    nodecay_2d_keys = (
        "embed", "wte", "wpe", "tok_emb", "pos_emb",
        "norm", "layernorm", "rmsnorm", ".ln", "ln_",
        "bias", "codebook", "anchor", "rotary", "rope",
    )
    readout_keys = ("lm_head", "head.", "classifier", "readout")
    residual_out_keys = ("out_proj", "o_proj", "c_proj", "down_proj", "w_down", "w_out", "lora_b")

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lname = name.lower()
        if p.ndim < 2 or any(k in lname for k in nodecay_2d_keys):
            adamw_nodecay.append((name, p))
        elif any(k in lname for k in readout_keys) or any(k in lname for k in extra_adamw_substrings):
            adamw_decay.append((name, p))
        elif exclude_residual_readout and any(k in lname for k in residual_out_keys):
            adamw_decay.append((name, p))
        elif p.ndim == 2:
            matrix_2d.append((name, p))
        else:
            adamw_decay.append((name, p))

    return {
        "matrix_2d": matrix_2d,
        "adamw_decay": adamw_decay,
        "adamw_nodecay": adamw_nodecay,
    }


def _block_svd_polar_2d(
    G: Tensor,
    block_n: int = 8,
    svd_method: str = "auto",
    compute_dtype: str = "fp32",
) -> Tensor:
    """Apply fused batched Triton thin-SVD Polar across column-blocks of width `block_n`."""
    M, N = G.shape
    transposed = M < N
    X = G.transpose(0, 1).contiguous() if transposed else G.contiguous()
    m, n = X.shape

    rem = n % block_n
    if rem != 0:
        pad = block_n - rem
        X_pad = torch.cat([X, X.new_zeros((m, pad))], dim=1)
    else:
        pad = 0
        X_pad = X

    n_blocks = X_pad.shape[1] // block_n
    blocks = X_pad.reshape(m, n_blocks, block_n).permute(1, 0, 2).contiguous()
    Q_blocks = batched_polar(
        blocks,
        method=svd_method,
        compute_dtype=compute_dtype,
        differentiable=False,
    )
    Q_pad = Q_blocks.permute(1, 0, 2).reshape(m, n_blocks * block_n)
    Q = Q_pad[:, :n] if pad > 0 else Q_pad
    return Q.transpose(0, 1).contiguous() if transposed else Q


def _block_svd_shaped_2d(
    G: Tensor,
    shape_kind: str,
    block_n: int = 8,
    spectral_gamma: float = 0.25,
    spectral_tau: float = 0.1,
    svd_method: str = "auto",
    compute_dtype: str = "fp32",
) -> Tensor:
    """Fast Triton column-block spectral shaping (`2.6x` faster than NS_5, arbitrary singular-value law!)."""
    M, N = G.shape
    transposed = M < N
    X = G.transpose(0, 1).contiguous() if transposed else G.contiguous()
    m, n = X.shape

    rem = n % block_n
    if rem != 0:
        pad = block_n - rem
        X_pad = torch.cat([X, X.new_zeros((m, pad))], dim=1)
    else:
        pad = 0
        X_pad = X

    n_blocks = X_pad.shape[1] // block_n
    dt = torch.float64 if compute_dtype == "fp64" else torch.float32
    blocks = X_pad.reshape(m, n_blocks, block_n).permute(1, 0, 2).contiguous()
    U, S, Vh = batched_svd(blocks, method=svd_method, compute_dtype=dt, differentiable=False)
    S_c = S.to(dt)
    if shape_kind == "power":
        s_max = S_c.amax(dim=-1, keepdim=True).clamp_min(1e-12)
        shaped = (S_c / s_max).clamp_min(1e-12).pow(spectral_gamma)
    elif shape_kind == "clip":
        s_rms = (S_c * S_c).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
        tau_abs = spectral_tau * s_rms
        shaped = S_c / torch.sqrt(S_c * S_c + tau_abs * tau_abs)
    else:
        raise ValueError(f"Unknown block shape_kind {shape_kind!r}")

    Q_blocks = torch.bmm(U.to(dt) * shaped.unsqueeze(1), Vh.to(dt)).to(G.dtype)
    Q_pad = Q_blocks.permute(1, 0, 2).reshape(m, n_blocks * block_n)
    Q = Q_pad[:, :n] if pad > 0 else Q_pad
    return Q.transpose(0, 1).contiguous() if transposed else Q


def _subspace_svd_update_2d(
    G: Tensor,
    rank: int = 8,
    power_iters: int = 2,
    residual_scale: float = 0.25,
    svd_method: str = "auto",
    compute_dtype: str = "fp32",
) -> Tensor:
    """Top-r subspace polar orthogonalization powered by fused thin-SVD (width r <= 32).

    Computes an orthonormal sketch Q (M x r) of the dominant momentum subspace via
    `power_iters` subspace iterations, solves exact thin-SVD of the (N x r) projection
    B = G^T Q using Triton thin-SVD, replaces the top-r component with its exact polar
    factor, and keeps a damped orthogonal residual.
    """
    M, N = G.shape
    r = min(rank, M, N)
    if r == min(M, N):
        U, _, Vh = svd(G, method=svd_method, compute_dtype=compute_dtype, differentiable=False)
        return (U @ Vh).to(G.dtype)

    dt = torch.float64 if compute_dtype == "fp64" else torch.float32
    X = G.to(dt)
    col_idx = torch.linspace(0, N - 1, steps=r, device=G.device).round().long()
    Y = X[:, col_idx]
    for _ in range(power_iters):
        Q, _ = torch.linalg.qr(Y, mode="reduced")
        Z = X.transpose(0, 1) @ Q            # (N, r)
        Qz, _ = torch.linalg.qr(Z, mode="reduced")
        Y = X @ Qz                            # (M, r)

    Q, _ = torch.linalg.qr(Y, mode="reduced")  # (M, r)
    B = (X.transpose(0, 1) @ Q).unsqueeze(0)  # (1, N, r)
    Ub, Sb, Vhb = batched_svd(B, method=svd_method, compute_dtype=dt, differentiable=False)
    Ub = Ub.squeeze(0)   # (N, r)
    Vhb = Vhb.squeeze(0) # (r, r)

    U_top = Q @ Vhb.transpose(0, 1)          # (M, r)
    polar_top = U_top @ Ub.transpose(0, 1)   # (M, N), singular values = 1 on top-r

    if residual_scale > 0.0:
        proj_X = Q @ (Q.transpose(0, 1) @ X)
        res = X - proj_X
        res_rms = res.pow(2).mean().sqrt().clamp_min(1e-8)
        top_rms = polar_top.pow(2).mean().sqrt().clamp_min(1e-8)
        out = polar_top + residual_scale * (res * (top_rms / res_rms))
    else:
        out = polar_top
    return out.to(G.dtype)


def compute_spectral_direction(
    G: Tensor,
    mode: str,
    *,
    ns_steps: int = 5,
    block_n: int = 8,
    spectral_gamma: float = 0.25,
    spectral_tau: float = 0.1,
    subspace_rank: int = 8,
    subspace_residual: float = 0.25,
    svd_method: str = "auto",
    compute_dtype: str = "fp32",
    rms_normalize: bool = True,
) -> Tensor:
    """Transform a 2D momentum matrix G (M, N) into its orthogonal/spectral update direction."""
    assert G.ndim == 2, f"Expected 2D matrix, got {G.shape}"
    dt = torch.float64 if compute_dtype == "fp64" else torch.float32

    if mode == "muon_ns5":
        delta = newton_schulz_polar(G, steps=ns_steps)
    elif mode == "polar_svd":
        U, _, Vh = svd(G, method=svd_method, compute_dtype=dt, differentiable=False)
        delta = (U.to(dt) @ Vh.to(dt)).to(G.dtype)
    elif mode == "block_svd_polar":
        delta = _block_svd_polar_2d(G, block_n=block_n, svd_method=svd_method, compute_dtype=compute_dtype)
    elif mode == "block_spectral_power":
        delta = _block_svd_shaped_2d(
            G,
            shape_kind="power",
            block_n=block_n,
            spectral_gamma=spectral_gamma,
            svd_method=svd_method,
            compute_dtype=compute_dtype,
        )
    elif mode == "block_spectral_clip":
        delta = _block_svd_shaped_2d(
            G,
            shape_kind="clip",
            block_n=block_n,
            spectral_tau=spectral_tau,
            svd_method=svd_method,
            compute_dtype=compute_dtype,
        )
    elif mode == "spectral_power":
        U, S, Vh = svd(G, method=svd_method, compute_dtype=dt, differentiable=False)
        S_c = S.to(dt)
        s_max = S_c.max().clamp_min(1e-12)
        shaped = (S_c / s_max).clamp_min(1e-12).pow(spectral_gamma)
        delta = ((U.to(dt) * shaped.unsqueeze(0)) @ Vh.to(dt)).to(G.dtype)
    elif mode == "spectral_clip":
        U, S, Vh = svd(G, method=svd_method, compute_dtype=dt, differentiable=False)
        S_c = S.to(dt)
        s_rms = (S_c * S_c).mean().sqrt().clamp_min(1e-12)
        tau_abs = spectral_tau * s_rms
        shaped = S_c / torch.sqrt(S_c * S_c + tau_abs * tau_abs)
        delta = ((U.to(dt) * shaped.unsqueeze(0)) @ Vh.to(dt)).to(G.dtype)
    elif mode == "subspace_svd":
        delta = _subspace_svd_update_2d(
            G,
            rank=subspace_rank,
            residual_scale=subspace_residual,
            svd_method=svd_method,
            compute_dtype=compute_dtype,
        )
    else:
        raise ValueError(f"Unsupported spectral mode {mode!r}; expected one of {VALID_MODES}")

    if rms_normalize:
        cur_rms = delta.float().pow(2).mean().sqrt().clamp_min(1e-12)
        delta = delta * (0.2 / cur_rms).to(delta.dtype)
    return delta


class SVDTextOptimizer(Optimizer):
    """Unified SVD/Polar/Muon + AdamW hybrid optimizer for text models.

    Param groups with `use_svd=True` use the configured spectral/orthogonal mode;
    all other param groups (readouts, embeddings, norms, biases, gates) run standard
    decoupled AdamW so output layers stay well-conditioned.
    """

    def __init__(
        self,
        param_groups: List[Dict[str, Any]],
        *,
        mode: str = "polar_svd",
        lr: float = 1e-3,
        adamw_lr: float = 3e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
        block_n: int = 8,
        spectral_gamma: float = 0.25,
        spectral_tau: float = 0.1,
        subspace_rank: int = 8,
        subspace_residual: float = 0.25,
        svd_method: str = "auto",
        compute_dtype: str = "fp32",
        rms_normalize: bool = True,
    ):
        if mode not in VALID_MODES:
            raise ValueError(f"Unknown mode {mode!r}; valid modes: {VALID_MODES}")
        defaults = dict(
            mode=mode,
            lr=lr,
            adamw_lr=adamw_lr,
            momentum=momentum,
            nesterov=nesterov,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            use_svd=(mode != "adamw"),
            ns_steps=ns_steps,
            block_n=block_n,
            spectral_gamma=spectral_gamma,
            spectral_tau=spectral_tau,
            subspace_rank=subspace_rank,
            subspace_residual=subspace_residual,
            svd_method=svd_method,
            compute_dtype=compute_dtype,
            rms_normalize=rms_normalize,
        )
        super().__init__(param_groups, defaults)
        self.last_step_stats: Dict[str, float] = {}

    @classmethod
    def from_model(
        cls,
        model: torch.nn.Module,
        *,
        mode: str = "polar_svd",
        lr: float = 1e-3,
        adamw_lr: float = 3e-4,
        matrix_wd: float = 0.01,
        readout_wd: float = 0.1,
        exclude_residual_readout: bool = False,
        **kwargs: Any,
    ) -> "SVDTextOptimizer":
        parts = partition_text_model_params(model, exclude_residual_readout=exclude_residual_readout)
        use_svd_for_matrices = mode != "adamw"
        groups: List[Dict[str, Any]] = []
        if parts["matrix_2d"]:
            groups.append(
                dict(
                    name="matrix_2d",
                    params=[p for _, p in parts["matrix_2d"]],
                    lr=lr if use_svd_for_matrices else adamw_lr,
                    weight_decay=matrix_wd,
                    use_svd=use_svd_for_matrices,
                )
            )
        if parts["adamw_decay"]:
            groups.append(
                dict(
                    name="adamw_decay",
                    params=[p for _, p in parts["adamw_decay"]],
                    lr=adamw_lr,
                    weight_decay=readout_wd,
                    use_svd=False,
                )
            )
        if parts["adamw_nodecay"]:
            groups.append(
                dict(
                    name="adamw_nodecay",
                    params=[p for _, p in parts["adamw_nodecay"]],
                    lr=adamw_lr,
                    weight_decay=0.0,
                    use_svd=False,
                )
            )
        return cls(groups, mode=mode, lr=lr, adamw_lr=adamw_lr, **kwargs)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], Tensor]] = None) -> Optional[Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        svd_rms_vals: List[float] = []
        adam_rms_vals: List[float] = []

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            use_svd = bool(group["use_svd"]) and group["mode"] != "adamw"

            if use_svd:
                mu = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                mode = group["mode"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(mu).add_(g)
                    update_in = g.add(buf, alpha=mu) if nesterov else buf

                    direction = compute_spectral_direction(
                        update_in,
                        mode=mode,
                        ns_steps=group["ns_steps"],
                        block_n=group["block_n"],
                        spectral_gamma=group["spectral_gamma"],
                        spectral_tau=group["spectral_tau"],
                        subspace_rank=group["subspace_rank"],
                        subspace_residual=group["subspace_residual"],
                        svd_method=group["svd_method"],
                        compute_dtype=group["compute_dtype"],
                        rms_normalize=group["rms_normalize"],
                    )
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(direction, alpha=-lr)
                    svd_rms_vals.append(float((lr * direction.float()).pow(2).mean().sqrt().item()))
            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    step_t = state["step"]
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]

                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                    bc1 = 1.0 - beta1 ** step_t
                    bc2 = 1.0 - beta2 ** step_t
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    step_dir = (exp_avg / bc1) / denom

                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(step_dir, alpha=-lr)
                    adam_rms_vals.append(float((lr * step_dir.float()).pow(2).mean().sqrt().item()))

        self.last_step_stats = {
            "matrix_update_rms": float(sum(svd_rms_vals) / len(svd_rms_vals)) if svd_rms_vals else 0.0,
            "adamw_update_rms": float(sum(adam_rms_vals) / len(adam_rms_vals)) if adam_rms_vals else 0.0,
        }
        return loss
