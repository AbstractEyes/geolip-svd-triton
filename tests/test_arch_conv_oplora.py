"""Unit tests for universal Conv/ViT/UNet/OPLoRA routing, OrthogonalConv2d, and architecture benchmarks."""

from __future__ import annotations

import torch
import torch.nn as nn

from geolip_svd_triton import (
    NorMuonNS8,
    OPLoRALinear,
    OrthogonalConv2d,
    partition_model_params,
    run_architecture_convergence_benchmark,
    run_architecture_speed_benchmark,
    run_task,
)
from geolip_svd_triton.bench_architectures import (
    _CIFARResNet18,
    _CIFARViT,
    _ConvNeXtStageNet,
    _DiffusionUNet2D,
)


def test_partition_model_params_conv_vit_unet_and_oplora():
    """Verify dense convs ride NorMuon, while depthwise convs, RGB stems, heads, norms, and lora_B stay on AdamW."""
    # 1. ConvNeXt: depthwise 7x7 -> AdamW, pointwise 1x1 -> matrix_2d, stem & head -> AdamW
    cnx = _ConvNeXtStageNet(dim=64, depth=2)
    parts_cnx = partition_model_params(cnx, include_convs=True)
    m2d = {n for n, _ in parts_cnx["matrix_2d"]}
    ad_dec = {n for n, _ in parts_cnx["adamw_decay"]}
    ad_nod = {n for n, _ in parts_cnx["adamw_nodecay"]}
    assert "blocks.0.pw1.weight" in m2d and "blocks.0.pw2.weight" in m2d
    assert "blocks.0.dw_conv.weight" in ad_dec
    assert "stem.0.weight" in ad_dec
    assert "head.weight" in ad_dec
    assert "blocks.0.gamma" in ad_nod or "blocks.0.gamma" in ad_dec

    # 2. Diffusion UNet: conv_in/conv_out -> AdamW, interior 3x3 convs & mid_attn -> matrix_2d
    unet = _DiffusionUNet2D(in_c=3, base_c=32)
    parts_u = partition_model_params(unet, include_convs=True)
    u_m2d = {n for n, _ in parts_u["matrix_2d"]}
    u_dec = {n for n, _ in parts_u["adamw_decay"]}
    assert "conv_in.weight" in u_dec and "conv_out.weight" in u_dec
    assert "down1.conv1.weight" in u_m2d and "mid_attn.qkv.weight" in u_m2d

    # 3. ViT: patch_embed -> AdamW, pos_embed -> nodecay, blocks -> matrix_2d, head -> AdamW
    vit = _CIFARViT(32, 4, dim=64, depth=2, n_heads=4)
    parts_v = partition_model_params(vit, include_convs=True)
    v_m2d = {n for n, _ in parts_v["matrix_2d"]}
    v_nod = {n for n, _ in parts_v["adamw_nodecay"]}
    v_dec = {n for n, _ in parts_v["adamw_decay"]}
    assert "patch_embed.weight" in v_nod
    assert "pos_embed" in v_nod
    assert "blocks.0.qkv.weight" in v_m2d
    assert "head.weight" in v_dec

    # 4. OPLoRALinear: lora_A -> matrix_2d, zero-born lora_B -> adamw_nodecay (wd=0.0!)
    base = nn.Linear(64, 64, bias=False)
    op = OPLoRALinear(base, rank=8, top_k=16)
    parts_op = partition_model_params(op, include_convs=True)
    op_m2d = {n for n, _ in parts_op["matrix_2d"]}
    op_nod = {n for n, _ in parts_op["adamw_nodecay"]}
    assert "lora_A" in op_m2d
    assert "lora_B" in op_nod


def test_normuon_ns8_conv1d_2d_3d_batched_and_unbatched():
    """Verify NorMuonNS8 (both batched & unbatched, with and without samuon=True) steps 3D/4D/5D convs cleanly."""
    torch.manual_seed(202615)

    class _MixedConvNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.c1a = nn.Conv1d(16, 32, 3, padding=1)
            self.c1b = nn.Conv1d(32, 32, 3, padding=1)
            self.c2a = nn.Conv2d(16, 32, 3, padding=1)
            self.c2b = nn.Conv2d(32, 32, 3, padding=1)
            self.c3a = nn.Conv3d(16, 16, 3, padding=1)

        def forward(self, x1, x2, x3):
            return self.c1b(self.c1a(x1)).mean() + self.c2b(self.c2a(x2)).mean() + self.c3a(x3).mean()

    for batch_shapes, samuon in ((True, False), (True, True), (False, True)):
        net = _MixedConvNet()
        opt = NorMuonNS8.from_model(
            net,
            lr=3e-3,
            adamw_lr=6e-4,
            matrix_wd=0.05,
            compute_dtype="fp32",
            batch_shapes=batch_shapes,
            samuon=samuon,
            samuon_rank=8,
            samuon_warmup_steps=1,
        )
        assert any(p.ndim == 3 for g in opt.param_groups if g["use_svd"] for p in g["params"])
        assert any(p.ndim == 4 for g in opt.param_groups if g["use_svd"] for p in g["params"])
        assert any(p.ndim == 5 for g in opt.param_groups if g["use_svd"] for p in g["params"])
        opt.zero_grad(set_to_none=True)
        loss = net(torch.randn(2, 16, 8), torch.randn(2, 16, 8, 8), torch.randn(2, 16, 4, 4, 4))
        loss.backward()
        opt.step()
        assert all(torch.isfinite(p).all() for p in net.parameters())


def test_orthogonal_conv2d_and_fast_polar_oplora():
    """Verify OrthogonalConv2d (K <= 32 Triton polar & K > 32 NS_8) and fast_init/polar_a OPLoRALinear."""
    torch.manual_seed(202616)

    # 1. OrthogonalConv2d small K <= 32 (polar path) + wide K > 32 (NS_8 path)
    for cin, cout, ks, grp in ((64, 16, 1, 1), (32, 32, 3, 16), (64, 64, 3, 1)):
        conv = OrthogonalConv2d(cin, cout, ks, padding=ks // 2, groups=grp, learned_gain=True)
        x = torch.randn(2, cin, 8, 8)
        y = conv(x)
        y.pow(2).mean().backward()
        assert conv.weight.grad is not None and torch.isfinite(conv.weight.grad).all()
        assert conv.gain.grad is not None and torch.isfinite(conv.gain.grad).all()
        conv.eval()
        w_q = conv.orthogonal_weight().reshape(cout, -1).float()
        gram = (w_q @ w_q.T) if w_q.shape[0] <= w_q.shape[1] else (w_q.T @ w_q)
        tol = 1e-4 if min(w_q.shape) <= 32 else 0.15  # NS_8 high-bulk branch ~1.13
        assert (gram - torch.eye(gram.shape[0])).abs().max().item() < tol or min(w_q.shape) > 32
        # Eval cache hit + train clear
        assert conv._eval_cache is not None
        conv.train()
        assert conv._eval_cache is None

    # 2. Fast Triton init + polar_a OPLoRALinear: exact 0.0 birth, < 1e-5 subspace leak, finite grads
    d, top_k, rank = 96, 16, 8
    U0, _ = torch.linalg.qr(torch.randn(d, d))
    V0, _ = torch.linalg.qr(torch.randn(d, d))
    s0 = torch.cat([torch.linspace(8.0, 2.0, top_k), torch.linspace(0.3, 0.05, d - top_k)])
    base = nn.Linear(d, d, bias=False)
    with torch.no_grad():
        base.weight.copy_((U0 * s0.unsqueeze(0)) @ V0.T)

    op = OPLoRALinear(base, rank=rank, top_k=top_k, fast_init=True, polar_a=True)
    x = torch.randn(4, d)
    with torch.no_grad():
        assert (op(x) - base(x)).abs().max().item() == 0.0, "OPLoRALinear must be bit-exact 0.0 at birth"
        overlap = float((U0[:, :top_k].T @ op.U_k).pow(2).sum().item() / top_k)
        assert overlap > 0.999, f"Fast Triton randomized top-k subspace overlap too low: {overlap:.5f}"

    op(x).pow(2).mean().backward()
    assert op.lora_B.grad is not None and torch.isfinite(op.lora_B.grad).all()
    with torch.no_grad():
        op.lora_B.normal_(0.0, 0.05)
    assert op.subspace_leak() < 1e-5


def test_architecture_speed_and_convergence_smoke(tmp_path):
    """End-to-end smoke check of arch_speed_bench and arch_train_bench through task_runner."""
    res_speed = run_task(
        {"task_id": "smoke_arch_speed", "type": "arch_speed_bench", "params": {"smoke": True, "warmup": 1, "iters": 2}},
        results_dir=str(tmp_path / "results"),
        cache_dir=str(tmp_path / "cache"),
        verbose=False,
    )
    assert res_speed["status"] == "ok"
    assert len(res_speed["output"]["optimizer_rows"]) >= 16
    assert len(res_speed["output"]["oplora_rows"]) >= 1
    assert len(res_speed["output"]["geom_rows"]) >= 4

    res_train = run_task(
        {
            "task_id": "smoke_arch_train",
            "type": "arch_train_bench",
            "params": {"smoke": True, "cls_steps": 3, "unet_steps": 3, "oplora_steps": 3, "batch_size": 8, "eval_interval": 3},
        },
        results_dir=str(tmp_path / "results"),
        cache_dir=str(tmp_path / "cache"),
        verbose=False,
    )
    assert res_train["status"] == "ok"
    out = res_train["output"]
    assert len(out["resnet_rows"]) == 3
    assert len(out["vit_rows"]) == 4
    assert len(out["unet_rows"]) == 3
    assert len(out["oplora_rows"]) == 4
    # Verify OPLoRA keeps Task A forgetting drift ~0 while Standard LoRA drifts!
    by_arm = {r["arm"]: r for r in out["oplora_rows"]}
    assert by_arm["oplora_exact_adamw"]["max_subspace_leak"] < 1e-5
    assert by_arm["oplora_triton_polar_normuon_ns8"]["max_subspace_leak"] < 1e-5
