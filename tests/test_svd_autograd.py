"""Autograd & fp64 finite-difference gradcheck tests for ThinSVDFunction and PolarFactorFunction."""

import pytest
import torch

from geolip_svd_triton import (
    PolarFactorFunction,
    ThinSVDFunction,
    batched_polar,
    batched_svd,
    polar,
    polar_backward_pytorch,
    svd,
    svd_backward_pytorch,
)


@pytest.mark.parametrize("shape", [(2, 7, 4), (2, 4, 4), (2, 4, 7)])
def test_thin_svd_fp64_gradcheck_full_loss(shape):
    torch.manual_seed(42)
    A = torch.randn(shape, dtype=torch.float64, requires_grad=True)
    W_u = torch.randn((shape[0], shape[1], min(shape[1], shape[2])), dtype=torch.float64)
    W_v = torch.randn((shape[0], min(shape[1], shape[2]), shape[2]), dtype=torch.float64)

    def fn(x):
        U, S, Vh = batched_svd(x, method="torch", compute_dtype="fp64", bwd_method="pytorch")
        # Sign-invariant quadratic forms in U and Vh + singular values S
        Q = torch.bmm(U, Vh)
        return (Q * (torch.bmm(W_u, W_v) if shape[1] == shape[2] else 1.0)).sum() + (S ** 2).sum()

    assert torch.autograd.gradcheck(fn, (A,), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_thin_svd_partial_grad_outputs():
    """Verify backward handles U-only, S-only, Vh-only, and combined gradients cleanly."""
    torch.manual_seed(7)
    A_base = torch.randn((3, 9, 5), dtype=torch.float64)

    for mode in ("U_only", "S_only", "Vh_only", "U_Vh"):
        A_ref = A_base.clone().requires_grad_(True)
        Ur, Sr, Vhr = torch.linalg.svd(A_ref, full_matrices=False)
        A_our = A_base.clone().requires_grad_(True)
        Uo, So, Vho = batched_svd(A_our, method="gram_eigh", compute_dtype="fp64", bwd_method="pytorch")

        if mode == "U_only":
            # Sign-invariant U U^T loss
            loss_r = (torch.bmm(Ur, Ur.transpose(1, 2)) ** 2).sum()
            loss_o = (torch.bmm(Uo, Uo.transpose(1, 2)) ** 2).sum()
        elif mode == "S_only":
            loss_r = (Sr * torch.arange(1, 6, dtype=torch.float64)).sum()
            loss_o = (So * torch.arange(1, 6, dtype=torch.float64)).sum()
        elif mode == "Vh_only":
            # Sign-invariant projector Vh^T diag(w) Vh
            w = torch.linspace(1.0, 2.0, 5, dtype=torch.float64).view(1, 5, 1)
            loss_r = (torch.bmm(Vhr.transpose(1, 2), Vhr * w) ** 2).sum()
            loss_o = (torch.bmm(Vho.transpose(1, 2), Vho * w) ** 2).sum()
        else:
            loss_r = (torch.bmm(Ur, Vhr) ** 2).sum()
            loss_o = (torch.bmm(Uo, Vho) ** 2).sum()

        loss_r.backward()
        loss_o.backward()
        err = (A_our.grad - A_ref.grad).abs().max().item()
        assert err < 1e-9, f"{mode} backward mismatch: {err}"


@pytest.mark.parametrize("shape", [(2, 7, 4), (2, 4, 4), (2, 4, 7)])
def test_polar_factor_fp64_gradcheck(shape):
    torch.manual_seed(11)
    A = torch.randn(shape, dtype=torch.float64, requires_grad=True)

    def fn(x):
        return batched_polar(x, method="torch", compute_dtype="fp64", bwd_method="pytorch")

    assert torch.autograd.gradcheck(fn, (A,), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_polar_factor_exact_degenerate_singular_values():
    """Polar backward 1/(s_i + s_j) must remain exact and finite even when s_0 == s_1 == ... == 2.0."""
    torch.manual_seed(123)
    U0 = torch.linalg.qr(torch.randn((2, 10, 4), dtype=torch.float64)).Q
    V0 = torch.linalg.qr(torch.randn((2, 4, 4), dtype=torch.float64)).Q
    A = (2.0 * torch.bmm(U0, V0.transpose(1, 2))).detach().requires_grad_(True)

    assert torch.autograd.gradcheck(
        lambda x: batched_polar(x, method="torch", compute_dtype="fp64", bwd_method="pytorch"),
        (A,),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )


def test_arbitrary_rank_svd_and_polar_autograd():
    """Check 2D and 4D wrappers preserve shapes and propagate gradients."""
    torch.manual_seed(5)
    for shape in [(8, 4), (2, 3, 6, 4), (2, 3, 4, 6)]:
        A = torch.randn(shape, dtype=torch.float64, requires_grad=True)
        U, S, Vh = svd(A, method="torch", compute_dtype="fp64", bwd_method="pytorch")
        K = min(shape[-2], shape[-1])
        assert U.shape == (*shape[:-2], shape[-2], K)
        assert S.shape == (*shape[:-2], K)
        assert Vh.shape == (*shape[:-2], K, shape[-1])
        recon = torch.matmul(U * S.unsqueeze(-2), Vh)
        assert (recon - A).abs().max().item() < 1e-12

        Q = polar(A, method="torch", compute_dtype="fp64", bwd_method="pytorch")
        assert Q.shape == shape
        (Q.pow(2).sum() + S.sum()).backward()
        assert A.grad is not None and torch.isfinite(A.grad).all()
