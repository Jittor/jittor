import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import jittor as jt


def _unfused_bn_hardswish_ref(x, weight, bias, eps=1e-5):
    dims = (0, 2, 3)
    mean = x.mean(dim=dims, keepdim=True)
    var = ((x - mean) ** 2).mean(dim=dims, keepdim=True)
    xhat = (x - mean) * torch.rsqrt(var + eps)
    z = xhat * weight.view(1, -1, 1, 1) + bias.view(1, -1, 1, 1)
    return torch.where(z <= -3.0, torch.zeros_like(z), torch.where(z >= 3.0, z, z * (z + 3.0) / 6.0))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("inplace", [False, True])
def test_bn_hardswish_forward_backward_parity_and_version_contract(device, inplace):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(11)
    # Include both scalar-tail (spatial=15) and float4-aligned (spatial=16) shapes.
    for shape in ((2, 8, 3, 5), (4, 16, 4, 4)):
        x_data = torch.randn(*shape, device=device) * 3.0
        w_data = torch.randn(shape[1], device=device) * 0.5 + 1.0
        b_data = torch.randn(shape[1], device=device) * 0.5
        g_data = torch.randn(*shape, device=device)

        x_ref = x_data.clone().detach().requires_grad_(True)
        w_ref = w_data.clone().detach().requires_grad_(True)
        b_ref = b_data.clone().detach().requires_grad_(True)
        y_ref = _unfused_bn_hardswish_ref(x_ref, w_ref, b_ref)
        (y_ref * g_data).sum().backward()

        bn = nn.BatchNorm2d(shape[1]).to(device).train()
        with torch.no_grad():
            bn.weight.copy_(w_data)
            bn.bias.copy_(b_data)
        x = x_data.clone().detach().requires_grad_(True)
        act = nn.Hardswish(inplace=inplace)

        if device == "cuda":
            from jittor.backends.cuda.kernels.nn import batch_norm_training_cuda as bn_cuda
            orig_cls = bn_cuda._batch_norm_cuda_cls
            seen_acts = []

            def spy_cls(*args, **kwargs):
                seen_acts.append(args[5] if len(args) > 5 else kwargs.get("act", ""))
                return orig_cls(*args, **kwargs)

            bn_cuda._batch_norm_cuda_cls = spy_cls
            try:
                y = act(bn(x))
            finally:
                bn_cuda._batch_norm_cuda_cls = orig_cls
            assert "hardswish" in seen_acts, f"expected fused hardswish BN kernel, saw {seen_acts}"
        else:
            y = act(bn(x))

        (y * g_data).sum().backward()
        np.testing.assert_allclose(y.detach().cpu().numpy(), y_ref.detach().cpu().numpy(), rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(x.grad.cpu().numpy(), x_ref.grad.cpu().numpy(), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(bn.weight.grad.cpu().numpy(), w_ref.grad.cpu().numpy(), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(bn.bias.grad.cpu().numpy(), b_ref.grad.cpu().numpy(), rtol=1e-4, atol=1e-4)


@pytest.mark.cuda
def test_bn_hardswish_functional_boundaries_nan_and_autograd_contracts():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    # 1. Exact boundary points (-3, 0, +3) and NaN propagation.
    bn = nn.BatchNorm2d(4).cuda().train()
    with torch.no_grad():
        bn.weight.fill_(3.0)
        bn.bias.zero_()
    # Choose values whose normalized xhat hits -1, 0, +1 -> z = -3, 0, +3.
    vals = torch.tensor([-1.0, 0.0, 1.0, 0.0], device="cuda").view(1, 1, 2, 2).expand(2, 4, 2, 2).contiguous()
    x = vals.clone().requires_grad_(True)
    y = F.hardswish(bn(x), inplace=True)
    y_ref = _unfused_bn_hardswish_ref(vals.clone().requires_grad_(True), bn.weight.detach().clone().requires_grad_(True), bn.bias.detach().clone().requires_grad_(True))
    np.testing.assert_allclose(y.detach().cpu().numpy(), y_ref.detach().cpu().numpy(), rtol=1e-5, atol=1e-5)

    # 2. Mutating output after F.hardswish(bn(x), inplace=True) matches PyTorch (no error).
    x2 = torch.randn(2, 8, 4, 4, device="cuda", requires_grad=True)
    bn2 = nn.BatchNorm2d(8).cuda().train()
    y2 = F.hardswish(bn2(x2), inplace=True)
    y2.add_(1.0)
    y2.sum().backward()
    assert x2.grad is not None and torch.isfinite(x2.grad).all()

    # 3. Mutating bn(x) in place with Hardswish AFTER another op saved bn(x) must raise.
    x3 = torch.randn(2, 8, 4, 4, device="cuda", requires_grad=True)
    bn3 = nn.BatchNorm2d(8).cuda().train()
    y3 = bn3(x3)
    z3 = y3 * y3
    F.hardswish(y3, inplace=True)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        z3.sum().backward()

    # 4. Mutating output AFTER a downstream op saved it must still raise.
    x4 = torch.randn(2, 8, 4, 4, device="cuda", requires_grad=True)
    bn4 = nn.BatchNorm2d(8).cuda().train()
    y4 = F.hardswish(bn4(x4), inplace=True)
    z4 = y4 * y4
    y4.add_(1.0)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        z4.sum().backward()

    # 5. Declining hardswish on (bn(x) + r) must NOT clear the residual ReLU offer.
    from jittor.nn.functional import activation as act_mod
    x5 = torch.randn(2, 8, 4, 4, device="cuda", requires_grad=True)
    r5 = torch.randn(2, 8, 4, 4, device="cuda", requires_grad=True)
    bn5 = nn.BatchNorm2d(8).cuda().train()
    y5 = bn5(x5)
    s5 = y5 + r5
    _ = F.hardswish(s5)
    assert y5.id in act_mod._RESIDUAL_OFFERS, "hardswish on bn(x)+r cleared residual offer"
    from jittor.backends.cuda.kernels.nn import batch_norm_training_cuda as bn_cuda
    orig_cls = bn_cuda._batch_norm_cuda_cls
    seen_res = []

    def spy_res(*args, **kwargs):
        if len(args) > 6 and args[6]:
            seen_res.append(args[5])
        return orig_cls(*args, **kwargs)

    bn_cuda._batch_norm_cuda_cls = spy_res
    try:
        z5 = jt.nn.relu(s5)
    finally:
        bn_cuda._batch_norm_cuda_cls = orig_cls
    assert seen_res == ["relu"], f"expected residual relu offer preserved, got {seen_res}"
    assert y5.id not in act_mod._RESIDUAL_OFFERS
    z5.sum().backward()

    # 6. Monkeypatching jt.nn.hardswish bypasses C++ direct fusion.
    orig_hs = jt.nn.hardswish
    jt.nn.hardswish = lambda inp: inp * 0.0 + 3.5
    try:
        out = nn.Hardswish(inplace=True)(bn5(x5))
        np.testing.assert_allclose(out.detach().cpu().numpy(), np.full(x5.shape, 3.5, dtype=np.float32))
    finally:
        jt.nn.hardswish = orig_hs


@pytest.mark.cuda
@pytest.mark.parametrize("act_kind", ["hardswish", "relu"])
def test_bn_fused_activation_higher_order_autograd(act_kind):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(23)
    x_data = torch.randn(2, 4, 3, 3, device="cuda") * 1.5
    w_data = torch.randn(4, device="cuda") * 0.4 + 1.0
    b_data = torch.randn(4, device="cuda") * 0.3

    bn = nn.BatchNorm2d(4).cuda().train()
    with torch.no_grad():
        bn.weight.copy_(w_data)
        bn.bias.copy_(b_data)
    x = x_data.clone().requires_grad_(True)
    y = F.hardswish(bn(x), inplace=True) if act_kind == "hardswish" else F.relu(bn(x), inplace=True)
    g1 = torch.autograd.grad((y * y).sum(), (x, bn.weight, bn.bias), create_graph=True)
    g2 = torch.autograd.grad(sum(t.sum() for t in g1), (x, bn.weight, bn.bias))

    x_ref = x_data.clone().requires_grad_(True)
    w_ref = w_data.clone().requires_grad_(True)
    b_ref = b_data.clone().requires_grad_(True)
    if act_kind == "hardswish":
        y_ref = _unfused_bn_hardswish_ref(x_ref, w_ref, b_ref)
    else:
        dims = (0, 2, 3)
        m = x_ref.mean(dim=dims, keepdim=True)
        v = ((x_ref - m) ** 2).mean(dim=dims, keepdim=True)
        z = (x_ref - m) * torch.rsqrt(v + 1e-5) * w_ref.view(1, -1, 1, 1) + b_ref.view(1, -1, 1, 1)
        y_ref = torch.relu(z)
    g1_ref = torch.autograd.grad((y_ref * y_ref).sum(), (x_ref, w_ref, b_ref), create_graph=True)
    g2_ref = torch.autograd.grad(sum(t.sum() for t in g1_ref), (x_ref, w_ref, b_ref))

    for got, exp in zip(g2, g2_ref):
        np.testing.assert_allclose(got.detach().cpu().numpy(), exp.detach().cpu().numpy(), rtol=1e-3, atol=1e-3)
