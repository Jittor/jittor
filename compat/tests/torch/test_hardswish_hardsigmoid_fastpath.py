"""Regression tests for native C++ Hardswish and Hardsigmoid fast dispatch."""

import math

import jittor as jt
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

_DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
_DTYPES = [torch.float32, torch.float16, torch.bfloat16]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("inplace", [False, True])
def test_hardswish_hardsigmoid_module_and_functional_parity(device, dtype, inplace):
    rtol, atol = (1e-5, 1e-6) if dtype == torch.float32 else (2e-2, 2e-2)
    vals = [-4.0, -3.0, -1.5, -0.25, 0.0, 0.25, 1.5, 3.0, 4.0]
    go_vals = [0.5 * (i + 1) for i in range(len(vals))]

    for mod_cls, fn_oop, fn_ip in [
        (nn.Hardswish, lambda z: F.hardswish(z, inplace=False), lambda z: F.hardswish(z, inplace=True)),
        (nn.Hardsigmoid, lambda z: F.hardsigmoid(z, inplace=False), lambda z: F.hardsigmoid(z, inplace=True)),
    ]:
        mod = mod_cls(inplace=inplace).to(device)
        for runner in [mod, fn_ip if inplace else fn_oop]:
            x = torch.tensor(vals, device=device, dtype=dtype, requires_grad=True)
            x_ref = torch.tensor(vals, device=device, dtype=dtype, requires_grad=True)
            go = torch.tensor(go_vals, device=device, dtype=dtype)

            z = x * 1.0
            y = runner(z)
            if inplace:
                assert y is z
            y_ref = fn_oop(x_ref * 1.0)
            (g,) = torch.autograd.grad(y, x, grad_outputs=go)
            (g_ref,) = torch.autograd.grad(y_ref, x_ref, grad_outputs=go)

            np.testing.assert_allclose(
                y.detach().float().cpu().numpy(),
                y_ref.detach().float().cpu().numpy(),
                rtol=rtol,
                atol=atol,
            )
            np.testing.assert_allclose(
                g.float().cpu().numpy(),
                g_ref.float().cpu().numpy(),
                rtol=rtol,
                atol=atol,
            )


@pytest.mark.parametrize("device", _DEVICES)
def test_hardswish_hardsigmoid_inplace_post_mutation_and_double_backward(device):
    vals = [
        -3.5,
        -3.0,
        float(np.nextafter(np.float32(-3.0), np.float32(0.0))),
        -0.5,
        0.0,
        0.5,
        float(np.nextafter(np.float32(3.0), np.float32(-np.inf))),
        3.0,
        3.5,
    ]
    for mod_cls, fn_ref in [
        (nn.Hardswish, lambda z: F.hardswish(z, inplace=False)),
        (nn.Hardsigmoid, lambda z: F.hardsigmoid(z, inplace=False)),
    ]:
        mod = mod_cls(inplace=True).to(device)
        x = torch.tensor(vals, device=device, dtype=torch.float32, requires_grad=True)
        x_ref = torch.tensor(vals, device=device, dtype=torch.float32, requires_grad=True)
        z = x * 1.0
        y = mod(z)
        assert y is z
        # Mutating y after in-place Hardswish/Hardsigmoid must remain valid.
        y.add_(1.0)
        (g,) = torch.autograd.grad(y.sum(), x)
        (g_ref,) = torch.autograd.grad((fn_ref(x_ref * 1.0) + 1.0).sum(), x_ref)
        np.testing.assert_allclose(g.cpu().numpy(), g_ref.cpu().numpy(), rtol=1e-5, atol=1e-6)

    # Double backward on Hardswish(inplace=True): d^2/dx^2 [x*(x+3)/6] = 1/3 for -3 < x < 3.
    x2 = torch.tensor([-4.0, -1.0, 0.5, 4.0], device=device, dtype=torch.float32, requires_grad=True)
    y2 = nn.Hardswish(inplace=True)(x2 * 1.0)
    (g1,) = torch.autograd.grad(y2.sum(), x2, create_graph=True)
    (g2,) = torch.autograd.grad(g1.sum(), x2)
    np.testing.assert_allclose(g2.cpu().numpy(), [0.0, 1.0 / 3.0, 1.0 / 3.0, 0.0], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", _DEVICES)
def test_hardswish_hardsigmoid_alias_and_autograd_guards(device):
    for mod_cls in (nn.Hardswish, nn.Hardsigmoid):
        mod = mod_cls(inplace=True).to(device)

        # External alias must see in-place write.
        with torch.no_grad():
            base = torch.linspace(-4.0, 4.0, 16, device=device)
            z = base * 1.0
            alias = z.view_as(z)
            expected = mod_cls(inplace=False)(base).cpu().numpy()
            out = mod(z)
            assert out is z
            np.testing.assert_allclose(alias.cpu().numpy(), expected, rtol=1e-5, atol=1e-6)

        # Leaf tensor requiring grad must raise RuntimeError.
        leaf = torch.randn(8, device=device, requires_grad=True)
        with pytest.raises(RuntimeError):
            mod(leaf)

        # View of trainable leaf must raise RuntimeError.
        leaf2 = torch.randn(8, device=device, requires_grad=True)
        with pytest.raises(RuntimeError):
            mod(leaf2[:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_hardswish_hardsigmoid_lazy_and_vertical_fusion():
    with jt.flag_scope(use_cuda=1, auto_graph_replay=0):
        x = torch.randn(2, 16, 16, 16, device="cuda", dtype=torch.float32)
        sc = torch.randn(1, 16, 1, 1, device="cuda", dtype=torch.float32)
        bi = torch.randn(1, 16, 1, 1, device="cuda", dtype=torch.float32)
        jt.sync_all(True)

        hw_ip = nn.Hardswish(inplace=True)
        hs_ip = nn.Hardsigmoid(inplace=True)
        hs_oop = nn.Hardsigmoid(inplace=False)

        # 1. Private in-place Hardswish stays lazy (zero mid-forward sync) in both eval and train.
        with torch.no_grad():
            z = x * sc + bi
            assert not z._mem_ptr_now
            y = hw_ip(z)
            assert y is z
            assert not y._mem_ptr_now
            assert y._producer_op() == "fast_unary_ext"

        xt = x.detach().clone().requires_grad_(True)
        zt = xt * sc + bi
        yt = hw_ip(zt)
        assert yt is zt
        assert not yt._mem_ptr_now
        assert yt._producer_op() == "fast_unary_ext"
        (gt,) = torch.autograd.grad(yt.sum(), xt)
        assert gt.shape == xt.shape

        # 2. Hardsigmoid preserves vertical fusion on lazy no_grad chains while
        #    standalone materialized inputs take fast_unary_ext directly once published.
        with torch.no_grad():
            # Warm up once to publish the module onto the native C++ call path.
            _ = hs_oop(x)
            _ = hw_ip(x * sc + bi)
            jt.sync_all(True)
            assert hs_oop(x)._producer_op() == "fast_unary_ext"
            ref_prod = F.hardsigmoid(x * sc + bi)._producer_op()
            assert ref_prod != "fast_unary_ext"
            assert hs_oop(x * sc + bi)._producer_op() == ref_prod
            z_hs = x * sc + bi
            y_hs = hs_ip(z_hs)
            assert y_hs is z_hs
            assert not y_hs._mem_ptr_now
            assert y_hs._producer_op() == ref_prod

            # 3. Hardswish preserves fast_unary_ext extreme-value semantics (1e38 -> 1e38, -inf -> 0.0).
            ext = torch.tensor([1e38, -float("inf"), float("nan")], device="cuda", dtype=torch.float32)
            one = torch.ones((1,), device="cuda", dtype=torch.float32)
            res = hw_ip(ext * one).cpu().numpy()
            assert math.isfinite(float(res[0])) and float(res[0]) == np.float32(1e38)
            assert float(res[1]) == 0.0
            assert math.isnan(float(res[2]))

        # 4. Monkeypatching jt.nn.hardswish must bypass C++ fast dispatch.
        calls = []
        orig_hw = jt.nn.hardswish
        try:
            def _patched_hw(t):
                calls.append(1)
                return orig_hw(t)

            jt.nn.hardswish = _patched_hw
            with torch.no_grad():
                _ = hw_ip(x * sc + bi)
            assert len(calls) == 1
        finally:
            jt.nn.hardswish = orig_hw
