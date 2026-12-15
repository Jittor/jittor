"""Regression tests for fused CUDA cross_entropy, nll_loss, bce_with_logits, and avg pools."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("weighted", [False, True])
def test_cross_entropy_and_nll_cuda_cpu_parity(reduction, weighted):
    rng = np.random.RandomState(11)
    x_np = rng.randn(32, 64).astype(np.float32)
    t_np = rng.randint(0, 64, size=(32,)).astype(np.int64)
    t_np[0] = -100
    w_np = (rng.rand(64).astype(np.float32) + 0.1) if weighted else None

    for fn, inp_np, t_arr, ign in [
        (F.cross_entropy, x_np, t_np, -100),
        (F.nll_loss, x_np - np.log(np.exp(x_np - x_np.max(-1, keepdims=True)).sum(-1, keepdims=True)) - x_np.max(-1, keepdims=True),
         np.where(t_np < 0, 0, t_np), 0),
    ]:
        xc = torch.tensor(inp_np, requires_grad=True)
        tc = torch.tensor(t_arr)
        wc = torch.tensor(w_np) if weighted else None
        lc = fn(xc, tc, weight=wc, ignore_index=ign, reduction=reduction)
        (lc.sum() if reduction == "none" else lc).backward()

        xg = torch.tensor(inp_np, device="cuda", requires_grad=True)
        tg = torch.tensor(t_arr, device="cuda")
        wg = torch.tensor(w_np, device="cuda") if weighted else None
        lg = fn(xg, tg, weight=wg, ignore_index=ign, reduction=reduction)
        (lg.sum() if reduction == "none" else lg).backward()

        np.testing.assert_allclose(lg.cpu().numpy(), lc.numpy(), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(xg.grad.cpu().numpy(), xc.grad.numpy(), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_bce_with_logits_cuda_cpu_parity(reduction):
    rng = np.random.RandomState(12)
    x_np = rng.randn(64, 32).astype(np.float32)
    t_np = rng.rand(64, 32).astype(np.float32)

    xc = torch.tensor(x_np, requires_grad=True)
    lc = F.binary_cross_entropy_with_logits(xc, torch.tensor(t_np), reduction=reduction)
    (lc.sum() if reduction == "none" else lc).backward()

    xg = torch.tensor(x_np, device="cuda", requires_grad=True)
    lg = F.binary_cross_entropy_with_logits(xg, torch.tensor(t_np, device="cuda"), reduction=reduction)
    (lg.sum() if reduction == "none" else lg).backward()

    np.testing.assert_allclose(lg.cpu().numpy(), lc.numpy(), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(xg.grad.cpu().numpy(), xc.grad.numpy(), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_adaptive_and_avg_pool_cuda_cpu_parity():
    rng = np.random.RandomState(13)
    img2 = rng.randn(3, 8, 13, 15).astype(np.float32)
    for out_sz in ((5, 7), (4, 4)):
        xc = torch.tensor(img2, requires_grad=True)
        yc = F.adaptive_avg_pool2d(xc, out_sz)
        w = np.arange(1, yc.numel() + 1, dtype=np.float32).reshape(yc.shape)
        (yc * torch.tensor(w)).sum().backward()

        xg = torch.tensor(img2, device="cuda", requires_grad=True)
        yg = F.adaptive_avg_pool2d(xg, out_sz)
        (yg * torch.tensor(w, device="cuda")).sum().backward()

        np.testing.assert_allclose(yg.cpu().numpy(), yc.numpy(), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(xg.grad.cpu().numpy(), xc.grad.numpy(), rtol=1e-4, atol=1e-4)

    xc2 = torch.tensor(img2, requires_grad=True)
    yc2 = F.avg_pool2d(xc2, 3, stride=2, padding=1, count_include_pad=False)
    yc2.sum().backward()
    xg2 = torch.tensor(img2, device="cuda", requires_grad=True)
    yg2 = F.avg_pool2d(xg2, 3, stride=2, padding=1, count_include_pad=False)
    yg2.sum().backward()
    np.testing.assert_allclose(yg2.cpu().numpy(), yc2.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(xg2.grad.cpu().numpy(), xc2.grad.numpy(), rtol=1e-4, atol=1e-4)

    vol3 = rng.randn(2, 4, 7, 8, 9).astype(np.float32)
    xc = torch.tensor(vol3, requires_grad=True)
    yc = F.avg_pool3d(xc, 3, stride=2, padding=1, count_include_pad=False)
    yc.sum().backward()
    xg = torch.tensor(vol3, device="cuda", requires_grad=True)
    yg = F.avg_pool3d(xg, 3, stride=2, padding=1, count_include_pad=False)
    yg.sum().backward()
    np.testing.assert_allclose(yg.cpu().numpy(), yc.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(xg.grad.cpu().numpy(), xc.grad.numpy(), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_adaptive_and_avg_pool_double_backward_cuda_cpu_parity():
    rng = np.random.RandomState(14)
    img2 = rng.randn(2, 4, 7, 9).astype(np.float32)
    v2 = rng.randn(2, 4, 7, 9).astype(np.float32)

    # AdaptiveAvgPool2d 2nd-order gradient (exercises _AdaptiveAvgPool2dBwdCuda.grad)
    xc = torch.tensor(img2, requires_grad=True)
    yc = F.adaptive_avg_pool2d(xc, (3, 4))
    w_ad = rng.randn(*yc.shape).astype(np.float32)
    wc = torch.tensor(w_ad, requires_grad=True)
    (gxc,) = torch.autograd.grad((yc * wc).sum(), (xc,), create_graph=True)
    (gwc,) = torch.autograd.grad((gxc * torch.tensor(v2)).sum(), (wc,))

    xg = torch.tensor(img2, device="cuda", requires_grad=True)
    yg = F.adaptive_avg_pool2d(xg, (3, 4))
    wg = torch.tensor(w_ad, device="cuda", requires_grad=True)
    (gxg,) = torch.autograd.grad((yg * wg).sum(), (xg,), create_graph=True)
    (gwg,) = torch.autograd.grad((gxg * torch.tensor(v2, device="cuda")).sum(), (wg,))
    np.testing.assert_allclose(gwg.cpu().numpy(), gwc.numpy(), rtol=1e-4, atol=1e-4)

    # AvgPool2d 2nd-order gradient (exercises _AvgPool2dBwdCuda.grad)
    xc2 = torch.tensor(img2, requires_grad=True)
    yc2 = F.avg_pool2d(xc2, 3, stride=2, padding=1, count_include_pad=False)
    w_p2 = rng.randn(*yc2.shape).astype(np.float32)
    wc2 = torch.tensor(w_p2, requires_grad=True)
    (gxc2,) = torch.autograd.grad((yc2 * wc2).sum(), (xc2,), create_graph=True)
    (gwc2,) = torch.autograd.grad((gxc2 * torch.tensor(v2)).sum(), (wc2,))

    xg2 = torch.tensor(img2, device="cuda", requires_grad=True)
    yg2 = F.avg_pool2d(xg2, 3, stride=2, padding=1, count_include_pad=False)
    wg2 = torch.tensor(w_p2, device="cuda", requires_grad=True)
    (gxg2,) = torch.autograd.grad((yg2 * wg2).sum(), (xg2,), create_graph=True)
    (gwg2,) = torch.autograd.grad((gxg2 * torch.tensor(v2, device="cuda")).sum(), (wg2,))
    np.testing.assert_allclose(gwg2.cpu().numpy(), gwc2.numpy(), rtol=1e-4, atol=1e-4)

    # AvgPool3d 2nd-order gradient (exercises _AvgPool3dBwdCuda.grad)
    vol3 = rng.randn(2, 3, 5, 6, 7).astype(np.float32)
    v3 = rng.randn(2, 3, 5, 6, 7).astype(np.float32)
    xc3 = torch.tensor(vol3, requires_grad=True)
    yc3 = F.avg_pool3d(xc3, 3, stride=2, padding=1, count_include_pad=False)
    w_p3 = rng.randn(*yc3.shape).astype(np.float32)
    wc3 = torch.tensor(w_p3, requires_grad=True)
    (gxc3,) = torch.autograd.grad((yc3 * wc3).sum(), (xc3,), create_graph=True)
    (gwc3,) = torch.autograd.grad((gxc3 * torch.tensor(v3)).sum(), (wc3,))

    xg3 = torch.tensor(vol3, device="cuda", requires_grad=True)
    yg3 = F.avg_pool3d(xg3, 3, stride=2, padding=1, count_include_pad=False)
    wg3 = torch.tensor(w_p3, device="cuda", requires_grad=True)
    (gxg3,) = torch.autograd.grad((yg3 * wg3).sum(), (xg3,), create_graph=True)
    (gwg3,) = torch.autograd.grad((gxg3 * torch.tensor(v3, device="cuda")).sum(), (wg3,))
    np.testing.assert_allclose(gwg3.cpu().numpy(), gwc3.numpy(), rtol=1e-4, atol=1e-4)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("kind", ["adaptive2d", "avg2d", "avg3d", "resize2d"])
def test_backward_kernel_gradients_have_exact_numpy_references(kind, dtype):
    """Exercise each Python backward owner's own gradient, without dispatch ambiguity."""
    import itertools
    import jittor as jt
    from jittor.backends.cuda.kernels.pooling import avg_pool_cuda as pool
    from jittor.backends.cuda.kernels.nn import resize_cuda as resize

    shape = (1, 1, 4, 4, 4) if kind == "avg3d" else (1, 1, 2, 2) if kind == "resize2d" else (1, 1, 4, 4)
    out_shape = (1, 1, 2, 2, 2) if kind == "avg3d" else (1, 1, 4, 4) if kind == "resize2d" else (1, 1, 2, 2)
    seed = np.arange(np.prod(out_shape), dtype=dtype).reshape(out_shape) / 8
    incoming = np.arange(np.prod(shape), dtype=dtype).reshape(shape) / 16
    with jt.flag_scope(use_cuda=1, backend_fallback="error"), torch.device("cuda"):
        dout = jt.array(seed, dtype=dtype).start_grad()
        ddx = jt.array(incoming, dtype=dtype).stop_grad()
        dout.sync()
        pointer = int(dout._storage_address)
        if kind == "adaptive2d":
            fn = pool._AdaptiveAvgPool2dBwdCuda(shape, 2, 2)
        elif kind == "avg2d":
            fn = pool._AvgPool2dBwdCuda(shape, (2, 2, 2, 2, 2, 2, 0, 0, True))
        elif kind == "avg3d":
            fn = pool._AvgPool3dBwdCuda(shape, (2, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, True))
        else:
            fn = resize._ResizeBilinear2dBwdCuda(shape, 4, 4, False, False)
        value = fn(dout)
        grad = jt.grad((value * ddx).sum(), dout)
        grad.sync()
        value.sync()
        assert grad.location() == value.location() == dout.location() == "device"
        if kind == "resize2d":
            expected = np.empty(out_shape, dtype=dtype)
            for y, x in itertools.product(range(4), repeat=2):
                fy, fx = max((y + .5) / 2 - .5, 0.), max((x + .5) / 2 - .5, 0.)
                iy, ix = int(fy), int(fx)
                wy, wx = fy - iy, fx - ix
                expected[0, 0, y, x] = (
                    incoming[0, 0, iy, ix] * (1 - wy) * (1 - wx)
                    + incoming[0, 0, min(iy + 1, 1), ix] * wy * (1 - wx)
                    + incoming[0, 0, iy, min(ix + 1, 1)] * (1 - wy) * wx
                    + incoming[0, 0, min(iy + 1, 1), min(ix + 1, 1)] * wy * wx
                )
        else:
            dimensions = 3 if kind == "avg3d" else 2
            expected = np.empty(out_shape, dtype=dtype)
            for index in itertools.product(range(2), repeat=dimensions):
                region = (0, 0) + tuple(slice(i * 2, i * 2 + 2) for i in index)
                expected[(0, 0) + index] = incoming[region].mean()
        actual = grad.numpy()
        assert actual.dtype == expected.dtype and np.isfinite(actual).all()
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(dout.clone().numpy(), seed)
        assert int(dout._storage_address) == pointer and dout.location() == "device"


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("kind", ["adaptive2d", "avg2d", "avg3d"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("input_device", ["cpu", "cuda"])
@pytest.mark.parametrize("ambient_device", ["cpu", "cuda"])
def test_pool_auxiliary_factories_follow_input_device(kind, dtype, input_device, ambient_device):
    """Internal geometry follows the operand, preserving the caller's device scope."""
    import itertools
    import jittor as jt

    shape = (1, 1, 5, 4, 3) if kind == "avg3d" else (1, 1, 5, 6)
    source = (np.arange(np.prod(shape)).reshape(shape) / 16 - 1).astype(dtype)
    out_shape = (1, 1, 3, 3, 2) if kind == "avg3d" else (1, 1, 3, 2) if kind == "adaptive2d" else (1, 1, 3, 4)
    weights = (np.arange(np.prod(out_shape)).reshape(out_shape) / 8 + 1).astype(dtype)
    expected = np.zeros(out_shape, dtype=dtype)
    expected_grad = np.zeros(shape, dtype=dtype)
    for index in itertools.product(*(range(n) for n in out_shape[2:])):
        windows = []
        for axis, position in enumerate(index):
            size = shape[axis + 2]
            if kind == "adaptive2d":
                low = position * size // out_shape[axis + 2]
                high = ((position + 1) * size + out_shape[axis + 2] - 1) // out_shape[axis + 2]
            else:
                low, high = max(position * 2 - 1, 0), min(position * 2 + 2, size)
            windows.append(slice(low, high))
        region = (0, 0, *windows)
        output_index = (0, 0, *index)
        expected[output_index] = source[region].mean()
        expected_grad[region] += weights[output_index] / source[region].size

    with jt.flag_scope(use_cuda=int(ambient_device == "cuda")), torch.device(ambient_device):
        x = torch.tensor(source, dtype=getattr(torch, dtype), device=input_device, requires_grad=True)
        x.sync()
        alias = x.detach()
        pointer = int(x._storage_address)
        placement = jt.core._current_tensor_placement()
        use_cuda_before = int(jt.flags.use_cuda)
        for _ in range(2):
            if kind == "adaptive2d":
                y = F.adaptive_avg_pool2d(x, (3, 2))
            elif kind == "avg2d":
                y = F.avg_pool2d(x, 3, stride=2, padding=1, ceil_mode=True, count_include_pad=False)
            else:
                y = F.avg_pool3d(x, 3, stride=2, padding=1, ceil_mode=True, count_include_pad=False)
            assert jt.core._current_tensor_placement() == placement
            assert int(jt.flags.use_cuda) == use_cuda_before
            assert torch.get_default_device().type == ambient_device
            assert y.device.type == x.device.type == input_device
            assert y.dtype == x.dtype and tuple(y.shape) == out_shape
            seed = torch.tensor(weights, dtype=x.dtype, device=input_device)
            gradient, = torch.autograd.grad((y * seed).sum(), x)
            assert gradient.device.type == input_device
            actual = y.detach().clone().cpu().numpy()
            actual_grad = gradient.detach().clone().cpu().numpy()
            assert np.isfinite(actual).all() and np.isfinite(actual_grad).all()
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(actual_grad, expected_grad, rtol=1e-4, atol=1e-4)
            np.testing.assert_array_equal(x.detach().clone().cpu().numpy(), source)
            np.testing.assert_array_equal(alias.clone().cpu().numpy(), source)
            assert int(x._storage_address) == int(alias._storage_address) == pointer
            assert x.device.type == alias.device.type == input_device


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("kind", ["adaptive2d", "avg2d", "avg3d"])
def test_pool_auxiliary_factory_error_restores_device_context(kind, monkeypatch):
    """A constructor error restores both the outer request and native placement."""
    import jittor as jt

    shape = (1, 1, 5, 4, 3) if kind == "avg3d" else (1, 1, 5, 6)
    x = torch.tensor(np.ones(shape, dtype="float32"), device="cpu")
    x.sync()
    pointer = int(x._storage_address)
    with jt.flag_scope(use_cuda=1), torch.device("cuda"):
        placement = jt.core._current_tensor_placement()

        def fail_factory(*args, **kwargs):
            raise RuntimeError("pool auxiliary factory failure")

        with monkeypatch.context() as patched:
            patched.setattr(jt, "arange" if kind == "adaptive2d" else "array", fail_factory)
            with pytest.raises(RuntimeError, match="^pool auxiliary factory failure$"):
                if kind == "adaptive2d":
                    F.adaptive_avg_pool2d(x, (3, 2))
                elif kind == "avg2d":
                    F.avg_pool2d(x, 3, stride=2, padding=1, count_include_pad=False)
                else:
                    F.avg_pool3d(x, 3, stride=2, padding=1, count_include_pad=False)
        assert jt.core._current_tensor_placement() == placement
        assert int(jt.flags.use_cuda) == 1
        assert torch.get_default_device().type == "cuda"
        assert x.device.type == "cpu" and int(x._storage_address) == pointer
        np.testing.assert_array_equal(x.detach().clone().cpu().numpy(), np.ones(shape, dtype="float32"))
