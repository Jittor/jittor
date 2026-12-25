"""Targeted CPU and CUDA regressions for Batch 2 Top-100 compatibility fixes."""

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICES = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)


@pytest.mark.parametrize("device", DEVICES)
def test_parallel_scatter_gather(device):
    from torch.nn.parallel.scatter_gather import gather, scatter, scatter_kwargs

    x = torch.arange(12, dtype=torch.float32, device=device).reshape(4, 3)
    target = "cuda:0" if device == "cuda" else "cpu"
    scattered = scatter(x, [target])
    assert isinstance(scattered, tuple) and len(scattered) == 1
    assert scattered[0].device.type == device
    np.testing.assert_allclose(scattered[0].cpu().numpy(), x.cpu().numpy())

    # Multi-chunk scatter + gather round-trip (nested dict/tuple)
    s2 = scatter({"a": x, "tag": "meta"}, [target, target], dim=0)
    assert len(s2) == 2
    assert tuple(s2[0]["a"].shape) == (2, 3)
    assert tuple(s2[1]["a"].shape) == (2, 3)
    assert s2[0]["tag"] == "meta" and s2[1]["tag"] == "meta"
    gathered = gather([s2[0]["a"], s2[1]["a"]], target, dim=0)
    np.testing.assert_allclose(gathered.cpu().numpy(), x.cpu().numpy())

    in_s, kw_s = scatter_kwargs((x,), {"b": x + 1.0}, [target, target], dim=0)
    assert len(in_s) == 2 and len(kw_s) == 2
    assert tuple(in_s[0][0].shape) == (2, 3)
    assert tuple(kw_s[1]["b"].shape) == (2, 3)


@pytest.mark.parametrize("device", DEVICES)
def test_nn_grad_conv2d_input_and_weight(device):
    import torch.nn.grad as nn_grad

    assert nn.grad is nn_grad
    rng = np.random.RandomState(42)
    x_np = rng.randn(2, 4, 7, 8).astype(np.float32)
    w_np = rng.randn(6, 2, 3, 3).astype(np.float32)
    go_np = rng.randn(2, 6, 4, 4).astype(np.float32)

    x = torch.tensor(x_np, device=device, requires_grad=True)
    w = torch.tensor(w_np, device=device, requires_grad=True)
    go = torch.tensor(go_np, device=device)

    y = F.conv2d(x, w, stride=(2, 2), padding=(1, 1), dilation=(1, 1), groups=2)
    assert tuple(y.shape) == (2, 6, 4, 4)
    ref_dx, ref_dw = torch.autograd.grad((y * go).sum(), (x, w))

    dx = nn_grad.conv2d_input(
        x.shape, w.detach(), go, stride=(2, 2), padding=(1, 1), dilation=(1, 1), groups=2
    )
    dw = nn_grad.conv2d_weight(
        x.detach(), w.shape, go, stride=(2, 2), padding=(1, 1), dilation=(1, 1), groups=2
    )
    assert dx.device.type == device and dw.device.type == device
    assert tuple(dx.shape) == tuple(x.shape)
    assert tuple(dw.shape) == tuple(w.shape)
    np.testing.assert_allclose(dx.cpu().numpy(), ref_dx.cpu().numpy(), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(dw.cpu().numpy(), ref_dw.cpu().numpy(), rtol=1e-4, atol=1e-4)

    # Also works inside torch.no_grad()
    with torch.no_grad():
        dw_ng = nn_grad.conv2d_weight(
            x.detach(), w.shape, go, stride=(2, 2), padding=(1, 1), dilation=(1, 1), groups=2
        )
    np.testing.assert_allclose(dw_ng.cpu().numpy(), ref_dw.cpu().numpy(), rtol=1e-4, atol=1e-4)


def test_from_file_shared_and_non_shared(tmp_path):
    raw_path = tmp_path / "weights.bin"
    data = np.array([1.25, -2.5, 3.75, 4.0], dtype=np.float32)
    data.tofile(raw_path)

    # A zero-size mapping stays empty even when the file contains data.
    assert torch.from_file(str(raw_path), dtype=torch.float32).numel() == 0
    t_ro = torch.from_file(str(raw_path), shared=False, size=data.size, dtype=torch.float32)
    assert t_ro.dtype == torch.float32 and tuple(t_ro.shape) == (4,)
    np.testing.assert_allclose(t_ro.numpy(), data)

    # Byte read with explicit size (fastsafetensors pattern)
    t_u8 = torch.from_file(str(raw_path), shared=False, size=8, dtype=torch.uint8)
    assert t_u8.dtype == torch.uint8 and tuple(t_u8.shape) == (8,)
    np.testing.assert_array_equal(t_u8.numpy(), data.view(np.uint8)[:8])

    # Shared creation of new file (torchrl memmap pattern)
    mm_path = tmp_path / "shared_buf.memmap"
    t_sh = torch.from_file(str(mm_path), shared=True, size=6, dtype=torch.int64)
    assert mm_path.exists() and mm_path.stat().st_size == 6 * 8
    assert t_sh.dtype == torch.int64 and tuple(t_sh.shape) == (6,)


def test_lr_scheduler_enable_get_lr_call():
    from torch.optim.lr_scheduler import StepLR, _enable_get_lr_call

    p = nn.Parameter(torch.ones(2))
    opt = torch.optim.SGD([p], lr=0.1)
    sched = StepLR(opt, step_size=2, gamma=0.5)
    assert sched._get_lr_called_within_step is False
    with _enable_get_lr_call(sched):
        assert sched._get_lr_called_within_step is True
        lrs = sched.get_lr()
        assert len(lrs) == 1
    assert sched._get_lr_called_within_step is False


@pytest.mark.parametrize("device", DEVICES)
def test_nn_modules_padding_pooling_shuffle_softmin_softmax2d(device):
    # #78, #82, #85, #86, #89 padding & pooling ABCs
    from torch.nn.modules.padding import (
        _CircularPadNd,
        _ConstantPadNd,
        _ReflectionPadNd,
        _ReplicationPadNd,
    )
    from torch.nn.modules.pooling import _AdaptiveMaxPoolNd, _MaxUnpoolNd

    assert issubclass(nn.ConstantPad2d, _ConstantPadNd)
    assert issubclass(nn.ZeroPad2d, _ConstantPadNd)
    assert issubclass(nn.ReflectionPad2d, _ReflectionPadNd)
    assert issubclass(nn.ReplicationPad2d, _ReplicationPadNd)
    assert _CircularPadNd is not None
    assert issubclass(nn.MaxUnpool2d, _MaxUnpoolNd)
    assert issubclass(nn.AdaptiveMaxPool1d, _AdaptiveMaxPoolNd)

    # #84 ChannelShuffle
    cs = nn.ChannelShuffle(2)
    x = torch.arange(16, dtype=torch.float32, device=device).reshape(1, 4, 2, 2)
    y_cs = cs(x)
    assert tuple(y_cs.shape) == (1, 4, 2, 2)
    # Channel order [0, 1, 2, 3] grouped into [[0, 1], [2, 3]] -> transposed -> [0, 2, 1, 3]
    expected_cs = x.cpu().numpy()[:, [0, 2, 1, 3], :, :]
    np.testing.assert_allclose(y_cs.cpu().numpy(), expected_cs)
    np.testing.assert_allclose(F.channel_shuffle(x, 2).cpu().numpy(), expected_cs)

    # #87 Softmin & #91 Softmax2d
    v = torch.tensor([[1.0, 2.0, 3.0]], device=device)
    sm = nn.Softmin(dim=1)(v)
    ref_sm = F.softmax(-v, dim=1)
    np.testing.assert_allclose(sm.cpu().numpy(), ref_sm.cpu().numpy(), rtol=1e-5, atol=1e-6)

    s2d_in = torch.randn((2, 3, 4, 5), device=device)
    s2d_out = nn.Softmax2d()(s2d_in)
    np.testing.assert_allclose(
        s2d_out.cpu().numpy(),
        F.softmax(s2d_in, dim=1).cpu().numpy(),
        rtol=1e-5,
        atol=1e-6,
    )

    # #90 AdaptiveMaxPool1d (with & without return_indices)
    p1d_in = torch.tensor([[[1.0, 4.0, 2.0, 3.0, 9.0, 5.0]]], device=device, requires_grad=True)
    val, idx = nn.AdaptiveMaxPool1d(2, return_indices=True)(p1d_in)
    assert tuple(val.shape) == (1, 1, 2) and tuple(idx.shape) == (1, 1, 2)
    assert idx.dtype == torch.int64
    np.testing.assert_allclose(val.cpu().numpy(), np.array([[[4.0, 9.0]]], dtype=np.float32))
    np.testing.assert_array_equal(idx.cpu().numpy(), np.array([[[1, 4]]], dtype=np.int64))
    val.sum().backward()
    np.testing.assert_allclose(
        p1d_in.grad.cpu().numpy(),
        np.array([[[0.0, 1.0, 0.0, 0.0, 1.0, 0.0]]], dtype=np.float32),
    )

    # #92 FractionalMaxPool2d (deterministic _random_samples + return_indices + autograd)
    f2_in = torch.arange(1, 26, dtype=torch.float32, device=device).reshape(1, 1, 5, 5)
    f2_in.requires_grad_(True)
    samples2 = torch.full((1, 1, 2), 0.5, dtype=torch.float64, device=device)
    pool2 = nn.FractionalMaxPool2d(
        kernel_size=2, output_size=(3, 3), return_indices=True, _random_samples=samples2
    )
    out2, idx2 = pool2(f2_in)
    assert tuple(out2.shape) == (1, 1, 3, 3) and tuple(idx2.shape) == (1, 1, 3, 3)
    assert idx2.dtype == torch.int64
    # Flat indices must point to the exact selected values in f2_in
    flat_vals = f2_in.detach().reshape(-1).cpu().numpy()[idx2.cpu().numpy()]
    np.testing.assert_allclose(out2.cpu().numpy(), flat_vals)
    out2.sum().backward()
    assert f2_in.grad is not None and float(f2_in.grad.sum().item()) == 9.0

    # #83 FractionalMaxPool3d (output_ratio + return_indices)
    f3_in = torch.arange(64, dtype=torch.float32, device=device).reshape(1, 1, 4, 4, 4)
    samples3 = torch.full((1, 1, 3), 0.25, dtype=torch.float64, device=device)
    pool3 = nn.FractionalMaxPool3d(
        kernel_size=2, output_ratio=(0.5, 0.5, 0.5), return_indices=True, _random_samples=samples3
    )
    out3, idx3 = pool3(f3_in)
    assert tuple(out3.shape) == (1, 1, 2, 2, 2) and tuple(idx3.shape) == (1, 1, 2, 2, 2)
    flat_vals3 = f3_in.reshape(-1).cpu().numpy()[idx3.cpu().numpy()]
    np.testing.assert_allclose(out3.cpu().numpy(), flat_vals3)


@pytest.mark.parametrize("device", DEVICES)
def test_setitem_0d_bool_mask_and_singleton_axes(device):
    # #97 0-D target with 0-D bool mask
    s0 = torch.tensor(1.0, dtype=torch.float32, device=device)
    s0[torch.tensor(True, device=device)] = torch.tensor([7.0], dtype=torch.float32, device=device)
    np.testing.assert_allclose(s0.cpu().numpy(), 7.0)
    s0[torch.tensor(False, device=device)] = torch.empty((0,), dtype=torch.float32, device=device)
    np.testing.assert_allclose(s0.cpu().numpy(), 7.0)

    # 1-D target with 0-D bool mask (True & False with empty (0, 4) RHS)
    v1 = torch.zeros((4,), dtype=torch.float32, device=device)
    v1[torch.tensor(False, device=device)] = torch.empty((0, 4), dtype=torch.float32, device=device)
    np.testing.assert_allclose(v1.cpu().numpy(), np.zeros(4, dtype=np.float32))
    v1[torch.tensor(True, device=device)] = torch.full((1, 4), 3.0, dtype=torch.float32, device=device)
    np.testing.assert_allclose(v1.cpu().numpy(), np.full(4, 3.0, dtype=np.float32))

    # Scalar 0-D int tensor index with leading singleton RHS
    m2 = torch.zeros((3, 4), dtype=torch.float32, device=device)
    m2[torch.tensor(1, dtype=torch.int64, device=device)] = torch.ones((1, 4), dtype=torch.float32, device=device)
    expected = np.zeros((3, 4), dtype=np.float32)
    expected[1] = 1.0
    np.testing.assert_allclose(m2.cpu().numpy(), expected)

    # Full-rank bool mask with leading singleton RHS
    mask = torch.tensor([[True, False], [False, True]], device=device)
    m22 = torch.zeros((2, 2), dtype=torch.float32, device=device)
    m22[mask] = torch.tensor([[5.0, 9.0]], dtype=torch.float32, device=device)
    np.testing.assert_allclose(m22.cpu().numpy(), np.array([[5.0, 0.0], [0.0, 9.0]], dtype=np.float32))
