"""Regression tests for Module.save, state_dict, load_parameters, and serialization host fetch."""

import numpy as np
import pytest
import torch
import torch.nn as nn

import jittor as jt
from jittor.distributed import checkpoint as sharded_ckpt
from jittor.serialization.native import dfs_to_numpy
from _helpers.capability import require_accelerator


_DEVICES = ["cpu"] + ([pytest.param("cuda", marks=pytest.mark.cuda)] if torch.cuda.is_available() else [])


def _make_net(device):
    return nn.Sequential(
        nn.Conv2d(3, 4, 3, padding=1),
        nn.BatchNorm2d(4),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(4 * 4 * 4, 2),
    ).to(device)


@pytest.mark.parametrize("device", _DEVICES)
def test_module_save_load_and_state_dict_export_with_requires_grad_and_cuda(tmp_path, device):
    if device == "cuda":
        require_accelerator("cuda")
    torch.manual_seed(0)
    src = _make_net(device)
    src.eval()
    x = torch.randn(2, 3, 4, 4, device=device)
    with torch.no_grad():
        y_src = src(x).cpu().numpy()

    # state_dict(to="numpy") and state_dict(to="torch") must work on CUDA & requires_grad params.
    sd_np = src.state_dict(to="numpy")
    assert all(isinstance(v, np.ndarray) for v in sd_np.values())
    sd_pt = src.state_dict(to="torch")
    assert all(isinstance(v, torch.Tensor) for v in sd_pt.values())
    np.testing.assert_array_equal(sd_np["0.weight"], src[0].weight.detach().cpu().numpy())

    for ext in ("pkl", "pth"):
        ckpt = tmp_path / f"model_{device}.{ext}"
        src.save(str(ckpt))

        dst = _make_net(device)
        dst.load(str(ckpt))
        dst.eval()
        for p in dst.parameters():
            assert p.device.type == device
        with torch.no_grad():
            y_dst = dst(x).cpu().numpy()
        np.testing.assert_allclose(y_dst, y_src, atol=1e-6, rtol=1e-6)


@pytest.mark.cuda
def test_load_parameters_preserves_destination_device_for_var_inputs():
    require_accelerator("cuda")
    torch.manual_seed(1)
    x_cpu = torch.randn(2, 3, 4, 4, device="cpu")
    x_cuda = x_cpu.cuda()

    # CPU Var state_dict -> CUDA module must keep CUDA module parameters on CUDA.
    src_cpu = _make_net("cpu")
    src_cpu.eval()
    with torch.no_grad():
        y_ref = src_cpu(x_cpu).numpy()

    dst_cuda = _make_net("cuda")
    dst_cuda.load_parameters(src_cpu.state_dict())
    dst_cuda.eval()
    for p in (*dst_cuda.parameters(), *dst_cuda.buffers()):
        assert p.device.type == "cuda"
    for p in dst_cuda.parameters():
        assert p.requires_grad and not p.is_stop_grad()
    with torch.no_grad():
        y_cuda = dst_cuda(x_cuda).cpu().numpy()
    np.testing.assert_allclose(y_cuda, y_ref, atol=1e-5, rtol=1e-5)
    dst_cuda.zero_grad()
    dst_cuda(x_cuda).sum().backward()
    assert dst_cuda[0].weight.grad is not None
    assert float(dst_cuda[0].weight.grad.abs().max().item()) > 0.0

    # CUDA Var state_dict -> CPU module must keep CPU module parameters on CPU and trainable.
    dst_cpu = _make_net("cpu")
    dst_cpu.load_parameters(dst_cuda.state_dict())
    dst_cpu.eval()
    for p in (*dst_cpu.parameters(), *dst_cpu.buffers()):
        assert p.device.type == "cpu"
    for p in dst_cpu.parameters():
        assert p.requires_grad and not p.is_stop_grad()
    with torch.no_grad():
        y_cpu = dst_cpu(x_cpu).numpy()
    np.testing.assert_allclose(y_cpu, y_ref, atol=1e-5, rtol=1e-5)
    dst_cpu.zero_grad()
    dst_cpu(x_cpu).sum().backward()
    assert dst_cpu[0].weight.grad is not None
    assert float(dst_cpu[0].weight.grad.abs().max().item()) > 0.0


@pytest.mark.parametrize("device", _DEVICES)
def test_dfs_to_numpy_and_sharded_save_with_requires_grad_and_cuda(tmp_path, device):
    if device == "cuda":
        require_accelerator("cuda")
    w = nn.Parameter(torch.arange(6, dtype=torch.float32, device=device).reshape(2, 3))
    bf16 = torch.tensor([1.0, -2.5, 3.25], dtype=torch.bfloat16, device=device, requires_grad=True)

    converted = dfs_to_numpy({"w": w, "nested": [w]})
    assert isinstance(converted["w"], np.ndarray)
    assert isinstance(converted["nested"][0], np.ndarray)
    np.testing.assert_array_equal(converted["w"], np.arange(6, dtype=np.float32).reshape(2, 3))

    root = tmp_path / f"sharded_{device}"
    sharded_ckpt.save({"w": w, "bf16": bf16}, root)
    restored = sharded_ckpt.load(root)
    np.testing.assert_array_equal(restored["w"].fetch_sync(), np.arange(6, dtype=np.float32).reshape(2, 3))
    np.testing.assert_allclose(restored["bf16"].float32().fetch_sync(), [1.0, -2.5, 3.25], atol=0, rtol=0)


def test_module_save_rejects_meta_parameters_cleanly(tmp_path):
    m = nn.Linear(4, 2, device="meta")
    with pytest.raises(RuntimeError):
        m.save(str(tmp_path / "meta.pkl"))
