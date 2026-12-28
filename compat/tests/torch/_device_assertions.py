"""Shared physical device checks for Torch compatibility tests."""

import pytest
import torch


def active_accelerator():
    # ACL also publishes torch.cuda. Prefer the physical device name.
    npu = getattr(torch, "npu", None)
    if npu is not None and npu.is_available():
        return "npu"
    return "cuda" if torch.cuda.is_available() else None


ACCELERATORS = (
    pytest.param("cuda", marks=pytest.mark.cuda),
    pytest.param("npu", marks=pytest.mark.npu),
)
DEVICES = ("cpu", *ACCELERATORS)


def require_physical_device(device):
    if device != "cpu" and device != active_accelerator():
        pytest.skip(f"requires a physical {device} device")
    return device


def require_residency(value, device):
    assert value.device.type == device
    if hasattr(torch, '_torch_compat_install_context') or getattr(torch, '__name__', None) == 'jittor':
        import jittor as jt
        value.sync()
        assert value.location() == ('device' if device in ('cuda', 'npu') else 'cpu')
        backend = 'acl' if device == 'npu' else device
        assert jt.core.dispatch_context([value])[0] == backend
