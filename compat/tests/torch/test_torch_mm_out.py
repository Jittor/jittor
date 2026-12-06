"""Public mm(out=...) must write the destination, including a storage view."""
import numpy as np
import pytest
import torch
import jittor as jt

from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks


DEVICES = ['cpu'] + (['cuda'] if capability.any_accelerator_enabled(backend=jt) else [])


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('dtype', ('float32', 'float16', 'bfloat16'))
@pytest.mark.parametrize('strided', (False, True))
def test_mm_out_writes_view_and_returns_same_tensor(device, dtype, strided):
    dtype = getattr(torch, dtype)
    left = np.arange(12, dtype=np.float32).reshape(3, 4)
    right = np.arange(20, dtype=np.float32).reshape(4, 5) / 8
    a = torch.tensor(left, dtype=dtype, device=device)
    b = torch.tensor(right.T.copy(), dtype=dtype, device=device).t()
    base = torch.full((5, 10), -7, dtype=dtype, device=device)
    out = base[1:4, ::2] if strided else base[1:4, :5]
    with forbid_backend_fallbacks(), torch.no_grad():
        result = torch.mm(a, b, out=out)
        assert result is out
        assert result.dtype == dtype
        assert result.device.type == device
        actual = base.detach().float().cpu().numpy()
        # Inputs and resulting sums here are exactly representable in all
        # three input dtypes. For bfloat16 allow only its final rounding.
        product = torch.tensor(left @ right, dtype=dtype, device=device).float().cpu().numpy()
    expected = np.full((5, 10), -7, dtype=np.float32)
    if strided:
        expected[1:4, ::2] = product
    else:
        expected[1:4, :5] = product
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('device', DEVICES)
def test_mm_out_guards_and_no_grad(device):
    a = torch.ones((3, 4), device=device)
    b = torch.ones((4, 5), device=device)
    out = torch.zeros((3, 5), device=device)
    with forbid_backend_fallbacks():
        with pytest.raises(RuntimeError, match='compatible matrices'):
            torch.mm(a.unsqueeze(0), b, out=out)
        with pytest.raises(RuntimeError, match='compatible matrices'):
            torch.mm(a, b[:3], out=out)
        with pytest.raises(RuntimeError, match='input dtypes'):
            torch.mm(a, b.half(), out=out)
        with pytest.raises(RuntimeError, match='out dtype'):
            torch.mm(a, b, out=out.half())
        # Explicitly reject unsupported resizing rather than rebind the
        # destination silently. Native Torch may resize owning destinations.
        with pytest.raises(RuntimeError, match='resizing is not supported'):
            torch.mm(a, b, out=out[:, :4])
        if device == 'cuda':
            with pytest.raises(RuntimeError, match='same device'):
                torch.mm(a, b, out=out.cpu())
            with pytest.raises(RuntimeError, match='same device'):
                torch.mm(a, b.cpu(), out=out)
        a.requires_grad_(True)
        with pytest.raises(RuntimeError, match='automatic differentiation'):
            torch.mm(a, b, out=out)
        with torch.no_grad():
            assert torch.mm(a, b, out=out) is out
        np.testing.assert_array_equal(out.detach().cpu().numpy(), np.full((3, 5), 4, dtype=np.float32))
        out.requires_grad_(True)
        with pytest.raises(RuntimeError, match='automatic differentiation'):
            torch.mm(a.detach(), b, out=out)
