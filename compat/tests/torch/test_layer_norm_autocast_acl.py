"""NPU LayerNorm autocast must preserve BF16 storage and affine gradients."""
import numpy as np
import pytest
import jittor as jt
import torch

from _helpers.capability import require_accelerator
from jittor._runtime.fallback import forbid_backend_fallbacks


def _snapshot(value):
    value.sync()
    assert value.location() == "device"
    assert value.placement_backend == 2 and value.device_id >= 0
    return value.detach().float().cpu().numpy()


def _reference(x, weight, bias, eps):
    x, weight, bias = (value.astype(np.float64) for value in (x, weight, bias))
    centered = x - x.mean(axis=-1, keepdims=True)
    rstd = 1 / np.sqrt((centered * centered).mean(axis=-1, keepdims=True) + eps)
    normalized = centered * rstd
    output = normalized * weight + bias
    dy = 2 * output / output.size
    weighted = dy * weight
    dx = rstd * (weighted - weighted.mean(axis=-1, keepdims=True)
                 - normalized * (weighted * normalized).mean(axis=-1, keepdims=True))
    return output, dx, (dy * normalized).sum(axis=(0, 1)), dy.sum(axis=(0, 1))


@pytest.mark.npu
@pytest.mark.parametrize("input_dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("affine_dtype", ["float32", "bfloat16"])
def test_layer_norm_autocast_affine_storage_and_gradients(input_dtype, affine_dtype):
    require_accelerator("acl")
    assert torch is not jt and torch.Tensor._frontend_backend is jt
    source = ((np.arange(1536).reshape(1, 2, 768) % 97 - 48) / 31).astype(np.float32)
    with jt.flag_scope(use_acl=1, use_cuda=1), forbid_backend_fallbacks():
        x = torch.tensor(source, device="npu", dtype=getattr(torch, input_dtype), requires_grad=True)
        weight = torch.tensor(np.linspace(.5, 1.5, 768, dtype=np.float32),
                              device="npu", dtype=getattr(torch, affine_dtype), requires_grad=True)
        bias = torch.tensor(np.linspace(-.1, .1, 768, dtype=np.float32),
                            device="npu", dtype=getattr(torch, affine_dtype), requires_grad=True)
        inputs = tuple(_snapshot(value).copy() for value in (x, weight, bias))
        with torch.autocast("npu", dtype=torch.bfloat16):
            output = torch.nn.functional.layer_norm(x, (768,), weight, bias, eps=1e-12)
            loss = output.float().square().mean()
        gradients = torch.autograd.grad(loss, (x, weight, bias))
        assert output.dtype == torch.float32
        assert tuple(value.dtype for value in gradients) == (x.dtype, weight.dtype, bias.dtype)
        for value, before in zip((x, weight, bias), inputs):
            np.testing.assert_array_equal(_snapshot(value), before)
        actual = tuple(_snapshot(value) for value in (output, *gradients))
    expected = _reference(*inputs, eps=1e-12)
    np.testing.assert_allclose(actual[0], expected[0], rtol=3e-5, atol=3e-5)
    for index, dtype in enumerate((input_dtype, affine_dtype, affine_dtype), 1):
        rtol, atol = (2e-2, 2e-5) if dtype == "bfloat16" else (3e-4, 2e-7)
        np.testing.assert_allclose(actual[index], expected[index], rtol=rtol, atol=atol)
