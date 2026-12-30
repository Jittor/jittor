"""Single-round RMS normalization over projected and transposed rows."""

import jittor as jt
import numpy as np
import pytest
import torch
from torch.nn import functional as F

from _helpers.capability import require_accelerator
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.fixture(params=["cpu", "cuda", "npu"])
def device(request):
    target = request.param
    if target != "cpu":
        require_accelerator("acl" if target == "npu" else "cuda")
    with jt.runtime.scope(use_cuda=int(target != "cpu")):
        yield target


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("start,step,width", [(32, 1, 64), (1, 1, 32), (3, 2, 32), (0, 1, 0)])
def test_rms_norm_on_a_view(device, dtype, start, step, width):
    rng = np.random.default_rng(15)
    eps = 1e-5
    with torch.no_grad(), forbid_backend_fallbacks():
        packed = torch.tensor(rng.normal(size=(2, 7, 128)), device=device, dtype=dtype)
        weight = torch.tensor(rng.uniform(0.4, 1.6, size=width), device=device, dtype=dtype)
        # Keep the channel stride arbitrary and transpose the leading axes.
        view = packed[..., start:start + width * step:step].transpose(0, 1)
        direct = F.rms_norm(view, (width,), weight, eps)
        assert direct.device.type == device
        assert direct.dtype == dtype
        if device == "cuda" and step == 1 and width:
            assert direct._producer_name() == "code"
        reference = F.rms_norm(view.contiguous(), (width,), weight, eps)
        np.testing.assert_array_equal(direct.float().cpu().numpy(), reference.float().cpu().numpy())


def test_rms_norm_view_replays_new_input_values():
    require_accelerator("cuda")
    rng = np.random.default_rng(16)
    with torch.no_grad(), forbid_backend_fallbacks(), jt.flag_scope(auto_graph_replay=0):
        weight = torch.ones(32, dtype=torch.bfloat16, device="cuda")

        @torch.compile(mode="reduce-overhead")
        def normalize(packed):
            return F.rms_norm(packed[..., 32:64], (32,), weight, 1e-6)

        for _ in range(8):
            value = torch.tensor(rng.normal(size=(3, 5, 96)), dtype=weight.dtype, device="cuda")
            expected = F.rms_norm(value[..., 32:64].contiguous(), (32,), weight, 1e-6)
            actual = normalize(value)
            assert actual.device.type == "cuda"
            np.testing.assert_array_equal(actual.float().cpu().numpy(), expected.float().cpu().numpy())
        assert normalize.stats["graph"] > 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_weighted_rms_norm_keeps_a_dense_row_permutation(device, dtype):
    rng = np.random.default_rng(31)
    with torch.no_grad(), forbid_backend_fallbacks():
        packed = torch.tensor(rng.normal(size=(2, 7, 3, 64)), device=device, dtype=dtype)
        weight = torch.tensor(rng.uniform(0.5, 1.5, size=64), device=device, dtype=dtype)
        transposed = packed.transpose(1, 2)
        actual = jt.nn.rms_norm(transposed, weight)
        expected = jt.nn.rms_norm(packed, weight).transpose(1, 2)
        assert actual.device.type == device
        if device == "cuda":
            assert actual.stride() == transposed.stride()
        np.testing.assert_array_equal(actual.float().cpu().numpy(), expected.float().cpu().numpy())


def test_weighted_rms_norm_on_offset_rows_matches_analytic_gradient(device):
    rng = np.random.default_rng(37)
    source = rng.normal(size=(2, 7, 64)).astype(np.float32)
    gamma = rng.uniform(.4, 1.6, size=32).astype(np.float32)
    seed = rng.normal(size=(7, 2, 32)).astype(np.float32)
    eps = 1e-5
    x = source[:, :, 8:40].transpose(1, 0, 2)
    scale = 1 / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
    weighted = gamma * seed
    dx = weighted * scale - x * (weighted * x).mean(-1, keepdims=True) * scale ** 3
    expected = np.zeros_like(source)
    expected[:, :, 8:40] = dx.transpose(1, 0, 2)
    with torch.enable_grad(), forbid_backend_fallbacks():
        packed = torch.tensor(source, device=device, requires_grad=True)
        weight = torch.tensor(gamma, device=device, requires_grad=True)
        y = F.rms_norm(packed[:, :, 8:40].transpose(0, 1), (32,), weight, eps)
        dp, dw = torch.autograd.grad((y * torch.tensor(seed, device=device)).sum(), (packed, weight))
        for value, ref in ((y, x * scale * gamma), (dp, expected),
                           (dw, (seed * x * scale).sum((0, 1)))):
            value.sync(device_sync=True, weak_sync=False)
            assert value.device.type == device
            assert value.dtype == torch.float32
            np.testing.assert_allclose(value.detach().cpu().numpy(), ref, rtol=5e-5, atol=5e-6)
