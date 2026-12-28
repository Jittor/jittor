"""A slice update on the affine LayerNorm result must preserve its backward."""
import jittor as jt
import numpy as np
import pytest
import torch

from _device_assertions import require_residency
from _helpers.capability import require_accelerator


@pytest.mark.cuda
@pytest.mark.parametrize("rows,hidden", [(24, 16), (4, 17)])
def test_layer_norm_slice_write_backward(rows, hidden):
    require_accelerator("cuda")
    # Exercise both the warp and block kernels with a nonuniform cotangent.
    data = np.random.default_rng(144).standard_normal((1, 2, rows, hidden)).astype(np.float32)
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        layer = torch.nn.LayerNorm(hidden).to("cuda")
        x = torch.tensor(data, device="cuda", requires_grad=True)
        y = layer(x)
        y[:, :, rows // 2:] = -y[:, :, rows // 2:]
        (y * torch.arange(hidden, device="cuda", dtype=torch.float32)).sum().backward()

        values = data.astype(np.float64)
        std = np.sqrt(values.var(axis=-1, keepdims=True) + layer.eps)
        norm = (values - values.mean(axis=-1, keepdims=True)) / std
        dy = np.broadcast_to(np.arange(hidden, dtype=np.float64), data.shape).copy()
        dy[:, :, rows // 2:] *= -1
        dx = (dy - dy.mean(axis=-1, keepdims=True)
              - norm * (norm * dy).mean(axis=-1, keepdims=True)) / std
        for actual, expected in ((x.grad, dx), (layer.weight.grad, (dy * norm).sum((0, 1, 2))),
                                 (layer.bias.grad, dy.sum((0, 1, 2)))):
            require_residency(actual, "cuda")
            np.testing.assert_allclose(actual.cpu().numpy(), expected, rtol=2e-5, atol=2e-5)
