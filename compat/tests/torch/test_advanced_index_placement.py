"""Advanced index placement follows the indexed tensor, including its ordinal."""

import numpy as np
import pytest

import jittor as jt
import torch
from _helpers import capability
from jittor._runtime import forbid_backend_fallbacks
from jittor.compat.torch.installers.tensor.method_api import _align_advanced_index


def test_same_device_keeps_native_and_frontend_indices():
    x = torch.tensor([1., 2.], device="cpu")
    indices = [torch.tensor([0], device="cpu"), jt.array([1]).cpu()]
    actual = _align_advanced_index(x, (slice(None), indices))
    assert all(a is b for a, b in zip(actual[1], indices))


def test_empty_acl_index_keeps_tensor_frontend():
    from jittor.backends.acl.kernels.ops.getitem_op import GetItemACL

    x = torch.ones((2, 3, 4), device="cpu")
    op = GetItemACL()
    y = op.execute(x, (-1, slice(None), torch.empty((0,), dtype=torch.int32, device="cpu")))
    dx, _ = op.grad(torch.empty((3, 0), dtype=x.dtype, device="cpu"))
    assert type(y) is type(dx) is type(x)
    assert y.device == dx.device == x.device
    assert tuple(y.shape) == (3, 0)
    np.testing.assert_array_equal(dx.numpy(), np.zeros((2, 3, 4)))


@pytest.mark.parametrize("ordinal", [0, 1])
def test_advanced_indices_follow_data_for_reads_and_writes(ordinal):
    acl = capability.check_accelerator("acl", backend=jt).enabled
    if not acl and not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("ACL or CUDA device required")
    with jt.runtime.scope(use_cuda=1), forbid_backend_fallbacks():
        backend = torch.npu if acl else torch.cuda
        if ordinal >= backend.device_count():
            pytest.skip("requires two visible devices")
        device = torch.device("npu" if acl else "cuda", ordinal)
        x = torch.tensor([[1., 2.], [3., 4.]], device=device)
        source = torch.device(device.type, 0) if ordinal else torch.device("cpu")
        idx = torch.tensor([1, 0], device=source, dtype=torch.int32)
        moved = _align_advanced_index(x, idx)
        assert moved.device == x.device == device
        assert moved.dtype == idx.dtype and idx.device == source
        np.testing.assert_array_equal(x[idx].cpu().numpy(), [[3., 4.], [1., 2.]])
        x[idx] = torch.tensor([[5., 6.], [7., 8.]], device=device)
        np.testing.assert_array_equal(x.cpu().numpy(), [[7., 8.], [5., 6.]])
        assert idx.device == source
        if acl:
            empty = torch.empty((0,), dtype=torch.int32, device=source)
            y = x[empty]
            assert type(y) is type(x) and y.device == device and tuple(y.shape) == (0, 2)
