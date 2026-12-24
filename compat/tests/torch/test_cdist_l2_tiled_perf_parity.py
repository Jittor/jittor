"""Public CUDA Euclidean cdist dispatch, numerical and JIT contracts."""

from pathlib import Path
from unittest.mock import patch

import jittor as jt
import numpy as np
import pytest
import torch

from jittor._runtime.fallback import forbid_backend_fallbacks


pytestmark = pytest.mark.cuda


@pytest.fixture(autouse=True)
def cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    with jt.flag_scope(use_cuda=1, auto_graph_replay=0), forbid_backend_fallbacks():
        yield
        jt.sync_all(True)


def _distance(a, b):
    from jittor.backends.cuda.kernels.misc import cdist_cuda

    # The registry retains the original callable. Observe its jt.code call
    # to distinguish this path from other device-native implementations.
    with patch.object(jt, "code", wraps=jt.code) as code:
        out = torch.cdist(a, b, p=2.0)
        assert out.device.type == "cuda"
        values = out.cpu().numpy().copy()
    assert any(call.kwargs.get("cuda_src") == cdist_cuda._CDIST_SRC
               for call in code.call_args_list)
    return values


def _bits(values):
    assert values.dtype == np.float32
    return values.view(np.uint32)


def test_public_cdist_shapes_and_jit_reuse():
    rng = np.random.default_rng(37)
    cache = Path(jt.compiler.cache_path) / "jit"
    compiled = None
    for batch, m, n, d in (
        ((), 1024, 1024, 128), ((), 2048, 2048, 256), ((), 4096, 4096, 64),
        ((8,), 512, 512, 128), ((2, 3), 256, 256, 64),
        ((), 512, 1024, 64), ((), 1024, 256, 96),
        ((), 1025, 1025, 129), ((), 2000, 2000, 256),
        ((), 300, 450, 36), ((), 513, 450, 36), ((), 1500, 1500, 100),
        ((), 64, 64, 32), ((), 1, 1, 1), ((), 31, 33, 3),
    ):
        # Integer coordinates keep every squared sum exactly representable.
        # The Gram identity avoids allocating an M x N x D reference.
        a = rng.integers(-8, 9, size=(*batch, m, d)).astype(np.float32)
        b = rng.integers(-8, 9, size=(*batch, n, d)).astype(np.float32)
        actual = _distance(torch.tensor(a, device="cuda"), torch.tensor(b, device="cuda"))
        squared = ((a * a).sum(-1)[..., :, None] + (b * b).sum(-1)[..., None, :]
                   - 2 * (a @ b.swapaxes(-1, -2)))
        np.testing.assert_array_equal(_bits(actual), _bits(np.sqrt(squared)))
        current = set(cache.glob("*.so"))
        assert current
        if compiled is None:
            compiled = current
        else:
            assert current == compiled, (batch, m, n, d, current - compiled)


def test_offset_inputs_match_aligned_bits():
    rng = np.random.default_rng(12)
    a = rng.standard_normal((513, 100), dtype=np.float32)
    b = rng.standard_normal((511, 100), dtype=np.float32)
    aligned = [torch.tensor(x, device="cuda") for x in (a, b)]
    offset = [torch.tensor(np.pad(x.ravel(), (1, 0)), device="cuda")[1:].reshape(x.shape)
              for x in (a, b)]
    for x, y in zip(aligned, offset):
        assert x.data_ptr() % 16 == 0
        assert y.contiguous().data_ptr() % 16 == 4
    expected = _bits(_distance(*aligned))
    for x, y in ((offset[0], aligned[1]), (aligned[0], offset[1]), tuple(offset)):
        np.testing.assert_array_equal(_bits(_distance(x, y)), expected)


def test_self_distance_positive_zero_and_extreme_coordinates():
    values = np.zeros((512, 32), dtype=np.float32)
    values[:, 0] = np.resize(np.array([0., 2.**-55, 2.**55], np.float32), 512)
    x = torch.tensor(values, device="cuda")
    result = _distance(x, x)
    np.testing.assert_array_equal(_bits(result.diagonal()), 0)
    np.testing.assert_array_equal(_bits(result), _bits(np.abs(values[:, :1] - values[:, 0])))


def test_gradients_bypass_inference_kernel():
    from jittor.backends.cuda.kernels.misc.cdist_cuda import supports_cdist_l2

    for left, right in ((True, True), (True, False), (False, True)):
        a = torch.tensor([[0., 0.], [3., 0.]], device="cuda", requires_grad=left)
        b = torch.tensor([[0., 0.], [0., 4.]], device="cuda", requires_grad=right)
        assert not supports_cdist_l2(a, b)
        out = torch.cdist(a, b, p=2.0)
        out.sum().backward()
        np.testing.assert_array_equal(out.detach().cpu().numpy(), [[0., 4.], [3., 5.]])
        for x, enabled, grad in ((a, left, [[0., -1.], [1.6, -0.8]]),
                                 (b, right, [[-1., 0.], [-0.6, 1.8]])):
            if enabled:
                assert x.grad.device.type == "cuda"
                np.testing.assert_array_equal(x.grad.cpu().numpy(), np.array(grad, np.float32))
            else:
                assert x.grad is None
