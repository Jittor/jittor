"""Native scatter must include the destination when reducing duplicates."""
import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.parametrize("mode", ["max", "min", "multiply", "add"])
@pytest.mark.parametrize("inplace", [True, False])
def test_scatter_scalar_reduces_duplicates_on_last_axis(mode, inplace):
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("ACL backend is unavailable")
    base = np.array([[5., 2., -3.], [-1., 0., 8.]], dtype=np.float32)
    idx = np.array([[0, 0, 2], [2, 1, 2]], dtype=np.int32)
    ref = base.copy()
    op = {"max": np.maximum, "min": np.minimum, "multiply": np.multiply, "add": np.add}[mode]
    op.at(ref, (np.arange(2)[:, None], idx), 3.)
    with jt.flag_scope(use_cuda=1), jt.no_grad(), forbid_backend_fallbacks():
        x = jt.array(base.copy())
        call = x.scatter_ if inplace else x.scatter
        out = call(-1, jt.array(idx), jt.array(3.), reduce=mode)
        jt.sync([x, out])
        assert out.location() == "device"
        np.testing.assert_array_equal(out.numpy(), ref)
        np.testing.assert_array_equal(x.numpy(), ref if inplace else base)


def test_scatter_normalizes_multiply_and_tensor_scalar(monkeypatch):
    from jittor.backends.acl.kernels import tensor

    def record(x, dim, index, src, mode):
        assert dim == 0 and mode == "mul"
        return src

    monkeypatch.setattr(tensor, "ScatterACL", lambda: record)
    with jt.flag_scope(use_cuda=0):
        src = jt.array(2.)
        indices = jt.array([[1], [0]])
        out = tensor.scatter_acl(jt.ones((2, 3)), 0, indices, src, "multiply")
        np.testing.assert_array_equal(out.numpy(), [[2.], [2.]])
        assert src.ndim == 0
