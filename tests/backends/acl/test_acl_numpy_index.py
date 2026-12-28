"""NumPy permutations enter the ACL integer-index path without narrowing."""

import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.parametrize("index, dtype", [
    (np.array([0, 2], np.int16), "int32"),
    (np.array([True, False, True]), "bool"),
    (np.array([2 ** 32, -1], np.int64), "int64"),
    (np.array([2 ** 31], np.uint32), "int64"),
])
def test_numpy_index_storage_before_gather(monkeypatch, index, dtype):
    from jittor.backends.acl.kernels import tensor

    monkeypatch.setattr(tensor, "single_axis_gather_acl", lambda x, i: i)
    with jt.flag_scope(use_cuda=0, auto_convert_64_to_32=1):
        x = jt.ones((3, 2))
        normalized = tensor.getitem_acl(x, index)
        assert str(normalized.dtype) == dtype
        np.testing.assert_array_equal(normalized.numpy(), index)
        with pytest.raises(TypeError):
            tensor.getitem_acl(x, np.array([1.5]))


@pytest.mark.parametrize("width", [1, 4])
@pytest.mark.parametrize("index", [
    np.array([2, 0, 1, 0], dtype=np.intp)[::-1],
    np.array([True, False, True]),
    np.array([-1, -2, -1, 0], dtype=np.int32),
])
def test_numpy_selection_and_repeated_gradient(width, index):
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("ACL backend is unavailable")
    base = np.arange(3 * width, dtype=np.float32).reshape(3, width)
    if width == 1:
        base = base.ravel()
    expected = base[index]
    weights = np.arange(expected.size, dtype=np.float32).reshape(expected.shape) + 1
    reference = np.zeros_like(base)
    np.add.at(reference, index, weights)
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        x = jt.array(base).start_grad()
        out = x[index]
        grad = jt.grad((out * jt.array(weights)).sum(), x)
        jt.sync([out, grad])
        assert out.location() == grad.location() == "device"
        np.testing.assert_array_equal(out.numpy(), expected)
        np.testing.assert_array_equal(grad.numpy(), reference)
