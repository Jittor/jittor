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


@pytest.mark.parametrize("bad", [2**32, -(2**32), -(2**63), 2**63 - 1])
@pytest.mark.parametrize("device", ["cpu", "acl"])
def test_checked_gather_before_gradient_scatter(device, bad):
    from jittor.backends.acl.kernels.tensor import getitem_acl

    if device == "acl":
        capability.require_accelerator("acl")
    with jt.flag_scope(use_cuda=int(device == "acl"), auto_convert_64_to_32=1), forbid_backend_fallbacks():
        x = jt.array([1., 2., 3.]).start_grad()
        key = np.array([bad], dtype=np.int64)
        with pytest.raises(IndexError, match="out of range"):
            selected = x[key] if device == "acl" else getitem_acl(x, key)
            jt.grad(selected.sum(), x).sync()
        np.testing.assert_array_equal(x.numpy(), [1., 2., 3.])
        if device == "acl":
            valid = x[np.array([-3, 2], dtype=np.int64)]
            grad = jt.grad(valid.sum(), x)
            jt.sync([valid, grad])
            assert valid.location() == grad.location() == "device"
            np.testing.assert_array_equal(grad.numpy(), [1., 0., 1.])


@pytest.mark.parametrize("key", [
    (slice(None), np.array([0, -1], dtype=np.int64)),
    (np.array([2, 0]), np.array([0, -2], dtype=np.int32)),
    (np.array([1, 2], dtype=np.uint64), [2, 0]),
    (np.uint64(1), slice(None)),
    (np.array(1, dtype=np.int64), slice(None)),
    range(2, -1, -1), np.array(True), np.array(False),
])
def test_public_host_key_read_and_write(key):
    capability.require_accelerator("acl")
    raw = np.arange(12, dtype=np.float32).reshape(3, 4)
    with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=1), forbid_backend_fallbacks():
        x = jt.array(raw.copy()).start_grad()
        selected = x[key]
        expected = raw[key]
        assert tuple(selected.shape) == expected.shape
        selected.sync()
        if expected.size:
            assert selected.location() == "device"
            np.testing.assert_array_equal(selected.numpy(), expected)
        with jt.no_grad():
            dest = jt.array(raw.copy())
            dest[key] = -7.
            raw[key] = -7.
            dest.sync()
            assert dest.location() == "device"
            np.testing.assert_array_equal(dest.numpy(), raw)


@pytest.mark.parametrize("key", [
    range(2**32, 2**32 + 1), [-(2**32)], np.uint64(2**64 - 1),
    np.array([2**63], dtype=np.uint64), (slice(None), np.array([2**32], np.int64)),
    (np.array([0, 1]), [0, -(2**32)]),
])
def test_public_host_key_rejects_out_of_range_before_access(key):
    capability.require_accelerator("acl")
    raw = np.arange(12, dtype=np.float32).reshape(3, 4)
    with jt.flag_scope(use_cuda=1, auto_convert_64_to_32=1), forbid_backend_fallbacks():
        x = jt.array(raw.copy()).start_grad()
        with pytest.raises(IndexError):
            x[key].sync()
        with pytest.raises(IndexError):
            x[key] = 99.
        np.testing.assert_array_equal(x.numpy(), raw)
