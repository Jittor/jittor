"""Strided assignments keep scalar truth values and the untouched base."""

import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime import forbid_backend_fallbacks
from jittor.backends.acl.kernels.ops import setitem_op as writer


@pytest.mark.parametrize("value", [True, 0, 256, -256, 0.5, -0.5])
def test_boolean_rhs_converts_before_narrowing(value):
    base = jt.zeros((3, 5), dtype="bool")
    shape, rhs = writer._slice_value(base, value, (3,), [3, 1, 1], True)
    assert shape == () and tuple(rhs.shape) == (3, 1, 1)
    assert str(rhs.dtype) == "int8"
    np.testing.assert_array_equal(rhs.numpy(), int(bool(value)))


def test_tensor_rhs_broadcasts_before_restoring_integer_axes():
    base = jt.zeros((3, 4, 2), dtype="bool")
    shape, rhs = writer._slice_value(
        base, jt.array([256, 0]), (3, 2), [3, 1, 2], True
    )
    assert shape == (2,) and rhs._storage_is_contiguous()
    np.testing.assert_array_equal(rhs.numpy(), np.tile([1, 0], (3, 1, 1)))


@pytest.fixture
def strided_device():
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("requires ACL")
    with jt.runtime.scope(use_cuda=1), forbid_backend_fallbacks():
        if not writer.kernel_available("StridedSliceAssignV2"):
            pytest.skip("requires StridedSliceAssignV2")
        yield


@pytest.mark.parametrize("value", [False, 256, -0.25, [256, 0]])
def test_boolean_assignment_uses_byte_storage(strided_device, monkeypatch, value):
    calls = []
    original = writer.setitem_forward

    def record(name, inputs, **kwargs):
        calls.append((name, [str(v.dtype) for v in inputs]))
        return original(name, inputs=inputs, **kwargs)

    monkeypatch.setattr(writer, "setitem_forward", record)
    src = np.arange(3 * 4 * 2).reshape(3, 4, 2) % 3 == 0
    x = jt.array(src)
    expected = src.copy()
    expected[:, 2, :] = value
    v = jt.array(value) if isinstance(value, list) else value
    out = writer.SetItemACL()(x, (slice(None), 2, slice(None)), v)
    assert calls == [("StridedSliceAssignV2", ["int8", "int8"])]
    assert str(out.dtype) == "bool"
    np.testing.assert_array_equal(out.numpy(), expected)
    np.testing.assert_array_equal(x.numpy(), src)


def test_empty_and_strided_scalar_writes_keep_base_gradient(strided_device):
    src = np.arange(30, dtype="float32").reshape(3, 10)
    for interval in (slice(8, 2), slice(1, 7, 2)):
        x = jt.array(src).start_grad()
        out = writer.SetItemACL()(x, (slice(None), interval), -0.5)
        expected = src.copy()
        expected[:, interval] = -0.5
        grad = np.ones_like(src)
        grad[:, interval] = 0
        np.testing.assert_array_equal(jt.grad(out.sum(), x).numpy(), grad)
        np.testing.assert_array_equal(out.numpy(), expected)
