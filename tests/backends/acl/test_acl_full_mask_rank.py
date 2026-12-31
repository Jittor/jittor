"""A mask that selects a vector must check its RHS before assignment."""
from types import SimpleNamespace

import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks


def _check_rejected_matrix(shape, selected):
    data = np.arange(6, dtype=np.float32).reshape(2, 3)
    values = np.arange(selected, dtype=np.float32).reshape(shape) + 7
    bits = (data == 1) | (data == 5) if selected else np.zeros_like(data, dtype=bool)
    x = jt.array(data.copy()).stop_grad()
    rhs = jt.array(values.copy()).start_grad()
    mask = jt.array(bits.copy())
    with pytest.raises(ValueError, match="mask value must be 1D"):
        x[mask] = rhs
    assert x.is_stop_grad() and not rhs.is_stop_grad()
    for operand, original in ((x, data), (rhs, values), (mask, bits)):
        np.testing.assert_array_equal(operand.numpy(), original)


@pytest.mark.parametrize("shape", [(2, 1), (1, 2)])
def test_full_mask_checks_rank_before_flattening(monkeypatch, shape):
    from jittor.ops import indexing
    from jittor.backends.acl.kernels import tensor

    original = indexing.try_dispatch

    def dispatch(op, *args, **kwargs):
        if op == "tensor.setitem":
            return tensor.setitem_acl(*args, **kwargs)
        return original(op, *args, **kwargs)

    with jt.flag_scope(use_cuda=0):
        monkeypatch.setattr(indexing, "dispatch_context", lambda x: SimpleNamespace(backend="acl"))
        monkeypatch.setattr(indexing, "try_dispatch", dispatch)
        _check_rejected_matrix(shape, 2)


@pytest.mark.parametrize("shape,selected", [((2, 1), 2), ((1, 2), 2), ((0, 1), 0)])
def test_acl_full_mask_rejects_matrix_without_writing(shape, selected):
    capability.require_accelerator("acl")
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        _check_rejected_matrix(shape, selected)


def test_acl_matching_vector_and_prefix_rows_keep_gradients():
    capability.require_accelerator("acl")
    data = np.arange(12, dtype=np.float32).reshape(4, 3)
    for bits in ((data == 3) | (data == 8), np.array([True, False, True, False])):
        expected = data.copy()
        expected[bits] += 5
        weights = data - 3
        dx = weights.copy()
        dx[bits] = 0
        with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
            base = jt.array(data.copy()).start_grad()
            values = jt.array(expected[bits].copy()).start_grad()
            out = base.clone()
            out[jt.array(bits)] = values
            grads = jt.grad((out * jt.array(weights)).sum(), [base, values])
            jt.sync([out, *grads])
            assert all(v.location() == "device" for v in [out, *grads])
            for v, ref in zip([out, *grads], [expected, dx, weights[bits]]):
                np.testing.assert_array_equal(v.numpy(), ref)


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("device", ["cpu", "acl"])
def test_mask_assignment_rejects_equal_numel_wrong_shape(monkeypatch, mixed, device):
    if device == "acl":
        capability.require_accelerator("acl")
    else:
        from jittor.ops import indexing

        # Run the public ACL fast path on CPU without emulating a device.
        monkeypatch.setattr(indexing, "dispatch_context", lambda x: SimpleNamespace(backend="acl"))
        monkeypatch.setattr(indexing, "try_dispatch", lambda *args, **kwargs: None)
    data = np.arange(12, dtype=np.float32).reshape(3, 4)
    bits = np.array([True, False, True, False] if mixed else [True, False, True])
    values = (np.arange(2, dtype=np.float32).reshape(2, 1) if mixed else
              np.arange(8, dtype=np.float32).reshape(4, 2)) + 20
    with jt.flag_scope(use_cuda=int(device == "acl")), forbid_backend_fallbacks():
        x, rhs, mask = jt.array(data.copy()), jt.array(values.copy()), jt.array(bits.copy())
        key = (0, mask) if mixed else mask
        with pytest.raises(ValueError, match="cannot broadcast value"):
            x[key] = rhs
        for actual, expected in ((x, data), (rhs, values), (mask, bits)):
            np.testing.assert_array_equal(actual.numpy(), expected)
        compatible = values.reshape((2,) if mixed else (2, 4))
        x[key] = jt.array(compatible.copy())
        expected = data.copy()
        expected[(0, bits) if mixed else bits] = compatible
        x.sync()
        if device == "acl":
            assert x.location() == "device"
        np.testing.assert_array_equal(x.numpy(), expected)
