"""ACL reads and writes must agree on the dimensions consumed by an index."""

import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime import forbid_backend_fallbacks
from jittor.backends.acl.kernels.ops._slices import expand_slices, normalize_indices


@pytest.mark.parametrize("index", [
    (..., -1), (-2, ..., -3), (slice(1, None), ..., -4),
    (0, -1, ..., -5), (..., 1, slice(None)), (None, ..., -2),
    (slice(None), -2), ([0, 1], ..., -2), (),
])
def test_negative_axis_after_ellipsis_matches_numpy(index):
    x = np.arange(30).reshape(2, 3, 5)
    expected = x[index]
    items = normalize_indices(index, x.shape)
    np.testing.assert_array_equal(x[tuple(items)], expected)
    np.testing.assert_array_equal(x[expand_slices(index, x.ndim)], expected)


@pytest.mark.parametrize("index", [
    (..., ..., 0), (0, 1, 2, 0), (-3, ...), (..., 5), (..., -6), (..., 3, 0)
])
def test_invalid_indices_fail_before_launch(index):
    with pytest.raises(IndexError):
        normalize_indices(index, (2, 3, 5))


def test_ellipsis_counts_mask_rank_without_reading_tensor():
    mask = jt.ones((2, 3), dtype="bool")
    index = jt.array([1, 2], dtype="int32")
    result = normalize_indices((mask, ..., -1), (2, 3, 7, 11))
    assert result[0] is mask and result[1:] == [slice(None), 10]
    result = expand_slices((index, ...), 3)
    assert result[0] is index and result[1:] == (slice(None),) * 2
    assert expand_slices((..., ...), 3) is None
    assert expand_slices((1, 2, 3), 2) is None


@pytest.mark.parametrize("index", [(Ellipsis, -1), (slice(None), Ellipsis, -4)])
def test_acl_read_write_same_negative_axis(index):
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("real ACL device required")
    from jittor.backends.acl.kernels.ops.getitem_op import GetItemACL
    from jittor.backends.acl.kernels.ops.setitem_op import SetItemACL
    with jt.runtime.scope(use_cuda=1), forbid_backend_fallbacks():
        src = np.arange(30, dtype="float32").reshape(2, 3, 5)
        x = jt.array(src).start_grad()
        np.testing.assert_array_equal(GetItemACL()(x, index).numpy(), src[index])
        expected = src.copy()
        expected[index] = -10
        updated = SetItemACL()(x, index, -10)
        np.testing.assert_array_equal(updated.numpy(), expected)
        np.testing.assert_array_equal(x.numpy(), src)


@pytest.mark.parametrize("key", [np.s_[1, :, :], np.s_[:, 1, :], np.s_[1, :, 2]])
@pytest.mark.parametrize("device", ["cpu", "acl"])
def test_integer_axis_adjoint_without_strided_assign(monkeypatch, key, device):
    from jittor.backends.acl.kernels.ops import getitem_op, setitem_op

    if device == "acl":
        capability.require_accelerator("acl")
    else:
        # Exercise both real slice planners. Only stand in for SliceV2 and
        # IndexPutImpl at their device submission boundaries.
        def read(name, inputs, **kwargs):
            assert name == "SliceV2"
            expanded = tuple(slice(i, i + 1) if isinstance(i, int) else i for i in key)
            return [jt.core.ops.getitem(inputs[0], expanded)]

        def write(name, inputs, **kwargs):
            assert name == "IndexPutImpl"
            base, values, *indices = inputs
            result = base.numpy().copy()
            result[tuple(i.numpy() for i in indices)] = values.numpy()
            return [jt.array(result)]

        monkeypatch.setattr(getitem_op, "getitem_forward", read)
        monkeypatch.setattr(setitem_op, "setitem_cmd", write)
    for module in (getitem_op, setitem_op):
        monkeypatch.setattr(module, "kernel_available",
                            lambda name, query=module.kernel_available:
                            name != "StridedSliceAssignV2" and query(name))
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    weights = data[key] + 1
    expected = np.zeros_like(data)
    expected[key] = weights
    with jt.flag_scope(use_cuda=int(device == "acl")), forbid_backend_fallbacks():
        x = jt.array(data.copy()).start_grad()
        selected = getitem_op.GetItemACL()(x, key)
        gradient = jt.grad((selected * jt.array(weights)).sum(), x)
        jt.sync([selected, gradient], device_sync=True, weak_sync=False)
        if device == "acl":
            assert selected.location() == gradient.location() == "device"
        np.testing.assert_array_equal(selected.numpy(), data[key])
        np.testing.assert_array_equal(gradient.numpy(), expected)
