"""Native ACL basic indexing retains NumPy view metadata and ownership."""

import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.parametrize("index", [
    None, (None, None), (Ellipsis, None), (None, 1, Ellipsis, None),
    (slice(None), None, slice(1, None, 2), None),
    (slice(1, None), None, Ellipsis, 1, None),
])
@pytest.mark.parametrize("device", ["cpu", "acl"])
@pytest.mark.parametrize("materialized", [False, True])
def test_newaxis_layout_and_reassignment(index, device, materialized):
    if device == "acl" and not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("ACL backend is unavailable")
    from jittor.backends.acl.kernels.tensor import getitem_acl

    source = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    expected = source[index]
    offset = expected.ctypes.data - source.ctypes.data
    strides = [s // source.itemsize for s in expected.strides]
    with jt.flag_scope(use_cuda=int(device == "acl")), jt.no_grad(), forbid_backend_fallbacks():
        base = jt.array(source.copy())
        if materialized:
            base.sync()
        # Exercise the provider directly on the host and public dispatch on ACL.
        out = base[index] if device == "acl" else getitem_acl(base, index)
        jt.sync([out, base])
        assert out._is_view()
        assert out._storage_address == base._storage_address + offset
        assert out._storage_offset() == offset // source.itemsize
        assert list(out._storage_strides()) == strides
        np.testing.assert_array_equal(out.numpy(), expected)
        base.assign(base + 1)
        jt.sync([base, out])
        np.testing.assert_array_equal(out.numpy(), expected + 1)
        assert list(out._storage_strides()) == strides


@pytest.mark.parametrize("device", ["cpu", "acl"])
def test_newaxis_strided_writeback_updates_base_and_sibling(device):
    if device == "acl" and not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("ACL backend is unavailable")
    from jittor.backends.acl.kernels.tensor import getitem_acl

    source = np.arange(12, dtype=np.float32).reshape(3, 4)
    key = (slice(None), None, slice(1, None, 2))
    selected = source[key]
    offset = selected.ctypes.data - source.ctypes.data
    strides = [s // source.itemsize for s in selected.strides]
    weights = np.arange(1, selected.size + 1, dtype=np.float32).reshape(selected.shape)
    weights[1] *= -1
    expected = source.copy()
    expected[key] = weights

    with jt.flag_scope(use_cuda=int(device == "acl")), jt.no_grad(), forbid_backend_fallbacks():
        base = jt.array(source.copy())
        view = base[key] if device == "acl" else getitem_acl(base, key)
        sibling = base[key] if device == "acl" else getitem_acl(base, key)
        jt.sync([base, view, sibling])
        assert view._storage_address == sibling._storage_address == base._storage_address + offset
        assert list(view._storage_strides()) == strides
        view.assign(jt.array(weights.copy()))
        jt.sync([base, view, sibling])
        for alias in (view, sibling):
            assert alias._is_view() and alias.device_id == base.device_id
            assert alias._storage_address == base._storage_address + offset
            assert alias._storage_offset() == offset // source.itemsize
            assert list(alias._storage_strides()) == strides
            assert str(alias.dtype) == "float32"
            if device == "acl":
                assert base.location() == alias.location() == "device"
        np.testing.assert_array_equal(base.numpy(), expected)
        np.testing.assert_array_equal(view.numpy(), weights)
        np.testing.assert_array_equal(sibling.numpy(), weights)


@pytest.mark.parametrize("device", ["cpu", "acl"])
def test_logical_view_follows_dtype_change(device):
    if device == "acl" and not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("ACL backend is unavailable")
    from jittor.backends.acl.kernels.tensor import getitem_acl

    source = np.arange(12, dtype=np.float16).reshape(3, 4)
    replacement = source.astype(np.float32) + 1
    with jt.flag_scope(use_cuda=int(device == "acl")), jt.no_grad(), forbid_backend_fallbacks():
        base = jt.array(source, dtype="float16")
        index = (slice(None), None, slice(None, None, 2))
        view = base[index] if device == "acl" else getitem_acl(base, index)
        jt.sync([view, base])
        assert str(view.dtype) == "float16"
        base.assign(jt.array(replacement, dtype="float32"))
        jt.sync([base, view])
        assert str(view.dtype) == "float32"
        assert list(view._storage_strides()) == [4, 0, 2]
        np.testing.assert_array_equal(view.numpy(), replacement[index])


@pytest.mark.parametrize("columns", [slice(None), slice(1, None, 2)],
                         ids=["dense", "strided-offset"])
def test_newaxis_training_layout_and_gradient(columns):
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("ACL backend is unavailable")

    source = np.arange(12, dtype=np.float32).reshape(3, 4)
    key = (slice(None), None, columns)
    expected = source[key]
    offset = expected.ctypes.data - source.ctypes.data
    weights = np.arange(1, expected.size + 1, dtype=np.float32).reshape(expected.shape)
    weights[1] *= -1
    dx = np.zeros_like(source)
    dx[key] = weights

    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        base = jt.array(source.copy()).start_grad()
        view = base[key]
        assert view.requires_grad
        grad = jt.grad((view * jt.array(weights.copy()).stop_grad()).sum(), base)
        jt.sync([base, view, grad])
        assert base.location() == view.location() == grad.location() == "device"
        assert base.device_id == view.device_id == grad.device_id
        assert view._is_view()
        assert view._storage_address == base._storage_address + offset
        assert view._storage_offset() == offset // source.itemsize
        assert list(view._storage_strides()) == [s // source.itemsize for s in expected.strides]
        assert str(view.dtype) == str(grad.dtype) == "float32"
        np.testing.assert_array_equal(view.numpy(), expected)
        np.testing.assert_array_equal(grad.numpy(), dx)


@pytest.mark.parametrize("device", ["cpu", "acl"])
def test_newaxis_lazy_write_preserves_untouched_columns(device):
    if device == "acl" and not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("ACL backend is unavailable")
    from jittor.backends.acl.kernels.tensor import getitem_acl

    source = np.arange(12, dtype=np.float32).reshape(3, 4)
    key = (slice(None), None, slice(1, None, 2))
    expected = source.copy()
    expected[key] = -source[key] - 2
    with jt.flag_scope(use_cuda=int(device == "acl")), jt.no_grad(), forbid_backend_fallbacks():
        base = jt.array(source.copy())
        view = base[key] if device == "acl" else getitem_acl(base, key)
        view.assign(-view - 2)
        jt.sync([base, view])
        assert view._is_view()
        if device == "acl":
            assert base.location() == view.location() == "device"
        np.testing.assert_array_equal(base.numpy(), expected)
        np.testing.assert_array_equal(view.numpy(), expected[key])



@pytest.mark.parametrize("layout", ["transpose", "gapped"])
@pytest.mark.parametrize("device", ["cpu", "acl"])
def test_newaxis_replays_current_layout_and_writeback(device, layout):
    if device == "acl" and not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("ACL backend is unavailable")
    from jittor.backends.acl.kernels.tensor import getitem_acl

    key = (slice(None), None, slice(None))
    with jt.flag_scope(use_cuda=int(device == "acl")), jt.no_grad(), forbid_backend_fallbacks():
        base = jt.array(np.arange(12, dtype=np.float32).reshape(3, 4))
        view = base[key] if device == "acl" else getitem_acl(base, key)
        sibling = base[key] if device == "acl" else getitem_acl(base, key)
        jt.sync([base, view, sibling])
        if layout == "transpose":
            values = np.arange(12, dtype=np.float32).reshape(4, 3) + 20
            replacement = jt.array(values.copy()).transpose(0, 1)
            expected = values.T
        else:
            values = np.arange(24, dtype=np.float32).reshape(3, 8) + 20
            replacement = jt.array(values.copy())[:, 1::2]
            expected = values[:, 1::2]
        base.assign(replacement)
        jt.sync([base, view, sibling])
        strides = [s // values.itemsize for s in expected[key].strides]
        for alias in (view, sibling):
            assert alias._is_view()
            assert alias._storage_address == base._storage_address
            assert list(alias._storage_strides()) == strides
            np.testing.assert_array_equal(alias.numpy(), expected[key])
        written = (expected[key] * -3).copy()
        view.assign(jt.array(written))
        jt.sync([base, view, sibling])
        np.testing.assert_array_equal(base.numpy(), written[:, 0])
        np.testing.assert_array_equal(sibling.numpy(), written)
