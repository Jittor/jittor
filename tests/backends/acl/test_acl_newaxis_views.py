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
