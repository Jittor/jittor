"""Mixed boolean vectors and integers use paired coordinates on ACL."""
import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime import forbid_backend_fallbacks
from jittor.backends.acl.kernels.ops.setitem_op import SetItemACL


def test_mask_length_is_checked_before_building_device_indices():
    x = jt.zeros((3, 2, 4), dtype="int32")
    with pytest.raises(IndexError, match="length"):
        SetItemACL()(x, (..., -1, jt.ones((2,), dtype="bool")), 1)
    np.testing.assert_array_equal(x.numpy(), np.zeros((3, 2, 4), dtype="int32"))


@pytest.fixture
def acl():
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("requires ACL hardware")
    with jt.runtime.scope(use_cuda=1), forbid_backend_fallbacks():
        yield
        jt.sync_all(True)


@pytest.mark.parametrize("row", [0, 1, -1])
@pytest.mark.parametrize("dtype", ["int32", "int64"])
@pytest.mark.parametrize("selected", [[True, False, False, True], [True] * 4, [False] * 4])
def test_row_and_vector_preserve_unselected_elements(acl, row, dtype, selected):
    data = np.arange(24, dtype=dtype).reshape(3, 2, 4)
    mask = np.array(selected, dtype=bool)
    values = -np.arange(1, 1 + 3 * sum(selected), dtype=dtype).reshape(3, -1)
    expected = data.copy()
    expected[..., row, mask] = values
    with jt.no_grad():
        x = jt.array(data)
        result = SetItemACL()(x, (..., row, jt.array(mask)), jt.array(values))
        jt.sync([x, result], device_sync=True)
        assert result.location() == "device"
        updated, base = jt.fetch_sync([result, x])
    np.testing.assert_array_equal(updated, expected)
    np.testing.assert_array_equal(base, data)


def test_vector_pairs_with_integer_tensor_and_propagates_gradients(acl):
    data = np.arange(24, dtype="float32").reshape(2, 3, 4)
    mask = np.array([True, False, True])
    columns = np.array([1, 3], "int32")
    weights = data + 1
    values = np.array([[-9., -4.]], "float32")
    expected, base_grad = data.copy(), weights.copy()
    expected[:, mask, columns] = values
    base_grad[:, mask, columns] = 0
    x, v = jt.array(data).start_grad(), jt.array(values).start_grad()
    index = (slice(None), jt.array(mask), jt.array(columns))
    result = SetItemACL()(x, index, v)
    dx, dv = jt.grad((result * jt.array(weights)).sum(), [x, v])
    jt.sync([result, dx, dv], device_sync=True)
    wanted = (expected, base_grad, weights[:, mask, columns].sum(0, keepdims=True))
    for var, value in zip((result, dx, dv), wanted):
        assert var.location() == "device"
        np.testing.assert_array_equal(var.numpy(), value)
