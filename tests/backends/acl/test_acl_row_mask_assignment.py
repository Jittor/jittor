"""Mixed scalar and last-axis boolean indexing on ACL integer tensors."""
import numpy as np
import pytest
import jittor as jt

from _helpers import capability as _test_capability


@pytest.mark.parametrize("row", [0, 1, -1])
@pytest.mark.parametrize("dtype", ["int32", "int64"])
@pytest.mark.parametrize("selected", [[True, False, False, True], [True] * 4, [False] * 4])
def test_row_column_mask_assignment(row, dtype, selected):
    if not _test_capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("ACL backend is unavailable")
    from jittor.backends.acl.kernels.ops.setitem_op import SetItemACL

    original = np.arange(24, dtype=dtype).reshape(3, 2, 4)
    mask = np.array(selected, dtype=bool)
    source = -np.arange(1, 1 + 3 * sum(selected), dtype=dtype).reshape(3, -1)
    expected = original.copy()
    expected[..., row, mask] = source
    with jt.runtime.scope(use_cuda=1), jt.no_grad():
        base, index, data = jt.array(original), jt.array(mask), jt.array(source)
        result = SetItemACL()(base, (Ellipsis, row, index), data)
        jt.sync([base, result])
        assert result.location() == "device"
        actual, unchanged = jt.fetch_sync([result, base])
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(unchanged, original)
