"""Exact copies through the dense ROCm join, including offset storage."""
import numpy as np
import pytest

import jittor as jt
from _helpers.rocm import native_rocm
from jittor.backends.rocm.kernels import concatenation


@pytest.mark.parametrize('dtype', [np.int32, np.int64, np.uint8])
@pytest.mark.parametrize('rows,widths,offset', [
    (1, (256, 192), 0),                    # single row, 16-byte packs
    (259, (80, 112, 48), 0),               # multiple rows, unequal pack widths
    (71, (256, 512, 768), 0),              # tiled 16-byte rows, including a partial row tile
    (259, (80, 112, 48), 1),               # unaligned storage, same row widths
    (275, (17, 31, 13), 0),                # scalar widths, partial final block
    (137, (16, 15), 0),                    # short unequal rows with two inputs
    (131, (2,) * 12, 0),                   # interleaved, uniform short slices
    (131, (1, 3, 2, 4, 5) * 6, 0),        # interleaved, unequal short slices
])
def test_rocm_join_copies_exact_values(dtype, rows, widths, offset):
    rng = np.random.default_rng(27)
    info = np.iinfo(dtype)
    raw = [rng.integers(info.min, info.max, rows * width + offset, dtype=dtype)
           for width in widths]
    with jt.no_grad():
        xs = [jt.array(a, dtype=a.dtype.name)[offset:].reshape((rows, width))
              for a, width in zip(raw, widths)]
        expected = np.concatenate([a[offset:].reshape(rows, width)
                                   for a, width in zip(raw, widths)], axis=1)
        result = concatenation.concat(xs, 1)
        assert result is not None and str(result.dtype) == np.dtype(dtype).name
        result.sync()
        assert result.location() == 'device'
        assert jt.core.dispatch_context([result])[0] == 'rocm'
        np.testing.assert_array_equal(result.numpy(), expected)
