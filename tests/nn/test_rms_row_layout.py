"""Row order must not affect the reduction of a dense normalization row."""
import numpy as np
import pytest

import jittor as jt
from jittor.nn.functional._layout import physical_row_order


@pytest.mark.parametrize("order", [(1, 0, 2, 3), (2, 0, 1, 3), (0, 2, 1, 3)])
@pytest.mark.parametrize("before,offset", [(True, 0.), (False, 0.), (False, 1.)])
def test_inference_normalizes_dense_rows_in_storage_order(order, before, offset):
    rng = np.random.default_rng(31)
    with jt.flag_scope(use_cuda=0), jt.no_grad():
        data = rng.normal(size=(2, 7, 3, 64)).astype(np.float32)
        weight = jt.array(rng.uniform(.5, 1.5, size=64).astype(np.float32))
        packed = jt.array(data)
        view = packed._storage_permute(jt.NanoVector(order))
        kwargs = dict(round_before_weight=before, weight_offset=offset)
        result = jt.nn.rms_norm(view, weight, **kwargs)
        reference = jt.nn.rms_norm(packed, weight, **kwargs)
        assert tuple(result._storage_strides()) == tuple(view._storage_strides())
        np.testing.assert_array_equal(result.numpy(), reference.numpy().transpose(order))


def test_reject_layout_changes_that_would_move_features_or_copy_rows():
    with jt.flag_scope(use_cuda=0), jt.no_grad():
        x = jt.ones((3, 4, 5))
        for value in (x, x.transpose(1, 2), x[:, ::2, :].transpose(0, 1),
                      x[:1].expand((3, 4, 5)).transpose(0, 1)):
            assert physical_row_order(value) is None
