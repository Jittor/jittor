"""Superseded CUDA entry points must stay out of the generated bindings."""
import pytest

import jittor as jt


@pytest.mark.parametrize("name", [
    "_cuda_eager_bce_with_logits",
    "_cuda_eager_cross_entropy",
    "_cuda_eager_cumminmax",
    "_cuda_eager_gather",
    "_cuda_eager_gather_pairs_2d",
    "_cuda_eager_gather_rows_2d",
    "_cuda_eager_minmax_dim",
    "_cuda_eager_nll_loss",
    "_cuda_eager_scan",
    "_cuda_eager_var_std",
])
def test_retired_cuda_eager_binding(name):
    assert not hasattr(jt.core, name)
