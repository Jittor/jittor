from unittest.mock import patch

import numpy as np
import pytest

from _helpers.capability import require_accelerator
import jittor as jt
from jittor.nn.functional import interpolation


@pytest.mark.cuda
@pytest.mark.parametrize(("shape", "size", "align_corners"), [
    ((1, 9, 7, 7), (96, 96), False),
    ((2, 5, 6, 13), (81, 83), True),
    ((1, 16, 1, 1), (64, 64), False),
])
def test_separable_bicubic_preserves_fp32_order(shape, size, align_corners):
    require_accelerator("cuda")
    data = np.random.default_rng(83).normal(size=shape).astype(np.float32)
    data.reshape(-1)[:3] = (np.nan, np.inf, -np.inf)
    with jt.flag_scope(use_cuda=1, cuda_kernel_math="strict", backend_fallback="error"), jt.no_grad():
        source = jt.array(data)
        source.sync()
        params = (source, size, "bicubic", align_corners)
        actual = jt.nn.resize(*params)
        assert actual._producer_op() == ""
        actual.sync()
        assert actual.location() == "device" and not actual.requires_grad
        with patch.object(interpolation, "_BACKEND_RESIZE", return_value=None):
            reference = jt.nn.resize(*params)
            reference.sync()
        np.testing.assert_allclose(
            actual.numpy(), reference.numpy(), rtol=1e-4, atol=1e-4, equal_nan=True
        )
    del source, actual, reference
    jt.gc()


@pytest.mark.cuda
def test_bicubic_declines_training_and_strided_input():
    require_accelerator("cuda")
    rng = np.random.default_rng(84)
    data = rng.normal(size=(1, 32, 5, 7)).astype(np.float32)
    with jt.flag_scope(use_cuda=1, transpose_storage_view=1, backend_fallback="error"):
        source = jt.array(data).start_grad()
        source.sync()
        with patch.object(
            interpolation, "_BACKEND_RESIZE", wraps=interpolation._BACKEND_RESIZE
        ) as spy:
            train_out = jt.nn.resize(source, (64, 64), "bicubic", False)
            assert train_out.requires_grad
            assert spy.call_count == 0
            train_out.sync()
        with jt.no_grad():
            view = source.transpose(2, 3)
            assert not view._storage_is_contiguous()
            strided_out = jt.nn.resize(view, (64, 64), "bicubic", False)
            contig_out = jt.nn.resize(view.contiguous(), (64, 64), "bicubic", False)
            np.testing.assert_allclose(
                strided_out.numpy(), contig_out.numpy(), rtol=1e-4, atol=1e-4
            )
    del source, train_out, view, strided_out, contig_out
    jt.gc()
