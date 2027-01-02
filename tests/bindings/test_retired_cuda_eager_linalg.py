"""Verify retired duplicate _cuda_eager_*_f32 linalg bindings and Python helpers stay removed."""
import pytest
import jittor as jt
from jittor.linalg import decompositions as jt_decompositions
from jittor.linalg import solving as jt_solving


@pytest.mark.parametrize("name", [
    "_cuda_eager_solve_f32",
    "_cuda_eager_inv_f32",
    "_cuda_eager_det_f32",
    "_cuda_eager_slogdet_f32",
    "_cuda_eager_cholesky_f32",
    "_cuda_eager_qr_f32",
    "_cuda_eager_svd_f32",
])
def test_cuda_eager_linalg_binding_retired(name):
    assert not hasattr(jt.core, name)


def test_python_linalg_dual_path_helpers_retired():
    assert not hasattr(jt_solving, "_materialize_cuda_f32")
    assert not hasattr(jt_solving, "_try_cuda_eager_f32")
    assert not hasattr(jt_solving, "_try_cuda_eager_solve_f32")
    assert not hasattr(jt_decompositions, "_try_cuda_eager_f32")
