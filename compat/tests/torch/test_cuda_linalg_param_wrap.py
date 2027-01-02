"""Computed CUDA outputs must not inherit module registration from their inputs,
plus unified single-path CUDA linalg contracts (meta, reversible-freeze, eager LinAlgError,
direct-exec under default grad_enabled=True).
"""

import numpy as np
import pytest
import torch
import jittor as jt

from _helpers.capability import require_accelerator, require_library
from jittor._runtime.dispatch import backend_op
from jittor.linalg import decompositions as jt_decompositions
from jittor.linalg import solving as jt_solving


_OPS = ("inv", "solve", "det", "slogdet", "cholesky", "qr", "svd", "fft")
_LINALG_MODE = {
    "solve": (0, 0),
    "inv": (1, 0),
    "det": (2, 1),
    "slogdet": (3, 1),
    "cholesky": (4, 0),
    "qr": (5, 0),
    "svd": (6, 0),
}


@pytest.fixture(autouse=True)
def cuda_scope():
    require_accelerator("cuda")
    with jt.flag_scope(use_cuda=1):
        yield


def _eye():
    matrix = torch.eye(4, device="cuda")
    matrix.sync()
    return matrix


def _check_outputs(result, source, expect_grad=False):
    outputs = result if isinstance(result, tuple) else (result,)
    for value in outputs:
        assert type(value) is torch.Tensor
        assert value.device == source.device
        assert value.requires_grad == expect_grad


def test_cuda_eager_linalg_dual_paths_retired():
    """Single-path invariant: linalg routes through BackendOpSlot::Linalg, not _cuda_eager_*_f32."""
    assert not hasattr(jt_solving, "_materialize_cuda_f32")
    assert not hasattr(jt_solving, "_try_cuda_eager_f32")
    assert not hasattr(jt_solving, "_try_cuda_eager_solve_f32")
    assert not hasattr(jt_decompositions, "_try_cuda_eager_f32")
    for name in _LINALG_MODE:
        assert not hasattr(jt.core, f"_cuda_eager_{name}_f32")


@pytest.mark.parametrize("wrapper", [torch.nn.Parameter, torch.nn.Buffer])
@pytest.mark.parametrize("op", _OPS)
def test_cuda_module_state_outputs(wrapper, op):
    eye = _eye()
    if op == "fft":
        require_library("cufft")
    source = wrapper(eye)
    source.sync()
    with torch.no_grad():
        if op == "fft":
            result = torch.fft.fft(source)
        elif op == "solve":
            result = torch.linalg.solve(source, source)
        else:
            result = getattr(torch.linalg, op)(source)
    _check_outputs(result, eye)
    assert type(source) is wrapper
    assert source.requires_grad == (wrapper is torch.nn.Parameter)


def test_computed_attributes_do_not_register():
    module = torch.nn.Module()
    module.weight = torch.nn.Parameter(_eye())
    module.weight.sync()
    with torch.no_grad():
        module.inverse = torch.linalg.inv(module.weight)
        module.factor = torch.linalg.cholesky(module.weight)
    assert list(dict(module.named_parameters())) == ["weight"]
    assert not list(module.named_buffers())


@pytest.mark.parametrize("wrapper", [torch.nn.Parameter, torch.nn.Buffer])
@pytest.mark.parametrize("name", _OPS)
def test_cuda_unified_linalg_result_types(wrapper, name):
    # Some public operations detach or reshape results. Exercise the unified
    # backend dispatcher directly, including subtypes admitted by direct-exec.
    class State(wrapper):
        _frontend_backend = jt

    eye = _eye()
    with torch.no_grad():
        source = eye.as_subclass(State)
        source.sync()
        if name == "fft":
            from jittor._runtime.backend_libraries import get_library
            require_library("cufft")
            result = get_library("cufft", load=True).cufft_eager_fft_real_1d(source, False, 1.0)
        else:
            mode, arg = _LINALG_MODE[name]
            op = backend_op("linalg")
            result = op(eye, source, mode, arg) if name == "solve" else op(source, None, mode, arg)
        _check_outputs(result, eye)


def test_cuda_unified_linalg_frontend_selection():
    class Selected(torch.Tensor):
        pass

    eye = _eye()
    param = torch.nn.Parameter(eye)
    param.sync()
    op = backend_op("linalg")
    # Non-status-checking op (det) on trainable Parameter stays deferred FastLinalgOp.
    deferred_det = op(param, None, 2, 1)
    assert deferred_det is not None
    assert not deferred_det.is_finished
    assert deferred_det._producer_op() == "fast_linalg"
    _check_outputs(deferred_det, eye, expect_grad=True)
    # Status-checking op (inv) on trainable Parameter executes eagerly while preserving grad.
    eager_inv = op(param, None, 1, 0)
    assert eager_inv is not None
    assert eager_inv.is_finished
    _check_outputs(eager_inv, eye, expect_grad=True)
    assert torch.linalg.inv(param).requires_grad
    with torch.no_grad():
        direct_eye = op(eye, None, 1, 0)
        direct_param = op(param, None, 1, 0)
        assert direct_eye.is_finished
        assert direct_param.is_finished
        _check_outputs(direct_eye, eye)
        _check_outputs(direct_param, eye)
        token = jt.core._set_tensor_frontend_type(Selected)
        try:
            assert type(op(param, None, 1, 0)) is Selected
        finally:
            jt.core._reset_tensor_frontend_type(token)


def test_cuda_linalg_default_grad_enabled_grad_free_direct_exec():
    """P1-2: Default grad_enabled=True with requires_grad=False stays direct-exec (no TapeOp)."""
    eye = _eye()
    assert not jt.flags.no_grad
    assert not eye.requires_grad
    y_inv = torch.linalg.inv(eye)
    assert y_inv.is_finished
    assert y_inv._producer_op() == ""
    assert not y_inv.requires_grad

    y_sol = torch.linalg.solve(eye, eye)
    assert y_sol.is_finished
    assert y_sol._producer_op() == ""

    y_chol = torch.linalg.cholesky(eye)
    assert y_chol.is_finished
    assert y_chol._producer_op() == ""

    u, s, vh = torch.linalg.svd(eye, full_matrices=False)
    assert u.is_finished and s.is_finished and vh.is_finished


def test_cuda_linalg_meta_tensor_declines_without_sync():
    """P0-1a: Meta tensors under use_cuda=1 must decline backend_op('linalg') without syncing."""
    m = torch.empty((3, 3), dtype=torch.float32, device="meta") + 1.0
    assert backend_op("linalg")(m, None, 1, 0) is None
    assert backend_op("linalg")(m, m, 0, 0) is None
    res = jt.linalg.inv(m)
    assert tuple(res.shape) == (3, 3)


def test_cuda_linalg_eager_error_no_poisoned_graph_and_grad_intact():
    """P1-1: Singular transposed / left=False / broadcast / requires_grad=True raise at call site
    without poisoning subsequent ops, and valid requires_grad=True backward computes exact grad."""
    sing_np = np.eye(3, dtype=np.float32)
    sing_np[1, 1] = 0.0
    sing = torch.tensor(sing_np, device="cuda")
    sing.sync()
    b = torch.ones((3, 2), dtype=torch.float32, device="cuda")
    b.sync()
    sentinel = torch.ones((3, 3), dtype=torch.float32, device="cuda")
    sentinel.sync()

    # Non-contiguous transpose singular inv
    sing_t = sing.as_strided((3, 3), (1, 3))
    with pytest.raises(np.linalg.LinAlgError):
        torch.linalg.inv(sing_t)
    sentinel.zero_()
    assert float(sentinel.abs().sum().cpu().item()) == 0.0

    # left=False singular solve
    with pytest.raises(np.linalg.LinAlgError):
        torch.linalg.solve(sing, torch.ones((2, 3), dtype=torch.float32, device="cuda"), left=False)
    sentinel.zero_()
    assert float(sentinel.abs().sum().cpu().item()) == 0.0

    # Broadcast batch singular solve
    b_batch = torch.ones((2, 3, 2), dtype=torch.float32, device="cuda")
    with pytest.raises(np.linalg.LinAlgError):
        torch.linalg.solve(sing, b_batch)
    sentinel.zero_()
    assert float(sentinel.abs().sum().cpu().item()) == 0.0

    # requires_grad=True singular inv / solve / cholesky / NaN svd
    sing_rg = torch.tensor(sing_np, device="cuda", requires_grad=True)
    with pytest.raises(np.linalg.LinAlgError):
        torch.linalg.inv(sing_rg)
    sentinel.zero_()
    assert float(sentinel.abs().sum().cpu().item()) == 0.0

    with pytest.raises(np.linalg.LinAlgError):
        torch.linalg.solve(sing_rg, b)
    sentinel.zero_()
    assert float(sentinel.abs().sum().cpu().item()) == 0.0

    non_spd = torch.tensor(-np.eye(3, dtype=np.float32), device="cuda", requires_grad=True)
    with pytest.raises((np.linalg.LinAlgError, torch.linalg.LinAlgError)):
        torch.linalg.cholesky(non_spd)
    sentinel.zero_()
    assert float(sentinel.abs().sum().cpu().item()) == 0.0

    nan_mat = torch.eye(3, dtype=torch.float32, device="cuda")
    nan_mat[0, 0] = float("nan")
    nan_rg = nan_mat.detach().clone().requires_grad_(True)
    with pytest.raises(np.linalg.LinAlgError):
        torch.linalg.svd(nan_rg, full_matrices=False)
    sentinel.zero_()
    assert float(sentinel.abs().sum().cpu().item()) == 0.0

    # Valid requires_grad=True with upstream producer graph (w * 2) computes exact gradient
    w = torch.eye(3, dtype=torch.float32, device="cuda", requires_grad=True)
    y = torch.linalg.inv(w * 2.0)
    assert y.requires_grad
    y.sum().backward()
    assert w.grad is not None
    expected = -0.5 * np.ones((3, 3), dtype=np.float32)
    np.testing.assert_allclose(w.grad.cpu().numpy(), expected, rtol=1e-4, atol=1e-4)

    # Higher-order gradient through inv(w * 2) still works
    w2 = torch.eye(3, dtype=torch.float32, device="cuda", requires_grad=True)
    y2 = torch.linalg.inv(w2 * 2.0)
    (g1,) = torch.autograd.grad(y2.sum(), (w2,), create_graph=True)
    (g2,) = torch.autograd.grad((g1 * g1).sum(), (w2,))
    assert np.all(np.isfinite(g2.cpu().numpy()))
