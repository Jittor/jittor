"""Single-path CUDA regressions for the Python kernels retired in round four."""

import numpy as np
import pytest

import jittor as jt
from _helpers.devices import explicit_tensor_placement
from jittor._runtime.dispatch import try_dispatch
from jittor.backends.cuda.kernels.indexing import gather_cuda
from jittor.backends.cuda.kernels.math import pointwise_cuda  # noqa: F401
from jittor.backends.cuda.kernels.nn import silu_cuda, softmax_cuda


def test_retired_kernels_are_absent():
    assert not hasattr(silu_cuda, "_SWIGLU_FWD_CUDA_SRC")
    for name in ("_GATHER_LAST_DIM_HEADER", "_gather_last_dim_src"):
        assert not hasattr(gather_cuda, name)


@pytest.fixture
def cuda():
    if not jt.has_cuda:
        pytest.skip("requires CUDA")
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        with explicit_tensor_placement(1, jt.current_device()):
            yield


def _check(value, expected, tol=2e-6):
    value.sync()
    assert value.location() == "device"
    np.testing.assert_allclose(value.float32().numpy(), expected, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype,tol", [("float32", 2e-6), ("float16", 2e-3), ("bfloat16", 2e-2)])
def test_split_swiglu_and_detached_matrix_backward(cuda, dtype, tol):
    rng = np.random.default_rng(41)
    gate, up, dy = [
        jt.array(rng.normal(size=(3, 17, 33)).astype("f")).cast(dtype).sync()
        for _ in range(3)
    ]
    g, u, d = [v.float32().numpy().astype("d") for v in (gate, up, dy)]
    gate.start_grad()
    up.start_grad()
    y = try_dispatch("nn.silu_and_mul.split", gate, up)
    assert y._producer_op() == "fast_silu"
    dg, du = jt.grad((y * dy).sum(), [gate, up])
    sig = 1 / (1 + np.exp(-g))
    ref_g = d * u * sig * (1 + g * (1 - sig))
    ref_u = d * g * sig
    _check(y, g * sig * u, tol)
    with jt.no_grad():
        _check(silu_cuda._swiglu_forward_cuda(gate, up), g * sig * u, tol)
    _check(dg, ref_g, tol)
    _check(du, ref_u, tol)
    # The detached batched GEMM caller supplies a cotangent directly.
    dx, dv = silu_cuda._swiglu_backward_cuda(dy, gate.detach(), up.detach())
    _check(dx, ref_g, tol)
    _check(dv, ref_u, tol)


@pytest.mark.parametrize("broadcast", [False, True])
def test_last_axis_gather_and_duplicate_gradients(cuda, broadcast):
    rng = np.random.default_rng(42)
    data = rng.normal(size=(4, 17, 11)).astype("f")
    indices = rng.integers(0, 11, (1 if broadcast else 4, 17, 17), dtype=np.int32)
    x = jt.array(data).sync().start_grad()
    idx = jt.array(indices).sync()
    if broadcast:
        idx = idx.broadcast((4, 17, 17))
    y = jt.gather(x, -1, idx)
    assert y._producer_op() == "fast_gather"
    if not broadcast:
        raw, table, mode, shape = gather_cuda.lookup_pending_last_dim_gather(y)
        assert raw.var_ptr == x.var_ptr and table.var_ptr == idx.var_ptr
        assert mode == (0, 17, 0) and shape == tuple(indices.shape)
    dx = jt.grad(y.sum(), x)
    expected = np.zeros_like(data)
    np.add.at(expected, (np.arange(4)[:, None, None], np.arange(17)[None, :, None], indices), 1)
    _check(y, np.take_along_axis(data, indices, -1))
    _check(dx, expected)
    with jt.no_grad():
        pending = jt.gather(x + 0., 2, idx)
        assert pending._producer_op() == "fast_gather"
        _check(pending, np.take_along_axis(data, indices, -1))


def test_index_add_uses_scatter_with_duplicate_rows(cuda):
    x = jt.zeros((4, 64)).sync().start_grad()
    source = jt.ones((3, 64)).sync().start_grad()
    y = jt.index_add(x, 0, jt.array([2, 1, 2]), source, alpha=0.5)
    assert y._producer_op() == "fast_scatter"
    dx, ds = jt.grad(y.sum(), [x, source])
    _check(y, np.broadcast_to(np.array([0, .5, 1, 0])[:, None], (4, 64)))
    _check(dx, np.ones((4, 64)))
    _check(ds, np.full((3, 64), .5))


@pytest.mark.parametrize("name", ["math.expm1", "math.reciprocal", "nn.elu", "nn.celu"])
def test_registered_unary_uses_native_gradient(cuda, name):
    data = np.linspace(-2, 2, 64, dtype="f").reshape(4, 16)
    x = jt.array(data).sync().start_grad()
    y = try_dispatch(name, x)
    assert y._producer_op() == "fast_unary_ext"
    dx = jt.grad(y.sum(), x)
    if name == "math.reciprocal":
        _check(y, 1 / data)
        _check(dx, -1 / data**2)
    else:
        linear = (data > 0) & (name != "math.expm1")
        _check(y, np.where(linear, data, np.expm1(data)))
        _check(dx, np.where(linear, 1., np.exp(data)))


def test_single_round_and_weightless_rms_inference(cuda):
    data = np.random.default_rng(43).normal(size=(32, 128)).astype("f")
    x = jt.array(data).sync().stop_grad()
    w = jt.full((128,), 1.25).sync().stop_grad()
    normalized = data / np.sqrt(np.mean(data**2, axis=-1, keepdims=True) + 1e-6)
    with jt.no_grad():
        y = jt.nn.rms_norm(x, w, round_before_weight=False)
        z = try_dispatch("nn.rms_norm.weightless.inference", x, 1e-6)
        assert y.is_finished and z.is_finished
        _check(y, normalized * 1.25)
        _check(z, normalized)


def test_log_softmax_ignores_zero_mask_option_in_forward_and_backward(cuda):
    data = np.random.default_rng(44).normal(size=(13, 127)).astype("f")
    x = jt.array(data).sync().start_grad()
    y = softmax_cuda.softmax_v1(x, log=True, zero_all_neg_inf=True)
    assert y._producer_op() == "fast_softmax"
    dx = jt.grad(y.sum(), x)
    ex = np.exp(data.astype("d"))
    prob = ex / ex.sum(axis=1, keepdims=True)
    _check(y, np.log(prob))
    _check(dx, 1 - data.shape[1] * prob)
