"""ROCm lazy Linear-activation match, fallback, and replay contracts."""

from functools import partial

import jittor as jt
import numpy as np
import pytest

from _helpers.rocm import native_rocm
from jittor._runtime.backend_libraries import get_library_ops
from jittor._runtime.dispatch import register_kernel, unregister_kernel

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


_ACTS = {
    'relu': (jt.nn.relu, jt.nn.ReLU),
    'gelu': (partial(jt.nn.gelu, approximate='tanh'), partial(jt.nn.GELU, approximate='tanh')),
    'silu': (jt.nn.silu, jt.nn.SiLU),
}


@pytest.fixture(autouse=True)
def on_rocm(native_rocm):
    if not hasattr(get_library_ops('hipblas'), 'hipblas_linear_epilogue'):
        pytest.skip('hipBLASLt not installed')


def _operands(dtype, shape):
    rows, n, k = shape
    rng = np.random.default_rng(928)
    # Binary fractions are exactly representable in all three inputs, with
    # outputs spanning both signs and the nonlinear part of the activations.
    a, w, b = [rng.integers(-17, 18, s).astype('float32') / div for s, div in
               [((rows, k), 64), ((n, k), 32), ((n,), 32)]]
    return tuple(jt.array(v).cast(dtype).sync() for v in (a, w, b)), (a, w, b)


def _activate(x, act):
    if act == 'relu':
        return np.maximum(x, 0)
    if act == 'gelu':
        return .5 * x * (1 + np.tanh(.7978845608028654 * (x + .044715 * x ** 3)))
    return x / (1 + np.exp(-x))


def _check(y, expected, dtype):
    assert y.sync().location() == 'device'
    assert str(y.dtype) == dtype
    tol = {'float32': 4e-6, 'float16': 1e-3, 'bfloat16': 8e-3}[dtype]
    np.testing.assert_allclose(y.float32().numpy(), expected, atol=tol, rtol=tol)


@pytest.mark.parametrize('dtype', ('float32', 'float16', 'bfloat16'))
@pytest.mark.parametrize('act', _ACTS)
@pytest.mark.parametrize('biased', (False, True))
@pytest.mark.parametrize('shape', [(2048, 128, 128), (1027, 133, 127), (17, 7, 5)])
def test_linear_activations(dtype, act, biased, shape):
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0, float32_matmul_precision='highest'):
        (x, weight, bias), (a, w, b) = _operands(dtype, shape)
        linear = jt.nn.Linear(shape[-1], shape[-2], bias=biased)
        linear.weight = weight
        if biased:
            linear.bias = bias
        func, module = _ACTS[act]
        expected = _activate(a.astype('float64') @ w.T + (b if biased else 0), act)
        for activation in (module(), func, func):
            result = activation(linear(x))
            _check(result, expected, dtype)


@pytest.mark.parametrize('act', _ACTS)
def test_retained_output_and_both_consumer_orders(act):
    func, _ = _ACTS[act]
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0):
        (x, w, bias), (a, weight, b) = _operands('float32', (2048, 128, 128))
        ref = a @ weight.T + b
        for first in (False, True):
            y = jt.nn.linear(x, w, bias)
            if first:
                result = func(y) + y
            else:
                consumed = y * 2
                result = func(y) + consumed
            _check(result, _activate(ref, act) + (ref if first else 2 * ref), 'float32')
            _check(y, ref, 'float32')


def test_planner_replaces_only_unobserved_linear():
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0, float32_matmul_precision='highest'):
        (x, w, b), _ = _operands('float16', (2048, 128, 128))
        linear = jt.nn.Linear(128, 128)
        linear.weight, linear.bias = w, b
        with jt.log_capture_scope(log_vprefix='hipblas_linear_bias_op=10') as logs:
            jt.nn.ReLU()(linear(x)).sync()
        assert any('ROCm linear activation epilogue' in line['msg'] for line in logs)
        with jt.log_capture_scope(log_vprefix='hipblas_linear_bias_op=10') as logs:
            y = linear(x)
            z = jt.nn.ReLU()(y) + y
            z.sync()
        assert not any('ROCm linear activation epilogue' in line['msg'] for line in logs)


@pytest.mark.parametrize('dtype', ('float16', 'bfloat16'))
@pytest.mark.parametrize('act', _ACTS)
@pytest.mark.parametrize('biased', (False, True))
def test_row_gemv_activation_rounding_and_retained_product(dtype, act, biased):
    func, _ = _ACTS[act]
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0, backend_fallback='error'):
        (x, w, b), (a, weight, bias) = _operands(dtype, (1, 513, 4096))
        expected = a @ weight.T + (bias if biased else 0)
        # Explicitly narrow the product before activation, as the standalone
        # Linear followed by activation does.
        rounded = jt.array(expected).cast(dtype).float32().numpy()
        def linear():
            return jt.nn.linear(x, w, b if biased else None)
        with jt.log_capture_scope(log_vprefix='hipblas_linear_bias_op=10') as logs:
            result = func(linear())
            _check(result, _activate(rounded, act), dtype)
        assert any('ROCm linear activation epilogue' in line['msg'] for line in logs)
        retained = linear()
        separate = func(retained)
        _check(separate, _activate(rounded, act), dtype)
        np.testing.assert_array_equal(retained.float32().numpy(), rounded)
        np.testing.assert_array_equal(result.float32().numpy(), separate.float32().numpy())


@pytest.mark.parametrize('dtype', ('float16', 'bfloat16'))
def test_row_gemv_activation_graph_replay(dtype):
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0, backend_fallback='error'):
        (_, w, _), (a, weight, bias) = _operands(dtype, (1, 513, 4096))
        runner = jt.capture_step(lambda x, w, b: jt.nn.silu(jt.nn.linear(x, w, b)), record=True)
        try:
            for i in range(6):
                data, shift = a - i / 64, bias + i / 32
                rounded = jt.array(data @ weight.T + shift).cast(dtype).float32().numpy()
                y = runner(jt.array(data).cast(dtype), w, jt.array(shift).cast(dtype))
                _check(y, _activate(rounded, 'silu'), dtype)
            assert runner.refused is None and runner.stats['graph'] > 0, runner._graph_refused
        finally:
            runner.invalidate()


def test_strict_fp32_keeps_small_residual_bits():
    rows, n, k = 8192, 64, 64
    a = np.zeros((rows, k), 'float32')
    w = np.zeros((n, k), 'float32')
    a[:, :2] = (1, -1)
    w[:, :2] = (1 + 2 ** -15, 1)
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0, float32_matmul_precision='highest'):
        x, weight, bias = jt.array(a), jt.array(w), jt.zeros(n)
        for _ in range(3):
            result = jt.nn.relu(jt.nn.linear(x, weight, bias))
            assert result.sync().location() == 'device'
            np.testing.assert_array_equal(result.numpy(), np.full((rows, n), 2 ** -15, 'float32'))


def test_training_and_exact_gelu_remain_unfused():
    (x, w, b), (a, weight, bias) = _operands('float32', (512, 176, 199))
    x.start_grad()
    w.start_grad()
    b.start_grad()
    z = jt.nn.relu(jt.nn.linear(x, w, b))
    assert z._producer_op() != 'hipblas_linear_bias'
    dx, dw, db = jt.grad(z.sum(), [x, w, b])
    mask = (a @ weight.T + bias > 0).astype('float32')
    _check(dx, mask @ weight, 'float32')
    _check(dw, mask.T @ a, 'float32')
    _check(db, mask.sum(0), 'float32')
    with jt.no_grad():
        exact = jt.nn.gelu(jt.nn.linear(x, w, b), approximate='none')
        assert exact._producer_op() != 'hipblas_linear_bias'


def test_matmul_and_activation_overrides():
    with jt.no_grad():
        (x, w, b), _ = _operands('float32', (512, 176, 199))
        used = []

        def replace(a, weight, trans_a=False, trans_b=False):
            used.append((trans_a, trans_b))
            return jt.full((a.shape[0], weight.shape[0]), 2., dtype=a.dtype)

        register_kernel('matmul', 'rocm', replace, priority=500)
        try:
            _check(jt.nn.relu(jt.nn.linear(x, w)), np.full((512, 176), 2.), 'float32')
            assert used == [(False, True)]
        finally:
            unregister_kernel('matmul', 'rocm', replace)

        def activation(y, inplace=False):
            return jt.full(y.shape, 3., dtype=y.dtype)

        register_kernel('nn.relu', 'rocm', activation, priority=500)
        try:
            _check(jt.nn.ReLU()(jt.nn.linear(x, w, b)), np.full((512, 176), 3.), 'float32')
        finally:
            unregister_kernel('nn.relu', 'rocm', activation)


@pytest.mark.parametrize('act', _ACTS)
def test_hip_graph_replay_uses_live_bias_and_inputs(act):
    func, _ = _ACTS[act]

    def forward(x, w, b):
        return func(jt.nn.linear(x, w, b))

    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0, float32_matmul_precision='highest'):
        (x, weight, bias), (a, w, b) = _operands('float32', (2048, 128, 128))
        for _ in range(3):
            forward(x, weight, bias).sync()
        runner = jt.capture_step(forward, record=True)
        try:
            for i in range(6):
                data, offset = a - i / 64, b + i / 32
                y = runner(jt.array(data), weight, jt.array(offset))
                _check(y, _activate(data @ w.T + offset, act), 'float32')
            assert runner.refused is None and runner.stats['graph'] > 0, runner._graph_refused
        finally:
            runner.invalidate()
