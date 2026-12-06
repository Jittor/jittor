"""Exercise the public associative-scan module and tensor contracts."""

import importlib
import operator
import os
from dataclasses import dataclass

import numpy as np
import pytest
import torch

from torch._higher_order_ops.associative_scan import associative_scan
from torch.utils import _pytree


def _fold(fn, xs, dim, reverse):
    values = list(xs.unbind(dim))
    if reverse:
        values.reverse()
    prefixes = values[:1]
    for value in values[1:]:
        prefixes.append(fn(prefixes[-1], value))
    if reverse:
        prefixes.reverse()
    return torch.stack(prefixes, dim)


def test_scan_registered_module_and_callable():
    name = 'torch._higher_order_ops.associative_scan'
    assert importlib.util.find_spec(name) is not None
    module = importlib.import_module(name)
    assert module.associative_scan is associative_scan
    assert torch._higher_order_ops.associative_scan is module
    assert hasattr(torch._higher_order_ops.out_dtype, 'out_dtype')
    assert associative_scan.__torch_fidelity__ == 'approximate'


@pytest.mark.parametrize('mode', ['generic', 'pointwise'])
@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('length', [2, 5, 8])
def test_scan_nested_pytree_with_strided_axis(mode, reverse, length):
    rows = torch.arange(2 * length, dtype=torch.int64).reshape(length, 2).T
    x = {'a': rows, 'tail': [rows + 1, (torch.arange(length).reshape(1, length),)]}

    def affine(left, right):
        a, b = left['a'], left['tail'][0]
        c, d = right['a'], right['tail'][0]
        return {'a': a * c, 'tail': [c * b + d, (left['tail'][1][0] + right['tail'][1][0],)]}

    # Use an augmented 2x2 matrix product as an independent affine oracle.
    ones = torch.ones_like(rows)
    zeros = torch.zeros_like(rows)
    matrix = torch.stack((torch.stack((rows, rows + 1), -1), torch.stack((zeros, ones), -1)), -2)
    matrix_prefix = _fold(lambda left, right: right @ left, matrix, 1, reverse)
    got = associative_scan(affine, x, -1, reverse=reverse, combine_mode=mode)
    torch.testing.assert_close(got['a'], matrix_prefix[..., 0, 0])
    torch.testing.assert_close(got['tail'][0], matrix_prefix[..., 0, 1])
    tail = torch.arange(length).reshape(1, length)
    torch.testing.assert_close(got['tail'][1][0], _fold(operator.add, tail, 1, reverse))


def test_generic_scan_custom_pytree_and_ranks():
    @dataclass
    class State:
        value: torch.Tensor
        matrix: torch.Tensor

    _pytree.register_pytree_node(State, lambda s: ([s.value, s.matrix], None), lambda leaves, _: State(*leaves))
    xs = State(torch.arange(6, dtype=torch.float32), torch.arange(24, dtype=torch.float32).reshape(6, 2, 2) / 16)

    def combine(a, b):
        assert a.value.ndim == b.value.ndim == 0
        assert a.matrix.ndim == b.matrix.ndim == 2
        return State(a.value + b.value, a.matrix @ b.matrix)

    result = associative_scan(combine, xs, 0, combine_mode='generic')
    assert isinstance(result, State)
    torch.testing.assert_close(result.value, xs.value.cumsum(0))
    torch.testing.assert_close(result.matrix, _fold(torch.matmul, xs.matrix, 0, False))


@pytest.mark.parametrize('mode', ['generic', 'pointwise'])
@pytest.mark.parametrize('reverse', [False, True])
def test_scan_gradients(mode, reverse):
    x = torch.arange(1, 6, dtype=torch.float32).requires_grad_()
    value = associative_scan(operator.mul, x, 0, reverse=reverse, combine_mode=mode)
    first, = torch.autograd.grad(value.sum(), x, create_graph=True)
    second, = torch.autograd.grad(first.sum(), x)

    reference_x = x.detach().clone().requires_grad_()
    reference = _fold(operator.mul, reference_x, 0, reverse)
    expected_first, = torch.autograd.grad(reference.sum(), reference_x, create_graph=True)
    expected_second, = torch.autograd.grad(expected_first.sum(), reference_x)
    for actual, expected in zip((value, first, second), (reference, expected_first, expected_second)):
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize('length', [0, 1])
def test_empty_and_singleton_scan(length):
    xs = {'x': torch.zeros(2, length)}

    def unexpected(*args):
        pytest.fail('combine_fn should never run for an empty or singleton scan axis')

    result = associative_scan(unexpected, xs, -1, reverse=True)
    torch.testing.assert_close(result['x'], xs['x'])


def test_scan_validates_inputs_and_pointwise_metadata():
    x = torch.ones(4, 2)
    with pytest.raises(ValueError, match='same size'):
        associative_scan(operator.add, [x, torch.ones(2, 2)], 0)
    with pytest.raises(ValueError, match='dimension'):
        associative_scan(operator.add, x, -3)
    with pytest.raises(ValueError, match='dense tensors'):
        associative_scan(operator.add, {'x': 2}, 0)
    with pytest.raises(ValueError, match='same pytree'):
        associative_scan(lambda a, b: [a[0] + b[0]], (x,), 0)
    with pytest.raises(ValueError, match='dtype in pointwise'):
        associative_scan(lambda a, b: a.double() + b.double(), x, 0)
    with pytest.raises(ValueError, match='combine_mode'):
        associative_scan(operator.add, x, 0, combine_mode='invalid')


_SCAN_DEVICES = ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    os.environ.get('JITTOR_TEST_ROCM_ASSOCIATIVE_SCAN') != '1',
    reason='dedicated ROCm scan lane required'))]


def _affine(left, right):
    left_a, left_b = left
    right_a, right_b = right
    return left_a * right_a, right_a * left_b + right_b


def _check_exact(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.device == expected.device
    if actual.dtype == torch.bfloat16:
        actual, expected = actual.float(), expected.float()
    a, b = actual.detach().cpu().numpy(), expected.detach().cpu().numpy()
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(np.signbit(a[a == 0]), np.signbit(b[b == 0]))


@pytest.mark.parametrize('device', _SCAN_DEVICES)
@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16, torch.int64])
@pytest.mark.parametrize('length', [2, 3, 6, 17])
@pytest.mark.parametrize('reverse', [False, True])
def test_pointwise_batches_match_scalar_fold(device, dtype, length, reverse):
    from jittor.compat.torch.installers.numerical.scan_batching import can_batch

    a = torch.tensor((np.arange(2 * length) % 2).reshape(length, 2), dtype=dtype, device=device).T
    b = torch.tensor((np.arange(2 * length) % 5).reshape(length, 2), dtype=dtype, device=device).T
    xs = (a, b)
    assert can_batch(_affine, xs, torch, xs)
    expected = associative_scan(_affine, xs, -1, reverse, 'generic')
    actual = associative_scan(_affine, xs, -1, reverse, 'pointwise')
    for actual_leaf, expected_leaf in zip(actual, expected):
        _check_exact(actual_leaf, expected_leaf)


@pytest.mark.parametrize('device', _SCAN_DEVICES)
@pytest.mark.parametrize('reverse', [False, True])
def test_batched_pointwise_affine_derivatives_and_nonfinite(device, reverse):
    from jittor.compat.torch.installers.numerical.scan_batching import can_batch

    def derivatives(mode):
        a = torch.tensor([0.5, 1, 0.75, 1, 0.25], device=device, requires_grad=True)
        b = torch.tensor([1., 0, 1, 2, 3], device=device, requires_grad=True)
        xs = (a, b)
        assert can_batch(_affine, xs, torch, xs)
        out_a, out_b = associative_scan(_affine, xs, 0, reverse, mode)
        grad = torch.autograd.grad((out_a + out_b).sum(), xs, create_graph=True)
        hvp = torch.autograd.grad((grad[0] + grad[1]).sum(), xs)
        return grad + hvp

    for actual, expected in zip(derivatives('pointwise'), derivatives('generic')):
        _check_exact(actual, expected)
    x = torch.tensor([0., -0., float('inf'), float('-inf'), float('nan')], device=device)
    y = torch.tensor([1., -1., 0., float('inf'), -0.], device=device)
    for actual, expected in zip(associative_scan(_affine, (x, y), 0, reverse, 'pointwise'),
                                associative_scan(_affine, (x, y), 0, reverse, 'generic')):
        _check_exact(actual, expected)


def test_scan_fallback_preserves_callback_shapes_and_calls():
    from jittor.compat.torch.installers.numerical.scan_batching import can_batch

    counts = []

    def observed(x, y):
        counts.append(tuple(x.shape))
        return x + y if x.ndim == 0 else x * y

    def unpacks_tensor(a, b):
        x, y = a
        u, v = b
        return x + u, y + v

    x = torch.tensor([1., 2., 3., 4., 5.])
    assert not can_batch(observed, x, torch, [x])
    assert not can_batch(unpacks_tensor, x, torch, [x])
    result = associative_scan(observed, x, 0, combine_mode='pointwise')
    pointwise_counts = counts[:]
    counts.clear()
    expected = associative_scan(observed, x, 0, combine_mode='generic')
    assert pointwise_counts == counts == [()] * 5
    _check_exact(result, expected)

    a = torch.ones(5, 2, 2)
    b = torch.ones(5, 1, 2)

    def mixed_shapes(left, right):
        left_a, left_b = left
        right_a, right_b = right
        return left_a + right_a, left_b + right_b

    assert not can_batch(mixed_shapes, (a, b), torch, (a, b))
    for actual, expected in zip(associative_scan(mixed_shapes, (a, b), 0),
                                associative_scan(mixed_shapes, (a, b), 0, combine_mode='generic')):
        _check_exact(actual, expected)


@pytest.mark.parametrize('device', _SCAN_DEVICES)
@pytest.mark.parametrize('name', ['__add__', '__radd__', '__sub__', '__rsub__', '__mul__', '__rmul__'])
def test_scan_rechecks_live_tensor_arithmetic(monkeypatch, device, name):
    import jittor as jt
    from jittor.compat.torch.context import get_install_context
    from jittor.compat.torch.installers.numerical.scan_batching import uses_bound_arithmetic

    implementation = importlib.import_module('jittor.compat.torch.installers.numerical.associative_scan')
    ctx = get_install_context(jt)
    assert uses_bound_arithmetic(ctx)
    batched = implementation.batched_prefixes
    batches = []
    calls = []
    original = getattr(torch.Tensor, name)

    def count_batches(*args):
        batches.append(True)
        return batched(*args)

    def override(self, other):
        calls.append(tuple(self.shape))
        result = original(self, other)
        return result if self.ndim == 0 else operator.add(result, 1)

    if 'mul' in name:
        combine = operator.mul
    elif 'sub' in name:
        combine = lambda left, right: left - right
    else:
        combine = operator.add
    x = torch.tensor([1., 2., 3., 4., 5.], device=device)
    with monkeypatch.context() as patch:
        patch.setattr(implementation, 'batched_prefixes', count_batches)
        patch.setattr(torch.Tensor, name, override)
        assert not uses_bound_arithmetic(ctx)
        actual = associative_scan(combine, x, 0, combine_mode='pointwise')
        pointwise_calls = calls[:]
        calls.clear()
        expected = associative_scan(combine, x, 0, combine_mode='generic')
        assert batches == [] and pointwise_calls == calls
        if name in ('__add__', '__sub__', '__mul__'):
            assert pointwise_calls == [()] * 5
        _check_exact(actual, expected)
    assert uses_bound_arithmetic(ctx)



def _right_associative_affine(left, right):
    a, b = left
    c, d = right
    return a * c, a * d + b


def test_scan_affine_signature_checks_operand_order():
    from jittor.compat.torch.installers.numerical.scan_batching import is_affine_composition

    def affine(left, right):
        a, b = left
        c, d = right
        return a * c, c * b + d

    assert is_affine_composition(affine)
    assert not is_affine_composition(_right_associative_affine)


@pytest.mark.skipif(os.environ.get('JITTOR_TEST_ROCM_ASSOCIATIVE_SCAN') != '1',
                    reason='dedicated ROCm scan lane required')
@pytest.mark.parametrize('shape,dim', [((3, 5), 0), ((2, 17, 3), 1), ((1, 3, 31, 5), -2), ((2, 65), 1), ((128,), 0)])
def test_hip_affine_scan_matches_grouping(monkeypatch, shape, dim):
    import jittor as jt
    from jittor._runtime.fallback import forbid_backend_fallbacks
    from jittor.backends.rocm.kernels import affine_scan as provider

    assert jt.compiler.has_rocm
    invoke = provider.affine_scan
    lowered = []

    def observed(*args):
        result = invoke(*args)
        lowered.append(result is not None)
        return result

    monkeypatch.setattr(provider, 'affine_scan', observed)
    rng = np.random.default_rng(2026)
    scale = rng.normal(0.75, 0.5, shape).astype('float32')
    bias = rng.normal(0, 1, shape).astype('float32')
    count = min(scale.size, 7)
    scale.flat[:count] = [0.0, -0.0, np.inf, -np.inf, np.nan, 1e-30, -1e-30][:count]
    bias.flat[:count] = [-0.0, 0.0, -np.inf, np.inf, 0.0, 1e20, -1e20][:count]
    pair = tuple(torch.tensor(x, device='cuda', dtype=torch.float32) for x in (scale, bias))
    with torch.no_grad(), forbid_backend_fallbacks():
        out = associative_scan(_affine, pair, dim, combine_mode='pointwise')
        expected = associative_scan(_affine, pair, dim, combine_mode='generic')
        assert lowered == [True]
        for a, b in zip(out, expected):
            _check_exact(a, b)
        associative_scan(_right_associative_affine, pair, dim)
        associative_scan(_affine, pair, dim, reverse=True)
        assert lowered == [True]
        associative_scan(_affine, tuple(x.half() for x in pair), dim)
        assert lowered == [True, False]
    with torch.enable_grad(), forbid_backend_fallbacks():
        pair = tuple(x.detach().requires_grad_(True) for x in pair)
        values = associative_scan(_affine, pair, dim)
        assert lowered == [True, False, False]
        assert all(x.requires_grad for x in values)
