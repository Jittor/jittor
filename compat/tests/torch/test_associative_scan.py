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
    assert torch._higher_order_ops.associative_scan is associative_scan
    out_dtype_module = importlib.import_module('torch._higher_order_ops.out_dtype')
    assert callable(torch._higher_order_ops.out_dtype)
    assert out_dtype_module.out_dtype is torch._higher_order_ops.out_dtype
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


def _require_nvidia_cuda():
    import jittor as jt
    from _helpers import capability

    capability.require_accelerator("cuda")
    if getattr(jt.compiler, "has_rocm", False) or getattr(jt.compiler, "has_corex", False):
        pytest.skip("requires NVIDIA CUDA")


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda":
        _require_nvidia_cuda()
    return request.param


def _graph_ops():
    import jittor as jt
    return [
        node.split(",", 1)[1].split("->", 1)[0]
        for node in jt.dump_all_graphs().nodes_info
        if node.startswith("Op(")
    ]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.int64])
@pytest.mark.parametrize("length", [2, 3, 6, 17, 65])
@pytest.mark.parametrize("reverse", [False, True])
def test_nvidia_cuda_batched_pointwise_affine_matches_generic(dtype, length, reverse):
    _require_nvidia_cuda()
    from jittor._runtime.fallback import forbid_backend_fallbacks
    from jittor.compat.torch.installers.numerical.scan_batching import can_batch

    a = torch.tensor((np.arange(2 * length) % 2).reshape(length, 2), dtype=dtype, device="cuda").T
    b = torch.tensor((np.arange(2 * length) % 5).reshape(length, 2), dtype=dtype, device="cuda").T
    xs = (a, b)
    assert can_batch(_affine, xs, torch, xs)
    with forbid_backend_fallbacks():
        expected = associative_scan(_affine, xs, -1, reverse, "generic")
        actual = associative_scan(_affine, xs, -1, reverse, "pointwise")
    for actual_leaf, expected_leaf in zip(actual, expected):
        _check_exact(actual_leaf, expected_leaf)


@pytest.mark.parametrize("reverse", [False, True])
def test_nvidia_cuda_batched_pointwise_affine_derivatives_and_nonfinite(reverse):
    _require_nvidia_cuda()
    from jittor._runtime.fallback import forbid_backend_fallbacks

    def derivatives(mode):
        a = torch.tensor([0.5, 1, 0.75, 1, 0.25], device="cuda", requires_grad=True)
        b = torch.tensor([1., 0, 1, 2, 3], device="cuda", requires_grad=True)
        xs = (a, b)
        out_a, out_b = associative_scan(_affine, xs, 0, reverse, mode)
        grad = torch.autograd.grad((out_a + out_b).sum(), xs, create_graph=True)
        hvp = torch.autograd.grad((grad[0] + grad[1]).sum(), xs)
        return grad + hvp

    with forbid_backend_fallbacks():
        for actual, expected in zip(derivatives("pointwise"), derivatives("generic")):
            _check_exact(actual, expected)
        x = torch.tensor([0., -0., float("inf"), float("-inf"), float("nan")], device="cuda")
        y = torch.tensor([1., -1., 0., float("inf"), -0.], device="cuda")
        for actual, expected in zip(
            associative_scan(_affine, (x, y), 0, reverse, "pointwise"),
            associative_scan(_affine, (x, y), 0, reverse, "generic"),
        ):
            _check_exact(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int32, torch.int64])
@pytest.mark.parametrize("length", [0, 1, 2, 3, 31, 32, 33, 63, 64, 65, 2048, 2049, 4097])
@pytest.mark.parametrize("reverse", [False, True])
def test_native_additive_scan_lengths_and_dtypes(device, dtype, length, reverse):
    import jittor as jt
    from jittor._runtime.fallback import forbid_backend_fallbacks

    rng = np.random.default_rng(77 + length)
    if dtype in (torch.int32, torch.int64):
        arr = rng.integers(-100, 101, size=(2, length), dtype=np.int32 if dtype == torch.int32 else np.int64)
        expected = np.flip(np.cumsum(np.flip(arr, axis=-1), axis=-1), axis=-1) if reverse else np.cumsum(arr, axis=-1)
    else:
        arr = (rng.integers(-16, 17, size=(2, length)) / 4.0).astype(
            np.float64 if dtype == torch.float64 else np.float32
        )
        expected = np.flip(np.cumsum(np.flip(arr, axis=-1), axis=-1), axis=-1) if reverse else np.cumsum(arr, axis=-1)
    x = torch.tensor(arr, dtype=dtype, device=device)
    with jt.flag_scope(auto_flush_ops=0), forbid_backend_fallbacks():
        jt.sync_all()
        before = _graph_ops().count("scan")
        out = associative_scan(operator.add, x, -1, reverse=reverse, combine_mode="pointwise")
        after = _graph_ops().count("scan")
        if length >= 2:
            assert after == before + 1
        out.sync()
        assert out.device.type == device
    np.testing.assert_allclose(out.detach().cpu().numpy(), expected, rtol=1e-5, atol=1e-5)


def test_native_additive_scan_callbacks_axes_views_overflow_and_guards(monkeypatch, device):
    import jittor as jt
    from jittor._runtime.fallback import forbid_backend_fallbacks

    # Recognized additive callbacks: operator.add, torch.add, lambda a,b: a+b, lambda a,b: b+a
    x = torch.arange(24, dtype=torch.float32, device=device).reshape(2, 3, 4)
    for fn in (operator.add, torch.add, lambda a, b: a + b, lambda a, b: b + a):
        for dim in (0, 1, -1):
            for rev in (False, True):
                with jt.flag_scope(auto_flush_ops=0), forbid_backend_fallbacks():
                    jt.sync_all()
                    before = _graph_ops().count("scan")
                    got = associative_scan(fn, x, dim, reverse=rev, combine_mode="pointwise")
                    assert _graph_ops().count("scan") == before + 1
                    got.sync()
                ref = _fold(operator.add, x, dim, rev)
                torch.testing.assert_close(got, ref)

    # Non-contiguous transposed view and zero-sized outer dimension
    xt = x.transpose(0, 2)
    with forbid_backend_fallbacks():
        torch.testing.assert_close(
            associative_scan(operator.add, xt, 1, reverse=True),
            _fold(operator.add, xt, 1, True),
        )
        xe = torch.empty((0, 5), dtype=torch.float32, device=device)
        ye = associative_scan(operator.add, xe, 1)
        assert tuple(ye.shape) == (0, 5)

    # Signed modular overflow on int32/int64
    for dtype, np_dt in ((torch.int32, np.int32), (torch.int64, np.int64)):
        lim = np.iinfo(np_dt)
        arr = np.array([lim.max, 2, 3, lim.min, -1, 7], dtype=np_dt)
        got = associative_scan(operator.add, torch.tensor(arr, dtype=dtype, device=device), 0)
        np.testing.assert_array_equal(got.detach().cpu().numpy(), np.cumsum(arr, dtype=np_dt))

    # NaN / Inf / signed-zero / cancellation behavior
    nonfin = torch.tensor([1.0, float("inf"), 2.0, float("nan"), 3.0], device=device)
    got_nf = associative_scan(operator.add, nonfin, 0)
    ref_nf = _fold(operator.add, nonfin, 0, False)
    np.testing.assert_allclose(got_nf.detach().cpu().numpy(), ref_nf.detach().cpu().numpy(), equal_nan=True)

    # Float16/bfloat16 stay on batched_prefixes (exact narrow element-dtype rounding)
    for half_dt, big in ((torch.float16, 2048.0), (torch.bfloat16, 256.0)):
        xh = torch.tensor([big, 1.0, -big], dtype=half_dt, device=device)
        with jt.flag_scope(auto_flush_ops=0), forbid_backend_fallbacks():
            jt.sync_all()
            before = _graph_ops().count("scan")
            yh = associative_scan(operator.add, xh, 0, combine_mode="pointwise")
            assert _graph_ops().count("scan") == before
        yh_ref = associative_scan(operator.add, xh, 0, combine_mode="generic")
        _check_exact(yh, yh_ref)

    # Non-additive callbacks MUST NOT lower to ScanOp
    for bad_fn in (lambda a, b: a + a, lambda a, b: a + b + b, lambda a, b: a - b):
        with jt.flag_scope(auto_flush_ops=0):
            jt.sync_all()
            before = _graph_ops().count("scan")
            got = associative_scan(bad_fn, x, -1, combine_mode="pointwise")
            assert _graph_ops().count("scan") == before
        torch.testing.assert_close(got, associative_scan(bad_fn, x, -1, combine_mode="generic"))

    # Single-leaf tuple with operator.add must NOT bypass pytree validation
    with pytest.raises(ValueError, match="same pytree"):
        associative_scan(operator.add, (x,), -1, combine_mode="pointwise")

    # Monkeypatched torch.add must NOT lower to ScanOp
    orig_add = torch.add
    seen = []

    def patched_add(a, b):
        seen.append(tuple(a.shape))
        return orig_add(a, b) + 1.0

    with monkeypatch.context() as patch:
        patch.setattr(torch, "add", patched_add)
        with jt.flag_scope(auto_flush_ops=0):
            jt.sync_all()
            before = _graph_ops().count("scan")
            out = associative_scan(torch.add, torch.tensor([1., 2., 3., 4.], device=device), 0)
            assert _graph_ops().count("scan") == before
        assert seen == [()] * 4
        # Pointwise must match generic under patched torch.add
        seen.clear()
        expected = associative_scan(
            torch.add, torch.tensor([1., 2., 3., 4.], device=device), 0, combine_mode="generic"
        )
        _check_exact(out, expected)


@pytest.mark.parametrize("reverse", [False, True])
def test_native_additive_scan_nonlinear_higher_order_autograd(device, reverse):
    from jittor._runtime.fallback import forbid_backend_fallbacks

    raw = np.array([[1.0, -2.0, 0.5, 3.0, -1.5], [2.0, 0.25, -1.0, 4.0, 0.5]], dtype=np.float32)

    def run(mode):
        x = torch.tensor(raw, device=device).transpose(0, 1).detach().requires_grad_(True)
        y = associative_scan(operator.add, x, 0, reverse=reverse, combine_mode=mode)
        loss = y.square().sum()
        first, = torch.autograd.grad(loss, x, create_graph=True)
        second, = torch.autograd.grad(first.sum(), x)
        return y, first, second

    with forbid_backend_fallbacks():
        actual = run("pointwise")
        expected = run("generic")
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("length", [2, 32, 33, 2049])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("strided", [False, True])
def test_native_additive_scan_preserves_signed_zero(device, length, reverse, strided):
    from jittor._runtime.fallback import forbid_backend_fallbacks

    # Both [-0.0, 1.0, ...] (first element -0.0) and all-[-0.0] (full prefix -0.0)
    arr_first = np.ones((2, length) if not strided else (length, 4), dtype=np.float32)
    arr_all_neg = np.full_like(arr_first, -0.0)
    dim = 0 if strided else -1
    if not strided:
        if reverse:
            arr_first[:, -1] = -0.0
        else:
            arr_first[:, 0] = -0.0
    else:
        if reverse:
            arr_first[-1, :] = -0.0
        else:
            arr_first[0, :] = -0.0

    with forbid_backend_fallbacks():
        for arr in (arr_first, arr_all_neg):
            x = torch.tensor(arr, dtype=torch.float32, device=device)
            got = associative_scan(operator.add, x, dim, reverse=reverse, combine_mode="pointwise")
            got_np = got.detach().cpu().numpy()
            if arr is arr_all_neg:
                np.testing.assert_array_equal(got_np, 0.0)
                assert np.signbit(got_np).all(), f"lost -0.0 signbit at len={length}, rev={reverse}, strided={strided}"
            else:
                first_slice = got_np[-1, :] if (strided and reverse) else (
                    got_np[0, :] if strided else (got_np[:, -1] if reverse else got_np[:, 0])
                )
                np.testing.assert_array_equal(first_slice, 0.0)
                assert np.signbit(first_slice).all(), f"lost first -0.0 signbit at len={length}, rev={reverse}, strided={strided}"


def test_generic_mode_never_lowers_recognized_addition(device):
    import jittor as jt

    x = torch.arange(16, dtype=torch.float32, device=device).reshape(2, 8)
    for fn in (operator.add, torch.add, lambda a, b: a + b):
        with jt.flag_scope(auto_flush_ops=0):
            jt.sync_all()
            before = _graph_ops().count("scan")
            out = associative_scan(fn, x, -1, combine_mode="generic")
            assert _graph_ops().count("scan") == before
            out.sync()
        torch.testing.assert_close(out, _fold(operator.add, x, -1, False))
