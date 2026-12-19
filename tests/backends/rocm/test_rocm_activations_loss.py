"""ROCm softmax, cross-entropy loss rows, hard activations, pointwise vector, and where tests."""

import pytest
import jittor as jt

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


# ========================================================================
# test_rocm_softmax.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm
from jittor._runtime.dispatch import select_kernel



def reference(raw, axis=-1, log=False):
    values = raw.astype('float64')
    with np.errstate(invalid='ignore', divide='ignore'):
        shifted = values - values.max(axis, keepdims=True)
        normalizer = np.exp(shifted).sum(axis, keepdims=True)
        return shifted - np.log(normalizer) if log else np.exp(shifted) / normalizer


@pytest.mark.parametrize('shape', [(3, 1), (2, 33), (4, 128), (9, 197), (2, 257),
                                  (4, 2048), (2, 4096), (3, 4608), (2, 8192), (2, 3, 65)])
def test_inference_matches_wide_reference_and_preserves_input(shape):
    raw = np.random.RandomState(103).normal(size=shape).astype('float32') * 7
    raw[..., ::7] = -np.inf
    # A width-one row must contain a finite value for a finite reference.
    if shape[-1] == 1:
        raw.fill(2)
    with jt.no_grad():
        x = jt.array(raw)
        assert select_kernel('nn.softmax', x, dim=-1) is not None
        y = jt.nn.softmax(x, dim=-1)
        y.sync()
        assert y.location() == 'device' and str(y.dtype) == 'float32'
        assert not y.requires_grad
        np.testing.assert_allclose(y.numpy(), reference(raw), rtol=2e-5, atol=2e-6)
        np.testing.assert_array_equal(x.numpy(), raw)


def test_rocm_explicit_code_source_cache_gelu():
    # The inference provider passes backend='rocm' explicitly. Repeated
    # calls on the graph-compiled path must reuse the compiled handle while
    # matching the direct eager launcher and retaining input values.
    from jittor.backends.rocm.kernels.gelu import _inference_kernel

    raw = np.linspace(-3, 3, 129, dtype=np.float32)
    with jt.no_grad():
        x = jt.array(raw).cast('bfloat16')
        x.sync()
        provider = select_kernel('nn.gelu.inference', x, approximate='tanh')
        assert provider is not None
        direct = provider(x, approximate='tanh')
        direct.sync()
        with jt.flag_scope(keep_graph=1):
            a = provider(x, approximate='tanh')
            a.sync()
            before = _inference_kernel.cache_info()
            b = provider(x, approximate='tanh')
            b.sync()
            after = _inference_kernel.cache_info()
        assert after.hits > before.hits and after.misses == before.misses
        assert direct.location() == a.location() == b.location() == 'device'
        assert not direct.requires_grad and not b.requires_grad
        np.testing.assert_array_equal(a.float32().numpy(), b.float32().numpy())
        np.testing.assert_array_equal(direct.float32().numpy(), a.float32().numpy())


@pytest.mark.parametrize('width', [3, 4096, 4609])
def test_nonfinite_rows_and_extreme_values_follow_softmax_semantics(width):
    raw = np.zeros((5, width), dtype='float32')
    raw[0, -1] = np.inf
    raw[1, width // 2] = np.nan
    raw[2] = -np.inf
    raw[3, :2] = [10000, -10000]
    raw[4, ::3] = -np.inf
    with jt.no_grad():
        y = jt.nn.softmax(jt.array(raw), -1)
        y.sync()
        assert y.location() == 'device'
        np.testing.assert_allclose(y.numpy(), reference(raw), rtol=2e-5, atol=2e-6, equal_nan=True)


@pytest.mark.parametrize('width', [512, 1024, 4096, 4608])
@pytest.mark.parametrize('offset', [0, 1])
def test_fp32_wide_softmax_alignment_and_nonfinite(width, offset):
    raw = np.random.default_rng(681).normal(size=(257, width)).astype('float32') * 8
    raw[0, :] = -np.inf
    raw[1, 3] = np.nan
    raw[2, -1] = np.inf
    raw[3, ::4] = -np.inf
    raw[4, :2] = [0., -100.]
    storage = np.concatenate((np.zeros(offset, dtype='float32'), raw.ravel()))
    with jt.no_grad():
        base = jt.array(storage).sync()
        x = base[offset:].reshape(raw.shape)
        y = jt.nn.softmax(x, -1).sync()
        assert y.location() == 'device'
        np.testing.assert_allclose(y.numpy(), reference(raw), rtol=2e-5, atol=2e-6, equal_nan=True)
        np.testing.assert_array_equal(base.numpy(), storage)


def test_noncontiguous_input_is_read_without_mutating_its_base():
    raw = np.random.RandomState(104).normal(size=(3, 65, 2)).astype('float32')
    with jt.no_grad():
        base = jt.array(raw)
        y = jt.nn.softmax(base.transpose((0, 2, 1)), -1)
        y.sync()
        assert y.location() == 'device'
        np.testing.assert_allclose(y.numpy(), reference(raw.transpose(0, 2, 1)), rtol=2e-5, atol=2e-6)
        np.testing.assert_array_equal(base.numpy(), raw)


def test_training_preserves_nonuniform_gradient():
    raw = np.random.RandomState(105).normal(size=(3, 65)).astype('float32')
    seed = np.random.RandomState(106).normal(size=raw.shape).astype('float32')
    x = jt.array(raw)
    assert select_kernel('nn.softmax', x, dim=-1) is not None
    y = jt.nn.softmax(x, -1)
    dx = jt.grad((y * jt.array(seed)).sum(), x)
    expected = reference(raw)
    for actual, wanted in [(y, expected), (dx, expected * (seed - (seed * expected).sum(-1, keepdims=True)))]:
        actual.sync()
        assert actual.location() == 'device'
        np.testing.assert_allclose(actual.numpy(), wanted, rtol=3e-5, atol=3e-6)


def test_other_axes_and_log_softmax_retain_portable_values():
    raw = np.random.RandomState(107).normal(size=(4, 65)).astype('float32')
    with jt.no_grad():
        x = jt.array(raw)
        for dim, log in [(0, False), (-1, True)]:
            assert select_kernel('nn.softmax', x, dim=dim, log=log) is None
            y = jt.nn.softmax(x, dim=dim, log=log)
            y.sync()
            assert y.location() == 'device'
            np.testing.assert_allclose(y.numpy(), reference(raw, dim, log), rtol=2e-5, atol=2e-6)
        assert select_kernel('nn.softmax', x, dim=-1, zero_all_neg_inf=True) is not None
        assert select_kernel('nn.softmax', x.half(), dim=-1) is not None
        with jt.flag_scope(amp_reg=18):
            assert select_kernel('nn.softmax', x, dim=-1) is None


@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16'])
@pytest.mark.parametrize('rows,width', [(9, 1), (9, 197), (9, 257), (257, 1024),
                                       (257, 8192), (9, 8193), (9, 4609)])
def test_zero_all_neg_inf_and_gradient(dtype, rows, width):
    rng = np.random.default_rng(123)
    raw = rng.normal(size=(rows, width)).astype('float32')
    raw[0] = -np.inf
    raw[1, 0] = np.nan
    raw[2] = -np.inf
    raw[2, -1] = np.nan
    raw[3, -1] = np.inf
    if width > 1:
        raw[4, 1::2] = -np.inf
    x = jt.array(raw).cast(dtype).start_grad()
    seed = jt.array(rng.normal(size=raw.shape).astype('float32')).cast(dtype).stop_grad()
    provider = select_kernel('nn.softmax', x, zero_all_neg_inf=True, dim=-1)
    assert provider is not None
    y = provider(x, zero_all_neg_inf=True, dim=-1)
    dx = jt.grad((y * seed).sum(), x)
    expected = reference(x.float32().numpy())
    expected[0] = 0
    tol = 2e-5 if dtype == 'float32' else 0.009
    assert y.sync().location() == dx.sync().location() == 'device'
    np.testing.assert_allclose(y.float32().numpy(), expected, rtol=tol, atol=1e-6)
    # The backward uses the stored (rounded) probability, as in Torch.
    p, g = y.float32().numpy(), seed.float32().numpy()
    expected_dx = p * (g - (p * g).sum(-1, keepdims=True))
    np.testing.assert_allclose(dx.float32().numpy(), expected_dx, rtol=tol, atol=2e-6)
    np.testing.assert_array_equal(dx.float32().numpy()[0], 0)


def test_softmax_second_derivative():
    rng = np.random.default_rng(812)
    raw, g, h = [rng.normal(size=(3, 197)).astype('float32') for _ in range(3)]
    x = jt.array(raw)
    dy = jt.array(g)
    y = jt.nn.softmax(x, -1)
    dx = jt.grad((y * dy).sum(), x, retain_graph=True)
    hx, hg = jt.grad((dx * jt.array(h).stop_grad()).sum(), [x, dy])
    p = reference(raw)
    s, t = [(p * z).sum(-1, keepdims=True) for z in (g, h)]
    v = h * (g - s) - g * t
    for actual, expected in [(hx, p * (v - (p * v).sum(-1, keepdims=True))),
                             (hg, p * (h - t))]:
        assert actual.sync().location() == 'device'
        np.testing.assert_allclose(actual.numpy(), expected, atol=3e-6, rtol=3e-5)


@pytest.mark.parametrize('training', [False, True])
def test_zero_all_neg_inf_graph_replay(training):
    rng = np.random.default_rng(124)
    shape = (257, 1024)
    seed = rng.normal(size=shape).astype('float32')
    g = jt.array(seed).stop_grad().sync()
    with jt.flag_scope(no_grad=int(not training)):
        def run(x):
            provider = select_kernel('nn.softmax', x, zero_all_neg_inf=True, dim=-1)
            assert provider is not None
            y = provider(x, zero_all_neg_inf=True, dim=-1)
            return (y, jt.grad((y * g).sum(), x)) if training else (y,)

        cap = jt.capture_step(run, record=True)
        try:
            for i in range(6):
                raw = rng.normal(size=shape).astype('float32')
                raw[i] = -np.inf
                actual = cap(jt.array(raw))
                wanted = reference(raw)
                wanted[i] = 0
                expected = [wanted]
                if training:
                    expected.append(wanted * (seed - (seed * wanted).sum(-1, keepdims=True)))
                for y, ref in zip(actual, expected):
                    assert y.sync().location() == 'device'
                    np.testing.assert_allclose(y.numpy(), ref, rtol=2e-5, atol=1e-6)
            assert cap.refused is None
            assert cap.stats['graph'] > 0, cap.graph_refused
        finally:
            cap.invalidate()


def test_empty_leading_dimension():
    with jt.no_grad():
        y = jt.nn.softmax(jt.empty((0, 128)), -1)
        y.sync()
        assert tuple(y.shape) == (0, 128)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("rows,width", [(9, 197), (9, 4608), (257, 1024), (256, 2048), (256, 4096),
                                         (257, 4608), (256, 4609), (256, 8192)])
def test_low_precision_softmax_uses_fp32_accumulation(dtype, rows, width):
    raw = np.random.RandomState(182).normal(size=(rows, width)).astype("float32")
    raw[0, -1] = np.inf
    raw[1, width // 2] = np.nan
    raw[2] = -np.inf
    with jt.no_grad():
        x = jt.array(raw).cast(dtype)
        expected = reference(x.numpy(), -1, False)
        assert select_kernel("nn.softmax", x, dim=-1) is not None
        y = jt.nn.softmax(x, dim=-1)
        y.sync()
        assert y.location() == "device" and str(y.dtype) == dtype
        np.testing.assert_allclose(y.numpy(), expected, rtol=0.008, atol=1e-6)


@pytest.mark.parametrize('shape,dim', [((257, 17, 65), 1), ((17, 8193), 0),
                                      ((2, 129, 8, 128), -2), ((33, 4, 31, 129), 2)])
def test_short_interior_axis_inference(shape, dim):
    rng = np.random.RandomState(194)
    raw = rng.normal(size=shape).astype('float32') * 3
    axis = dim % raw.ndim
    rows = np.moveaxis(raw, axis, -1).copy()
    flat = rows.reshape(-1, rows.shape[-1])
    flat[0, :] = -np.inf
    flat[1, 0] = np.nan
    flat[2, 0] = np.inf
    flat[3, :2] = [10000., -10000.]
    flat[4, :2] = [-0., 0.]
    raw = np.moveaxis(rows, -1, axis).copy()
    with jt.no_grad():
        x = jt.array(raw)
        assert select_kernel('nn.softmax', x, dim=dim) is not None
        y = jt.nn.softmax(x, dim=dim)
        y.sync()
        assert y.location() == 'device' and jt.core.dispatch_context([y])[0] == 'rocm'
        assert not y.requires_grad
        np.testing.assert_allclose(y.numpy(), reference(raw, axis), atol=2e-6, rtol=2e-5, equal_nan=True)
        np.testing.assert_array_equal(x.numpy(), raw)


def test_short_interior_axis_declines_non_dense_and_training_inputs():
    shape = (257, 17, 65)
    raw = np.random.RandomState(195).normal(size=shape).astype('float32')
    seed = np.random.RandomState(196).normal(size=shape).astype('float32')
    x = jt.array(raw)
    assert select_kernel('nn.softmax', x, dim=1) is None
    y = jt.nn.softmax(x, dim=1)
    dx = jt.grad((y * jt.array(seed)).sum(), x)
    prob = reference(raw, 1)
    np.testing.assert_allclose(dx.numpy(), prob * (seed - (seed * prob).sum(1, keepdims=True)),
                               atol=4e-6, rtol=4e-5)
    with jt.no_grad():
        # Native transpose is allowed to materialize; a broadcast view
        # provides a genuine non-contiguous layout in the native frontend.
        base = jt.array(raw[:, :, :1].copy())
        view = base.broadcast(shape)
        assert not view._storage_is_contiguous()
        assert select_kernel('nn.softmax', view, dim=1) is None
        broadcast_ref = reference(np.broadcast_to(raw[:, :, :1], shape), 1)
        np.testing.assert_allclose(jt.nn.softmax(view, dim=1).numpy(), broadcast_ref,
                                   atol=2e-6, rtol=2e-5)
        for other, axis in [(jt.array(raw).half(), 1), (jt.array(raw).bfloat16(), 1),
                            (jt.array(raw)[:1], 1), (jt.ones((257, 17, 3)), 1),
                            (jt.ones((257, 33, 65)), 1)]:
            assert select_kernel('nn.softmax', other, dim=axis) is None
        larger = jt.array(np.zeros((258, 17, 65), dtype='float32'))
        offset = larger[1:]
        assert offset._storage_offset() != 0
        assert select_kernel('nn.softmax', offset, dim=1) is None
        with jt.flag_scope(amp_reg=18):
            assert select_kernel('nn.softmax', jt.array(raw), dim=1) is None


# ========================================================================
# test_rocm_loss_rows.py
# ========================================================================

import jittor as jt
import numpy as np
import pytest
from jittor._runtime.dispatch import override_kernel, select_kernel
from _helpers.rocm import native_rocm



def _host(value):
    assert value.sync().location() == 'device'
    return value.float32().numpy()


@pytest.mark.parametrize('dtype, width, rank, reduction, weighted, label_dtype', [
    ('float32', 8033, 2, 'mean', True, 'int64'),
    ('float16', 5201, 4, 'none', False, 'int32'),
    ('bfloat16', 4179, 3, 'sum', True, 'int64'),
    ('float32', 2053, 5, 'none', False, 'int32'),
])
def test_rocm_cross_entropy_values_and_derivatives(dtype, width, rank, reduction, weighted, label_dtype):
    rng = np.random.default_rng(1081 + rank)
    spatial = (2,) * (rank - 2)
    raw = rng.normal(size=(37, *spatial, width)).astype('float32') / 2
    raw += np.float32(1e6) if dtype == 'float32' else 0
    x = jt.array(raw).cast(dtype).start_grad()
    targets = rng.integers(0, width, size=raw.shape[:-1], dtype=label_dtype)
    targets.reshape(-1)[::7] = 11
    row_weight = np.ones(targets.shape)
    target = jt.array(targets).cast(label_dtype)
    flat = targets.reshape(-1)
    weights = None
    if weighted:
        classes = rng.uniform(-.2, 1., size=width).astype('float32')
        classes[flat[1]] = 0
        weights = jt.array(classes).stop_grad()
        row_weight = classes[targets].astype('float64')
    row_weight[targets == 11] = 0
    cast_values = _host(x).astype('float64').reshape(-1, width)
    shifted = cast_values - cast_values.max(axis=1, keepdims=True)
    exps = np.exp(shifted)
    denom = exps.sum(axis=1, keepdims=True)
    probability = exps / denom
    independent = (np.log(denom[:, 0]) - shifted[np.arange(len(flat)), flat]) * row_weight.reshape(-1)
    residual = probability.copy()
    residual[np.arange(len(flat)), flat] -= 1
    if reduction == 'none':
        seed = rng.normal(size=targets.shape).astype('float32')
        expected = independent.reshape(targets.shape)
        scale = seed.reshape(-1) * row_weight.reshape(-1)
    else:
        seed = np.float32(.25)
        normalizer = row_weight.sum() if reduction == 'mean' else 1
        expected = independent.sum() / normalizer
        scale = seed * row_weight.reshape(-1) / normalizer
    if rank > 2:
        axes = (0, rank - 1, *range(1, rank - 1))
        # Feed the common channels-first class axis through a real view.
        x_in = x.transpose(axes)
    else:
        x_in = x
    from jittor.backends.rocm.kernels.loss_rows import cross_entropy, supports_cross_entropy
    calls = []
    def track(*args):
        calls.append(args[0].shape)
        return cross_entropy(*args)
    with override_kernel('nn.cross_entropy.rows', 'rocm', track, supports=supports_cross_entropy):
        actual = jt.nn.cross_entropy_loss(x_in, target, weight=weights, ignore_index=11, reduction=reduction)
        gradient = jt.grad((actual * jt.array(seed)).sum(), x)
    assert calls == [(len(flat), width)]
    np.testing.assert_allclose(_host(actual), expected, rtol=3e-6, atol=3e-6)
    relative = {'float16': 5e-4, 'bfloat16': 4e-3, 'float32': 3e-6}[dtype]
    np.testing.assert_allclose(_host(gradient), (residual * scale[:, None]).reshape(raw.shape),
                               rtol=relative, atol=4e-7)


def test_rocm_cross_entropy_hessian_and_mixed_seed_derivative():
    rng = np.random.default_rng(167)
    x = rng.normal(size=(65, 1457)).astype('float32')
    y = rng.integers(0, x.shape[1], (x.shape[0],), dtype='int32')
    z = rng.normal(size=x.shape).astype('float32')
    u = rng.uniform(.5, 1.5, x.shape[0]).astype('float32')
    logits = jt.array(x).start_grad()
    seed = jt.array(u).start_grad()
    loss = jt.nn.cross_entropy_loss(logits, jt.array(y), reduction='none')
    dx = jt.grad((loss * seed).sum(), logits)
    ddx, du = jt.grad((dx * jt.array(z)).sum(), (logits, seed))
    stable = x.astype('float64') - x.max(axis=1, keepdims=True)
    p = np.exp(stable)
    p /= p.sum(axis=1, keepdims=True)
    moment = (p*z).sum(axis=1)
    np.testing.assert_allclose(_host(ddx), p*(z - moment[:,None])*u[:,None], rtol=4e-5, atol=3e-7)
    np.testing.assert_allclose(_host(du), moment - z[np.arange(len(y)),y], rtol=4e-5, atol=3e-7)


@pytest.mark.parametrize('reduction', ['none', 'sum', 'mean'])
@pytest.mark.parametrize('all_ignored', [False, True])
def test_rocm_cross_entropy_masks_ignored_nonfinite_rows(reduction, all_ignored):
    width = 4096
    raw = np.zeros((32, width), dtype='float32')
    raw[:3] = [[np.nan], [np.inf], [-np.inf]]
    labels = np.full(len(raw), 1, dtype='int64')
    labels[:3] = -100
    if all_ignored:
        labels.fill(-100)
    x = jt.array(raw).start_grad()
    target = jt.array(labels)
    assert select_kernel('nn.cross_entropy.rows', x, target, jt.ones((32,))) is not None
    loss = jt.nn.cross_entropy(x, target, ignore_index=-100, reduction=reduction)
    gradient = jt.grad(loss.sum(), x)
    active = labels != -100
    reference = np.where(active, np.log(width), 0.)
    if reduction == 'sum':
        reference = reference.sum()
    elif reduction == 'mean':
        reference = np.log(width) if active.any() else np.nan
    np.testing.assert_allclose(_host(loss), reference, rtol=2e-6, atol=0, equal_nan=True)
    expected = np.broadcast_to(active[:, None] / width, raw.shape).copy()
    expected[active, 1] -= 1
    if reduction == 'mean' and active.any():
        expected /= active.sum()
    np.testing.assert_allclose(_host(gradient), expected, rtol=2e-6, atol=0)


def test_rocm_cross_entropy_graph_replay_refreshes_logits_and_targets():
    rng = np.random.default_rng(653)
    shape = (32, 4096)
    x = jt.array(np.zeros(shape, dtype='float32')).start_grad().sync()
    label = jt.array(np.zeros(shape[0], dtype='int32')).sync()

    def forward_backward():
        y = jt.nn.cross_entropy(x, label, ignore_index=-100, reduction='mean')
        return y, jt.grad(y, x, retain_graph=True)

    jt.sync(forward_backward(), True)
    assert jt.core.graph_capture_begin()
    try:
        result = forward_backward()
        jt.sync(result, False, False)
    finally:
        graph = jt.core.graph_capture_end()
    assert graph, jt.core.graph_capture_refusal()
    try:
        for _ in range(2):
            logits = rng.normal(size=shape).astype('float32')
            targets = rng.integers(0, shape[1], shape[0], dtype='int32')
            targets[::3] = -100
            active = targets != -100
            x._copy_into(jt.array(logits))
            label._copy_into(jt.array(targets))
            jt.core.graph_launch(graph)
            shifted = logits[active].astype('float64') - logits[active].max(axis=1, keepdims=True)
            exps = np.exp(shifted)
            totals = exps.sum(axis=1, keepdims=True)
            idx = np.arange(active.sum())
            expected_loss = (np.log(totals[:, 0]) - shifted[idx, targets[active]]).mean()
            expected = np.zeros(shape, dtype='float64')
            expected[active] = exps / totals
            expected[np.flatnonzero(active), targets[active]] -= 1
            expected /= active.sum()
            np.testing.assert_allclose(_host(result[0]), expected_loss, rtol=2e-6)
            np.testing.assert_allclose(_host(result[1]), expected, rtol=3e-6, atol=3e-8)
    finally:
        jt.core.graph_release(graph)


@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16'])
def test_rocm_tiled_log_softmax_exceptional_values(dtype):
    rng = np.random.default_rng(141)
    data = rng.normal(size=(2, 15, 5021)).astype('float32')
    data[0, 0, :4096] = -np.inf
    data[0, 1] = -np.inf
    data[0, 2, 5] = np.inf
    data[1, 0, -5] = np.nan
    with jt.no_grad():
        x = jt.array(data).cast(dtype)
        assert select_kernel('nn.softmax', x, log=True, dim=-1) is not None
        out = jt.nn.log_softmax(x, dim=-1)
    rounded = _host(x).astype('float64')
    with np.errstate(invalid='ignore'):
        shifted = rounded - rounded.max(axis=-1, keepdims=True)
        reference = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    result = _host(out)
    np.testing.assert_array_equal(np.isnan(result), np.isnan(reference))
    np.testing.assert_array_equal(np.isneginf(result), np.isneginf(reference))
    valid = np.isfinite(reference)
    tolerance = {'float32': 3e-6, 'float16': 5e-4, 'bfloat16': 4e-3}[dtype]
    np.testing.assert_allclose(result[valid], reference[valid], rtol=tolerance, atol=1e-6)


# ========================================================================
# test_rocm_hard_activation.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm
from jittor._runtime.dispatch import select_kernel



@pytest.mark.parametrize('dtype', ['float16','bfloat16','float32'])
@pytest.mark.parametrize('name', ['hardswish','hardsigmoid'])
def test_hard_activation_opmath_and_extreme_values(dtype, name):
    raw = np.array([-np.inf,-65504.,-10.,-3.1,-3.,-2.9,-1.,-0.,0.,.25,1.,2.9,3.,3.1,65504.,np.inf,np.nan], 'float32')
    with jt.no_grad():
        x = jt.array(raw.reshape(1,-1)).cast(dtype).transpose(0,1)
        ref_input=x.float32().numpy()
        with np.errstate(invalid='ignore',over='ignore'):
            clipped=np.clip(ref_input+np.float32(3),0,6)
            wide=(ref_input*clipped if name=='hardswish' else clipped)*np.float32(1/6)
        expected=jt.array(wide).cast(dtype).float32().numpy()
        assert select_kernel('nn.'+name,x) is not None
        actual=getattr(jt.nn,name)(x);actual.sync()
        assert actual.location()=='device' and not actual.requires_grad and str(actual.dtype)==dtype
        np.testing.assert_allclose(actual.float32().numpy(), expected, rtol=1e-6,atol=0,equal_nan=True)
        if name=='hardswish' and dtype=='float16':
            # The narrow multiply used to overflow even though the mathematically
            # correct result and native Torch output are representable.
            assert actual[14,0].float32().item()==65504.


@pytest.mark.parametrize('name', ['hardswish','hardsigmoid'])
def test_hard_activation_preserves_gradient_route(name):
    raw=np.array([-4.,-2.,-1.,1.,2.,4.], 'float32')
    x=jt.array(raw).start_grad()
    assert select_kernel('nn.'+name,x) is None
    out=getattr(jt.nn,name)(x);g=jt.grad(out.sum(),x);g.sync()
    expected=np.where(raw < -3,0,np.where(raw>3,1,raw/3+.5)) if name=='hardswish' else np.where(abs(raw)<3,1/6,0)
    assert g.location()=='device'
    np.testing.assert_allclose(g.numpy(),expected,atol=1e-6,rtol=1e-6)
    with jt.no_grad(),jt.flag_scope(amp_reg=jt.amp_flags.prefer16):
        assert select_kernel('nn.'+name,x) is None


@pytest.mark.parametrize('dtype', ['float16','bfloat16','float32'])
def test_silu_inference_opmath_and_grad_boundary(dtype):
    raw=np.array([-np.inf,-100.,-10.,-3.,-1.,-0.,0.,.5,1.,3.,10.,65504.,np.inf,np.nan], 'float32')
    with jt.no_grad():
        x=jt.array(raw).cast(dtype)
        wide=x.float32().numpy()
        with np.errstate(invalid='ignore',over='ignore'):
            expected=jt.array(wide/(np.float32(1)+np.exp(-wide))).cast(dtype).float32().numpy()
        assert select_kernel('nn.silu.inference',x) is not None
        y=jt.nn.silu(x);y.sync()
        assert y.location()=='device' and not y.requires_grad and str(y.dtype)==dtype
        np.testing.assert_allclose(y.float32().numpy(),expected,atol=1e-6,rtol=1e-6,equal_nan=True)
    with jt.flag_scope(no_grad=0):
        x=jt.ones((4,),dtype=dtype).start_grad()
        assert select_kernel('nn.silu.inference',x) is None


# ========================================================================
# test_rocm_pointwise_vector.py
# ========================================================================

from unittest import mock

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm
from jittor.backends.rocm.kernels import convolution



def _round(values, dtype):
    return jt.array(values.astype('float32')).cast(dtype).float32().numpy()


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
@pytest.mark.parametrize('shape', [(1, 96, 24), (1, 24, 97), (1, 576, 144), (4, 64, 17)])
def test_pointwise_vector_default_rounding(dtype, shape):
    n, channels, oc = shape
    rng = np.random.default_rng(421)
    # Small dyadic values exercise exact accumulation with independent FP64
    # contraction, including channels/output counts not divisible by a wave.
    raw = rng.integers(-16, 17, (n, channels, 1, 1)).astype('float32') / 16
    weights = rng.integers(-16, 17, (oc, channels, 1, 1)).astype('float32') / 16
    biases = rng.integers(-16, 17, (oc,)).astype('float32') / 32
    want = _round(_round(raw.reshape(n, channels).astype('float64') @
                        weights.reshape(oc, channels).astype('float64').T, dtype) + biases, dtype)
    with jt.no_grad():
        x, w, b = (jt.array(v).cast(dtype).stop_grad() for v in (raw, weights, biases))
        with mock.patch.object(convolution, '_pointwise_vector', wraps=convolution._pointwise_vector) as called:
            out = jt.nn.conv2d(x, w, b)
            out.sync()
            assert out.location() == 'device' and str(out.dtype) == dtype and not out.requires_grad
            assert called.call_count == 1
        np.testing.assert_array_equal(out.float32().numpy(), want[..., None, None])


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
def test_pointwise_vector_guard(dtype):
    with jt.no_grad():
        x = jt.ones((1, 16, 1, 1), dtype=dtype)
        w = jt.ones((4, 16, 1, 1), dtype=dtype)
        b = jt.ones((4,), dtype=dtype)
        shape = convolution._pointwise_vector_shape
        assert shape(x,w,b,(1,1),(0,0),(1,1),1) == (1,4,1,1)
        assert shape(x,w,None,(1,1),(0,0),(1,1),1) is None
        assert shape(x,w,b,(2,1),(0,0),(1,1),1) is None
        assert shape(x,w,b,(1,1),(1,0),(1,1),1) is None
        assert shape(x,w,b.float32(),(1,1),(0,0),(1,1),1) is None
        assert shape(jt.ones((9,16,1,1), dtype=dtype),w,b,(1,1),(0,0),(1,1),1) is None
        with jt.flag_scope(amp_reg=jt.amp_flags.keep_reduce):
            assert shape(x,w,b,(1,1),(0,0),(1,1),1) is None
    with jt.enable_grad():
        x.start_grad(); w.start_grad(); b.start_grad()
        assert shape(x,w,b,(1,1),(0,0),(1,1),1) is None


# ========================================================================
# test_rocm_where.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm



@pytest.mark.parametrize('shape', [(0,), (0, 3), (7,), (512,), (1536,), (257, 19), (4, 3, 257)])
@pytest.mark.parametrize('dtype', ['int32', 'int64'])
def test_where_coordinates_are_stable(shape, dtype):
    raw = (np.arange(np.prod(shape)).reshape(shape) % 5) != 0
    expected = np.where(raw)
    actual = jt.where(jt.array(raw), dtype=dtype)
    assert len(actual) == len(expected)
    for value, reference in zip(actual, expected):
        value.sync(True)
        assert value.location() == 'device'
        assert str(value.dtype) == dtype
        np.testing.assert_array_equal(value.numpy(), reference.astype(dtype))


def test_where_noncontiguous_values():
    raw = np.arange(4 * 389).reshape(4, 389).astype('float32')
    raw[raw % 6 != 0] = 0
    mask = jt.array(raw).transpose(0, 1)
    for value, expected in zip(jt.where(mask), np.where(raw.T)):
        assert value.sync(True).location() == 'device'
        np.testing.assert_array_equal(value.numpy(), expected)


@pytest.mark.parametrize('kind,op,kwargs', [
    ('silu', 'nn.silu', {}),
    ('softplus', 'nn.softplus', dict(beta=1.25, threshold=2.5)),
    ('gelu', 'nn.gelu.training', dict(approximate='none')),
    ('gelu', 'nn.gelu.training', dict(approximate='tanh')),
])
@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16'])
def test_hip_dense_activation_vjp(kind, op, kwargs, dtype):
    from jittor._runtime.dispatch import override_kernel

    raw = np.linspace(-3., 3., 1031, dtype=np.float32)
    if kind == 'softplus':
        raw[:3] = [1.99, 2., 2.01]  # below, on, and above the strict threshold
    x = jt.array(raw).cast(dtype).start_grad()
    seed = jt.array(np.cos(raw)).cast(dtype).stop_grad()
    fn = getattr(jt.nn, kind)
    with jt.flag_scope(backend_fallback='error'):
        assert select_kernel(op, x, **kwargs) is not None
        y = fn(x, **kwargs)
        dy = jt.grad((y * seed).sum(), x, retain_graph=True)
        with override_kernel(op, 'rocm', None):
            ref = fn(x, **kwargs)
            dref = jt.grad((ref * seed).sum(), x)
        assert y.sync().location() == dy.sync().location() == 'device'
        for a, b in [(y, ref), (dy, dref)]:
            np.testing.assert_allclose(a.float32().numpy(), b.float32().numpy(),
                                       rtol=0.012, atol=0.001)


@pytest.mark.parametrize('width', [13, 16])
def test_hip_swiglu_packed_forward_and_backward(width):
    from jittor._runtime.dispatch import override_kernel

    x = jt.array(np.linspace(-2, 2, 6 * width, dtype=np.float32).reshape(3, -1)).start_grad()
    assert select_kernel('nn.silu_and_mul', x) is not None
    y = jt.nn.silu_and_mul(x)
    grad = jt.grad(y.sum(), x)
    with override_kernel('nn.silu_and_mul', 'rocm', None):
        ref = jt.nn.silu_and_mul(x)
        dref = jt.grad(ref.sum(), x)
    assert y.sync().location() == grad.sync().location() == 'device'
    np.testing.assert_allclose(y.numpy(), ref.numpy(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(grad.numpy(), dref.numpy(), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize('dtype,width,span', [('float32',32,16), ('bfloat16',24,16), ('float16',14,10)])
def test_hip_indexed_rope_gqa_partial_head(dtype, width, span):
    from jittor._runtime.dispatch import override_kernel

    rng = np.random.default_rng(391)
    with jt.no_grad(), jt.flag_scope(backend_fallback='error'):
        p = jt.array(np.array([3, -1, 0], dtype=np.int32))
        q, k, cache = [jt.array(rng.normal(size=s).astype('float32')).cast(dtype)
                       for s in ((3,2*width), (3,width), (5,span))]
        op = 'nn.rotary_embedding.inference'
        kw = dict(head_size=width, rotary_dim=span, is_neox_style=True)
        assert select_kernel(op, p, q, k, cache, **kw) is not None
        y = jt.nn.rotary_embedding(p, q, k, cache, width, True, span)
        with override_kernel(op, 'rocm', None):
            ref = jt.nn.rotary_embedding(p, q, k, cache, width, True, span)
        for a, b in zip(y, ref):
            assert a.sync().location() == 'device' and a.dtype == b.dtype
            np.testing.assert_allclose(a.float32().numpy(), b.float32().numpy(), rtol=1e-6, atol=2e-6)


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16', 'float32'])
def test_neox_rope_prepared_entry_live_shapes(dtype):
    from jittor.backends.rocm.kernels import rope

    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0, backend_fallback='error'):
        for batch, heads, length in ((1, 3, 1), (2, 4, 5), (1, 7, 3)):
            raw = (np.arange(batch * heads * length * 32) % 19 - 9).astype(np.float32)
            raw = raw.reshape(batch, heads, length, 32)
            x = jt.array(raw).cast(dtype).cuda()
            # Changing factor rank also changes CodeOp's compiled ABI.
            # Materialize the factors instead of a broadcast from scalar one.
            for shape in ((length, 32), (1, 1, length, 32)):
                c = jt.array(np.ones(shape, dtype=np.float32)).cast(dtype).cuda()
                s = jt.array(np.ones(shape, dtype=np.float32)).cast(dtype).cuda()
                out = rope.neox(x, c, s)
                assert out is not None and out.sync().location() == 'device'
                assert jt.core.dispatch_context([out])[0] == 'rocm'
                expected = raw + np.concatenate((-raw[..., 16:], raw[..., :16]), -1)
                np.testing.assert_array_equal(out.float32().numpy(), expected)


def test_hip_partial_rope_prefix_and_tail():
    from jittor._runtime.dispatch import override_kernel

    rng = np.random.default_rng(54)
    with jt.no_grad():
        args = [jt.array(rng.normal(size=s).astype('float32'))
                for s in ((2,3,5,24), (2,3,5,24), (3,16), (3,16))]
        op = 'nn.partial_rotary_embedding.inference'
        kw = dict(prefix_tokens=2, rotary_dim=16)
        assert select_kernel(op, *args, **kw) is not None
        a, b = jt.nn.partial_rotary_embedding_cuda(*args, **kw)
        for out, raw in zip((a,b), args):
            assert out.sync().location() == 'device'
            expected = raw.numpy().copy()
            part = expected[..., 2:, :16].copy()
            expected[..., 2:, :16] = part * args[2].numpy() + np.concatenate(
                (-part[..., 8:], part[..., :8]), axis=-1) * args[3].numpy()
            np.testing.assert_allclose(out.numpy(), expected, rtol=1e-6, atol=1e-6)


def test_rocm_wide_softmax_log_softmax_logsumexp_grads():
    from jittor.backends.rocm.kernels import loss_rows

    rng = np.random.default_rng(73)
    x_np = rng.normal(scale=0.5, size=(2, 3, 10240)).astype(np.float32)
    dy_np = rng.normal(scale=0.5, size=(2, 3, 10240)).astype(np.float32)
    v_np = rng.normal(scale=0.5, size=(2, 3, 10240)).astype(np.float32)
    dlse_np = rng.normal(scale=0.5, size=(2, 3)).astype(np.float32)

    # Wide softmax 1st + 2nd order grad
    x = jt.array(x_np).start_grad()
    y = loss_rows.wide_softmax(x)
    dx = jt.grad((y * jt.array(dy_np)).sum(), x)
    hvp = jt.grad((dx * jt.array(v_np)).sum(), x)
    jt.sync([y, dx, hvp], True)
    assert y.location() == dx.location() == hvp.location() == 'device'
    with jt.flag_scope(use_cuda=0):
        xc = jt.array(x_np).start_grad()
        yc = jt.nn.softmax(xc, dim=-1)
        dxc = jt.grad((yc * jt.array(dy_np)).sum(), xc)
        hvpc = jt.grad((dxc * jt.array(v_np)).sum(), xc)
        jt.sync([yc, dxc, hvpc], True)
    np.testing.assert_allclose(y.numpy(), yc.numpy(), rtol=1e-4, atol=5e-5)
    np.testing.assert_allclose(dx.numpy(), dxc.numpy(), rtol=1e-4, atol=5e-5)
    np.testing.assert_allclose(hvp.numpy(), hvpc.numpy(), rtol=1e-4, atol=1e-4)

    # Fused log_softmax 1st + 2nd order grad
    x = jt.array(x_np).start_grad()
    y = loss_rows.log_softmax(x, dim=-1, log=True)
    dx = jt.grad((y * jt.array(dy_np)).sum(), x)
    hvp = jt.grad((dx * jt.array(v_np)).sum(), x)
    jt.sync([y, dx, hvp], True)
    assert y.location() == dx.location() == hvp.location() == 'device'
    with jt.flag_scope(use_cuda=0):
        xc = jt.array(x_np).start_grad()
        yc = jt.nn.log_softmax(xc, dim=-1)
        dxc = jt.grad((yc * jt.array(dy_np)).sum(), xc)
        hvpc = jt.grad((dxc * jt.array(v_np)).sum(), xc)
        jt.sync([yc, dxc, hvpc], True)
    np.testing.assert_allclose(y.numpy(), yc.numpy(), rtol=1e-4, atol=5e-5)
    np.testing.assert_allclose(dx.numpy(), dxc.numpy(), rtol=1e-4, atol=5e-5)
    np.testing.assert_allclose(hvp.numpy(), hvpc.numpy(), rtol=1e-4, atol=1e-4)

    # Fused logsumexp 1st + 2nd order grad + inf/nan edge cases
    x = jt.array(x_np).start_grad()
    lse = loss_rows.logsumexp(x, dim=-1, keepdim=False)
    dlse_t = jt.array(dlse_np).start_grad()
    dx = jt.grad((lse * dlse_t).sum(), x)
    hvp_x, hvp_dy = jt.grad((dx * jt.array(v_np)).sum(), [x, dlse_t])
    jt.sync([lse, dx, hvp_x, hvp_dy], True)
    assert lse.location() == dx.location() == hvp_x.location() == 'device'
    assert tuple(hvp_dy.shape) == (2, 3)
    with jt.flag_scope(use_cuda=0):
        xc = jt.array(x_np).start_grad()
        m = xc.max(dim=-1, keepdims=True)
        lsec = (m + jt.log(jt.exp(xc - m).sum(dim=-1, keepdims=True))).squeeze(-1)
        dlsec = jt.array(dlse_np).start_grad()
        dxc = jt.grad((lsec * dlsec).sum(), xc)
        hvpx_c, hvpdy_c = jt.grad((dxc * jt.array(v_np)).sum(), [xc, dlsec])
        jt.sync([lsec, dxc, hvpx_c, hvpdy_c], True)
    np.testing.assert_allclose(lse.numpy(), lsec.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(dx.numpy(), dxc.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(hvp_x.numpy(), hvpx_c.numpy(), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(hvp_dy.numpy(), hvpdy_c.numpy(), rtol=1e-4, atol=1e-4)

    # Edge cases: +inf row gives +inf; all-NaN and all--inf rows give NaN gradients
    edge = np.zeros((3, 10240), dtype=np.float32)
    edge[0, 0] = np.inf
    edge[1, :] = np.nan
    edge[2, :] = -np.inf
    xe = jt.array(edge).start_grad()
    le = loss_rows.logsumexp(xe, dim=-1, keepdim=False)
    dxe = jt.grad(le.sum(), xe)
    jt.sync([le, dxe], True)
    le_np = le.numpy()
    dxe_np = dxe.numpy()
    assert np.isposinf(le_np[0]) and np.isnan(le_np[1]) and np.isneginf(le_np[2])
    assert np.isnan(dxe_np[0, 0]) and np.all(dxe_np[0, 1:] == 0.0)
    assert np.all(np.isnan(dxe_np[1]))
    assert np.all(np.isnan(dxe_np[2]))

    # Admitted [64, 1024] shape with all--inf row (P0-04 regression)
    edge64 = np.zeros((64, 1024), dtype=np.float32)
    edge64[0, :] = -np.inf
    xe64 = jt.array(edge64).start_grad()
    assert loss_rows.supports_logsumexp(xe64, dim=-1)
    le64 = loss_rows.logsumexp(xe64, dim=-1, keepdim=False)
    dxe64 = jt.grad(le64.sum(), xe64)
    jt.sync([le64, dxe64], True)
    assert np.isneginf(le64.numpy()[0])
    assert np.all(np.isnan(dxe64.numpy()[0]))
