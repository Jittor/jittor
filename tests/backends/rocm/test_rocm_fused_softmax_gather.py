"""Checked gather and producer-fused row softmax on a real HIP device."""
import numpy as np
import pytest
import jittor as jt
from _helpers.child_process import run_child_script
from _helpers.rocm import native_rocm

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


@pytest.mark.parametrize('axis,dtype,index_dtype,layout', [
    (-1, 'float32', 'int64', 'aligned'),
    (-1, 'float16', 'int32', 'offset'),
    (1, 'bfloat16', 'int64', 'strided'),
])
def test_axis_gather_values_and_gradient(axis, dtype, index_dtype, layout):
    rng = np.random.default_rng(72)
    raw = rng.integers(-16, 17, (7, 13, 55, 257)).astype(np.float32)
    axis %= raw.ndim
    shape = (7, 11, 53, 192 if layout == 'aligned' else 191)
    ids = rng.integers(-raw.shape[axis], raw.shape[axis], shape, dtype=index_dtype)
    if layout == 'offset':
        index = jt.array(np.pad(ids, ((0, 0), (0, 0), (0, 0), (1, 0))), dtype=index_dtype)[..., 1:]
        x = jt.array(raw, dtype=dtype)
    elif layout == 'strided':
        index = jt.array(ids.transpose(1, 0, 2, 3).copy(), dtype=index_dtype).permute(1, 0, 2, 3)
        x = jt.array(raw.transpose(1, 0, 2, 3).copy(), dtype=dtype).permute(1, 0, 2, 3)
    else:
        x, index = jt.array(raw, dtype=dtype), jt.array(ids, dtype=index_dtype)
    coords = list(np.ogrid[tuple(slice(n) for n in shape)])
    coords[axis] = ids
    out = jt.gather(x, axis, index)
    assert out.sync(True).location() == 'device'
    np.testing.assert_array_equal(out.numpy(), raw[tuple(coords)])
    # Integer adjoints within exact narrow representability, including repeated IDs.
    weight = (np.arange(ids.size).reshape(shape) % 3 - 1).astype(np.float32)
    expected = np.zeros_like(raw)
    np.add.at(expected, tuple(coords), weight)
    dx = jt.grad((out.float32() * jt.array(weight)).sum(), x)
    assert dx.sync(True).location() == 'device'
    np.testing.assert_array_equal(dx.numpy(), expected)


@pytest.mark.parametrize('fused', [False, True])
def test_axis_gather_traps_on_bad_index(fused):
    # A bounds fault can invalidate the HIP queue. Isolate the context, and
    # check even indices that only feed a masked-out score.
    result = run_child_script(f'''
import numpy as np
import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.backends.rocm.kernels.fused_softmax_rocm import _plan
with jt.no_grad(), forbid_backend_fallbacks():
    shape = (5, 65, 256)
    x = jt.array(np.ones(shape, dtype=np.float32)).sync(True)
    raw = np.zeros(shape, dtype=np.int64)
    raw[-1, -1, -1] = -257
    ids = jt.array(raw, dtype='int64').sync(True)
    assert x.location() == ids.location() == 'device'
    y = jt.gather(x, -1, ids)
    if {fused!r}:
        mask = jt.array(np.ones((1, 1, 256), dtype=bool))
        scores = jt.masked_fill(y + x, mask, -15.)
        assert _plan(scores, False)[1]
        y = jt.nn.softmax(scores, dim=-1)
    print('GATHER READY', flush=True)
    y.sync(True)
    y.numpy()
    print('GATHER RETURNED', flush=True)
''', text=True, timeout=300, crash_isolated=True, name='rocm_axis_gather_bounds')
    output = (result.stdout or '') + (result.stderr or '')
    assert 'GATHER READY' in output and 'GATHER RETURNED' not in output, output
    assert result.returncode != 0 and any(word in output.lower() for word in (
        'out of bounds', 'hsa_status_error_exception', 'kernel vmfault', 'trap')), output


def _numpy_softmax(x):
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def test_axis_gather_broadcast_inner_vector_copy():
    rng = np.random.default_rng(51)
    shape = (4, 71, 256)
    raw = rng.integers(-32, 33, shape).astype(np.float32)
    ids = rng.integers(-71, 71, (4, 97, 1), dtype=np.int32)
    with jt.no_grad():
        x = jt.array(raw, dtype='bfloat16')
        index = jt.array(ids, dtype='int32').broadcast((4, 97, 256))
        y = jt.gather(x, 1, index)
        assert y.sync(True).location() == 'device'
        np.testing.assert_array_equal(y.numpy(), np.take_along_axis(raw, ids, axis=1))


def test_axis_gather_replay_broadcast_indices():
    rng = np.random.default_rng(38)
    data = rng.standard_normal((7, 93, 274)).astype(np.float32)
    ids = rng.integers(-270, 269, (1, 93, 260), dtype=np.int64)
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0):
        step = jt.capture_step(lambda x, i: jt.gather(x, -1, i.broadcast((7, 93, 260))), record=True)
        try:
            for shift in range(6):
                x, index = data + shift, ids + shift
                out = step(jt.array(x).sync(), jt.array(index, dtype='int64').sync())
                assert out.sync(True).location() == 'device'
                np.testing.assert_array_equal(out.numpy(), np.take_along_axis(x, index, axis=-1))
            assert step.stats['graph'] > 0, step._graph_refused
        finally:
            step.invalidate()


@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16'])
def test_masked_scaled_bias_values_and_gradient(dtype):
    from jittor.backends.rocm.kernels.fused_softmax_rocm import _plan
    from jittor.backends.rocm.kernels.softmax import softmax as unfused_softmax

    rng = np.random.default_rng(12)
    big = (3, 5, 41, 137)
    a, u, v = [jt.array(rng.standard_normal(s).astype(np.float32), dtype=dtype)
               for s in (big, (1, 5, 137, 41), (3, 1, 1, 137))]
    mask = jt.array(rng.random((3, 1, 41, 137)) < .2)
    dy = jt.array(rng.standard_normal(big).astype(np.float32), dtype=dtype)
    with jt.flag_scope(amp_reg=0):
        z = jt.masked_fill(a * .75 + (u.transpose(-1, -2) + v), mask, -20.)
        assert _plan(z, False) is not None
        actual = jt.nn.softmax(z, dim=-1)
        ref = unfused_softmax(z, dim=-1)
        assert actual.sync(True).location() == 'device'
        tol = {'float32': 1e-6, 'float16': 2e-4, 'bfloat16': 2e-3}[dtype]
        np.testing.assert_allclose(actual.numpy(), ref.numpy(), atol=tol, rtol=tol)
        dx = jt.grad((actual * dy).sum(), (a, u, v), retain_graph=True)
        expected = jt.grad((ref * dy).sum(), (a, u, v))
        for got, want in zip(dx, expected):
            assert got.sync(True).location() == 'device'
            np.testing.assert_allclose(got.numpy(), want.numpy(), atol=tol, rtol=tol)


def test_fused_softmax_masked_rows():
    from jittor.backends.rocm.kernels.fused_softmax_rocm import softmax

    shape = (553, 127)
    raw = np.zeros(shape, dtype=np.float32)
    raw[1, 2] = np.nan
    mask = np.zeros(shape, dtype=bool)
    mask[0] = True
    mask[2, ::2] = True
    with jt.no_grad():
        x, m = jt.array(raw), jt.array(mask)
        y = softmax(jt.masked_fill(x * 2., m, -float('inf')), zero_all_neg_inf=True)
        assert y.sync(True).location() == 'device'
        result = y.numpy()
        np.testing.assert_array_equal(result[0], 0.)
        assert np.isnan(result[1]).all()
        np.testing.assert_allclose(result[2], (~mask[2]).astype('float32') / 63, rtol=1e-6)
        np.testing.assert_allclose(result[3:], 1. / 127, rtol=1e-6)


@pytest.mark.parametrize('n', [119, 263])
def test_indexed_bias_softmax_graph_replay(n):
    from jittor.backends.rocm.kernels.fused_softmax_rocm import _plan

    rng = np.random.default_rng(29)
    groups, width = 5, n + 74
    data = tuple(rng.standard_normal(s).astype(np.float32)
                 for s in ((groups, n, n), (groups, n, width), (groups, n, width)))
    index = rng.integers(-width, width - 5, (1, n, n), dtype=np.int64)
    mask = rng.random((1, 1, n, n)) < .15

    def forward(x, a, b, i, m):
        ids = i.broadcast(x.shape)
        p = jt.gather(a, -1, ids)
        q = jt.gather(b, -1, ids).transpose(-1, -2)
        z = (x + (p * .5 + q / 2)).reshape((1, groups, n, n))
        z = jt.masked_fill(z, m, -30.)
        plan = _plan(z, False)
        assert plan is not None and plan[1], 'expected a pending checked gather in the row kernel'
        assert ('__shared__ float staged' in plan[2]) == (n >= 256)
        return jt.nn.softmax(z, dim=-1)

    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0):
        step = jt.capture_step(forward, record=True)
        try:
            for shift in range(6):
                x, a, b = (t + shift for t in data)
                ids = index + shift
                p = np.take_along_axis(a, ids, axis=-1)
                q = np.take_along_axis(b, ids, axis=-1).swapaxes(-1, -2)
                ref = _numpy_softmax(np.where(mask, -30., (x + (p * .5 + q / 2))[None]))
                out = step(*(jt.array(t).sync() for t in (x, a, b)),
                           jt.array(ids, dtype='int64').sync(), jt.array(mask).sync())
                assert out.sync(True).location() == 'device'
                np.testing.assert_allclose(out.numpy(), ref, atol=3e-7, rtol=3e-6)
            assert step.stats['graph'] > 0, step._graph_refused
        finally:
            step.invalidate()
