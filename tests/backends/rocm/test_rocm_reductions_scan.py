"""ROCm dense/short-row/tall-column/wide-suffix/spatial reductions and prefix scan tests."""

import pytest
import jittor as jt

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


# ========================================================================
# test_rocm_dense_reduction.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm
from jittor._runtime.dispatch import override_kernel, select_kernel
from jittor.backends.rocm.kernels import reduction



@pytest.mark.parametrize('axes,keep', [(None, False), ((0,1,2), True), ((2,), False),
                                      ((1,), True), ((0,1), False)])
@pytest.mark.parametrize('mean', [False, True])
def test_materialized_reductions_match_full_fp64_oracle(axes, keep, mean):
    raw = np.random.default_rng(317).normal(size=(8,1024,1024)).astype('float32')
    with jt.no_grad():
        x = jt.array(raw).sync()
        wanted = (np.mean if mean else np.sum)(raw.astype('float64'), axis=axes, keepdims=keep)
        if axes is None:
            assert select_kernel('nn.full_reduce', x, divisor=x.numel() if mean else None)
            out = getattr(x, 'mean' if mean else 'sum')()
        else:
            assert select_kernel('nn.axis_reduce', x, axes, mean=mean, keepdim=keep)
            out = getattr(jt, 'mean' if mean else 'sum')(x, dims=axes, keepdims=keep)
        out.sync()
        assert out.location() == 'device' and str(out.dtype) == 'float32'
        assert tuple(out.shape) == wanted.shape and not out.requires_grad
        np.testing.assert_allclose(out.numpy(), wanted, rtol=2e-5,
                                   atol=2e-7 if mean else 8e-3)
        np.testing.assert_array_equal(x.numpy(),raw)


@pytest.mark.parametrize('length,inner', [
    (2, 17), (3, 16), (48, 16), (64, 16), (64, 32),
    (65, 16), (64, 17), (127, 16), (128, 17),
])
def test_affine_prefix_tree_aligned_rows(length, inner):
    from jittor.backends.rocm.kernels.affine_scan import affine_scan
    rng = np.random.default_rng(151)
    shape = (257, length, inner)
    a = rng.uniform(.8, 1.1, shape).astype('float32')
    b = rng.normal(size=shape).astype('float32')
    a[0, 0, 0] = np.nan
    b[0, 1, 1] = np.inf
    expected_a, expected_b = a.copy(), b.copy()
    half = 1
    with np.errstate(invalid='ignore'):
        while 2*half <= length:
            dst = np.arange(2*half-1, length, 2*half)
            src = dst-half
            expected_b[:, dst] = expected_a[:, dst]*expected_b[:, src] + expected_b[:, dst]
            expected_a[:, dst] = expected_a[:, src]*expected_a[:, dst]
            half *= 2
        while half:
            dst = np.arange(3*half-1, length, 2*half)
            src = dst-half
            expected_b[:, dst] = expected_a[:, dst]*expected_b[:, src] + expected_b[:, dst]
            expected_a[:, dst] = expected_a[:, src]*expected_a[:, dst]
            half //= 2
    with jt.no_grad():
        outputs = affine_scan(jt.array(a).sync(), jt.array(b).sync(), 1)
        for out, expected in zip(outputs, (expected_a, expected_b)):
            assert out.sync().location() == 'device'
            np.testing.assert_array_equal(out.numpy(), expected)


@pytest.mark.parametrize('dim,shape', [(1, (273, 48, 16)), (2, (3, 171, 33))])
def test_affine_scan_graph_reads_current_coefficients(dim, shape):
    from jittor.backends.rocm.kernels.affine_scan import affine_scan

    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0, backend_fallback='error'):
        step = jt.capture_step(lambda a, b: affine_scan(a, b, dim), record=True)
        try:
            # Affine maps with unit slope sum exactly on these dyadic inputs.
            a = np.ones(shape, dtype=np.float32)
            ramp = (np.arange(np.prod(shape), dtype=np.float32).reshape(shape) % 17) / 8
            for i in range(7):
                b = ramp + i / 4
                slope, offset = step(jt.array(a), jt.array(b))
                assert slope.sync().location() == offset.sync().location() == 'device'
                np.testing.assert_array_equal(slope.numpy(), a)
                np.testing.assert_array_equal(offset.numpy(), b.cumsum(axis=dim))
            assert step.refused is None and step.stats['graph'] > 0, step._graph_refused
        finally:
            step.invalidate()


@pytest.mark.parametrize('shape,dim,strided', [
    ((2, 129, 64, 16), 2, False),
    ((2, 48, 192, 32), 1, True),
])
def test_affine_scan_pending_broadcast_coefficients(shape, dim, strided):
    from jittor.backends.rocm.kernels.affine_scan import affine_scan, _fused_scan
    from jittor.backends.rocm.kernels.triton_causal import _device_arch

    if _device_arch(jt.current_device()) != 'gfx928':
        pytest.skip('gfx928 compact coefficient path')
    rng = np.random.default_rng(417)
    lhs_shape = list(shape)
    lhs_shape[dim] = 1
    rhs_shape = list(shape)
    rhs_shape[-1] = 1
    a = rng.uniform(-.2, .1, lhs_shape).astype('float32')
    b = rng.uniform(.1, .9, rhs_shape).astype('float32')
    c = rng.normal(size=lhs_shape).astype('float32')
    a.flat[0] = np.nan
    c.flat[1] = np.inf

    def inputs(raw):
        if strided:
            return jt.array(raw.swapaxes(0, -1).copy()).sync()._storage_permute(
                (3, 1, 2, 0))
        return jt.array(raw).sync()

    def coefficients(x, y, z):
        return jt.exp(x * y), (y * z) * y

    with jt.no_grad(), jt.flag_scope(keep_graph=1):
        x, y, z = map(inputs, (a, b, c))
        scale, bias = coefficients(x, y, z)
        fused = _fused_scan(scale, bias, dim)
        assert fused is not None
        scale.sync(); bias.sync()
        expected = affine_scan(scale, bias, dim)
        for out, ref in zip(fused, expected):
            assert out.sync().location() == 'device'
            np.testing.assert_array_equal(out.numpy(), ref.numpy())

    # Use finite inputs for repeated graph replay and change all coefficients.
    a.flat[0] = -.15
    c.flat[1] = .25
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0, backend_fallback='error'):
        def forward(x, y, z):
            return affine_scan(*coefficients(x, y, z), dim)

        step = jt.capture_step(forward, record=True)
        try:
            for i in range(7):
                x, y, z = map(inputs, (a + i/128, b + i/64, c - i/16))
                got = step(x, y, z)
                scale, bias = coefficients(x, y, z)
                scale.sync(); bias.sync()
                expected = affine_scan(scale, bias, dim)
                for out, ref in zip(got, expected):
                    assert out.sync().location() == 'device'
                    np.testing.assert_array_equal(out.numpy(), ref.numpy())
            assert step.refused is None and step.stats['graph'] > 0, step._graph_refused
        finally:
            step.invalidate()


def test_nonfinite_rows_and_mean_prescaling_near_fp32_max():
    raw = np.ones((4096,1024), dtype='float32')
    raw[0,-1] = np.inf
    raw[1,-1] = -np.inf
    raw[2,:2] = [np.inf,-np.inf]
    raw[3,1] = np.nan
    raw[4] = np.finfo('float32').max
    raw[5] = -np.finfo('float32').max
    with jt.no_grad():
        x = jt.array(raw).sync()
        y = x.mean(-1).sync()
        y2 = x.sum(-1).sync()
        assert y.location() == y2.location() == 'device'
        with np.errstate(over='ignore', invalid='ignore'):
            wide = raw.astype('float64')
            expected = wide.mean(-1).astype('float32')
            expected_sum = wide.sum(-1).astype('float32')
        np.testing.assert_allclose(y.numpy(),expected,rtol=2e-6,equal_nan=True)
        np.testing.assert_allclose(y2.numpy(),expected_sum,rtol=2e-6,equal_nan=True)
        near = jt.full((4096,2048), np.finfo('float32').max, dtype='float32').sync()
        assert np.isfinite(float(near.mean().numpy()))
        np.testing.assert_allclose(float(near.mean().numpy()), np.finfo('float32').max, rtol=2e-6)


@pytest.mark.parametrize('axes,keep,mean',[((2,),False,False),((1,),True,True),(None,False,True)])
def test_reduction_gradient_uses_incoming_nonuniform_values(axes,keep,mean):
    shape=(8,1024,1024)
    x=jt.ones(shape).sync()
    if axes is None:
        out=x.mean()
        wanted=np.full(shape,3/int(np.prod(shape)),dtype='float32')
        result=jt.grad(out*3,x)
    else:
        out=(x.mean if mean else x.sum)(dims=axes,keepdims=keep)
        seed=np.random.default_rng(71).normal(size=tuple(out.shape)).astype('float32')
        kept=seed if keep else np.expand_dims(seed,axis=axes)
        wanted=np.broadcast_to(kept,shape) / (shape[axes[0]] if mean else 1)
        result=jt.grad((out*jt.array(seed)).sum(),x)
    assert result.sync().location()=='device'
    np.testing.assert_allclose(result.numpy(),wanted,rtol=2e-6,atol=1e-7)


@pytest.mark.parametrize('shape,strided,keep', [((3, 1031, 701), False, False),
                                                ((3, 1031, 701), True, True),
                                                ((2063, 1152), False, True)])
def test_prefix_sum_nonfinite_and_vjp(shape, strided, keep):
    rng = np.random.default_rng(329)
    raw = rng.integers(-16, 17, size=shape).astype('float32') / 16
    raw.reshape(-1, shape[-1])[:2, :3] = [[np.inf, -np.inf, np.nan], [1., np.inf, 2.]]
    if strided:
        order = tuple(reversed(range(len(shape))))
        x = jt.array(raw.transpose(order).copy()).transpose(order)
    else:
        x = jt.array(raw)
    axes = tuple(range(len(shape) - 1))
    # Exercise the generated reduction used by broadcast/bias backward, not
    # the Python dispatch for an already materialized dense sum.
    y = jt.ops.reduce(x, 'add', axes, keep)
    assert y.sync().location() == 'device'
    with np.errstate(invalid='ignore'):
        expected = raw.sum(axis=axes, keepdims=keep, dtype='float64')
    np.testing.assert_array_equal(y.numpy(), expected)
    seed = jt.array(rng.uniform(-1, 1, tuple(y.shape)).astype('float32'))
    # Do not multiply the nonfinite forward values into a scalar loss.
    _, (dx,) = jt.autograd.functional.vjp(
        lambda value: jt.ops.reduce(value, 'add', axes, keep), (x,), (seed,))
    assert dx.sync().location() == 'device'
    np.testing.assert_array_equal(dx.numpy(), np.broadcast_to(seed.numpy(), shape))


def test_small_rows_and_explicit_decline_conditions():
    raw=np.random.default_rng(319).normal(size=(2,65536,4)).astype('float32')
    with jt.no_grad():
        x=jt.array(raw).sync()
        assert reduction.supports_axis_reduce(x,(2,))
        y=x.mean(-1).sync()
        np.testing.assert_allclose(y.numpy(),raw.astype('float64').mean(-1),rtol=1e-5,atol=2e-7)
        assert not reduction.supports_full_reduce(x)
        assert not reduction.supports_axis_reduce(x,(0,2))
        assert not reduction.supports_axis_reduce(x,(2,2))
        assert not reduction.supports_axis_reduce(x,(3,))
        assert not reduction.supports_axis_reduce(x+1,(2,))
        assert not reduction.supports_axis_reduce(x.cast('float16').sync(),(2,))
        view=x.transpose((0,2,1))
        if not view._storage_is_contiguous():
            assert not reduction.supports_axis_reduce(view,(1,))
        with jt.flag_scope(amp_reg=18):
            assert not reduction.supports_axis_reduce(x,(2,))
        with jt.flag_scope(compile_options={'use_shared_reduce':0}):
            assert not reduction.supports_axis_reduce(x,(2,))


@pytest.mark.parametrize('shape', [(151936,), (3, 65537), (64, 262145)])
@pytest.mark.parametrize('mean', [False, True])
def test_small_batch_wide_row_reduction(shape, mean):
    rng = np.random.default_rng(93)
    raw = rng.uniform(-1, 1, shape).astype('float32')
    function = jt.mean if mean else jt.sum
    with jt.no_grad():
        # Contiguous view starting at a non-vector-aligned address.
        backing = np.empty(raw.size + 1, dtype='float32')
        backing[0] = np.nan
        backing[1:] = raw.ravel()
        x = jt.array(backing)[1:].reshape(shape).sync()
        axes = (x.ndim - 1,)
        assert reduction.supports_axis_reduce(x, axes, mean=mean, keepdim=True)
        out = function(x, dims=axes, keepdims=True).sync()
        assert out.location() == 'device' and not out.requires_grad
        ref = (np.mean if mean else np.sum)(raw, axis=-1, dtype='float64', keepdims=True)
        np.testing.assert_allclose(out.numpy(), ref, rtol=2e-5, atol=3e-7 if mean else 4e-4)


def test_small_batch_wide_row_nonfinite_gradient_and_replay():
    width = 65537
    raw = np.zeros((5, width), dtype='float32')
    raw[0, [0, -1]] = [np.inf, -np.inf]
    raw[1, -1] = np.nan
    raw[2, width//2] = np.inf
    raw[3, 0] = -np.inf
    # Large but with headroom for the last rounding at each tree level.
    large = np.finfo('float32').max / 2
    raw[4] = large
    x = jt.array(raw).start_grad().sync()
    assert reduction.supports_axis_reduce(x, (1,), mean=True)
    mean = x.mean(-1)
    seed = np.array([1, -2, 3, -4, 5], dtype='float32')
    _, (dx,) = jt.autograd.functional.vjp(lambda u: u.mean(-1), (x,), (jt.array(seed),))
    assert dx.sync().location() == mean.sync().location() == 'device'
    np.testing.assert_allclose(dx.numpy(), np.broadcast_to(seed[:, None] / width, raw.shape), rtol=1e-6)
    np.testing.assert_allclose(mean.numpy(), [np.nan, np.nan, np.inf, -np.inf, large], rtol=2e-6)

    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0, backend_fallback='error'):
        def sum_and_mean(u):
            # The dispatch only owns materialized inputs; capture_step stamps
            # live input slots from the materialized tensors passed below.
            assert reduction.supports_axis_reduce(u, (1,))
            return u.sum(1), u.mean(1, keepdims=True)

        cap = jt.capture_step(sum_and_mean, record=True)
        try:
            for i in range(7):
                data = (np.arange(5) + i).astype('float32')
                u = jt.array(np.broadcast_to(data[:, None], raw.shape).copy()).sync()
                total, average = cap(u)
                assert total.sync().location() == average.sync().location() == 'device'
                np.testing.assert_array_equal(total.numpy(), data * width)
                np.testing.assert_allclose(average.numpy(), data[:, None], rtol=2e-6)
            assert cap.stats['graph'] > 0, cap.graph_refused
        finally:
            cap.invalidate()


def test_dispatch_overrides_and_no_full_join_semantics_change():
    with jt.no_grad():
        x=jt.ones((2048,4096)).sync()
        calls=[]
        def axis_override(value,axes,mean=False,keepdim=False):
            calls.append((axes,mean,keepdim))
            return jt.ones((2048,))*3
        with override_kernel('nn.axis_reduce','rocm',axis_override):
            np.testing.assert_array_equal(x.sum(-1).numpy(),np.full(2048,3,dtype='float32'))
        assert calls==[((1,),False,False)]
        with override_kernel('nn.axis_reduce','rocm',None):
            np.testing.assert_array_equal(x.sum(-1).numpy(),np.full(2048,4096,dtype='float32'))
        old=select_kernel('nn.full_reduce',x)
        assert old is not None
        with override_kernel('nn.full_reduce','rocm',lambda value,divisor=None: jt.array(9.)):
            assert float(x.sum().numpy())==9.0
        with override_kernel('nn.full_reduce','rocm',None):
            assert float(x.mean().numpy())==1.0
        assert select_kernel('nn.full_reduce',x) is old


# ========================================================================
# test_rocm_short_row_sum.py
# ========================================================================

from pathlib import Path
import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm



@pytest.mark.parametrize('batch,rows,width', [(4097,17,3), (2049,9,7), (1024,19,16),
                                             (2049,9,31), (1024,19,33), (9,7,3)])
def test_broadcast_product_sum_and_vjp(batch,rows,width):
    shape = batch, rows, width
    rng = np.random.default_rng(sum(shape))
    a = rng.uniform(-.2,.2, shape).astype('float32')
    y = rng.uniform(-.2,.2, (batch,1,width)).astype('float32')
    seed = rng.uniform(-.2,.2, (batch,rows)).astype('float32')
    x, b = jt.array(a), jt.array(y)
    x.start_grad(); b.start_grad()
    result = (x*b).sum(-1)
    expected = (a.astype('float64')*y).sum(-1)
    assert result.sync(True).location() == 'device'
    np.testing.assert_allclose(result.numpy(), expected, rtol=2e-5, atol=2e-6)
    da, db = jt.grad((result*jt.array(seed)).sum(), [x,b])
    assert da.sync(True).location() == db.sync(True).location() == 'device'
    np.testing.assert_allclose(da.numpy(), np.broadcast_to(y,a.shape)*seed[...,None], rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(db.numpy(), (a.astype('float64')*seed[...,None]).sum(1,keepdims=True), rtol=2e-5, atol=2e-6)


def test_strided_offset_and_overlap():
    # An expanded left view has repeated storage addresses. The right operand
    # uses every other element of an offset base, and gradients must reach the
    # actual base tensors without losing any repeated contribution.
    batch, rows, width = 4097,17,7
    rng = np.random.default_rng(101)
    a = rng.uniform(-.2,.2,(batch,1,width)).astype('float32')
    y = rng.uniform(-.2,.2,(batch,1,2*width+1)).astype('float32')
    xa, yb = jt.array(a), jt.array(y)
    xa.start_grad(); yb.start_grad()
    x = xa.broadcast((batch,rows,width))
    b = yb[...,1::2]
    result = (x*b).sum(-1)
    expected = (a.astype('float64') * y[...,1::2]).sum(-1)
    assert result.sync(True).location() == 'device'
    np.testing.assert_allclose(result.numpy(), np.broadcast_to(expected,(batch,rows)), rtol=2e-5, atol=2e-6)
    da, db = jt.grad(result.sum(), [xa,yb])
    want_db = np.zeros_like(y)
    want_db[...,1::2] = a * rows
    assert da.sync(True).location() == db.sync(True).location() == 'device'
    np.testing.assert_allclose(da.numpy(), y[...,1::2]*rows, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(db.numpy(), want_db, rtol=2e-5, atol=2e-6)


def test_nonfinite_rows_and_nonlast_axis():
    raw = np.ones((4097,17,3), dtype='float32')
    raw[0,0] = [np.inf,1,2]
    raw[0,1] = [np.inf,-np.inf,2]
    raw[0,2] = [np.nan,1,2]
    raw[0,3] = [-np.inf,1,2]
    raw[0,4] = [-0.,0.,-0.]
    y = np.full((4097,1,3),.5,dtype='float32')
    product = jt.array(raw)*jt.array(y)
    with np.errstate(invalid='ignore'):
        expected = (raw*y).sum(-1)
    result = product.sum(-1)
    assert result.sync(True).location() == 'device'
    np.testing.assert_array_equal(result.numpy(), expected)
    np.testing.assert_array_equal(np.signbit(result.numpy()[0,4]), np.signbit(expected[0,4]))
    # A non-final-axis ordinary sum is not the new admission condition.
    raw[0] = 1
    result = (jt.array(raw)*jt.array(y)).sum(1)
    assert result.sync(True).location() == 'device'
    np.testing.assert_array_equal(result.numpy(), (raw*y).sum(1))


def test_codegen_admits_short_row_sum_and_keeps_runtime_shape_guard():
    # The arithmetic tests above alone would also pass with the old schedule.
    # Force emission in a separate key and require the host launch guard.
    shape = (2049,9,7)
    x = jt.array(np.ones(shape,dtype='float32')).sync()
    y = jt.array(np.ones((shape[0],1,shape[2]),dtype='float32')).sync()
    with jt.profile_scope(compile_options={'test_short_row_sum':1}) as report:
        out = (x*y).sum(-1)
        out.sync(True)
    assert out.location() == 'device'
    np.testing.assert_array_equal(out.numpy(), np.full(shape[:-1],7,dtype='float32'))
    generated = [Path(entry[1]).read_text(encoding='utf-8') for entry in report[1:]
                 if len(entry) > 1 and Path(entry[1]).is_file()]
    assert any(('thread_num_left==1' in source and '<=32' in source)
               or ('<32' in source and '>=32' in source)
               for source in generated), 'short-row launch guard was not emitted'


@pytest.mark.parametrize('shape', [(65, 53, 3), (51, 43, 8), (9, 11, 3), (51, 43, 13)])
def test_fused_sums_share_independent_rows(shape):
    rng = np.random.default_rng(sum(shape))
    raw = rng.uniform(-.2, .2, (*shape[:-1], shape[-1] * 2)).astype('float32')
    left, right = rng.uniform(-.2, .2, (2, *shape)).astype('float32')
    seed = rng.uniform(-.2, .2, shape[:-1]).astype('float32')
    source = jt.array(raw)
    source.start_grad()
    sample = source[..., 1::2]
    first = (sample * jt.array(left)).sum(-1)
    second = (sample * jt.array(right)).sum(-1)
    jt.sync([first, second])
    assert first.location() == second.location() == 'device'
    np.testing.assert_allclose(first.numpy(), (raw[..., 1::2] * left).sum(-1), rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(second.numpy(), (raw[..., 1::2] * right).sum(-1), rtol=2e-5, atol=2e-6)
    gradient, = jt.grad(((first + second) * jt.array(seed)).sum(), [source])
    want = np.zeros_like(raw)
    want[..., 1::2] = (left + right) * seed[..., None]
    assert gradient.sync(True).location() == 'device'
    np.testing.assert_allclose(gradient.numpy(), want, rtol=2e-5, atol=2e-6)


def test_shared_input_with_different_reduction_addresses():
    rng = np.random.default_rng(443)
    raw = rng.uniform(-.2, .2, (97, 29, 3)).astype('float32')
    source = jt.array(raw)
    shifted = source + .125
    row_sum = shifted.sum(-1)
    column_sum = shifted.sum(-2)
    scatter = shifted.reindex_reduce('add', (97, 4), ['i0', '(i1+i2)%4'])
    jt.sync([row_sum, column_sum, scatter])
    assert row_sum.location() == column_sum.location() == scatter.location() == 'device'
    expected = raw + np.float32(.125)
    np.testing.assert_allclose(row_sum.numpy(), expected.sum(-1), rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(column_sum.numpy(), expected.sum(-2), rtol=2e-5, atol=2e-6)
    buckets = np.zeros((97, 4), dtype=np.float64)
    for row in range(raw.shape[1]):
        for col in range(raw.shape[2]):
            buckets[:, (row + col) % 4] += expected[:, row, col]
    np.testing.assert_allclose(scatter.numpy(), buckets, rtol=2e-5, atol=2e-6)


# ========================================================================
# test_rocm_tall_column_sum.py
# ========================================================================

from pathlib import Path

import jittor as jt
import numpy as np
import pytest
from _helpers.rocm import native_rocm




@pytest.mark.parametrize('rows,width', [(32767, 64), (32777, 64), (32777, 65), (34817, 128)])
def test_fused_column_sum_rounds_and_gradients(rows, width):
    rng = np.random.default_rng(rows + width)
    values = rng.integers(-16, 17, (rows, width)).astype('float32') / 64
    bias = rng.integers(-9, 10, width).astype('float32') / 32
    x, b = jt.array(values).sync(), jt.array(bias).sync()
    x.start_grad()
    b.start_grad()
    with jt.profile_scope(compile_options={'test_tall_column_sum': 1}) as report:
        summed = (2 * (x + b) * x + b).sum(0)
        summed.sync(True)
    assert summed.location() == 'device'
    expected = 2 * (values + bias) * values + bias
    np.testing.assert_allclose(summed.numpy(), expected.sum(0, dtype='float64'), rtol=2e-6, atol=2e-6)
    dx, db = jt.grad(summed.sum(), [x, b])
    assert dx.sync(True).location() == db.sync(True).location() == 'device'
    np.testing.assert_array_equal(dx.numpy(), values * 4 + bias * 2)
    np.testing.assert_array_equal(db.numpy(), (2 * values + 1).sum(0, dtype='float64'))
    generated = [Path(row[1]).read_text(encoding='utf-8') for row in report[1:]
                 if len(row) > 1 and Path(row[1]).is_file()]
    assert any('range0 >= 32768' in source and '? 131072 : 65536' in source for source in generated)


def test_fused_column_sum_nonfinite_and_odd_views():
    values = np.ones((32771, 129), dtype='float32')
    values[:, 7] = -0.
    values[0, 1] = np.inf
    values[:2, 3] = (np.inf, -np.inf)
    values[0, 5] = np.nan
    a = jt.array(values)[:, 1::2]
    weight = jt.full((1, 64), 0.5, dtype='float32')
    total = (a * weight).sum(0)
    assert total.sync(True).location() == 'device'
    with np.errstate(invalid='ignore'):
        expected = (values[:, 1::2] * 0.5).sum(0, dtype='float64')
    actual = total.numpy()
    np.testing.assert_array_equal(actual, expected)
    assert not np.signbit(actual[3])


# ========================================================================
# test_rocm_wide_suffix_mean.py
# ========================================================================

from pathlib import Path

import jittor as jt
import numpy as np
import pytest
from _helpers.rocm import native_rocm




def test_wide_suffix_means_share_a_shape_polymorphic_launch():
    rng = np.random.default_rng(318)
    # Cross the row-count, width, and alignment guards under the same JIT key.
    shapes = [(16, 32, 4, 4096), (8, 32, 4, 4096), (16, 32, 4, 4097),
              (16, 32, 4, 128), (16, 32, 4, 4096)]
    for shape in shapes:
        raw = rng.integers(-4, 5, size=shape).astype('float32') / 8
        weight = rng.integers(-4, 5, size=shape).astype('float32') / 8
        a, b = jt.array(raw).sync(), jt.array(weight).sync()
        a.start_grad()
        with jt.profile_scope(compile_options={'test_wide_suffix_mean': 1}) as profile:
            mean = a.mean((2, 3), keepdims=True)
            product_mean = (a * b).mean((2, 3), keepdims=True)
            jt.sync([mean, product_mean], False, False)
            jt.sync_all(True)
        for actual, expected in ((mean, raw), (product_mean, raw * weight)):
            assert actual.location() == 'device'
            np.testing.assert_allclose(actual.numpy(), expected.mean(axis=(2, 3), dtype='float64', keepdims=True),
                                       rtol=2e-6, atol=3e-7)
        (gradient,) = jt.grad((mean + product_mean).sum(), [a])
        assert gradient.sync(True).location() == 'device'
        np.testing.assert_allclose(gradient.numpy(), (1 + weight) / (shape[2] * shape[3]), rtol=2e-6, atol=1e-8)
        sources = [Path(row[1]).read_text(encoding='utf-8') for row in profile[1:]
                   if len(row) > 1 and Path(row[1]).is_file()]
        assert any('? 32768 : 16384' in source for source in sources)


# ========================================================================
# test_rocm_spatial_mean.py
# ========================================================================

from unittest import mock

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm
from jittor.backends.rocm.kernels import spatial_mean
from jittor._runtime.dispatch import override_kernel, select_kernel



@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
@pytest.mark.parametrize('shape', [(2, 17, 7, 7), (1, 96, 28, 28), (1, 32, 112, 112)])
def test_narrow_spatial_mean_public_spellings(shape, dtype):
    rng = np.random.default_rng(225)
    raw = rng.normal(0, 0.25, shape).astype('float32')
    with jt.no_grad():
        x = jt.array(raw).cast(dtype).stop_grad()
        expected = x.float32().numpy().astype('float64').mean((2, 3))
        expected = jt.array(expected.astype('float32')).cast(dtype).float32().numpy()
        with mock.patch.object(spatial_mean, 'spatial_mean', wraps=spatial_mean.spatial_mean) as provider:
            y = x.mean([-2, -1], True)
            z = jt.mean(x, dims=[3, 2])
            for out, want in ((y, expected[..., None, None]), (z, expected)):
                out.sync()
                assert out.location() == 'device' and str(out.dtype) == dtype and not out.requires_grad
                # Rounded FP32 tree vs rounded FP64 reference can differ by a last bit.
                np.testing.assert_allclose(out.float32().numpy(), want, atol=2e-7, rtol=4e-3)
            assert provider.call_count == 2
        with override_kernel('nn.spatial_mean', 'rocm', None):
            generic = x.mean((2, 3))
            assert generic.dtype == z.dtype
            np.testing.assert_allclose(generic.float32().numpy(), z.float32().numpy(),
                                       atol=2e-7, rtol=4e-3)


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
def test_spatial_mean_nonfinite_and_grad_guard(dtype):
    raw = np.ones((1, 17, 7, 7), 'float32')
    raw[0, 0, 0, 0] = np.nan
    raw[0, 1, 0, 0] = np.inf
    raw[0, 2, 0, 0] = -np.inf
    raw[0, 3, 0, 0] = np.inf
    raw[0, 3, 0, 1] = -np.inf
    with jt.no_grad():
        x = jt.array(raw).cast(dtype).stop_grad()
        actual = x.mean((2, 3)).float32().numpy().reshape(-1)
        assert np.isnan(actual[0]) and np.isposinf(actual[1]) and np.isneginf(actual[2]) and np.isnan(actual[3])
        np.testing.assert_array_equal(actual[4:], np.ones(13, 'float32'))
        assert not spatial_mean.supported(jt.ones((1, 17, 1, 1), dtype=dtype))
        with jt.flag_scope(amp_reg=jt.amp_flags.keep_reduce):
            assert not spatial_mean.supported(x)
    with jt.enable_grad():
        x = jt.ones((1, 17, 7, 7), dtype=dtype).start_grad()
        assert select_kernel('nn.spatial_mean', x) is None
        dx = jt.grad(x.mean((2,3)).sum(), x)
        dx.sync()
        assert dx.location() == 'device'
        np.testing.assert_allclose(dx.float32().numpy(), 1/49, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize('hw', [(8, 8), (7, 7), (28, 28)])
def test_bfloat16_spatial_mean_prescales_extreme_finite_values(hw):
    # BF16 shares the FP32 exponent range. Summing even two maximum finite
    # BF16 values in FP32 would overflow although their mean is representable.
    # The generic reduction prescales by the reciprocal before adding.
    maximum = np.array(0x7f7f0000, dtype=np.uint32).view(np.float32).item()
    smallest = np.array(0x00010000, dtype=np.uint32).view(np.float32).item()
    width = hw[0] * hw[1]
    raw = np.zeros((17, width), dtype='float32')
    raw[0].fill(maximum)
    raw[1].fill(-maximum)
    raw[2, :width//2] = maximum
    raw[3].fill(maximum); raw[3, 1::2] = -maximum
    raw[4].fill(maximum); raw[4, :width//4] = -maximum
    raw[5, 0] = np.inf
    raw[6, 0] = -np.inf
    raw[7, :2] = [np.inf, -np.inf]
    raw[8, 0] = np.nan
    raw[9].fill(smallest); raw[10].fill(-smallest)
    raw[11].fill(maximum / 8); raw[11, :width//4] = maximum
    raw[12].fill(-maximum / 8); raw[12, :width//4] = -maximum
    raw[13].fill(1); raw[14].fill(-1)
    raw[15, 0] = maximum; raw[16, 0] = -maximum
    with jt.no_grad():
        x = jt.array(raw.reshape(1, 17, *hw)).cast('bfloat16').stop_grad()
        with np.errstate(invalid='ignore'):
            expected = raw.astype('float64').mean(axis=-1)
        result = x.mean((2,3)).float32().numpy().reshape(-1)
        for classify in (np.isfinite, np.isnan, np.isposinf, np.isneginf):
            np.testing.assert_array_equal(classify(result), classify(expected))
        # Normalize before subtracting extreme values, and allow FP32 tree
        # rounding for cancellation. The two largest uniform rows must stay
        # finite at exactly the BF16 maximum.
        np.testing.assert_array_equal(result[:2], [maximum, -maximum])
        large = [0,1,2,3,4,11,12,15,16]
        np.testing.assert_allclose(result[large].astype('float64')/maximum,
                                   expected[large]/maximum,
                                   atol=2e-6, rtol=8e-3)
        np.testing.assert_array_equal(result[13:15], [1,-1])
        # HIP atomic reductions may flush FP32 subnormal partials. Retaining
        # the mathematically correct smallest BF16 result is also valid.
        np.testing.assert_allclose(result[9:11].astype('float64'),
                                   [smallest, -smallest], atol=smallest, rtol=0)


# ========================================================================
# test_rocm_prefix_scan.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm
from jittor._runtime.dispatch import select_kernel
from jittor._runtime.core_api import _output_requires_grad



def _reference_product_grad(x, seed, dim):
    x, seed = np.moveaxis(x.astype('float64'), dim, -1), np.moveaxis(seed.astype('float64'), dim, -1)
    out = np.zeros_like(x)
    for i in range(x.shape[-1]):
        for j in range(i, x.shape[-1]):
            out[..., i] += seed[..., j] * np.prod(np.concatenate((x[..., :i], x[..., i+1:j+1]), axis=-1), axis=-1)
    return np.moveaxis(out, -1, dim)


@pytest.mark.parametrize('dim', [0, 1, 2, -2])
@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16', 'int32', 'int64'])
def test_native_scans_match_reference_and_dtype(dim, dtype):
    rng = np.random.default_rng(923)
    raw = rng.integers(-2,3,(5,17,33)).astype('float32') / 2
    if dtype.startswith('int'):
        raw = (raw * 2).astype(dtype)
    with jt.no_grad():
        x = jt.array(raw).cast(dtype)
        dim %= x.ndim
        inspect = x.float32().numpy() if dtype in ('float16','bfloat16') else x.numpy()
        for name, ref in [('cumsum',np.cumsum), ('cumprod',np.cumprod)]:
            assert select_kernel('tensor.'+name,x,dim) is not None
            out = getattr(jt,name)(x,dim)
            out.sync(); assert out.location() == 'device' and str(out.dtype)==dtype
            actual = out.float32().numpy() if dtype in ('float16','bfloat16') else out.numpy()
            wanted = ref(inspect,axis=dim,dtype=inspect.dtype)
            if dtype == 'float16': wanted = wanted.astype('float16').astype('float32')
            np.testing.assert_allclose(actual,wanted,rtol=0.008 if dtype=='bfloat16' else 1e-5,atol=1e-6,equal_nan=True)
        np.testing.assert_array_equal(x.float32().numpy() if dtype in ('float16','bfloat16') else x.numpy(), inspect)


@pytest.mark.parametrize('dim', [0,1,2])
def test_scans_noncontiguous_views_preserve_input_and_shape(dim):
    raw = np.random.default_rng(75).normal(0.9,0.1,(9,7,5)).astype('float32')
    with jt.no_grad():
        base=jt.array(raw); x=base.transpose((2,0,1))
        for name,fn in [('cumsum',np.cumsum),('cumprod',np.cumprod)]:
            y=getattr(jt,name)(x,dim);y.sync();assert y.location()=='device'
            np.testing.assert_allclose(y.numpy(),fn(raw.transpose(2,0,1),axis=dim),rtol=2e-5,atol=2e-6)
        np.testing.assert_array_equal(base.numpy(),raw)


@pytest.mark.parametrize('rows,width', [(255, 33), (256, 16), (257, 33), (513, 128), (257, 129)])
@pytest.mark.parametrize('view', [False, True])
def test_last_axis_scan_tile_edges(rows, width, view):
    rng = np.random.default_rng(812)
    raw = rng.uniform(-1.1, 1.1, (rows, width)).astype('float32')
    raw[0, :4] = [-0., -2., np.inf, np.nan]
    raw[-1, :4] = [np.inf, -np.inf, 0., -0.]
    with jt.no_grad(), np.errstate(invalid='ignore'):
        x = jt.array(raw.T.copy()).transpose(1, 0) if view else jt.array(raw)
        for name, reference in [('cumsum', np.cumsum), ('cumprod', np.cumprod)]:
            y = getattr(jt, name)(x, -1).sync()
            assert y.location() == 'device'
            actual = y.numpy()
            expected = reference(raw, axis=-1)
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(np.signbit(actual[expected == 0]),
                                          np.signbit(expected[expected == 0]))
        np.testing.assert_array_equal(x.numpy(), raw)


def test_last_axis_scan_tile_reverse_gradient():
    rng = np.random.default_rng(911)
    raw = rng.normal(size=(273, 39)).astype('float32')
    seed = rng.normal(size=raw.shape).astype('float32')
    x, g = jt.array(raw), jt.array(seed)
    dx = jt.grad((jt.cumsum(x, -1) * g).sum(), x).sync()
    assert dx.location() == 'device'
    np.testing.assert_array_equal(dx.numpy(), np.cumsum(seed[:, ::-1], axis=-1)[:, ::-1])


def test_last_axis_scan_tile_graph():
    with jt.no_grad():
        cap = jt.capture_step(lambda x: (jt.cumprod(x, -1), jt.cumsum(x, -1)), record=True)
        try:
            for i in range(7):
                raw = np.full((259, 37), 0.75 + i / 32, dtype='float32')
                product, total = cap(jt.array(raw))
                assert product.sync().location() == total.sync().location() == 'device'
                np.testing.assert_array_equal(product.numpy(), np.cumprod(raw, axis=-1))
                np.testing.assert_array_equal(total.numpy(), np.cumsum(raw, axis=-1))
            assert cap.stats['graph'] > 0, cap.graph_refused
        finally:
            cap.invalidate()


def test_native_product_nonfinite_and_signed_zero():
    raw = np.array([[2.,0.,np.inf,-1.,np.nan],[-0.,-2.,3.,-1.,2.],
                    [np.inf,0.,2.,3.,4.],[np.nan,0.,-1.,2.,3.],[2.,-3.,4.,-5.,0.]],dtype='float32')
    with jt.no_grad(), np.errstate(invalid='ignore'):
        y=jt.cumprod(jt.array(raw),-1);y.sync();assert y.location()=='device'
        want=np.cumprod(raw,axis=-1)
        got=y.numpy();np.testing.assert_allclose(got,want,equal_nan=True)
        np.testing.assert_array_equal(np.signbit(got[want==0]),np.signbit(want[want==0]))


@pytest.mark.parametrize('dim',[0,1,2])
def test_cumprod_zero_and_negative_vjp_graph(dim):
    rng=np.random.default_rng(1224)
    x=rng.uniform(-1.2,1.2,(5,4,9)).astype('float32'); x.flat[::7]=0
    g=rng.normal(size=x.shape).astype('float32')
    h=rng.normal(size=x.shape).astype('float32')
    a,b,c=[jt.array(v) for v in (x,g,h)]
    y=jt.cumprod(a,dim);dy=jt.grad((y*b).sum(),a);dy.sync();assert dy.location()=='device'
    want=_reference_product_grad(x,g,dim);np.testing.assert_allclose(dy.numpy(),want,rtol=3e-5,atol=2e-6)
    ddx,ddg=jt.grad((dy*c).sum(),[a,b]);jt.sync([ddx,ddg]);assert ddx.location()==ddg.location()=='device'
    # Analytic Hessian-vector reference: differentiate each omitted product
    # using finite differences in float64 (the directional derivative is a polynomial).
    eps=1e-4
    want_ddx=(_reference_product_grad(x.astype('float64')+eps*h,g,dim)-_reference_product_grad(x.astype('float64')-eps*h,g,dim))/(2*eps)
    np.testing.assert_allclose(ddx.numpy(),want_ddx,rtol=2e-3,atol=1e-4)
    want_ddg=(np.cumprod(x.astype('float64')+eps*h,axis=dim)-np.cumprod(x.astype('float64')-eps*h,axis=dim))/(2*eps)
    np.testing.assert_allclose(ddg.numpy(),want_ddg,rtol=2e-3,atol=1e-4)


def test_batched_cumsum_reverse_vjp_and_higher_order():
    rng=np.random.default_rng(82);x=rng.normal(size=(3,48,257)).astype('float32');g=rng.normal(size=x.shape).astype('float32')
    a,b=jt.array(x),jt.array(g)
    y=jt.cumsum(a,1);da=jt.grad((y*b).sum(),a);da.sync();assert da.location()=='device'
    np.testing.assert_allclose(da.numpy(),np.cumsum(g[:,::-1,:],axis=1)[:,::-1,:],rtol=2e-5,atol=2e-6)
    db=jt.grad(da.sum(),b);db.sync();np.testing.assert_allclose(db.numpy(),np.broadcast_to(np.arange(1,49,dtype='float32')[None,:,None],x.shape))


@pytest.mark.parametrize('name',['cumsum','cumprod'])
def test_empty_scalar_and_invalid_axes(name):
    fn=getattr(jt,name)
    with jt.no_grad():
        x=jt.empty((3,0,7)); assert tuple(fn(x,1).shape)==(3,0,7)
        y=fn(jt.array(2.),-1); assert y.item()==2.
        with pytest.raises(IndexError):fn(jt.ones((2,3)),-3)


def test_fp64_remains_on_existing_scan_providers():
    from jittor.backends.rocm.libraries.install import _rocprim_scan
    with jt.no_grad():
        x = jt.array(np.array([[1., 2., 3.]], dtype='float64')).cast('float64')
        assert str(x.dtype) == 'float64'
        assert select_kernel('tensor.cumsum', x, 1) is None
        assert select_kernel('tensor.cumprod', x, 1) is None
        assert select_kernel('misc.scan_2d', x, False) is _rocprim_scan


def test_rocm_small_direct_store_reduction_overwrites_dirty_memory():
    # AtomicTunerPass skips the zero-init kernel for small/medium reductions
    # with ample outer parallelism (range < 32 & outer >= 256, or range <= 128
    # & outer >= 65536). The direct-store overwrite guard must be preserved
    # when the wave64 atomic aggregation path is enabled.
    rng = np.random.default_rng(1234)
    with jt.no_grad():
        for outer, inner in ((512, 8), (1024, 16), (2048, 31), (70000, 64)):
            dirty = jt.full((outer,), 1e9, dtype='float32')
            dirty.sync()
            del dirty
            raw = rng.standard_normal((outer, inner)).astype(np.float32)
            x = jt.array(raw)
            s = x.sum(dim=1)
            m = x.mean(dim=1)
            jt.sync_all(True)
            np.testing.assert_allclose(s.numpy(), raw.sum(axis=1), rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(m.numpy(), raw.mean(axis=1), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16', 'int32', 'int64'])
@pytest.mark.parametrize('shape,axis', [((17, 257), 1), ((259, 7), 0), ((3, 65), 1), ((1, 31), 1)])
def test_wave64_generated_sum(dtype, shape, axis):
    # Force generated reductions rather than a materialized row provider.
    # Small integral values are exact in every tested dtype.
    raw = np.random.default_rng(51).integers(-2, 3, shape).astype('int32')
    with jt.no_grad(), jt.flag_scope(compile_options={'use_shared_reduce': 0}):
        x = jt.array(raw).cast(dtype).sync()
        out = (x + x).sum(axis).sync()
        assert out.location() == 'device'
        actual = out.float32().numpy() if dtype in ('float16', 'bfloat16') else out.numpy()
        np.testing.assert_array_equal(actual, (raw * 2).sum(axis))


@pytest.mark.parametrize('width', [63, 64, 65])
def test_direct_store_middle_axis(width):
    # Enough output elements to exercise the enlarged direct-store budget,
    # including a non-power-of-two trailing dimension.
    shape = (1537, 48, width)
    rng = np.random.default_rng(72)
    raw = rng.integers(-4, 5, (shape[0], shape[1], 1)).astype('float32')
    weight = rng.integers(-4, 5, (1, shape[1], shape[2])).astype('float32')
    with jt.no_grad(), jt.flag_scope(compile_options={'use_shared_reduce': 0}):
        a = jt.array(raw).sync().broadcast(shape)
        b = jt.array(weight).sync().broadcast(shape)
        out = (a * b).sum(1).sync()
        assert out.location() == 'device'
        np.testing.assert_array_equal(out.numpy(), (raw * weight).sum(1))


def test_rocm_fp16_atomics_nan_propagation_and_shared_reduce():
    rng = np.random.default_rng(2026)
    vals = rng.integers(1, 3, size=(4096,)).astype(np.float16)
    with jt.no_grad(), jt.flag_scope(amp_reg=jt.amp_flags.keep_reduce | 32,
                                     compile_options={'use_shared_reduce': 0}):
        # Multi-block generated FP16 max/min/mul atomics + NaN propagation (both +nan and -nan).
        for nan_bits in (np.uint16(0x7e00), np.uint16(0xfe00)):
            arr = vals.copy()
            arr[2345] = nan_bits.view(np.float16)
            x = jt.array(arr).sync()
            # Fuse with +0 to force generated JIT atomic kernel rather than standalone provider.
            rmax = jt.ops.reduce(x + jt.float16(0), 'maximum', [0], False).sync()
            rmin = jt.ops.reduce(x + jt.float16(0), 'minimum', [0], False).sync()
            assert rmax.location() == rmin.location() == 'device'
            assert np.isnan(rmax.float32().numpy()) and np.isnan(rmin.float32().numpy())

        small = jt.array(np.array([1.5, 2.0, 0.5, 2.0] * 256, dtype=np.float16)).reshape(256, 4).sync()
        rmul = jt.ops.reduce(small + jt.float16(0), 'multiply', [1], False).sync()
        np.testing.assert_allclose(rmul.float32().numpy(), np.full(256, 3.0, dtype=np.float32))

        # Scatter setitem _rmw max/min/mul with colliding indices and NaN on adjacent halfwords.
        dst = jt.array(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float16)).sync()
        idx = jt.array(np.zeros(512, dtype=np.int32) + np.arange(512, dtype=np.int32) % 2).sync()
        upd_vals = np.ones(512, dtype=np.float16) * np.float16(5.0)
        upd_vals[333] = np.uint16(0xfe00).view(np.float16)  # odd index -> slot 1
        upd = jt.array(upd_vals).sync()
        smax = jt.ops.setitem(dst, (idx,), upd, 'maximum').sync().float32().numpy()
        assert smax[0] == 5.0 and np.isnan(smax[1]) and smax[2] == 3.0 and smax[3] == 4.0
        smin = jt.ops.setitem(dst, (idx,), upd, 'minimum').sync().float32().numpy()
        assert smin[0] == 1.0 and np.isnan(smin[1]) and smin[2] == 3.0 and smin[3] == 4.0

        dst_mul = jt.ones((3,), dtype='float16').sync()
        idx_mul = jt.array(np.array([0, 1, 0, 1, 0, 1], dtype=np.int32)).sync()
        rhs_mul = jt.array(np.array([2.0, 1.5, 2.0, 2.0, 0.5, 1.0], dtype=np.float16)).sync()
        smul = jt.ops.setitem(dst_mul, (idx_mul,), rhs_mul, 'multiply').sync().float32().numpy()
        np.testing.assert_allclose(smul, [2.0, 3.0, 1.0])

    # Exercise jittor::shared_reduce<__half / bfloat16> across multiple waves and loop re-entries.
    for dtype in ('float16', 'bfloat16'):
        inp = jt.ones((256,), dtype=dtype).sync()
        out = jt.code(
            (2,), dtype, [inp],
            cuda_header='#include "kernels/core/cuda_atomic.h"',
            cuda_src='''
                __global__ static void sr_test_kernel(const in0_type* x, out0_type* y) {
                    out0_type acc = out0_type(0.0f);
                    for (int k = 0; k < 3; ++k) {
                        out0_type s = jittor::shared_reduce<out0_type, jittor::shared_reduce_add>(x[threadIdx.x]);
                        acc = acc + s;
                    }
                    if (threadIdx.x == 0) y[0] = acc;
                    if (threadIdx.x == 199) y[1] = acc;
                }
                sr_test_kernel<<<1, 256>>>(in0_p, out0_p);
                CHECK(hipGetLastError() == hipSuccess);
            ''',
        ).sync()
        np.testing.assert_allclose(out.float32().numpy(), [768.0, 768.0])


def test_rocm_narrow_bool_and_64bit_integer_atomics():
    with jt.no_grad(), jt.flag_scope(compile_options={'use_shared_reduce': 0}):
        for dtype, np_dt in [('uint8', np.uint8), ('int8', np.int8),
                             ('int16', np.int16), ('uint16', np.uint16),
                             ('int64', np.int64), ('uint64', np.uint64)]:
            arr = (np.arange(4096) % 3 + 1).astype(np_dt).reshape(16, 256)
            x = jt.array(arr).sync()
            # Fuse with bitwise_xor 0 so generated JIT atomic paths run.
            fx = jt.ops.binary(x, jt.array(np_dt(0)), 'bitwise_xor')
            np.testing.assert_array_equal(
                jt.ops.reduce(fx, 'bitwise_or', [1], False).sync().numpy(), np.bitwise_or.reduce(arr, axis=1))
            np.testing.assert_array_equal(
                jt.ops.reduce(fx, 'bitwise_and', [1], False).sync().numpy(), np.bitwise_and.reduce(arr, axis=1))
            np.testing.assert_array_equal(
                jt.ops.reduce(fx, 'bitwise_xor', [1], False).sync().numpy(), np.bitwise_xor.reduce(arr, axis=1))
            if dtype != 'uint16':
                np.testing.assert_array_equal(
                    jt.ops.reduce(fx, 'maximum', [1], False).sync().numpy(), arr.max(axis=1))
                np.testing.assert_array_equal(
                    jt.ops.reduce(fx, 'minimum', [1], False).sync().numpy(), arr.min(axis=1))
            small = np.ones((64, 8), dtype=np_dt)
            small[:, 3] = np_dt(2)
            sx = jt.ops.binary(jt.array(small).sync(), jt.array(np_dt(0)), 'bitwise_xor')
            np.testing.assert_array_equal(
                jt.ops.reduce(sx, 'add', [1], False).sync().numpy(), small.sum(axis=1).astype(np_dt))
            np.testing.assert_array_equal(
                jt.ops.reduce(sx, 'multiply', [1], False).sync().numpy(), small.prod(axis=1).astype(np_dt))

        barr = np.zeros((16, 257), dtype=bool)
        barr[::2, 129] = True
        barr[1, :] = True
        bx = jt.array(barr).sync()
        fbx = jt.ops.binary(bx, jt.array(False), 'logical_xor')
        np.testing.assert_array_equal(
            jt.ops.reduce(fbx, 'logical_or', [1], False).sync().numpy(), barr.any(axis=1))
        np.testing.assert_array_equal(
            jt.ops.reduce(fbx, 'logical_and', [1], False).sync().numpy(), barr.all(axis=1))
        np.testing.assert_array_equal(
            jt.ops.reduce(fbx, 'logical_xor', [1], False).sync().numpy(),
            (barr.sum(axis=1) % 2 == 1))


def test_rocm_direct_heavy_grid_profile_loop_and_pool3d_check():
    # Trigger rocm_direct_heavy_grid (>=32 kernel parameters + power-of-two modulo)
    # with InsertProfileLoopPass enabled: must emit `else` rather than early `return;`.
    n = 4096
    base = jt.arange(n, dtype='int64').sync()
    extras = [jt.full((n,), float(i + 1), dtype='float32').sync() for i in range(32)]
    with jt.no_grad(), jt.profile_scope(compile_options={'insert_profile_loop': 1}) as report:
        acc = (base % 8).float32()
        for t in extras:
            acc = acc + t
        acc.sync(True)
    expected = (np.arange(n) % 8).astype(np.float32) + sum(range(1, 33))
    np.testing.assert_allclose(acc.numpy(), expected)
    sources = [Path(row[1]).read_text(encoding='utf-8') for row in report[1:]
               if len(row) > 1 and Path(row[1]).is_file()]
    direct_srcs = [s for s in sources if '_direct<<<' in s]
    assert direct_srcs, 'rocm_direct_heavy_grid was not triggered'
    for src in direct_srcs:
        assert 'for (int _ = 0; _<1024; _++)' in src or 'for (int _=0; _<1024; _++)' in src
        loop_body = src.split('_<1024; _++)', 1)[1]
        assert 'else' in loop_body and 'return;' not in loop_body.split('else', 1)[0]

    # Exercise Pool3d forward and backward with ROCm hipGetLastError() launch checks.
    x3 = jt.array(np.arange(2 * 2 * 4 * 4 * 4, dtype=np.float32).reshape(2, 2, 4, 4, 4)).start_grad()
    y3 = jt.nn.Pool3d(2, op='mean')(x3)
    dx3 = jt.grad(y3.sum(), x3)
    jt.sync([y3, dx3], True)
    assert y3.location() == dx3.location() == 'device'
    np.testing.assert_allclose(dx3.numpy(), np.full(x3.shape, 0.125, dtype=np.float32))


def test_rocm_bvm_and_wide_row_reduction_grads():
    from jittor.backends.rocm.kernels import reduction as rocm_red

    rng = np.random.default_rng(79)
    # Admitted _WideSumRows + _WideMulSumRows shape: [4, 16384] (width > 8192, numel >= 65536)
    a_np = rng.normal(scale=0.3, size=(4, 16384)).astype(np.float32)
    b_np = rng.normal(scale=0.3, size=(4, 16384)).astype(np.float32)
    dy_np = rng.normal(scale=0.5, size=(4,)).astype(np.float32)

    a = jt.array(a_np).start_grad()
    b = jt.array(b_np).start_grad()
    jt.sync([a, b], True)
    assert rocm_red._wide_last_axis_match(a, (-1,), False, False) is not None
    ys = a.sum(dim=-1)
    dxs = jt.grad((ys * jt.array(dy_np)).sum(), a)
    p = a * b
    assert rocm_red._wide_last_axis_match(p, (-1,), False, False)[0] == 'mul_sum'
    ym = p.sum(dim=-1)
    loss_m = (ym * jt.array(dy_np)).sum()
    dp, da, db = jt.grad(loss_m, [p, a, b])
    jt.sync([ys, dxs, ym, dp, da, db], True)
    assert ys.location() == dxs.location() == ym.location() == dp.location() == da.location() == db.location() == 'device'
    np.testing.assert_allclose(ys.numpy(), a_np.sum(axis=-1), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(dxs.numpy(), np.broadcast_to(dy_np[:, None], a_np.shape), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(ym.numpy(), (a_np * b_np).sum(axis=-1), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(dp.numpy(), np.broadcast_to(dy_np[:, None], a_np.shape), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(da.numpy(), b_np * dy_np[:, None], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(db.numpy(), a_np * dy_np[:, None], rtol=1e-5, atol=1e-5)

    # P0-02 regression: FP16 wide mul-sum must preserve intermediate FP16 overflow (400*200 -> +inf, +inf + -inf -> NaN)
    ah_np = np.zeros((2, 16384), dtype=np.float16)
    bh_np = np.zeros((2, 16384), dtype=np.float16)
    ah_np[0, 0] = np.float16(400.0)
    bh_np[0, 0] = np.float16(200.0)
    ah_np[0, 1] = np.float16(400.0)
    bh_np[0, 1] = np.float16(-200.0)
    ah_np[1, 0] = np.float16(2.0)
    bh_np[1, 0] = np.float16(3.0)
    ah = jt.array(ah_np)
    bh = jt.array(bh_np)
    jt.sync([ah, bh], True)
    ph = ah * bh
    assert rocm_red._wide_last_axis_match(ph, (-1,), False, False)[0] == 'mul_sum'
    yh = ph.sum(dim=-1)
    jt.sync([yh], True)
    yh_np = yh.numpy()
    assert np.isnan(yh_np[0]), f"expected NaN for FP16 overflow sum, got {yh_np[0]}"
    np.testing.assert_allclose(float(yh_np[1]), 6.0, rtol=1e-3, atol=1e-3)

    # P0-03 regression: grid-stride row loop reuse (rows=65536 > 65535 block cap)
    # with distinct per-row values so any shared-memory overwrite is observable.
    rows_big = 65536
    row_scales = ((np.arange(rows_big, dtype=np.float32) % 16) + 1.0) * 0.25
    x_big_np = np.broadcast_to(row_scales[:, None], (rows_big, 8200)).astype(np.float16).copy()
    x_big = jt.array(x_big_np)
    jt.sync([x_big], True)
    assert rocm_red._wide_last_axis_match(x_big, (-1,), False, False) is not None
    y_big = x_big.sum(dim=-1)
    jt.sync([y_big], True)
    np.testing.assert_allclose(
        y_big.numpy().astype(np.float32),
        row_scales * 8200.0,
        rtol=1e-2, atol=32.0,
    )

    # Admitted _BvmFp32 shape: B=1024 >= 16, (1024, 64, 64)
    v_np = rng.normal(scale=0.5, size=(1024, 64)).astype(np.float32)
    m_np = rng.normal(scale=0.5, size=(1024, 64, 64)).astype(np.float32)
    dv_out = rng.normal(scale=0.5, size=(1024, 64)).astype(np.float32)
    vec = jt.array(v_np).start_grad()
    mat = jt.array(m_np).start_grad()
    jt.sync([vec, mat], True)
    prod_bvm = vec.unsqueeze(-1) * mat
    assert rocm_red._bvm_match(prod_bvm, (-2,), False, False) is not None
    out = prod_bvm.sum(dim=-2)
    loss_bvm = (out * jt.array(dv_out)).sum()
    dprod, dvec, dmat = jt.grad(loss_bvm, [prod_bvm, vec, mat])
    jt.sync([out, dprod, dvec, dmat], True)
    assert out.location() == dprod.location() == dvec.location() == dmat.location() == 'device'
    ref = (v_np[..., None] * m_np).sum(axis=-2)
    np.testing.assert_allclose(out.numpy(), ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(dprod.numpy(), np.broadcast_to(dv_out[:, None, :], m_np.shape), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(dvec.numpy(), (m_np * dv_out[..., None, :]).sum(axis=-1), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(dmat.numpy(), v_np[..., None] * dv_out[..., None, :], rtol=1e-4, atol=1e-4)
