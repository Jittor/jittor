"""ROCm hipBLAS/hipBLASLt linear, matmul, batched matmul, transpose adjoint, and grouped GEMM tests."""

import pytest
import jittor as jt

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


# ========================================================================
# test_rocm_linear.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm
from jittor._runtime.backend_libraries import get_library_ops
from jittor._runtime.dispatch import select_kernel





@pytest.mark.parametrize('prefix', [(2, 3), (2, 1, 3)])
@pytest.mark.parametrize('trans_b', [False, True])
def test_native_values_and_both_nonuniform_gradients(prefix, trans_b):
    rng = np.random.RandomState(101)
    raw = rng.normal(size=prefix + (4,)).astype('float32')
    weight = rng.normal(size=(4, 5)).astype('float32')
    seed = rng.normal(size=prefix + (5,)).astype('float32')
    stored = weight.T.copy() if trans_b else weight
    x, w = jt.array(raw), jt.array(stored)
    y = get_library_ops('hipblas').hipblas_matmul(x, w, False, trans_b)
    dx, dw = jt.grad((y * jt.array(seed)).sum(), [x, w])
    grad_w = raw.reshape(-1, 4).T @ seed.reshape(-1, 5)
    for out, expected in [(y, raw @ weight), (dx, seed @ weight.T),
                          (dw, grad_w.T if trans_b else grad_w)]:
        out.sync()
        assert out.location() == 'device'
        np.testing.assert_allclose(out.numpy(), expected, rtol=2e-5, atol=2e-5)
    np.testing.assert_array_equal(x.numpy(), raw)
    np.testing.assert_array_equal(w.numpy(), stored)


@pytest.mark.parametrize('strided', [False, True])
@pytest.mark.parametrize('transpose_weight', [False, True])
def test_public_dense_and_strided_input_paths(strided, transpose_weight):
    raw = np.arange(24, dtype='float32').reshape(2, 3, 4) / 8
    weight = np.arange(20, dtype='float32').reshape(4, 5) / 16
    with jt.no_grad():
        x = jt.array(raw.transpose(1, 0, 2).copy()).transpose((1, 0, 2)) if strided else jt.array(raw)
        w = jt.array(weight.T.copy()) if transpose_weight else jt.array(weight)
        out = jt.nn.matmul_transpose(x, w) if transpose_weight else jt.matmul(x, w)
        out.sync()
        assert out.location() == 'device'
        np.testing.assert_allclose(out.numpy(), raw @ weight, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize('trans_b', [False, True])
def test_weight_gradient_retains_second_derivative_edges(trans_b):
    raw = np.arange(24, dtype='float32').reshape(2, 3, 4) / 16
    weight = np.arange(20, dtype='float32').reshape(4, 5) / 16
    x = jt.array(raw)
    w = jt.array(weight.T.copy() if trans_b else weight)
    y = get_library_ops('hipblas').hipblas_matmul(x, w, False, trans_b)
    first = jt.grad(y.sqr().sum(), w)
    second = jt.grad(first.sum(), w)
    gram = raw.reshape(-1, 4).T @ raw.reshape(-1, 4)
    expected = 2 * gram @ np.ones((4, 5), dtype='float32')
    second.sync()
    assert second.location() == 'device'
    np.testing.assert_allclose(second.numpy(), expected.T if trans_b else expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize('shape', [(2, 0, 4), (2, 3, 0)])
def test_empty_rows_or_inner_dimension(shape):
    with jt.no_grad():
        raw, weight = np.zeros(shape, dtype='float32'), np.zeros((shape[-1], 5), dtype='float32')
        y = jt.matmul(jt.array(raw), jt.array(weight))
        y.sync()
        assert tuple(y.shape) == shape[:-1] + (5,)
        if y.numel():
            assert y.location() == 'device'
        np.testing.assert_array_equal(y.numpy(), raw @ weight)


@pytest.mark.parametrize("policy,dtype", [("prefer16", "float16"), ("prefer_bfloat16", "bfloat16")])
def test_higher_rank_amp_uses_low_precision_gemm(policy, dtype):
    with jt.no_grad():
        a, b = jt.ones((2, 3, 4)), jt.ones((4, 5))
        with jt.flag_scope(amp_reg=getattr(jt.amp_flags, policy)):
            assert select_kernel('matmul', a, b, False, False) is not None
            out = jt.matmul(a, b)
            out.sync()
            assert out.location() == "device" and str(out.dtype) == dtype
            np.testing.assert_array_equal(out.numpy(), np.full((2, 3, 5), 4))

@pytest.mark.parametrize("shape", [(5, 7), (2, 3, 7)])
def test_rocm_linear_bias_inference_and_gradient_boundary(shape):
    rng = np.random.RandomState(132)
    raw = rng.normal(size=shape).astype("float32")
    weights = rng.normal(size=(11, 7)).astype("float32")
    biases = rng.normal(size=11).astype("float32")
    with jt.no_grad():
        x, w, b = map(jt.array, (raw, weights, biases))
        assert select_kernel("linear_bias_accumulator", x, w, b) is not None
        result = jt.nn.linear(x, w, b)
        result.sync()
        assert result.location() == "device" and not result.requires_grad
        np.testing.assert_allclose(result.numpy(), raw @ weights.T + biases,
                                   rtol=3e-5, atol=3e-6)
    with jt.flag_scope(no_grad=0):
        w.start_grad()
        assert select_kernel("linear_bias_accumulator", x, w, b) is None


@pytest.mark.parametrize('dtype,delta', [('float16', 2**-11), ('bfloat16', 2**-8)])
def test_rocm_inference_linear_bias_rounds_only_once(dtype, delta):
    # The product is exactly halfway between two output-dtype values. A
    # second narrow addition would round back to 1 instead of 1+2*delta.
    with jt.no_grad():
        x = jt.ones((2,3,2), dtype=dtype)
        w = jt.array(np.tile([1.0, delta], (5,1)).astype('float32')).cast(dtype)
        bias = jt.full((5,), delta, dtype=dtype)
        assert select_kernel('linear_bias_accumulator', x,w,bias) is not None
        y = jt.nn.linear(x,w,bias)
        y.sync()
        assert y.location() == 'device' and not y.requires_grad and str(y.dtype)==dtype
        np.testing.assert_array_equal(y.float32().numpy(), np.full((2,3,5), 1+2*delta, 'float32'))
        # The plan may cache geometry, never a previous bias allocation or value.
        bias.assign(jt.full((5,), -delta, dtype=dtype))
        updated = jt.nn.linear(x,w,bias)
        np.testing.assert_array_equal(updated.float32().numpy(), np.ones((2,3,5), 'float32'))
        np.testing.assert_array_equal(y.float32().numpy(), np.full((2,3,5), 1+2*delta, 'float32'))


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_rocm_training_linear_bias_uses_single_rounding(dtype):
    rng = np.random.RandomState(199)
    x = jt.array(rng.normal(size=(2, 3, 9)).astype("float32")).cast(dtype)
    w = jt.array(rng.normal(size=(7, 9)).astype("float32")).cast(dtype)
    b = jt.array(rng.normal(size=7).astype("float32")).cast(dtype)
    assert select_kernel("linear_bias_accumulator", x, w, b) is not None
    xh, wh, bh = (v.numpy().astype("float32") for v in (x,w,b))
    expected = xh @ wh.T + bh
    if dtype == "float16":
        expected = expected.astype("float16").astype("float32")
    else:
        bits = expected.view(np.uint32)
        expected = ((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000).view(np.float32)
    out = jt.nn.linear(x, w, b)
    out.sync()
    assert out.location() == "device" and str(out.dtype) == dtype
    np.testing.assert_allclose(out.numpy(), expected, rtol=0.002, atol=0.002)
    gradients = jt.grad(out.sum(), [x,w,b])
    seed = np.ones((2,3,7), dtype="float32")
    references = (seed @ wh, seed.reshape(-1,7).T @ xh.reshape(-1,9), seed.sum((0,1)))
    for g, reference in zip(gradients, references):
        g.sync()
        assert g.location() == "device" and np.isfinite(g.numpy()).all()
        np.testing.assert_allclose(g.numpy(), reference, rtol=0.008, atol=0.004)


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
def test_large_rocm_linear_bias_keeps_fp32_epilogue(dtype):
    # A full-width split-K reduction can need over 32 MiB. Use an analytic
    # two-term reference so its accuracy does not depend on another GEMM.
    rows, columns, inner = 1088, 1152, 4096
    raw = np.zeros((2, rows // 2, inner), dtype=np.float32)
    raw[..., 0] = 1
    raw[..., -1] = (np.arange(rows).reshape(2, -1) % 31 - 15) / 16
    weights = np.zeros((columns, inner), dtype=np.float32)
    weights[:, 0] = 1
    weights[:, -1] = (np.arange(columns) % 17 - 8) / 16
    delta = 2**(-11 if dtype == 'float16' else -8)
    biases = np.full(columns, delta, dtype=np.float32)
    with jt.no_grad():
        x, w, b = [jt.array(v).cast(dtype) for v in (raw, weights, biases)]
        assert select_kernel('linear_bias_accumulator', x, w, b) is not None
        y = jt.nn.linear(x, w, b).sync()
        assert y.location() == 'device' and str(y.dtype) == dtype
        acc = raw[..., 0, None] * weights[:, 0] + raw[..., -1, None] * weights[:, -1] + biases
        if dtype == 'float16':
            expected = acc.astype(np.float16).astype(np.float32)
        else:
            bits = acc.view(np.uint32)
            expected = ((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000).view(np.float32)
        np.testing.assert_array_equal(y.float32().numpy(), expected)


@pytest.mark.parametrize('rows,columns,inner', [(1024,1024,257), (2048,514,193), (1025,1025,257)])
def test_fp32_large_expansion_linear_strict_values_and_live_bias(rows, columns, inner):
    # Cover expansion shapes with odd K/N and a different bias on every new
    # invocation. The reference retains low bits that XF32 would discard.
    rng = np.random.RandomState(817)
    raw = rng.uniform(-.5, .5, size=(rows,inner)).astype('float32')
    weight = rng.uniform(-.5, .5, size=(columns,inner)).astype('float32')
    bias = rng.uniform(-.5,.5,size=columns).astype('float32')
    with jt.flag_scope(float32_matmul_precision='highest'), jt.no_grad():
        x,w,b = [jt.array(a) for a in (raw,weight,bias)]
        op = getattr(get_library_ops('hipblas'), 'hipblas_linear_bias', None)
        if op is None:
            pytest.skip('optional hipBLASLt not installed')
        expected = (raw.astype('float64') @ weight.astype('float64').T).astype('float32')
        y = jt.nn.linear(x,w,b).sync()
        assert y.location()=='device' and not y.requires_grad
        np.testing.assert_allclose(y.numpy(),expected+bias,rtol=3e-5,atol=3e-5)
        b.assign(jt.array(-bias))
        next_y = jt.nn.linear(x,w,b).sync()
        np.testing.assert_allclose(next_y.numpy(),expected-bias,rtol=3e-5,atol=3e-5)
        np.testing.assert_allclose(y.numpy(),expected+bias,rtol=3e-5,atol=3e-5)
        np.testing.assert_array_equal(x.numpy(),raw)
        np.testing.assert_array_equal(w.numpy(),weight)


def test_fp32_native_bias_nonfinite_and_small_geometry():
    with jt.flag_scope(float32_matmul_precision='highest'), jt.no_grad():
        op = getattr(get_library_ops('hipblas'), 'hipblas_linear_bias', None)
        if op is None:
            pytest.skip('optional hipBLASLt not installed')
        raw = np.array([[1.,np.inf,2.], [3.,4.,5.]],dtype='float32')
        weight = np.array([[1.,0.,2.], [1.,-2.,1.],[2.,1.,1.]],dtype='float32')
        bias = np.array([1.,2.,np.inf],dtype='float32')
        with np.errstate(invalid='ignore'):
            expected = raw @ weight.T + bias
        y = op(*map(jt.array,(raw,weight,bias))).sync()
        assert y.location()=='device'
        np.testing.assert_allclose(y.numpy(),expected,rtol=3e-5,atol=3e-5,equal_nan=True)


@pytest.mark.parametrize('columns,inner,dtype,layout', [
    (16384, 512, 'bfloat16', 'dense'),
    (16401, 776, 'float16', 'dense'),
    (17023, 1000, 'bfloat16', 'dense'),
    (16383, 512, 'bfloat16', 'dense'),
    (511, 2048, 'bfloat16', 'dense'),
    (769, 1024, 'float16', 'dense'),
    (2049, 3072, 'bfloat16', 'dense'),
    (4096, 1024, 'bfloat16', 'dense'),
    (1025, 4096, 'bfloat16', 'dense'),
    (4097, 1536, 'float16', 'dense'),
    (513, 1025, 'bfloat16', 'dense'),
    (513, 2050, 'float16', 'dense'),
    (769, 1024, 'bfloat16', 'offset'),
    (769, 1024, 'float16', 'strided'),
    (16384, 513, 'float16', 'dense'),  # unaligned row width
    (16384, 512, 'float16', 'offset'),
    (16384, 512, 'bfloat16', 'aligned_offset'),
    (16384, 512, 'float16', 'weight_offset'),
    (16384, 512, 'bfloat16', 'strided'),
    (16384, 512, 'float32', 'dense'),
])
def test_large_row_projection_preserves_values_and_input_layout(columns, inner, dtype, layout):
    rng = np.random.default_rng(712)
    x_raw = rng.normal(0, .125, size=(1, 1, inner)).astype('float32')
    w_raw = rng.normal(0, .25, size=(columns, inner)).astype('float32')
    with jt.no_grad(), jt.flag_scope(float32_matmul_precision='highest',backend_fallback='error'):
        if layout in ('offset', 'aligned_offset'):
            pad=1 if layout=='offset' else 8
            padded = np.zeros((1,1,inner+pad),dtype='float32'); padded[...,pad:] = x_raw
            x = jt.array(padded).cast(dtype).sync()[...,pad:]
            assert x._storage_offset()==pad
        else:
            x = jt.array(x_raw).cast(dtype).sync()
        if layout == 'strided':
            w = jt.array(w_raw.T.copy()).cast(dtype).sync().transpose((1,0))
        elif layout=='weight_offset':
            padded=np.zeros((columns+1,inner),'float32');padded[1:]=w_raw
            w=jt.array(padded).cast(dtype).sync()[1:]
            assert w._storage_offset()==inner
        else:
            w = jt.array(w_raw).cast(dtype).sync()
        X = x.float32().numpy().astype('float64')
        W = w.float32().numpy().astype('float64')
        expected = X @ W.T
        if dtype == 'float16':
            expected = expected.astype('float16').astype('float32')
        elif dtype == 'bfloat16':
            bits = expected.astype('float32').view(np.uint32)
            expected = ((bits+0x7fff+((bits>>16)&1))&0xffff0000).view(np.float32)
        actual = jt.nn.matmul_transpose(x,w).sync()
        assert actual.location() == 'device' and str(actual.dtype) == dtype
        # The device and CPU reference are different valid FP32 sum trees.
        np.testing.assert_allclose(actual.float32().numpy(),expected,rtol=.008 if dtype=='bfloat16' else .002,atol=.001 if dtype!='float32' else 1e-6)
        np.testing.assert_array_equal(x.float32().numpy(),X.astype('float32'))
        np.testing.assert_array_equal(w.float32().numpy(),W.astype('float32'))


@pytest.mark.parametrize('dtype', ['float16','bfloat16'])
def test_large_row_projection_nonfinite_and_bias_precision(dtype):
    rows,inner=16384,512
    raw=np.zeros((1,inner),'float32'); raw[0,0]=1
    weights=np.zeros((rows,inner),'float32')
    weights[:,0]=1
    weights[1,0]=np.inf; weights[2,0]=-np.inf; weights[3,1]=np.inf; weights[4,1]=np.nan
    with jt.no_grad(), jt.flag_scope(backend_fallback='error'):
        x,w=jt.array(raw).cast(dtype).sync(),jt.array(weights).cast(dtype).sync()
        expected=np.ones((1,rows),'float32'); expected[0,1:5]=[np.inf,-np.inf,np.nan,np.nan]
        y=jt.nn.matmul_transpose(x,w).sync()
        assert y.location()=='device'
        np.testing.assert_array_equal(y.float32().numpy(),expected)
        # Bias must remain part of the FP32 accumulator, not be rounded after
        # the narrowed projection, for the existing epilogue contract.
        delta=2**(-11 if dtype=='float16' else -8)
        raw[0,1]=1;weights[:]=0;weights[:,0]=1;weights[:,1]=delta
        x,w=jt.array(raw).cast(dtype),jt.array(weights).cast(dtype)
        bias=jt.full((rows,),delta,dtype=dtype)
        result=jt.nn.linear(x,w,bias).sync()
        assert result.location()=='device'
        np.testing.assert_array_equal(result.float32().numpy(),np.full((1,rows),1+2*delta,'float32'))


def test_large_row_projection_gradient_remains_on_native_path():
    rows,inner=16384,512
    raw=np.zeros((1,inner),'float32'); raw[:,0]=1
    weights=np.zeros((rows,inner),'float32');weights[:,1]=1
    with jt.flag_scope(no_grad=0,backend_fallback='error'):
        x=jt.array(raw).float16().start_grad()
        w=jt.array(weights).float16().start_grad()
        y=jt.nn.matmul_transpose(x,w)
        dx,dw=jt.grad(y.float32().sum(),[x,w])
        dx.sync();dw.sync()
        assert dx.location()=='device' and dw.location()=='device'
        expected_dx=np.zeros_like(raw);expected_dx[:,1]=rows
        np.testing.assert_array_equal(dx.float32().numpy(),expected_dx)
        np.testing.assert_array_equal(dw.float32().numpy(),np.broadcast_to(raw,weights.shape))


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
@pytest.mark.parametrize('columns,inner', [(513, 768), (257, 4096), (2049, 1024)])
def test_row_projection_graph_replay_reads_live_operands(dtype, columns, inner):
    rng = np.random.default_rng(713)
    raw = rng.integers(-4, 5, (1, 1, inner)).astype('float32') / 32
    weight = rng.integers(-4, 5, (columns, inner)).astype('float32') / 32
    matmul = get_library_ops('hipblas').hipblas_matmul
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0, backend_fallback='error'):
        step = jt.capture_step(lambda x, w: matmul(x, w, False, True), record=True)
        try:
            for i in range(6):
                a, b = raw + i / 32, weight - i / 32
                result = step(jt.array(a).cast(dtype), jt.array(b).cast(dtype))
                _assert_device_equal(result, a @ b.T, dtype)
            assert step.refused is None
            assert step.stats['graph'] > 0, step._graph_refused
        finally:
            step.invalidate()


# ========================================================================
# test_rocm_batched_matmul.py
# ========================================================================

import numpy as np
import pytest

import jittor as jt
from _helpers.rocm import native_rocm
from jittor._runtime.backend_libraries import get_library_ops
from jittor._runtime.dispatch import select_kernel




def assert_device(value, expected, dtype):
    value.sync()
    if np.size(expected):
        assert value.location() == "device"
        assert value.device_id >= 0
    assert str(value.dtype) == dtype
    tolerance = 2e-5 if dtype == "float32" else 1e-11
    np.testing.assert_allclose(value.numpy(), expected, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("dtype", ["float32"])
@pytest.mark.parametrize("batch", [(3,), (2, 3)])
@pytest.mark.parametrize("trans_a,trans_b", [(False, False), (True, False),
                                           (False, True), (True, True)])
def test_native_transposes_and_nonuniform_gradients(dtype, batch, trans_a, trans_b):
    # Binary fractions keep the fixture exact even under auto_convert_64.
    a = (np.arange(np.prod(batch) * 12).reshape(batch + (3, 4)) % 17 - 8) / 8
    b = (np.arange(np.prod(batch) * 20).reshape(batch + (4, 5)) % 13 - 6) / 8
    g = (np.arange(np.prod(batch) * 15).reshape(batch + (3, 5)) % 11 - 5) / 16
    a, b, g = (v.astype(dtype) for v in (a, b, g))
    raw_a = a.swapaxes(-1, -2).copy() if trans_a else a
    raw_b = b.swapaxes(-1, -2).copy() if trans_b else b
    x, y = jt.array(raw_a).cast(dtype), jt.array(raw_b).cast(dtype)
    output = get_library_ops("hipblas").hipblas_batched_matmul(x, y, trans_a, trans_b)
    dx, dy = jt.grad((output * jt.array(g).cast(dtype)).sum(), [x, y])
    da = g @ b.swapaxes(-1, -2)
    db = a.swapaxes(-1, -2) @ g
    assert_device(output, a @ b, dtype)
    assert_device(dx, da.swapaxes(-1, -2) if trans_a else da, dtype)
    assert_device(dy, db.swapaxes(-1, -2) if trans_b else db, dtype)


@pytest.mark.parametrize("transpose_a,transpose_b", [(False, False), (True, False),
                                                   (False, True), (True, True)])
def test_public_dispatch_with_batch_permutation_and_transpose_views(transpose_a, transpose_b):
    rng = np.random.RandomState(41)
    a = rng.normal(size=(3, 2, 3, 4)).astype("float32")
    b = rng.normal(size=(3, 2, 4, 5)).astype("float32")
    raw_a = a.swapaxes(-1, -2).copy() if transpose_a else a
    raw_b = b.swapaxes(-1, -2).copy() if transpose_b else b
    x0, y0 = jt.array(raw_a), jt.array(raw_b)
    x, y = x0.transpose((1, 0, 2, 3)), y0.transpose((1, 0, 2, 3))
    if transpose_a:
        x = x.transpose((0, 1, 3, 2))
    if transpose_b:
        y = y.transpose((0, 1, 3, 2))
    assert select_kernel("batched_matmul", x, y, False, False).__name__ == "_hipblas_batched_matmul"
    result = jt.matmul(x, y)
    g = rng.normal(size=(2, 3, 3, 5)).astype("float32")
    dx, dy = jt.grad((result * jt.array(g)).sum(), [x0, y0])
    actual_a, actual_b = a.transpose(1, 0, 2, 3), b.transpose(1, 0, 2, 3)
    da = (g @ actual_b.swapaxes(-1, -2)).transpose(1, 0, 2, 3)
    db = (actual_a.swapaxes(-1, -2) @ g).transpose(1, 0, 2, 3)
    assert_device(result, actual_a @ actual_b, "float32")
    assert_device(dx, da.swapaxes(-1, -2) if transpose_a else da, "float32")
    assert_device(dy, db.swapaxes(-1, -2) if transpose_b else db, "float32")
    np.testing.assert_array_equal(x0.numpy(), raw_a)
    np.testing.assert_array_equal(y0.numpy(), raw_b)


def test_batch_broadcast_keeps_the_existing_same_device_path():
    a = (np.arange(24).reshape(2, 1, 3, 4) / 8).astype("float32")
    b = (np.arange(60).reshape(1, 3, 4, 5) / 16).astype("float32")
    x, y = jt.array(a), jt.array(b)
    assert select_kernel("batched_matmul", x, y, False, False) is None
    result = jt.matmul(x, y)
    assert_device(result, a @ b, "float32")


@pytest.mark.parametrize("shape_a,shape_b", [((0, 3, 4), (0, 4, 5)),
                                          ((2, 0, 4), (2, 4, 5)),
                                          ((2, 3, 0), (2, 0, 5))])
def test_empty_batch_rows_and_inner_dimension(shape_a, shape_b):
    a, b = np.zeros(shape_a, dtype="float32"), np.zeros(shape_b, dtype="float32")
    assert_device(jt.matmul(jt.array(a), jt.array(b)), a @ b, "float32")


@pytest.mark.parametrize("length", [128, 512])
def test_attention_products_dispatch_to_hipblas(length):
    rng = np.random.RandomState(59)
    q = rng.normal(size=(1, 4, length, 16)).astype("float32")
    k = rng.normal(size=q.shape).astype("float32")
    v = (rng.normal(size=q.shape) / np.sqrt(length)).astype("float32")
    x, y, z = (jt.array(value) for value in (q, k, v))
    scores = jt.matmul(x, y.transpose((0, 1, 3, 2)))
    assert_device(scores, q @ k.swapaxes(-1, -2), "float32")
    output = jt.matmul(scores, z)
    assert_device(output, (q @ k.swapaxes(-1, -2)) @ v, "float32")


@pytest.mark.parametrize("policy,dtype", [("prefer16", "float16"), ("prefer_bfloat16", "bfloat16")])
def test_half_amp_uses_a_low_precision_output_provider(policy, dtype):
    x = jt.array(np.ones((2, 3, 4), dtype="float32"))
    y = jt.array(np.ones((2, 4, 5), dtype="float32"))
    with jt.flag_scope(amp_reg=getattr(jt.amp_flags, policy)):
        assert select_kernel("batched_matmul", x, y, False, False) is not None
        assert_device(jt.matmul(x, y), np.full((2, 3, 5), 4), dtype)


def test_shared_operand_accumulates_both_gradient_contributions():
    values = (np.arange(24).reshape(2, 3, 4) / 8).astype("float32")
    seed = (np.arange(18).reshape(2, 3, 3) / 16).astype("float32")
    x = jt.array(values)
    output = jt.matmul(x, x.transpose((0, 2, 1)))
    gradient = jt.grad((output * jt.array(seed)).sum(), x)
    expected = seed @ values + seed.swapaxes(-1, -2) @ values
    assert_device(gradient, expected, "float32")


def test_batched_gradient_retains_its_derivative_graph():
    a = (np.arange(24).reshape(2, 3, 4) / 8).astype("float32")
    b = (np.arange(40).reshape(2, 4, 5) / 16).astype("float32")
    seed = (np.arange(30).reshape(2, 3, 5) / 32).astype("float32")
    x, y = jt.array(a), jt.array(b)
    output = jt.matmul(x, y)
    first = jt.grad((output * jt.array(seed)).sum(), x)
    second = jt.grad(first.sum(), y)
    expected = np.broadcast_to(seed.sum(axis=1, keepdims=True), b.shape)
    assert_device(second, expected, "float32")


def test_float64_is_not_admitted_by_the_fp32_provider():
    x = jt.array64(np.ones((2, 3, 4)))
    y = jt.array64(np.ones((2, 4, 5)))
    assert select_kernel("batched_matmul", x, y, False, False) is None
    with pytest.raises(jt.JittorError, match="matching float32"):
        get_library_ops("hipblas").hipblas_batched_matmul(x, y, False, False)


@pytest.mark.parametrize("batch,m,k,n", [(255, 3, 3, 2), (257, 2, 3, 3),
                                         (263, 5, 7, 6), (259, 4, 6, 9)])
@pytest.mark.parametrize("trans_a,trans_b", [(False, False), (True, False),
                                           (False, True), (True, True)])
def test_small_fp32_products_keep_full_precision_in_no_grad(batch, m, k, n, trans_a, trans_b):
    rng = np.random.default_rng(427)
    a = rng.normal(size=(batch, m, k)).astype(np.float32)
    b = rng.normal(size=(batch, k, n)).astype(np.float32)
    a[0, 0, 0], a[1, 0, 0], a[2, 0, 0] = np.inf, -np.inf, np.nan
    b[3, 0, 0], a[3, 0, 0] = np.inf, 0
    raw_a = a.swapaxes(-1, -2).copy() if trans_a else a
    raw_b = b.swapaxes(-1, -2).copy() if trans_b else b
    owner = get_library_ops("hipblas").hipblas_batched_matmul
    with np.errstate(invalid="ignore"):
        expected = (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)
    with jt.no_grad(), jt.flag_scope(float32_matmul_precision="highest"):
        output = owner(jt.array(raw_a), jt.array(raw_b), trans_a, trans_b)
        assert_device(output, expected, "float32")
        assert output.is_stop_grad()


def test_small_fp32_products_read_changing_inputs_during_replay():
    rng = np.random.default_rng(619)
    owner = get_library_ops("hipblas").hipblas_batched_matmul
    with jt.no_grad(), jt.flag_scope(float32_matmul_precision="highest", auto_graph_replay=0):
        run = jt.capture_step(lambda x, y: owner(x, y, False, True), record=False)
        try:
            for _ in range(7):
                a = rng.normal(size=(259, 4, 5)).astype(np.float32)
                b = rng.normal(size=(259, 3, 5)).astype(np.float32)
                value = run(jt.array(a), jt.array(b))
                expected = (a.astype(np.float64) @ b.swapaxes(-1, -2).astype(np.float64)).astype(np.float32)
                assert_device(value, expected, "float32")
            assert run.refused is None and run.stats['replayed'] >= 2
        finally:
            run.invalidate()


@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16'])
@pytest.mark.parametrize('trans_a,trans_b', [(False, False), (False, True),
                                           (True, False), (True, True)])
def test_large_strided_batched_gemm_full_precision(dtype, trans_a, trans_b):
    rng = np.random.default_rng(283)
    a = rng.normal(0, .125, (2, 3, 160, 192)).astype('float32')
    b = rng.normal(0, .125, (2, 3, 192, 128)).astype('float32')
    with jt.no_grad(), jt.flag_scope(float32_matmul_precision='highest', backend_fallback='error'):
        x = jt.array(a.swapaxes(-1, -2).copy() if trans_a else a).cast(dtype).sync()
        w = jt.array(b.swapaxes(-1, -2).copy() if trans_b else b).cast(dtype).sync()
        xh, wh = x.float32().numpy(), w.float32().numpy()
        expected = (xh.swapaxes(-1, -2) if trans_a else xh).astype('float64') @ (
            wh.swapaxes(-1, -2) if trans_b else wh).astype('float64')
        op = get_library_ops('hipblas').hipblas_batched_matmul
        for _ in range(3):
            y = op(x, w, trans_a, trans_b).sync()
            assert tuple(jt.core.dispatch_context([y])) == ('rocm', jt.current_device())
            assert str(y.dtype) == dtype
            np.testing.assert_allclose(y.float32().numpy(), expected,
                                       atol=2e-6, rtol={'float32': 3e-5, 'float16': 5e-4,
                                                       'bfloat16': 4e-3}[dtype])


@pytest.mark.parametrize('rows, columns, inner', [(320, 256, 288), (512, 2048, 512)])
def test_strict_fp32_matmul_and_bias_graph_replay(rows, columns, inner):
    rng = np.random.default_rng(284)
    x = rng.uniform(-.125, .125, (rows, inner)).astype('float32')
    w = rng.uniform(-.125, .125, (columns, inner)).astype('float32')
    b = rng.uniform(-.125, .125, (columns,)).astype('float32')
    ops = get_library_ops('hipblas')
    if not hasattr(ops, 'hipblas_linear_bias'):
        pytest.skip('hipBLASLt is not installed')

    def execute(a, weight, bias):
        return (ops.hipblas_matmul(a, weight, False, True),
                ops.hipblas_linear_bias(a, weight, bias))

    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0, float32_matmul_precision='highest',
                                    backend_fallback='error'):
        for _ in range(3):
            jt.sync(execute(*map(jt.array, (x, w, b))), True)
        step = jt.capture_step(execute, record=True)
        try:
            for i in range(7):
                args = x + i / 128, w - i / 256, b + i / 64
                expected = args[0].astype('float64') @ args[1].astype('float64').T
                for y, want in zip(step(*map(jt.array, args)), (expected, expected + args[2])):
                    assert y.sync().location() == 'device'
                    np.testing.assert_allclose(y.numpy(), want, atol=3e-6, rtol=3e-5)
            assert step.refused is None and step.stats['graph'] > 0, step._graph_refused
        finally:
            step.invalidate()


# ========================================================================
# test_rocm_transpose_adjoint.py
# ========================================================================

from unittest import mock

import jittor as jt
import numpy as np
import pytest

from _helpers.convolution import transposed_convolution_reference as _reference
from _helpers.rocm import native_rocm
from jittor.backends.rocm.kernels import convolution_transpose as provider



def _call(x, weight, bias, stride, padding, extra, dilation, groups, out_spatial):
    if len(stride) == 3:
        # Same argument order as the conv_transpose3d backend registration.
        assert provider.supported3d(x, weight, out_spatial, stride, padding, dilation, groups)
        y = provider.conv_transpose3d(x, weight, out_spatial, stride, padding, dilation, groups)
        return y + bias.reshape((1, -1, 1, 1, 1))
    if len(stride) == 1:
        return jt.nn.conv_transpose1d(x, weight, bias, stride, padding, extra, groups, dilation)
    assert provider.supported(x, weight, bias, stride, padding, extra, dilation, groups)
    return jt.nn.conv_transpose2d(x, weight, bias, stride, padding, extra, groups, dilation)


@pytest.mark.parametrize('spatial,kernel,stride,padding,extra,dilation,groups,dtype', [
    ((6,), (3,), (2,), (1,), (1,), (1,), 4, 'float32'),
    ((4, 5), (3, 2), (2, 1), (1, 0), (1, 0), (1, 2), 1, 'float32'),
    ((4, 5), (2, 3), (1, 2), (0, 1), (2, 1), (3, 1), 2, 'float32'),
    ((3, 4, 2), (2, 3, 2), (1, 2, 1), (0, 1, 1), (0, 1, 1), (1, 1, 2), 2, 'float32'),
    ((3, 4, 2), (2, 2, 2), (2, 1, 1), (0, 1, 0), (1, 0, 0), (1, 2, 1), 1, 'float16'),
    ((3, 3, 4), (2, 2, 2), (1, 2, 2), (0, 1, 0), (0, 1, 1), (1, 1, 1), 4, 'bfloat16'),
])
def test_rank_grouped_transpose_values_and_gradients(spatial,kernel,stride,padding,extra,dilation,groups,dtype):
    rng = np.random.default_rng(6184)
    def values(shape):
        return rng.integers(-2, 3, shape).astype(np.float64) / 8
    x0 = values((2, 4, *spatial))
    w0 = values((4, 2, *kernel))
    y0, _, _ = _reference(x0, w0, stride, padding, extra, dilation, groups)
    b0, dy = values((2*groups,)), values(y0.shape)
    y0, dx0, dw0 = _reference(x0, w0, stride, padding, extra, dilation, groups, dy)
    # Preserve an offset view through the pack to exercise backward to storage.
    x = jt.array(np.pad(x0, [(0,0)]*(len(spatial)+1)+[(1,0)])).cast(dtype)[..., 1:]
    w = jt.array(np.ascontiguousarray(w0.swapaxes(-2,-1))).cast(dtype).transpose(-2,-1)
    b, g = jt.array(b0).cast(dtype), jt.array(dy).cast(dtype)
    y = _call(x,w,b,stride,padding,extra,dilation,groups,tuple(y0.shape[2:]))
    assert str(y.dtype) == dtype
    dx, dw, db = jt.grad((y*g).sum(), [x,w,b])
    rounded = jt.array(y0).cast(dtype).float64().numpy()
    expected_y = rounded + b0.reshape((1,len(b0),*([1]*len(spatial))))
    for a,expected in zip((y,dx,dw,db),(expected_y,dx0,dw0,dy.sum(axis=(0,*range(2,dy.ndim))))):
        assert a.sync().location() == 'device'
        # These inputs are binary fractions. Round the independently computed
        # sum to the gradient/output storage dtype before comparing.
        actual_ref = jt.array(expected).cast(a.dtype).float64().numpy()
        np.testing.assert_allclose(a.float64().numpy(), actual_ref, rtol=0, atol=1e-6)


def test_transpose_weight_input_mixed_second_derivatives():
    rng = np.random.default_rng(504)
    x0, w0 = rng.normal(size=(1,4,3,2)), rng.normal(size=(4,3,2,2))
    geom = ((1,1),(1,0),(1,0),(2,1),2)
    y0, _, _ = _reference(x0,w0,*geom)
    g0, h0, v0 = rng.normal(size=y0.shape),rng.normal(size=x0.shape),rng.normal(size=w0.shape)
    x,w,g,h,v = (jt.array(z).float32() for z in (x0,w0,g0,h0,v0))
    y = jt.nn.conv_transpose2d(x,w,None,geom[0],geom[1],geom[2],geom[4],geom[3])
    dx,dw = jt.grad((y*g).sum(),[x,w],retain_graph=True)
    hx,hw = jt.grad((dx*h).sum()+(dw*v).sum(),[x,w])
    _,expected_x,_ = _reference(x0,v0,*geom,g0)
    _,_,expected_w = _reference(h0,w0,*geom,g0)
    for a,b in [(hx,expected_x),(hw,expected_w)]:
        np.testing.assert_allclose(a.numpy(),b,atol=1e-5,rtol=1e-5)


def test_dense_transpose_with_absent_2d_vendor_and_mixed_amp():
    with jt.no_grad():
        x=jt.ones((1,2,3,3)).float32()
        w=jt.ones((2,2,2,2)).float16()
        b=jt.ones((2,)).float32()
        with mock.patch.object(provider,'get_library',return_value=None), jt.flag_scope(amp_reg=18):
            y=jt.nn.conv_transpose2d(x,w,b,2,0)
            assert y.sync().location()=='device' and str(y.dtype)=='float16'
            np.testing.assert_array_equal(y.float32().numpy(), np.full((1,2,6,6),3.0))


def test_invalid_transpose_extents_and_channels_decline():
    x=jt.ones((1,4,3,3)).float32();w=jt.ones((4,2,2,2)).float32()
    assert not provider.supported(x,w,None,(1,1),(0,0),(2,1),(2,2),1)
    assert not provider.supported(x,w,None,(1,1),(99,99),(0,0),(1,1),1)
    assert not provider.supported(x,w,None,(1,1),(0,0),(0,0),(1,1),3)


def test_large_dense_transpose_uses_bounded_device_route():
    # The legacy seven-dimensional contribution tensor would exceed 1 GiB.
    # A central delta kernel makes every element of the large result checkable.
    x0 = (np.arange(128*128, dtype=np.float32).reshape(1,1,128,128) % 7) / 8
    x0 = np.broadcast_to(x0, (2,64,128,128)).copy()
    w0 = np.zeros((64,16,3,3), np.float32)
    w0[:,:,1,1] = 1
    with jt.no_grad():
        y=jt.nn.conv_transpose2d(jt.array(x0).float16(), jt.array(w0).float16(), None, 2, 1, 1)
        expected=np.zeros((2,16,256,256), np.float32)
        expected[:,:,::2,::2]=x0.sum(axis=1,keepdims=True)
        assert y.sync().location() == 'device'
        np.testing.assert_array_equal(y.float32().numpy(), expected)


def test_empty_batch_transpose_has_zero_weight_gradient():
    x=jt.empty((0,4,5,6),dtype='float32')
    w=jt.ones((4,2,3,3),dtype='float32')
    y=jt.nn.conv_transpose2d(x,w,None,2,1,1,2)
    assert tuple(y.shape)==(0,4,10,12)
    dw=jt.grad(y.sum(),w)
    np.testing.assert_array_equal(dw.numpy(),np.zeros(tuple(w.shape),np.float32))


def test_transpose_fp64_admission_matches_device_arithmetic():
    from jittor.backends.rocm.kernels.convolution3d import precision_supported
    x = jt.ones((1,2,3,3)).float64()
    weight = jt.ones((2,1,2,2)).float64()
    geom = ((1,1),(0,0),(0,0),(1,1),1)
    assert provider.supported(x, weight, None, *geom) == precision_supported(x, weight)
    assert provider.supported(x.float32(), weight.float32(), jt.ones((1,)).float64(), *geom) == precision_supported(x, weight)
    vol = x.unsqueeze(2)
    assert provider.supported3d(vol, weight.unsqueeze(2), (1,4,4), (1,1,1), (0,0,0), (1,1,1), 1) == precision_supported(x, weight)


def test_transpose_large_spatial_parameters_on_small_storage():
    # The central tap lands in the input. Neighbor taps lie more than INT_MAX
    # away, so an int32 coordinate accumulator would read the wrong values.
    step = 1 << 31
    x = jt.array(np.array([1.,2.,3.,4.],dtype=np.float32).reshape(1,1,2,2))
    w = jt.ones((1,1,3,3)).float32()
    y = jt.nn.conv_transpose2d(x,w,None,1,step,0,1,step)
    np.testing.assert_array_equal(y.numpy(), x.numpy())
    dx,dw = jt.grad(y.sum(),[x,w])
    np.testing.assert_array_equal(dx.numpy(), np.ones((1,1,2,2),np.float32))
    expected = np.zeros((1,1,3,3),np.float32)
    expected[:,:,1,1] = 10
    np.testing.assert_array_equal(dw.numpy(), expected)


# ========================================================================
# test_rocm_row_batch.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt

from _helpers.rocm import native_rocm
from jittor._runtime.backend_libraries import get_library_ops



def _cast_reference(x, dtype):
    if dtype == 'float32':
        return x.astype('float32', copy=False)
    if dtype == 'float16':
        return x.astype('float16').astype('float32')
    # Reference round-to-nearest-even for the finite, dyadic fixtures.
    bits = x.astype('float32', copy=False).view('uint32')
    return ((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000).view('float32')


def _assert_device_equal(actual, expected, dtype):
    actual.sync()
    assert actual.location() == 'device'
    assert tuple(jt.core.dispatch_context([actual])) == ('rocm', jt.current_device())
    assert str(actual.dtype) == dtype
    np.testing.assert_array_equal(actual.float32().numpy(), _cast_reference(expected, dtype))


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
@pytest.mark.parametrize('rows,inner,cols', [
    (2048, 3072, 1024), (1536, 3072, 1024), (1024, 2048, 1024),
    (2048, 1792, 768), (1025, 2048, 1024),
])
def test_narrow_training_row_batch_forward_and_vjp(dtype, rows, inner, cols):
    rng = np.random.default_rng(171)
    # Dyadic values make every accumulator exactly representable in FP32, so
    # we can check the original narrow output rounding and VJP bit-for-bit.
    shape = (rows // 128, 128, inner) if rows % 128 == 0 else (rows, inner)
    raw = rng.integers(-8, 9, size=shape).astype('float32') / 32
    weight = rng.integers(-8, 9, size=(cols, inner)).astype('float32') / 32
    upstream = rng.integers(-8, 9, size=shape[:-1] + (cols,)).astype('float32') / 32
    w = jt.array(weight).cast(dtype).start_grad()
    matmul = get_library_ops('hipblas').hipblas_matmul
    with jt.flag_scope(auto_graph_replay=0), jt.enable_grad():
        for i in range(7):
            values = raw + np.float32(i % 3) / 32
            x = jt.array(values).cast(dtype).start_grad()
            result = matmul(x, w, False, True)
            assert not result.is_stop_grad()
            expected = values @ weight.T
            _assert_device_equal(result, expected, dtype)
            if i in (2, 6):
                dx, dw = jt.grad((result.float32() * jt.array(upstream)).sum(), [x, w])
                _assert_device_equal(dx, upstream @ weight, dtype)
                _assert_device_equal(dw, upstream.reshape(-1, cols).T @ values.reshape(-1, inner), dtype)
        np.testing.assert_array_equal(w.float32().numpy(), weight)


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
def test_row_batch_lazy_released_training_graph(dtype):
    rng = np.random.default_rng(174)
    raw = rng.integers(-4, 5, size=(1024, 2048)).astype('float32') / 32
    weight = rng.integers(-4, 5, size=(1024, 2048)).astype('float32') / 32
    w = jt.array(weight).cast(dtype).stop_grad()
    matmul = get_library_ops('hipblas').hipblas_matmul
    with jt.flag_scope(auto_graph_replay=0, auto_flush_ops=0, async_flush_ops=0), jt.enable_grad():
        for i in range(6):
            values = raw + np.float32(i % 3) / 32
            x = jt.array(values).cast(dtype).start_grad()
            # Do not hold the intermediate or materialize it before backward.
            # Its saved value is needed by the derivative of the square.
            loss = matmul(x, w, False, True).float32().sqr().sum()
            dx, = jt.grad(loss, [x], retain_graph=False)
            upstream = _cast_reference(2 * _cast_reference(values @ weight.T, dtype), dtype)
            _assert_device_equal(dx, upstream @ weight, dtype)


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
def test_narrow_training_row_batch_graph_replay(dtype):
    rng = np.random.default_rng(173)
    rows, cols, inner = 1024, 1024, 2048
    raw = rng.integers(-4, 5, size=(rows, inner)).astype('float32') / 32
    weight = rng.integers(-4, 5, size=(cols, inner)).astype('float32') / 32
    w = jt.array(weight).cast(dtype).start_grad()
    matmul = get_library_ops('hipblas').hipblas_matmul
    with jt.enable_grad(), jt.flag_scope(auto_graph_replay=0):
        # Settle the ordinary-call timing plan before capture. The same
        # geometry must subsequently accept fresh operands in the graph.
        for _ in range(7):
            x = jt.array(raw).cast(dtype).start_grad()
            matmul(x, w, False, True).sync()
        step = jt.capture_step(lambda x, y: matmul(x, y, False, True), record=True)
        try:
            for i in range(7):
                data = raw + np.float32(i) / 32
                x = jt.array(data).cast(dtype).start_grad()
                _assert_device_equal(step(x, w), data @ weight.T, dtype)
            assert step.refused is None
            assert step.stats['graph'] > 0, step._graph_refused
        finally:
            step.invalidate()


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
def test_row_batch_preserves_fp32_accumulator_and_inference_boundary(dtype):
    rng = np.random.default_rng(172)
    shape, cols = (1024, 2048), 1024
    raw = rng.integers(-4, 5, size=shape).astype('float32') / 32
    weight = rng.integers(-4, 5, size=(cols, shape[-1])).astype('float32') / 32
    expected = raw @ weight.T
    matmul = get_library_ops('hipblas').hipblas_matmul
    with jt.no_grad():
        x, w = (jt.array(z).cast(dtype) for z in (raw, weight))
        _assert_device_equal(matmul(x, w, False, True), expected, dtype)
        wide = matmul(x, w, False, True, True)
        wide.sync()
        assert tuple(jt.core.dispatch_context([wide])) == ('rocm', jt.current_device())
        assert str(wide.dtype) == 'float32'
        np.testing.assert_array_equal(wide.numpy(), expected)


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
@pytest.mark.parametrize('trans_a,trans_b', [(False, False), (False, True), (True, False)])
@pytest.mark.parametrize('view', ['dense', 'offset', 'strided'])
def test_mixed_output_odd_gemm_values_and_vjp(dtype, trans_a, trans_b, view):
    rng = np.random.default_rng(81)
    rows, cols, inner = (65, 257, 1025) if view == 'dense' else (3, 11, 17)

    def operand(shape):
        raw = rng.integers(-3, 4, shape).astype('float32') / 64
        if view == 'strided':
            packed = np.repeat(raw, 2, axis=1)
            return raw, jt.array(packed).cast(dtype)[:, ::2].start_grad()
        if view == 'offset':
            packed = np.concatenate((np.zeros(1, dtype='float32'), raw.ravel()))
            return raw, jt.array(packed).cast(dtype)[1:].reshape(shape).start_grad()
        return raw, jt.array(raw).cast(dtype).start_grad()

    with jt.enable_grad(), jt.flag_scope(amp_reg=0, auto_graph_replay=0):
        a, x = operand((inner, rows) if trans_a else (rows, inner))
        b, w = operand((cols, inner) if trans_b else (inner, cols))
        lhs, rhs = (a.T if trans_a else a), (b.T if trans_b else b)
        seed = rng.integers(-2, 3, (rows, cols)).astype('float32') / 64
        y = get_library_ops('hipblas').hipblas_matmul(x, w, trans_a, trans_b, True)
        dx, dw = jt.grad((y * jt.array(seed)).sum(), [x, w])
        assert str(y.dtype) == 'float32'
        _assert_device_equal(y, lhs @ rhs, 'float32')
        da, db = seed @ rhs.T, lhs.T @ seed
        _assert_device_equal(dx, da.T if trans_a else da, dtype)
        _assert_device_equal(dw, db.T if trans_b else db, dtype)


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16', 'float32'])
@pytest.mark.parametrize('m,k,n', [(1,1024,1025),(1,1536,2049),(1,2048,1023),
                                   (1,1025,1025),(1,1040,257),(2,1024,1025),(4,3072,259),(8,512,513)])
def test_decode_gemv_values(dtype, m, k, n):
    rng = np.random.default_rng(440)
    x, w, b = [rng.integers(-8, 9, shape).astype('float32') / 32
               for shape in ((m,k),(n,k),(n,))]
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0, float32_matmul_precision='highest'):
        xj, wj, bj = [jt.array(a).cast(dtype) for a in (x,w,b)]
        expected = x @ w.T
        _assert_device_equal(get_library_ops('hipblas').hipblas_matmul(xj,wj,False,True), expected, dtype)
        _assert_device_equal(jt.nn.linear(xj,wj,bj), expected+b, dtype)


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
def test_decode_gemv_graph_replay(dtype):
    rng = np.random.default_rng(441)
    x, w = [rng.integers(-8, 9, shape).astype('float32') / 32
            for shape in ((1,1024),(1025,1024))]
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0):
        matmul = get_library_ops('hipblas').hipblas_matmul
        wj = jt.array(w).cast(dtype)
        step = jt.capture_step(lambda a,b: matmul(a,b,False,True), record=True)
        try:
            for i in range(6):
                a = x + i/32
                _assert_device_equal(step(jt.array(a).cast(dtype),wj), a@w.T, dtype)
            assert step.refused is None
            assert step.stats['graph'] > 0, step._graph_refused
        finally:
            step.invalidate()


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
def test_mixed_output_and_biased_linear_capture_read_live_operands(dtype):
    rng = np.random.default_rng(82)
    rows, cols, inner = 65, 257, 1025
    raw, weight, bias = (rng.integers(-3, 4, shape).astype('float32') / 64
                         for shape in [(rows, inner), (cols, inner), (cols,)])
    ops = get_library_ops('hipblas')
    if not hasattr(ops, 'hipblas_linear_bias'):
        pytest.skip('hipBLASLt is not installed')

    def run(x, w, b):
        return (ops.hipblas_matmul(x, w, False, True, True), ops.hipblas_linear_bias(x, w, b))

    with jt.no_grad(), jt.flag_scope(amp_reg=0, auto_graph_replay=0):
        w = jt.array(weight).cast(dtype)
        step = jt.capture_step(run, record=True)
        try:
            for i in range(6):
                data, shift = raw + i / 64, bias - i / 64
                wide, biased = step(jt.array(data).cast(dtype), w, jt.array(shift).cast(dtype))
                assert str(wide.dtype) == 'float32'
                expected = data @ weight.T
                _assert_device_equal(wide, expected, 'float32')
                _assert_device_equal(biased, expected + shift, dtype)
            assert step.refused is None
            assert step.stats['graph'] > 0, step._graph_refused
        finally:
            step.invalidate()


# ========================================================================
# test_rocm_grouped_forward.py
# ========================================================================

import numpy as np
import pytest

import jittor as jt
from _helpers.rocm import native_rocm
from jittor._runtime.backend_libraries import get_library_ops
from jittor.backends.rocm.kernels import convolution



def reference_grouped(x, w, stride, padding, dilation, groups):
    n, ci, ih, iw = x.shape
    co, cg, kh, kw = w.shape
    oh = (ih + 2*padding[0] - dilation[0]*(kh-1) - 1)//stride[0]+1
    ow = (iw + 2*padding[1] - dilation[1]*(kw-1) - 1)//stride[1]+1
    # Small dyadic inputs keep the sums exactly representable even when the
    # implementation chooses a different FP32 accumulation order.
    out = np.zeros((n, co, oh, ow), dtype=np.float64)
    for g in range(groups):
        dest = slice(g*(co//groups), (g+1)*(co//groups))
        src = slice(g*cg, (g+1)*cg)
        for i in range(oh):
            for j in range(ow):
                for a in range(kh):
                    h = i*stride[0] - padding[0] + a*dilation[0]
                    if h < 0 or h >= ih:
                        continue
                    for b in range(kw):
                        k = j*stride[1] - padding[1] + b*dilation[1]
                        if 0 <= k < iw:
                            out[:,dest,i,j] += x[:,src,h,k] @ w[dest,:,a,b].T
    return out


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
@pytest.mark.parametrize('groups,stride,padding,dilation,bias', [
    (2,(1,1),(1,0),(1,1),False), (4,(2,1),(2,1),(2,1),True)])
def test_grouped_inference_reference_and_live_operands(dtype, groups, stride, padding, dilation, bias):
    if getattr(get_library_ops('hipblas'), 'miopen_conv2d', None) is None:
        pytest.skip('MIOpen library unavailable')
    rng = np.random.default_rng(231)
    raw = rng.integers(-8,9,(2,8,8,9)).astype('float32')/8
    weights = rng.integers(-8,9,(12,8//groups,3,2)).astype('float32')/8
    biases = rng.integers(-8,9,(12,)).astype('float32')/4
    with jt.no_grad():
        x, w, b = [jt.array(v).cast(dtype) for v in (raw, weights, biases)]
        for factor in (1, -2):
            if factor != 1:
                w.assign(jt.array(weights*factor).cast(dtype))
            y = jt.nn.conv2d(x,w,b if bias else None,stride,padding,dilation,groups)
            if not bias:
                assert y._producer_name() == 'miopen_conv2d'
            y.sync()
            assert y.location() == 'device' and str(y.dtype) == dtype and not y.requires_grad
            expected = reference_grouped(raw.astype('float64'), (weights*factor).astype('float64'), stride, padding, dilation, groups)
            # Torch grouped Conv preserves the narrow operation's output type.
            expected = jt.array(expected.astype('float32')).cast(dtype).float32().numpy()
            if bias:
                expected = jt.array(expected + biases[None,:,None,None]).cast(dtype).float32().numpy()
            np.testing.assert_allclose(y.float32().numpy(),expected,rtol=0,atol=0)


def test_narrow_grouped_predicate_and_library_miss(monkeypatch):
    from jittor._runtime import backend_libraries
    x = jt.ones((1,8,5,5)).half()
    w = jt.ones((12,4,3,3)).half()
    args = ((1,1),(1,1),(1,1),2)
    with jt.no_grad():
        assert convolution._narrow_grouped_shape(x,w,None,*args) == (1,12,5,5)
        assert convolution._narrow_grouped_shape(x,w.float32(),None,*args) is None
        assert convolution._narrow_grouped_shape(x,w,None,*args[:-1],3) is None
        with jt.flag_scope(amp_reg=18):
            assert convolution._narrow_grouped_shape(x,w,None,*args) is None
        # Simulate an SDK without the original 2-D MIOpen entry. The installed
        # device convolution can still run through its general 3-D direction.
        volume = backend_libraries.get_library_ops('hipblas').rocm_conv3d
        from types import SimpleNamespace
        monkeypatch.setattr(backend_libraries, 'get_library_ops', lambda name: SimpleNamespace(rocm_conv3d=volume))
        y = jt.nn.conv2d(x,w,padding=1,groups=2)
        value = y.float32().numpy()
        np.testing.assert_array_equal(value[:,:,2,2], np.full((1,12),36.))
    with jt.flag_scope(no_grad=0):
        x.start_grad()
        assert convolution._narrow_grouped_shape(x,w,None,*args) is None
