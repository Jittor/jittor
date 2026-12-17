"""ROCm MIOpen/hipBLAS 2D/3D/transpose/causal convolution tests."""

import pytest
import jittor as jt

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


# ========================================================================
# test_rocm_convolution.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm
from jittor._runtime.dispatch import select_kernel



def reference(x, w, bias, stride, padding, dilation, seed=None):
    n, c, h, width = x.shape
    oc, _, kh, kw = w.shape
    sh, sw = stride; ph, pw = padding; dh, dw = dilation
    oh = (h + 2*ph - dh*(kh-1) - 1)//sh + 1
    ow = (width + 2*pw - dw*(kw-1) - 1)//sw + 1
    output = np.zeros((n, oc, oh, ow), dtype='float64')
    dx, dwgt = np.zeros_like(x, dtype='float64'), np.zeros_like(w, dtype='float64')
    for i in range(oh):
        for j in range(ow):
            for r in range(kh):
                for s in range(kw):
                    hi, wi = i*sh-ph+r*dh, j*sw-pw+s*dw
                    if not (0 <= hi < h and 0 <= wi < width):
                        continue
                    output[:, :, i, j] += x[:, :, hi, wi] @ w[:, :, r, s].T
                    if seed is not None:
                        dx[:, :, hi, wi] += seed[:, :, i, j] @ w[:, :, r, s]
                        dwgt[:, :, r, s] += seed[:, :, i, j].T @ x[:, :, hi, wi]
    if bias is not None:
        output += bias.reshape(1, oc, 1, 1)
    return output, dx, dwgt


@pytest.mark.parametrize('stride,padding,dilation', [((1,1),(1,1),(1,1)),
    ((2,1),(1,0),(1,1)), ((1,2),(2,1),(2,1))])
@pytest.mark.parametrize('with_bias', [False, True])
def test_public_forward_and_nonuniform_input_weight_bias_gradients(stride, padding, dilation, with_bias):
    rng = np.random.RandomState(113)
    raw = rng.normal(size=(2, 3, 7, 8)).astype('float32')/4
    weights = rng.normal(size=(4, 3, 3, 2)).astype('float32')/4
    biases = rng.normal(size=4).astype('float32')/4 if with_bias else None
    expected, _, _ = reference(raw, weights, biases, stride, padding, dilation)
    seed = rng.normal(size=expected.shape).astype('float32')
    expected, dx, dw = reference(raw, weights, biases, stride, padding, dilation, seed)
    x, w = jt.array(raw), jt.array(weights)
    b = jt.array(biases) if with_bias else None
    assert select_kernel('conv2d', x, w, b, stride, padding, dilation, 1) is not None
    out = jt.nn.conv2d(x, w, b, stride, padding, dilation)
    targets = [x, w] + ([b] if with_bias else [])
    grads = jt.grad((out * jt.array(seed)).sum(), targets)
    wanted = [dx, dw] + ([seed.sum((0,2,3))] if with_bias else [])
    for value, truth in [(out, expected)] + list(zip(grads, wanted)):
        value.sync()
        assert value.location() == 'device'
        np.testing.assert_allclose(value.numpy(), truth, rtol=3e-5, atol=3e-5)
    np.testing.assert_array_equal(x.numpy(), raw)
    np.testing.assert_array_equal(w.numpy(), weights)


def test_noncontiguous_inputs_and_second_derivative():
    rng = np.random.RandomState(114)
    raw = rng.normal(size=(2, 3, 6, 5)).astype('float32')/8
    weights = rng.normal(size=(4, 3, 3, 3)).astype('float32')/8
    base = jt.array(raw.transpose(0,1,3,2).copy())
    x = base.transpose((0,1,3,2))
    w = jt.array(weights)
    out = jt.nn.conv2d(x, w, padding=1)
    first = jt.grad(out.sqr().sum(), w)
    second = jt.grad(first.sum(), w)
    # Hessian-vector product for ||Conv(x,w)||^2: 2 A^T A applied to ones.
    ones, _, _ = reference(raw, np.ones_like(weights), None, (1,1), (1,1), (1,1))
    _, _, expected = reference(raw, weights, None, (1,1), (1,1), (1,1), 2*ones)
    second.sync()
    assert second.location() == 'device'
    np.testing.assert_allclose(second.numpy(), expected, rtol=3e-5, atol=3e-5)
    np.testing.assert_array_equal(base.numpy(), raw.transpose(0,1,3,2))


def test_grouped_and_amp_use_the_supported_device_path():
    from jittor.backends.rocm.kernels.convolution import supported
    x, w = jt.ones((1, 4, 5, 5)), jt.ones((4, 2, 3, 3))
    assert supported(x, w, groups=2)
    y = jt.nn.conv2d(x, w, padding=1, groups=2)
    y.sync()
    assert y.location() == 'device'
    x, w = jt.ones((1, 4, 5, 5)), jt.ones((4, 4, 3, 3))
    with jt.flag_scope(amp_reg=18):
        assert supported(x, w)


def test_noncontiguous_weight_and_bias_values_and_base_gradients():
    rng = np.random.RandomState(117)
    raw = rng.normal(size=(2,3,5,6)).astype('float32')/8
    weights = rng.normal(size=(4,3,3,2)).astype('float32')/8
    biases = rng.normal(size=8).astype('float32')/8
    x = jt.array(raw)
    weight_base = jt.array(weights.transpose(0,1,3,2).copy())
    w = weight_base.transpose((0,1,3,2))
    bias_base = jt.array(biases)
    b = bias_base[::2]
    out = jt.nn.conv2d(x,w,b,padding=1)
    truth, _, _ = reference(raw,weights,biases[::2],(1,1),(1,1),(1,1))
    seed = rng.normal(size=truth.shape).astype('float32')
    _, dx, dw = reference(raw,weights,biases[::2],(1,1),(1,1),(1,1),seed)
    gradients = jt.grad((out*jt.array(seed)).sum(),[x,weight_base,bias_base])
    db = np.zeros_like(biases);db[::2] = seed.sum((0,2,3))
    for actual,expected in [(out,truth),(gradients[0],dx),
            (gradients[1],dw.transpose(0,1,3,2)),(gradients[2],db)]:
        actual.sync()
        assert actual.location()=='device'
        np.testing.assert_allclose(actual.numpy(),expected,rtol=3e-5,atol=3e-5)
    np.testing.assert_array_equal(weight_base.numpy(),weights.transpose(0,1,3,2))
    np.testing.assert_array_equal(bias_base.numpy(),biases)


def test_workspace_and_blas_limits_decline_without_allocating():
    from types import SimpleNamespace
    from jittor.backends.rocm.kernels.convolution import supports_fast_path as supported
    def metadata(shape):
        return SimpleNamespace(ndim=4,dtype='float32',shape=shape,
                               _storage_is_contiguous=lambda: True)
    # One im2col column is itself too large to fit even a single tile.
    assert not supported(metadata((1,8000000,3,3)),metadata((1,8000000,3,3)))
    assert not supported(metadata((1,2147483648,1,1)),metadata((1,2147483648,1,1)))
    assert not supported(metadata((0,3,65536,65536)),metadata((4,3,1,1)))
    assert not supported(metadata((0,3,2147483648,1)),metadata((4,3,1,1)))
    assert supported(metadata((1,64,32,32)),metadata((64,64,3,3)),padding=1)


@pytest.mark.parametrize('batch,kh,stride,padding,dilation', [
    (1, 3, (1, 1), (1, 1), (1, 1)), (4, 3, (2, 1), (1, 0), (1, 1)),
    (2, 3, (1, 2), (2, 1), (2, 1)), (4, 1, (1, 1), (0, 0), (2, 3)),
    (2, 1, (2, 1), (1, 0), (1, 1)),
])
@pytest.mark.parametrize('with_bias', [False, True])
def test_native_inference_batched_nchw_and_pointwise(batch, kh, stride, padding, dilation, with_bias):
    rng = np.random.RandomState(126)
    raw = rng.normal(size=(batch, 3, 7, 8)).astype('float32')/4
    weights = rng.normal(size=(4, 3, kh, kh)).astype('float32')/4
    biases = rng.normal(size=8).astype('float32')/4
    expected, _, _ = reference(raw, weights, biases[::2] if with_bias else None,
                               stride, padding, dilation)
    with jt.no_grad():
        base = jt.array(raw.transpose(0, 1, 3, 2).copy())
        x = base.transpose((0, 1, 3, 2))
        w, bb = jt.array(weights), jt.array(biases)
        out = jt.nn.conv2d(x, w, bb[::2] if with_bias else None, stride, padding, dilation)
        out.sync()
        assert out.location() == 'device' and out._storage_is_contiguous()
        assert not out.requires_grad
        np.testing.assert_allclose(out.numpy(), expected, rtol=3e-5, atol=3e-5)
        np.testing.assert_array_equal(base.numpy(), raw.transpose(0, 1, 3, 2))
        np.testing.assert_array_equal(w.numpy(), weights)
        np.testing.assert_array_equal(bb.numpy(), biases)


@pytest.mark.parametrize("batch,channels", [(1,128), (2,64)])
def test_native_inference_tiles_large_workspace(batch, channels):
    from jittor.backends.rocm.kernels.convolution import supported
    height = width = 256
    multipliers = np.arange(1, batch+1, dtype="float32")
    bias_values = np.arange(4, dtype="float32")
    with jt.no_grad():
        x = jt.ones((batch, channels, height, width)) * jt.array(multipliers).reshape((batch,1,1,1))
        w = jt.ones((4, channels, 3, 3))
        b = jt.array(bias_values)
        assert supported(x,w,b,padding=1)
        assert select_kernel("conv2d",x,w,b,(1,1),(1,1),(1,1),1) is not None
        out = jt.nn.conv2d(x,w,b,padding=1)
        out.sync()
        assert out.location() == "device" and not out.requires_grad
        rows = np.full(height,3,dtype="float32")
        cols = np.full(width,3,dtype="float32")
        rows[[0,-1]] = 2
        cols[[0,-1]] = 2
        valid = rows[:,None]*cols[None,:]
        expected = multipliers[:,None,None,None]*channels*valid[None,None,:,:]+bias_values[None,:,None,None]
        np.testing.assert_array_equal(out.numpy(),expected)
    with jt.flag_scope(no_grad=0):
        x.start_grad()
        w.start_grad()
        assert supported(x,w,b,padding=1)
        assert select_kernel("conv2d",x,w,b,(1,1),(1,1),(1,1),1) is not None


def test_large_training_stem_admits_bounded_miopen_plan():
    from jittor._runtime.backend_libraries import get_library_ops
    if getattr(get_library_ops('hipblas'), 'miopen_conv2d', None) is None:
        pytest.skip('MIOpen provider unavailable')
    # The full im2col matrix would be 450 MiB. On a MIOpen-capable
    # provider do not bypass its bounded solution admission in training.
    x = jt.ones((64, 3, 224, 224)).start_grad()
    w = jt.ones((64, 3, 7, 7)).start_grad()
    args = (x, w, None, (2,2), (3,3), (1,1), 1)
    assert select_kernel('conv2d', *args) is not None
    y = jt.nn.conv2d(*args)
    dx, dw = jt.grad(y.sum(), (x,w))
    for tensor in (y,dx,dw):
        tensor.sync()
        assert tensor.location() == 'device'
    # Analytic oracle for all-ones input and weights, independent of Jittor.
    indexes = 2*np.arange(112)[:,None] - 3 + np.arange(7)[None,:]
    valid = (indexes >= 0) & (indexes < 224)
    valid_taps = valid.sum(axis=1)
    cover = np.bincount(indexes[valid], minlength=224)
    valid_positions = valid.sum(axis=0)
    np.testing.assert_allclose(y[0,0].numpy(), 3*valid_taps[:,None]*valid_taps[None,:], atol=1e-5, rtol=0)
    np.testing.assert_allclose(dx[0,0].numpy(), 64*cover[:,None]*cover[None,:], atol=1e-5, rtol=0)
    np.testing.assert_allclose(dw[0,0].numpy(), 64*valid_positions[:,None]*valid_positions[None,:], atol=0.5, rtol=1e-6)


def test_native_inference_zero_batch_and_reused_workspace():
    with jt.no_grad():
        w = jt.ones((4, 3, 3, 3))
        empty = jt.nn.conv2d(jt.zeros((0, 3, 5, 7)), w, padding=1)
        empty.sync()
        assert tuple(empty.shape) == (0, 4, 5, 7)
        # Keep several outputs alive before syncing, exercising stream-ordered
        # workspace reuse without one output's columns corrupting another's.
        inputs = [np.full((2, 3, 5, 7), value, dtype='float32') for value in (1, 3, -2)]
        outputs = [jt.nn.conv2d(jt.array(x), w, padding=1) for x in inputs]
        jt.sync_all(True)
        for raw, out in zip(inputs, outputs):
            expected, _, _ = reference(raw, np.ones((4, 3, 3, 3)), None, (1, 1), (1, 1), (1, 1))
            assert out.location() == 'device'
            np.testing.assert_array_equal(out.numpy(), expected)


def test_native_selection_matches_python_convolution_predicate():
    from jittor.backends.rocm.kernels.convolution import supported
    with jt.no_grad():
        x, w, b = jt.ones((2, 4, 7, 9)), jt.ones((6, 4, 3, 3)), jt.zeros(6)
        for amp in (0, 18):
            for stride, padding, dilation, groups in [
                (1, 1, 1, 1), ((2, 1), (1, 0), (1, 1), 1),
                ([1, 2], [2, 1], [2, 1], 1), (1, 1, 1, 2), (1, 0, 4, 1),
            ]:
                with jt.flag_scope(amp_reg=amp):
                    expected = supported(x, w, b, stride, padding, dilation, groups)
                    assert (select_kernel('conv2d', x, w, b, stride, padding, dilation, groups) is not None) == expected
        empty = jt.zeros((0, 4, 65536, 65536))
        pointwise = jt.ones((6, 4, 1, 1))
        assert supported(empty, pointwise)
        out = jt.nn.conv2d(empty, pointwise)
        assert tuple(out.sync().shape) == (0, 6, 65536, 65536)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_low_precision_convolution_uses_native_gemm(dtype):
    rng = np.random.RandomState(184)
    with jt.no_grad():
        x = jt.array(rng.normal(size=(2, 3, 7, 8)).astype("float32") / 4).cast(dtype)
        w = jt.array(rng.normal(size=(4, 3, 3, 2)).astype("float32") / 4).cast(dtype)
        b = jt.array(rng.normal(size=4).astype("float32") / 4).cast(dtype)
        xh, wh, bh = (v.numpy().astype("float32") for v in (x, w, b))
        expected, _, _ = reference(xh, wh, bh, (2, 1), (1, 0), (1, 1))
        assert select_kernel("conv2d", x, w, b, (2, 1), (1, 0), (1, 1), 1) is not None
        y = jt.nn.conv2d(x, w, b, stride=(2, 1), padding=(1, 0))
        y.sync()
        assert y.location() == "device" and str(y.dtype) == dtype
        np.testing.assert_allclose(y.numpy(), expected, rtol=0.012, atol=0.003)


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
@pytest.mark.parametrize('length,padding', [(5, 0), (64, 3)])
def test_depthwise_conv1d_qwen_geometry_and_determinism(dtype, length, padding):
    # Qwen3.8-27B projects two sets of 16 key heads and 48 value heads of
    # width 128 before the four-tap causal convolution.
    channels = (2 * 16 + 48) * 128
    rng = np.random.default_rng(328)
    raw = rng.integers(-16, 17, size=(1, length, channels)).astype('float32') / 16
    weights = rng.integers(-16, 17, size=(channels, 1, 4)).astype('float32') / 16
    padded = np.pad(raw.transpose(0, 2, 1), ((0, 0), (0, 0), (padding, padding)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, 4, axis=-1)
    expected = (windows * weights[None, :, :, :]).sum(axis=-1)
    with jt.no_grad():
        x = jt.array(raw).cast(dtype).transpose(0, 2, 1)
        w = jt.array(weights).cast(dtype)
        assert select_kernel('conv2d', x.unsqueeze(-1), w.unsqueeze(-1), None,
                             (1, 1), (padding, 0), (1, 1), channels) is not None
        expected = jt.array(expected).cast(dtype).float32().numpy()
        for _ in range(5):
            y = jt.nn.conv1d(x, w, padding=padding, groups=channels)
            y.sync()
            assert y.location() == 'device' and str(y.dtype) == dtype
            assert not y.requires_grad
            np.testing.assert_array_equal(y.float32().numpy(), expected)


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
def test_depthwise_conv2d_bias_strides_padding_and_dilation(dtype):
    rng = np.random.default_rng(529)
    raw = rng.integers(-12, 13, size=(2, 3, 7, 8)).astype('float32') / 16
    weights = rng.integers(-12, 13, size=(3, 1, 2, 3)).astype('float32') / 16
    bias = np.array([0.125, -0.5, 0.75], dtype='float32')
    stride, padding, dilation = (2, 1), (1, 2), (2, 1)
    padded = np.pad(raw, ((0, 0), (0, 0), (1, 1), (2, 2)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(2, 3))
    windows = windows[:, :, ::2, :, ::2, :]
    expected = (windows * weights[:, 0, :, :][None, :, None, None, :, :]).sum(axis=(-2, -1))
    expected += bias[None, :, None, None]
    with jt.no_grad():
        x, w, b = (jt.array(t).cast(dtype) for t in (raw, weights, bias))
        args = (x, w, b, stride, padding, dilation, 3)
        assert select_kernel('conv2d', *args) is not None
        general = select_kernel('conv2d', *args, _depthwise_fast_path=False)
        assert general is not None and general is not select_kernel('conv2d', *args)
        via_library = jt.nn.conv2d(*args, _depthwise_fast_path=False)
        np.testing.assert_allclose(via_library.float32().numpy(), expected,
                                   rtol=.008 if dtype == 'bfloat16' else .002, atol=.004)
        y = jt.nn.conv2d(*args)
        y.sync()
        assert y.location() == 'device' and str(y.dtype) == dtype
        np.testing.assert_array_equal(y.float32().numpy(), jt.array(expected).cast(dtype).float32().numpy())


@pytest.mark.parametrize('kernel', [5, 7])
@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
def test_large_depthwise_inference_stays_on_native_path(kernel, dtype):
    rng = np.random.default_rng(530)
    raw = rng.integers(-8, 9, size=(2, 3, 11, 12)).astype('float32')/16
    weight = rng.integers(-8, 9, size=(3, 1, kernel, kernel)).astype('float32')/16
    bias = np.array([0.125, -0.5, 0.75], dtype='float32')
    stride, padding, dilation = (2, 1), (kernel//2, kernel//2), (1, 1)
    expected = np.concatenate([
        reference(raw[:, i:i+1], weight[i:i+1], bias[i:i+1], stride, padding, dilation)[0]
        for i in range(3)], axis=1)
    with jt.no_grad():
        x, w, b = (jt.array(t).cast(dtype) for t in (raw, weight, bias))
        args = (x, w, b, stride, padding, dilation, 3)
        assert select_kernel('conv2d', *args) is not None
        y = jt.nn.conv2d(*args)
        y.sync()
        assert y.location() == 'device' and not y.requires_grad
        np.testing.assert_array_equal(y.float32().numpy(), jt.array(expected.astype('float32')).cast(dtype).float32().numpy())


@pytest.mark.parametrize('stride,padding,dilation', [((2,1),(1,2),(1,2)), ((1,1),(0,0),(1,1))])
def test_grouped_fp32_inference_contracts_per_group(stride, padding, dilation):
    rng = np.random.default_rng(531)
    raw = rng.normal(size=(2, 6, 9, 8)).astype('float32')/8
    weight = rng.normal(size=(8, 3, 3, 2)).astype('float32')/8
    bias = rng.normal(size=8).astype('float32')/8
    expected = np.concatenate([
        reference(raw[:, g*3:(g+1)*3], weight[g*4:(g+1)*4], bias[g*4:(g+1)*4],
                  stride, padding, dilation)[0] for g in range(2)], axis=1)
    with jt.no_grad():
        x = jt.array(raw.transpose((0, 1, 3, 2)).copy()).transpose((0, 1, 3, 2))
        w = jt.array(weight.transpose((0, 1, 3, 2)).copy()).transpose((0, 1, 3, 2))
        b = jt.array(bias)
        args = (x, w, b, stride, padding, dilation, 2)
        assert select_kernel('conv2d', *args) is not None
        y = jt.nn.conv2d(*args)
        y.sync()
        assert y.location() == 'device' and not y.requires_grad
        np.testing.assert_allclose(y.numpy(), expected, rtol=3e-5, atol=3e-5)
    with jt.flag_scope(no_grad=0):
        x.start_grad(); w.start_grad()
        assert select_kernel('conv2d', *args) is not None


def test_depthwise_conv2d_training_keeps_grouped_gradients():
    with jt.flag_scope(no_grad=0):
        x = jt.ones((1, 3, 5, 1), dtype='float16').start_grad()
        w = jt.ones((3, 1, 4, 1), dtype='float16').start_grad()
        b = jt.ones((3,), dtype='float16').start_grad()
        args = (x, w, b, (1, 1), (0, 0), (1, 1), 3)
        assert select_kernel('conv2d', *args) is not None
        y = jt.nn.conv2d(*args)
        dx, dw, db = jt.grad(y.sum(), (x, w, b))
        for result, expected in [(dx, np.tile([1, 2, 2, 2, 1], (1, 3, 1))[..., None]),
                                 (dw, np.full(w.shape, 2)), (db, np.full(b.shape, 2))]:
            result.sync()
            assert result.location() == 'device'
            np.testing.assert_array_equal(result.numpy(), expected)


def test_miopen_training_adjoint_values_and_higher_gradient():
    from jittor._runtime.backend_libraries import get_library_ops
    native = getattr(get_library_ops("hipblas"), "miopen_conv2d", None)
    if native is None:
        pytest.skip("MIOpen development SDK unavailable")
    rng = np.random.RandomState(212)
    raw = rng.normal(size=(2,8,9,11)).astype("float32")/8
    weights = rng.normal(size=(16,8,3,3)).astype("float32")/8
    seed = rng.normal(size=(2,16,9,11)).astype("float32")/8
    x,w = jt.array(raw), jt.array(weights)
    y = native(x,w,seed.shape,(1,1),(1,1),(1,1),0)
    dx,dw = jt.grad((y*jt.array(seed)).sum(),[x,w])
    expected, gx, gw = reference(raw,weights,None,(1,1),(1,1),(1,1),seed)
    for actual, wanted in ((y,expected),(dx,gx),(dw,gw)):
        actual.sync()
        assert actual.location() == "device"
        np.testing.assert_allclose(actual.numpy(),wanted,rtol=4e-5,atol=4e-6)
    second = jt.grad(dx.sum(),w)
    _,_,ref = reference(np.ones_like(raw),weights,None,(1,1),(1,1),(1,1),seed)
    second.sync()
    assert second.location() == "device"
    np.testing.assert_allclose(second.numpy(),ref,rtol=4e-5,atol=4e-6)


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
@pytest.mark.parametrize('kernel,stride,padding,dilation', [
    (1, (1,1), (0,0), (2,3)),  # direct-input GEMM, no MIOpen or columns
    (3, (2,1), (1,2), (1,2)),
])
def test_bias_free_narrow_inference_uses_forward_only_provider(dtype, kernel, stride, padding, dilation, monkeypatch):
    from types import SimpleNamespace
    from jittor._runtime import backend_libraries
    from jittor.backends.rocm.kernels.convolution import supported
    get_ops = backend_libraries.get_library_ops
    native = get_ops('hipblas').hipblas_conv_inference
    calls = []
    def traced(*args):
        calls.append(True)
        return native(*args)
    def fail(*args):
        raise AssertionError('training convolution provider reached')
    def forward_only(name, *, load=False):
        if name == 'hipblas':
            return SimpleNamespace(hipblas_conv_inference=traced, miopen_conv2d=fail)
        return get_ops(name, load=load)
    rng = np.random.default_rng(532)
    raw = rng.integers(-8,9,size=(2,4,7,8)).astype('float32')/16
    weights = rng.integers(-8,9,size=(5,4,kernel,kernel)).astype('float32')/16
    expected = reference(raw,weights,None,stride,padding,dilation)[0]
    with jt.no_grad():
        x = jt.array(raw.transpose(0,1,3,2).copy()).cast(dtype).transpose((0,1,3,2))
        w = jt.array(weights).cast(dtype)
        args = (x,w,None,stride,padding,dilation,1)
        assert supported(*args) and select_kernel('conv2d',*args) is not None
        with monkeypatch.context() as patch:
            patch.setattr(backend_libraries, 'get_library_ops', forward_only)
            out = jt.nn.conv2d(*args)
            out.sync()
        assert calls == [True]
        assert out.location() == 'device' and not out.requires_grad
        assert out._storage_is_contiguous() and str(out.dtype) == dtype
        # Inputs are exactly representable, and the contraction sums of dyadic
        # multiples below are exact in FP32; narrow only once at the output.
        np.testing.assert_array_equal(out.float32().numpy(),
            jt.array(expected.astype('float32')).cast(dtype).float32().numpy())
        np.testing.assert_array_equal(x.float32().numpy(),raw)
        np.testing.assert_array_equal(w.float32().numpy(),weights)


@pytest.mark.parametrize('dtype,batch,channels', [
    ('float16',1,256), ('bfloat16',2,128),
])
def test_bias_free_narrow_inference_large_columns(dtype,batch,channels):
    from jittor.backends.rocm.kernels.convolution import supported
    # Both configurations would need 288 MiB of narrow full columns; the
    # provider must use a bounded MIOpen solution or tile/reuse HIP columns.
    height=width=256
    with jt.no_grad():
        multipliers=np.arange(1,batch+1,dtype='float32')
        x=(jt.ones((batch,channels,height,width)) * jt.array(multipliers).reshape((batch,1,1,1))).cast(dtype)
        w=jt.ones((4,channels,3,3)).cast(dtype)
        args=(x,w,None,(1,1),(1,1),(1,1),1)
        assert supported(*args) and select_kernel('conv2d',*args) is not None
        y=jt.nn.conv2d(*args)
        rows=np.full(height,3,dtype='float32'); rows[[0,-1]]=2
        cols=np.full(width,3,dtype='float32'); cols[[0,-1]]=2
        want=np.broadcast_to(multipliers[:,None,None,None]*channels*rows[None,None,:,None]*cols[None,None,None,:],
                             (batch,4,height,width))
        y.sync()
        assert y.location()=='device' and not y.requires_grad and str(y.dtype)==dtype
        np.testing.assert_array_equal(y.float32().numpy(),jt.array(want.copy()).cast(dtype).float32().numpy())


@pytest.mark.parametrize('dtype', ['float16','bfloat16'])
def test_bias_free_narrow_inference_guards(dtype):
    from types import SimpleNamespace
    from jittor.backends.rocm.kernels.convolution import supports_fast_path as supported
    from jittor._runtime.backend_libraries import get_library_ops
    native=get_library_ops('hipblas').hipblas_conv_inference
    def metadata(shape):
        return SimpleNamespace(ndim=4,dtype=dtype,shape=shape,_storage_is_contiguous=lambda:True)
    with jt.no_grad():
        # One narrow column fits when it exceeds the FP32 element cap; a
        # column exceeding the narrow byte cap must be declined, no allocation.
        for channels,allowed in (((1<<26)+1,True),((1<<27)+1,False)):
            x=metadata((1,channels,1,1)); w=metadata((1,channels,1,1))
            assert supported(x,w) is allowed
        x=jt.ones((2,3,4,5)).cast(dtype); w=jt.ones((4,3,1,1)).cast(dtype)
        args=(x,w,(1,1),(0,0),(1,1))
        with pytest.raises(jt.JittorError,match='bias-free FP16/BF16'):
            native(args[0],args[1],[jt.ones((4,)).cast(dtype)],*args[2:])
        with pytest.raises(jt.JittorError,match='matching FP32 or bias-free'):
            native(args[0],args[1].float32(),[],*args[2:])
        empty=jt.nn.conv2d(jt.zeros((0,3,4,5)).cast(dtype),w)
        assert tuple(empty.shape)==(0,4,4,5) and str(empty.dtype)==dtype
    with jt.enable_grad():
        x.start_grad(); w.start_grad()
        with pytest.raises(jt.JittorError,match='requires no gradients'):
            native(x,w,[],(1,1),(0,0),(1,1))
        out=jt.nn.conv2d(x,w)
        dx,dw=jt.grad(out.sum(),(x,w))
        for value,want in ((dx,np.full(x.shape,4,np.float32)),(dw,np.full(w.shape,40,np.float32))):
            value.sync()
            assert value.location()=='device'
            np.testing.assert_array_equal(value.float32().numpy(),want)


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
def test_large_narrow_bias_reuses_forward_only_convolution(dtype):
    # A full FP32 im2col buffer would be 288 MiB. A sparse, independent
    # analytical oracle needs only the two selected input channels. Exercise
    # edge padding and the narrow convolution boundary before adding bias.
    from jittor._runtime.backend_libraries import get_library_ops
    from unittest.mock import patch
    rng = np.random.default_rng(752)
    shape = (1, 128, 256, 256)
    raw = np.zeros(shape, dtype='float32')
    raw[:, 3] = rng.uniform(-1, 1, size=shape[2:])
    raw[:, 7] = rng.uniform(-1, 1, size=shape[2:])
    weights = np.zeros((2, shape[1], 3, 3), dtype='float32')
    weights[0, 3, 0, 1] = 1.5
    weights[1, 7, 1, 2] = -0.75
    biases = np.array([0.125, -0.375], dtype='float32')
    with jt.no_grad():
        x, w, b = [jt.array(v).cast(dtype) for v in (raw, weights, biases)]
        xhost = x.float32().numpy()
        expected = np.zeros((1, 2, 256, 256), dtype='float32')
        expected[:, 0, 1:, :] = xhost[:, 3, :-1, :] * 1.5
        expected[:, 1, :, :-1] = xhost[:, 7, :, 1:] * -0.75
        # The SDK can select a transformed convolution, so its rounded
        # result need not be bitwise equal to a spatial dot-product oracle.
        # Check the convolution against that oracle separately, and require
        # the bias addition to match the actual narrow contraction exactly.
        unbiased = jt.nn.conv2d(x, w, padding=1)
        rounded = unbiased.float32().numpy()
        eps = 2.**(-10 if dtype == 'float16' else -7)
        np.testing.assert_allclose(rounded, expected, rtol=2*eps, atol=2*eps)
        wanted = jt.array(rounded + biases.reshape(1, 2, 1, 1)).cast(dtype).float32().numpy()
        lib = get_library_ops('hipblas')
        with patch.object(lib, 'hipblas_conv_inference', wraps=lib.hipblas_conv_inference) as forward:
            y = jt.nn.conv2d(x, w, b, padding=1)
            y.sync()
        assert forward.call_count == 1 and forward.call_args.args[2] == []
        assert y.location() == 'device' and str(y.dtype) == dtype and not y.requires_grad
        np.testing.assert_array_equal(y.float32().numpy(), wanted)
        # The result is fresh; changing the bias must not mutate a saved output.
        b.update(-b)
        y2 = jt.nn.conv2d(x, w, b, padding=1)
        y2.sync()
        updated = jt.array(rounded - biases.reshape(1, 2, 1, 1)).cast(dtype).float32().numpy()
        np.testing.assert_array_equal(y2.float32().numpy(), updated)
        np.testing.assert_array_equal(y.float32().numpy(), wanted)


@pytest.mark.parametrize('shape,kernel,stride,padding,dilation', [
    ((2, 7, 19, 25), (3, 2), (1, 2), (2, 1), (2, 1)),
    ((2, 16, 63, 47), (3, 3), (1, 1), (1, 1), (1, 1)),
    ((1, 24, 43, 65), (3, 5), (2, 1), (2, 3), (2, 1)),
])
def test_batched_column_geometry_and_forward_plan_reuse(shape, kernel, stride, padding, dilation):
    """Check ordinary columns and sizeable geometry that may use a MIOpen plan.

    A second call uses changed inputs: plans may cache geometry but never
    input values. The independent spatial oracle retains padding/dilation.
    """
    from jittor._runtime.fallback import forbid_backend_fallbacks
    rng = np.random.default_rng(521)
    raw = rng.integers(-4, 5, shape).astype(np.float32) / 8
    weights = rng.integers(-4, 5, (11, shape[1], *kernel)).astype(np.float32) / 8
    biases = rng.integers(-4, 5, 11).astype(np.float32) / 8
    with forbid_backend_fallbacks(), jt.no_grad():
        x, w, b = jt.array(raw), jt.array(weights), jt.array(biases)
        for scale in (1, -1):
            y = jt.nn.conv2d(x * scale, w, b, stride, padding, dilation)
            expected = reference(raw * scale, weights, biases, stride, padding, dilation)[0]
            y.sync()
            assert y.location() == 'device'
            np.testing.assert_allclose(y.numpy(), expected, rtol=3e-5, atol=3e-5)


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
@pytest.mark.parametrize('batch', [1, 2, 4, 8])
@pytest.mark.parametrize('channels,oc,height,width', [(32,64,13,19), (33,61,9,17)])
def test_narrow_pointwise_multiple_image_plan(dtype,batch,channels,oc,height,width):
    # Include both sides of the plan's small-batch admission and odd channel
    # and spatial extents. A second call uses the same geometry but unrelated
    # buffers, so a cached plan cannot accidentally retain old pointers.
    from jittor._runtime.fallback import forbid_backend_fallbacks
    rng = np.random.default_rng(810 + batch)
    with forbid_backend_fallbacks(), jt.no_grad():
        for step in range(2):
            raw = rng.integers(-15,16,size=(batch,channels,height,width)).astype('float32')/32
            weights = rng.integers(-15,16,size=(oc,channels,1,1)).astype('float32')/32
            x, w = jt.array(raw).cast(dtype), jt.array(weights).cast(dtype)
            expected = np.einsum('nchw,oc->nohw',raw,weights[:,:,0,0],dtype=np.float64)
            out = jt.nn.conv2d(x,w)
            out.sync()
            assert out.location() == 'device' and not out.requires_grad
            assert jt.core.dispatch_context([out])[0] == 'rocm'
            assert str(out.dtype) == dtype and out._storage_is_contiguous()
            np.testing.assert_array_equal(out.float32().numpy(),
                jt.array(expected.astype('float32')).cast(dtype).float32().numpy())
            np.testing.assert_array_equal(x.float32().numpy(),raw)
            np.testing.assert_array_equal(w.float32().numpy(),weights)


# ========================================================================
# test_rocm_convolution_policy.py
# ========================================================================

import importlib

import jittor as jt
import pytest
from _helpers.rocm import native_rocm




@pytest.mark.parametrize("rank", [1, 2, 3])
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("selected", [False, True], ids=["no-provider", "no-plan"])
def test_declined_convolution_raises_before_reference(rank, transposed, selected, monkeypatch):
    owner_name = "convolution_transpose" if transposed else "convolution"
    owner = importlib.import_module("jittor.nn.functional." + owner_name)
    reference = importlib.import_module("jittor.nn.functional._convolution_reference")
    prefix = "conv_transpose" if transposed else "conv"
    lowered_name = f"{prefix}{max(2, rank)}d"
    monkeypatch.setattr(owner, "select_kernel", lambda *args, **kwargs: (lambda *a, **kw: None) if selected else None)
    monkeypatch.setattr(reference, lowered_name, lambda *args: pytest.fail("unexpected composite convolution"))
    x = jt.ones((1, 4, *((7,) * rank)))
    w = jt.ones((4, 2, *((3,) * rank)))
    function = getattr(jt.nn, f"{prefix}{rank}d")
    calls = [lambda: function(x, w, stride=2, padding=1, groups=2)]
    module = getattr(jt.nn, f"{'ConvTranspose' if transposed else 'Conv'}{rank}d", None)
    if module is not None:
        layer = module(4, 4, 3, stride=2, padding=1, groups=2)
        calls.append(lambda: layer(x))
    for call in calls:
        with pytest.raises(NotImplementedError, match=rf"{lowered_name}: no ROCm convolution kernel") as error:
            call()
        assert all(field in str(error.value) for field in ("input=", "weight=", "dtypes=", "stride=", "padding=", "dilation=", "groups=2", "rocm:"))


def test_integer_convolution_is_an_explicit_device_capability_error():
    x = jt.ones((1, 2, 5, 7), dtype='int32')
    w = jt.ones((3, 2, 1, 1), dtype='int32')
    with pytest.raises(NotImplementedError, match=r'conv2d: no ROCm convolution kernel.*int32'):
        jt.nn.conv2d(x, w)


# ========================================================================
# test_rocm_ordinary_conv2d.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm
from jittor.backends.rocm.kernels import convolution




def _reference(x, w, dy, stride, padding, dilation, groups):
    n, ci, h, width = x.shape
    oc, cg, kh, kw = w.shape
    og = oc // groups
    oh = (h + 2 * padding[0] - dilation[0] * (kh - 1) - 1) // stride[0] + 1
    ow = (width + 2 * padding[1] - dilation[1] * (kw - 1) - 1) // stride[1] + 1
    out = np.zeros((n, oc, oh, ow), dtype=np.float64)
    gx, gw = np.zeros_like(x), np.zeros_like(w)
    for g in range(groups):
        cs, os = slice(g * cg, (g + 1) * cg), slice(g * og, (g + 1) * og)
        for i in range(oh):
            for j in range(ow):
                seed = dy[:, os, i, j] if dy is not None else None
                for a in range(kh):
                    y = i * stride[0] - padding[0] + a * dilation[0]
                    if not 0 <= y < h:
                        continue
                    for b in range(kw):
                        z = j * stride[1] - padding[1] + b * dilation[1]
                        if 0 <= z < width:
                            lhs = x[:, cs, y, z]
                            rhs = w[os, :, a, b]
                            out[:, os, i, j] += lhs @ rhs.T
                            if seed is not None:
                                gx[:, cs, y, z] += seed @ rhs
                                gw[os, :, a, b] += seed.T @ lhs
    return out, gx, gw


def _tensor(raw, dtype):
    # Use exactly representable dyadic values to isolate shape/axis correctness.
    return jt.array(raw.astype(np.float32)).cast(dtype).start_grad()


@pytest.mark.parametrize('groups,x_dtype,w_dtype,b_dtype,amp,expected_dtype', [
    (2, 'float32', 'float32', 'float32', 0, 'float32'),
    (4, 'float32', 'float32', 'float32', 0, 'float32'),
    (2, 'float16', 'float16', 'float16', 0, 'float16'),
    (4, 'bfloat16', 'bfloat16', 'bfloat16', 0, 'bfloat16'),
    (1, 'float64', 'float64', 'float64', 0, 'float64'),
    (2, 'float16', 'float32', 'float32', 0, 'float32'),
    (2, 'float16', 'float32', 'float64', 0, 'float64'),
    (2, 'float32', 'float32', 'float32', 18, 'float16'),
])
def test_irregular_grouped_convolution_vjps_and_cross_derivatives(
        groups, x_dtype, w_dtype, b_dtype, amp, expected_dtype, monkeypatch):
    from jittor._runtime.fallback import forbid_backend_fallbacks
    rng = np.random.default_rng(190)
    geom = ((2, 1), (1, 0), (1, 2), groups)
    xh = rng.integers(-2, 3, (2, 4, 7, 8)).astype(np.float64)/4
    wh = rng.integers(-2, 3, (8, 4//groups, 3, 2)).astype(np.float64)/4
    bh = rng.integers(-2, 3, 8).astype(np.float64)/8
    truth, _, _ = _reference(xh, wh, None, *geom)
    sh = rng.integers(-2, 3, truth.shape).astype(np.float64)/4
    _, gx, gw = _reference(xh, wh, sh, *geom)
    # Noncontiguous weights and activations must preserve the gradients of
    # their physical base tensors. Grouped cases include a channel multiplier.
    xb = _tensor(xh.swapaxes(2, 3).copy(), x_dtype)
    wb = _tensor(wh.swapaxes(2, 3).copy(), w_dtype)
    bb = _tensor(bh, b_dtype)
    x, w = xb.transpose(2, 3), wb.transpose(2, 3)
    old_reindex = jt.Var.reindex
    def guarded(value, shape, *args, **kw):
        assert len(shape) <= 5, 'ordinary HIP convolution entered a high-rank reindex'
        return old_reindex(value, shape, *args, **kw)
    monkeypatch.setattr(jt.Var, 'reindex', guarded)
    with forbid_backend_fallbacks(), jt.flag_scope(amp_reg=amp):
        if 'float64' in (x_dtype, w_dtype, b_dtype):
            from jittor.backends.rocm.kernels.convolution3d import precision_supported
            if not precision_supported(x, w, bb):
                assert not convolution.supported(x, w, bb, *geom)
                assert convolution.conv2d(x, w, bb, *geom) is None
                return
        assert convolution.supported(x, w, bb, *geom)
        out = jt.nn.conv2d(x, w, bb, *geom)
        assert str(out.dtype) == expected_dtype
        seeds = _tensor(sh, expected_dtype)
        actual = jt.grad((out * seeds).sum(), [xb, wb, bb], retain_graph=True)
        # Take one derivative through each adjoint, contracting with ones.
        hx = jt.grad(actual[1].sum(), xb)
        hw = jt.grad(actual[0].sum(), wb)
    _, ex, _ = _reference(xh, np.ones_like(wh), sh, *geom)
    _, _, ew = _reference(np.ones_like(xh), wh, sh, *geom)
    expected = [truth + bh[None, :, None, None], gx.swapaxes(2,3), gw.swapaxes(2,3),
                sh.sum((0,2,3)), ex.swapaxes(2,3), ew.swapaxes(2,3)]
    for value, target in zip([out, *actual, hx, hw], expected):
        value.sync()
        assert value.location() == 'device'
        np.testing.assert_allclose(value.float64().numpy(), target, rtol=2e-3, atol=3e-3)


def test_missing_bounded_group_plan_stays_in_device_convolution(monkeypatch):
    from jittor._runtime import backend_libraries
    ops = backend_libraries.get_library_ops('hipblas')
    calls = []
    class MissingGroupPlan:
        def __getattr__(self, name):
            return getattr(ops, name)
        def miopen_conv2d(self, *args):
            calls.append(args[-1])
            raise jt.JittorError('MIOpen grouped convolution has no bounded forward solution')
    monkeypatch.setattr(backend_libraries, 'get_library_ops',
                        lambda name: MissingGroupPlan() if name == 'hipblas' else None)
    with jt.no_grad():
        x = jt.ones((2, 6, 11, 7)).half()
        w = jt.ones((9, 2, 3, 2)).half()
        y = jt.nn.conv2d(x, w, padding=(1, 0), groups=3)
        y.sync()
        assert y.location() == 'device' and tuple(y.shape) == (2, 9, 11, 6)
        np.testing.assert_array_equal(y[:, :, 1:-1].numpy(), np.full((2, 9, 9, 6), 12))
    assert calls == [3]


def test_native_grouped_conv1d_maps_to_device_and_propagates_grad(monkeypatch):
    original = jt.Var.reindex
    def guarded(value, shape, *args, **kw):
        assert len(shape) <= 5
        return original(value, shape, *args, **kw)
    monkeypatch.setattr(jt.Var, 'reindex', guarded)
    x = jt.ones((2, 3, 13)).start_grad()
    w = jt.ones((6, 1, 3)).start_grad()
    y = jt.nn.conv1d(x, w, stride=2, dilation=2, padding=1, groups=3)
    dx, dw = jt.grad(y.sum(), (x, w))
    for v in (y, dx, dw):
        v.sync()
        assert v.location() == 'device'
    np.testing.assert_array_equal(y.numpy(), np.broadcast_to([2, 3, 3, 3, 3, 2], (2, 6, 6)))
    np.testing.assert_array_equal(dw.numpy(), np.broadcast_to([10, 12, 10], (6, 1, 3)))


def test_float64_convolution_preserves_sub_float32_signal():
    delta = 2.0**-35
    x = jt.ones((1, 1, 1, 2)).float64() + jt.array([1., 0.]).float64().reshape((1,1,1,2))*delta
    w = jt.array([1., -1.]).float64().reshape((1, 1, 1, 2))
    from jittor.backends.rocm.kernels.convolution3d import precision_supported
    if not precision_supported(x, w):
        assert not convolution.supported(x, w)
        assert convolution.conv2d(x, w) is None
        return
    y = jt.nn.conv2d(x, w)
    assert str(y.dtype) == 'float64' and y.item() == delta


def test_zero_batch_has_device_weight_adjoint():
    x = jt.zeros((0, 4, 9, 8)).start_grad()
    w = jt.ones((8, 2, 3, 2)).start_grad()
    out = jt.nn.conv2d(x, w, padding=(1, 0), groups=2)
    assert tuple(out.shape) == (0, 8, 9, 7)
    dx, dw = jt.grad(out.sum(), (x, w))
    assert tuple(dx.shape) == tuple(x.shape)
    dw.sync()
    assert dw.location() == 'device'
    np.testing.assert_array_equal(dw.numpy(), np.zeros(w.shape))


# ========================================================================
# test_rocm_fp16_conv_stride_dilation.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm
from _helpers.convolution import transposed_convolution_reference as _transposed_reference



@pytest.mark.parametrize('groups', [1, 2, 4])
def test_fp16_noncoprime_input_gradient_and_transpose(groups):
    # Odd rows cannot contribute (stride 2, dilation 2, even padding).
    # Verify the structural zeros as well as the values at sampled positions.
    rng = np.random.default_rng(711)
    shape = (2, 4, 4, 6)
    x0 = rng.integers(-4, 5, shape).astype('float32') / 16
    w0 = rng.integers(-4, 5, (8, 4 // groups, 2, 3)).astype('float32') / 16
    stride, pad, extra, dilation = (2, 2), (2, 1), (1, 1), (2, 1)
    dy0 = rng.integers(-4, 5, (2, 8, 3, 3)).astype('float32') / 16
    expected_dx, expected_y, expected_dw = _transposed_reference(dy0, w0, stride, pad, extra, dilation, groups, x0)
    assert expected_dx.shape == shape
    x, w, dy = (jt.array(a).float16() for a in (x0, w0, dy0))
    y = jt.nn.conv2d(x, w, None, stride, pad, dilation, groups)
    dx, dw = jt.grad((y * dy).sum(), [x, w])
    actual_dx = dx.float32().numpy()
    np.testing.assert_array_equal(actual_dx[:, :, 1::2, :], 0.)
    for value, expected in ((y, expected_y), (dx, expected_dx), (dw, expected_dw)):
        value.sync()
        assert value.location() == 'device'
        np.testing.assert_array_equal(value.float32().numpy(), expected.astype(np.float16).astype(np.float32))
    for training in (False, True):
        with jt.flag_scope(no_grad=not training):
            out = jt.nn.conv_transpose2d(dy, w, None, stride, pad, extra, groups, dilation)
            out.sync()
            assert out.location() == 'device'
            np.testing.assert_array_equal(out.float32().numpy(), actual_dx)


# ========================================================================
# test_rocm_conv_transpose.py
# ========================================================================

from unittest import mock

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm
from jittor._runtime.backend_libraries import get_library_ops
from jittor._runtime.dispatch import select_kernel
from jittor.backends.rocm.kernels import convolution_transpose as provider



def transposed_reference(x,w,stride,padding,output_padding,dilation,groups):
    n,ic,h,width=x.shape
    _,ocpg,kh,kw=w.shape
    sh,sw=stride;ph,pw=padding;dh,dw=dilation;oph,opw=output_padding
    oh=(h-1)*sh-2*ph+(kh-1)*dh+oph+1
    ow=(width-1)*sw-2*pw+(kw-1)*dw+opw+1
    out=np.zeros((n,ocpg*groups,oh,ow),dtype=np.float64)
    for group in range(groups):
        start=group*ic//groups;end=(group+1)*ic//groups
        for i in range(h):
            for j in range(width):
                for r in range(kh):
                    for s in range(kw):
                        row=i*sh-ph+r*dh;col=j*sw-pw+s*dw
                        if 0<=row<oh and 0<=col<ow:
                            out[:,group*ocpg:(group+1)*ocpg,row,col] += x[:,start:end,i,j] @ w[start:end,:,r,s]
    return out


@pytest.mark.parametrize('dtype',['float16','bfloat16','float32'])
@pytest.mark.parametrize('groups,stride,padding,output_padding,dilation',[(1,(2,1),(1,0),(1,0),(1,2)),(2,(2,2),(1,1),(1,0),(1,1))])
def test_miopen_transposed_public_values(dtype,groups,stride,padding,output_padding,dilation):
    if not hasattr(get_library_ops('hipblas'),'miopen_conv_transpose2d'):
        pytest.skip('MIOpen unavailable')
    rng=np.random.RandomState(899)
    with jt.no_grad():
        x=jt.array(rng.randint(-4,5,(2,8,7,6)).astype('float32')/8).cast(dtype).sync()
        w=jt.array(rng.randint(-4,5,(8,3,3,2)).astype('float32')/16).cast(dtype).sync()
        b=jt.array(rng.randint(-4,5,(groups*3,)).astype('float32')/8).cast(dtype).sync()
        args=(stride,padding,output_padding,dilation,groups)
        kernel=select_kernel('conv_transpose2d',x,w,b,*args)
        assert kernel is not None
        want=transposed_reference(x.float32().numpy().astype('float64'),w.float32().numpy().astype('float64'),*args)
        # Match the API's existing narrow convolution + narrow bias arithmetic.
        want=(jt.array(want.astype('float32')).cast(dtype)+b.reshape((1,groups*3,1,1))).float32().numpy()
        with mock.patch.object(provider,'conv_transpose2d', wraps=provider.conv_transpose2d) as traced:
            y=jt.nn.conv_transpose2d(x,w,b,stride,padding,output_padding,groups,dilation).sync()
            assert traced.call_count==1
        assert y.location()=='device' and not y.requires_grad and str(y.dtype)==dtype
        tol=0.007 if dtype=='bfloat16' else (0.001 if dtype=='float16' else 1e-5)
        np.testing.assert_allclose(y.float32().numpy(),want,atol=tol,rtol=tol)


def test_transposed_admits_training_and_extended_geometry():
    x = jt.ones((1,4,4,5)).float32()
    w = jt.ones((4,3,3,3)).float32()
    geometry = ((2,2), (1,1), (0,0), (1,1), 1)
    assert provider.supported(x,w,None,*geometry)
    y = jt.nn.conv_transpose2d(x,w,None,2,1)
    grads = jt.grad(y.sum(), [x,w])
    assert all(g.sync().location() == 'device' for g in grads)
    with jt.no_grad():
        assert not provider.supported(x,w,None,*geometry[:-1],3)
        stride, pad, extra, dil = (1,1), (1,1), (1,1), (2,2)
        expected = transposed_reference(x.numpy(),w.numpy(),stride,pad,extra,dil,1)
        y = jt.nn.conv_transpose2d(x,w,None,stride,pad,extra,1,dil)
        np.testing.assert_array_equal(y.numpy(), expected)


# ========================================================================
# test_rocm_volume_convolution.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
from jittor.backends.rocm.kernels.convolution3d import conv3d_direction, precision_supported, supported
from jittor._runtime.dispatch import select_kernel
from _helpers.rocm import native_rocm



def _vol_conv_reference(x, w, dy, s, p, d, groups):
    """A scalar spatial stencil with independent double-precision channel products."""
    n, ic, *volume = x.shape
    oc, cg, *kernel = w.shape
    shape = dy.shape
    x, w, dy = (a.astype(np.float64) for a in (x,w,dy))
    y = np.zeros(shape, dtype=np.float64)
    dx, dw = np.zeros_like(x), np.zeros_like(w)
    for group in range(groups):
        ci = slice(group*cg, (group+1)*cg)
        co = slice(group*(oc//groups), (group+1)*(oc//groups))
        for pos in np.ndindex(*shape[2:]):
            oi = (slice(None), co, *pos)
            for k in np.ndindex(*kernel):
                src = tuple(i*step-pad+v*dil for i,step,pad,v,dil in zip(pos,s,p,k,d))
                if any(i < 0 or i >= lim for i,lim in zip(src,volume)):
                    continue
                xi = (slice(None), ci, *src)
                wi = (co, slice(None), *k)
                y[oi] += x[xi] @ w[wi].T
                dx[xi] += dy[oi] @ w[wi]
                dw[wi] += dy[oi].T @ x[xi]
    return y, dx, dw


def tensor(a, dtype):
    return jt.array(a.astype(np.float32)).cast(dtype).start_grad()


def host(v):
    v.sync()
    assert v.location() == 'device'
    return (v.float32() if str(v.dtype) == 'bfloat16' else v).numpy()


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16', 'float32'])
@pytest.mark.parametrize('groups,s,p,d', [
    (1, (1,1,1), (1,0,1), (1,1,1)),
    (2, (1,2,1), (0,1,2), (1,1,2)),
    (4, (2,1,2), (2,0,1), (2,1,1)),
])
def test_conv3d_forward_and_all_adjoint_values(dtype, groups, s, p, d):
    rng = np.random.default_rng(6101)
    x = rng.integers(-4,5,(2,4,4,5,6))/16
    w = rng.integers(-4,5,(8,4//groups,2,2,3))/16
    b = np.arange(8)/16
    shape = tuple((i+2*pad-(k-1)*dil-1)//step+1 for i,pad,k,dil,step in zip(x.shape[2:],p,w.shape[2:],d,s))
    dy = rng.integers(-4,5,(2,8,*shape))/16
    y, dx, dw = _vol_conv_reference(x,w,dy,s,p,d,groups)
    xx, ww, bb = (tensor(a,dtype) for a in (x,w,b))
    assert select_kernel('conv3d',xx,ww,s,p,d,groups) is not None
    out = jt.nn.conv3d(xx,ww,bb,s,p,d,groups)
    assert str(out.dtype) == dtype
    grads = jt.grad((out*tensor(dy,dtype)).sum(),[xx,ww,bb]); expected = (y+b[None,:,None,None,None],dx,dw,dy.sum(axis=(0,2,3,4)))
    atol = {'float16':.002,'bfloat16':.025,'float32':1e-5,'float64':1e-12}[dtype]
    for v, truth in zip([out,*grads],expected):
        assert tuple(v.shape) == truth.shape
        np.testing.assert_allclose(host(v),truth,atol=atol,rtol=atol)


def test_strided_operands_and_weight_hessian_vector():
    rng = np.random.default_rng(811)
    x = rng.integers(-4,5,(1,4,4,5,6))/16
    w = rng.integers(-4,5,(4,2,2,2,3))/16
    xb = tensor(x.swapaxes(2,4).copy(), 'float32'); xx = xb.transpose(2,4)
    wb = tensor(w.swapaxes(3,4).copy(), 'float32'); ww = wb.transpose(3,4)
    s,p,d = (2,1,1),(0,1,1),(1,1,1)
    y = jt.nn.conv3d(xx,ww,None,s,p,d,2)
    gw = jt.grad(y.sqr().sum(),wb)
    hv = jt.grad(gw.sum(),wb)
    ones = np.ones_like(w); zero = np.zeros(tuple(y.shape))
    y_one,_,_ = _vol_conv_reference(x,ones,zero,s,p,d,2)
    _,_,hvp = _vol_conv_reference(x,ones,2*y_one,s,p,d,2)
    np.testing.assert_allclose(host(hv),hvp.swapaxes(3,4),rtol=2e-5,atol=2e-5)


@pytest.mark.parametrize('dtype',['float16','bfloat16','float32'])
def test_noncanonical_transpose_tail_and_both_adjoints(dtype):
    # output_padding W=2 is legal with stride=2, dilation=3. This cannot
    # use a canonical library forward descriptor. The direct kernel shares
    # its explicit extents with the transposed map's own two adjoints.
    rng = np.random.default_rng(813)
    xs = (1,2,3,2,7); ys = (1,4,3,2,2)
    s,p,d = (1,1,2),(0,0,2),(1,1,3)
    raw = rng.integers(-7,8,ys)/16; w = rng.integers(-7,8,(4,1,1,1,3))/16
    seed = rng.integers(-7,8,xs)/16
    sy, truth, sw = _vol_conv_reference(seed,w,raw,s,p,d,2)
    a,b = tensor(raw,dtype),tensor(w,dtype)
    z = conv3d_direction(a,b,xs,s,p,d,2,1)
    da,db = jt.grad((z*tensor(seed,dtype)).sum(),[a,b])
    atol = {'float16':.002, 'bfloat16':.02, 'float32':1e-6, 'float64':1e-13}[dtype]
    for v, expected in ((z,truth),(da,sy),(db,sw)):
        np.testing.assert_allclose(host(v),expected,atol=atol,rtol=atol)


def test_double_capability_matches_the_precision_of_the_selected_device():
    from jittor._runtime.backend_libraries import get_library_ops
    # Materialize the exact bit pattern. Generic elementwise addition itself
    # may round a scalar to FP32 on gfx928, even when storing a double result.
    x = jt.code((1,1,2,2,3),'float64',[],cuda_header='#include <hip/hip_runtime.h>',
                cuda_src='__global__ static void fill(out0_type* p) {p[threadIdx.x]=1.0+0x1p-36;} fill<<<1,12>>>(out0_p);')
    w = jt.ones((1,1,1,1,2),dtype='float64')
    one, zero = (1,1,1), (0,0,0)
    if not precision_supported(x,w):
        assert not supported(x,w)
        assert not precision_supported(x.float32(),w.float32(),jt.ones((1,),dtype='float64'))
        with pytest.raises(jt.JittorError, match='requires native FP64'):
            get_library_ops('hipblas').rocm_conv3d(x,w,(1,1,2,2,2),one,zero,one,1,0)
        return
    y = jt.nn.conv3d(x,w)
    assert str(y.dtype) == 'float64'
    np.testing.assert_array_equal(host(y),np.full((1,1,2,2,2),2.+2.**-35))


def test_empty_batch_produces_zero_weight_derivative():
    x=jt.empty((0,2,3,4,4),dtype='float32');w=jt.ones((4,1,2,1,2),dtype='float32')
    assert supported(x,w,groups=2)
    y=jt.nn.conv3d(x,w,groups=2)
    assert tuple(y.shape)==(0,4,2,4,3)
    grad=jt.grad(y.sum(),w)
    np.testing.assert_array_equal(host(grad),np.zeros(tuple(w.shape)))


@pytest.mark.parametrize('shape', [(0,1,1,65536,65536), (0,1,1,1,2**31+1)])
def test_zero_batch_preserves_large_spatial_extents(shape):
    x = jt.empty(shape, dtype='float32')
    w = jt.ones((1,1,1,1,1), dtype='float32')
    assert supported(x, w)
    y = jt.nn.conv3d(x,w)
    assert tuple(y.shape) == shape
    # Directly request the weight adjoint: it has a real device allocation.
    dw = conv3d_direction(y,x,w.shape,(1,1,1),(0,0,0),(1,1,1),1,2)
    np.testing.assert_array_equal(host(dw),np.zeros((1,1,1,1,1)))


# ========================================================================
# test_rocm_causal_conv.py
# ========================================================================

import numpy as np
import pytest

import jittor as jt
from jittor.nn.serving_ops import try_causal_conv1d_decode
from _helpers.rocm import native_rocm



@pytest.mark.parametrize('dtype,taps,channels,bias_enabled,activation', [
    ('bfloat16', 4, 10240, False, 'silu'),
    ('float16', 4, 41, True, 'silu'),
    ('float32', 1, 5, True, None),
    ('bfloat16', 9, 35, True, None),
])
def test_causal_conv1d_decode_matches_rounded_reference(dtype, taps, channels, bias_enabled, activation):
    rng = np.random.default_rng(63)
    x = jt.array(rng.normal(size=(2, channels, 1)).astype(np.float32)).cast(dtype)
    state = jt.array(rng.normal(size=(2, channels, taps)).astype(np.float32)).cast(dtype)
    weight = jt.array(rng.normal(size=(channels, taps)).astype(np.float32)).cast(dtype)
    bias = jt.array(rng.normal(size=channels).astype(np.float32)).cast(dtype) if bias_enabled else None
    x, state, weight = x.stop_grad(), state.stop_grad(), weight.stop_grad()
    if bias is not None:
        bias.stop_grad()
    history = np.concatenate((state.float32().numpy()[..., 1:], x.float32().numpy()), axis=-1)
    accumulated = (history * weight.float32().numpy()).sum(axis=-1, dtype=np.float32)
    if bias is not None:
        accumulated += bias.float32().numpy()
    rounded = jt.array(accumulated).cast(dtype).float32().numpy()
    if activation == 'silu':
        rounded = rounded / (1.0 + np.exp(-rounded))
    expected = jt.array(rounded).cast(dtype).float32().numpy()[..., None]
    previous = None
    for _ in range(3):
        got, shifted = try_causal_conv1d_decode(x, state, weight, bias, activation)
        got.sync()
        shifted.sync()
        assert got.location() == shifted.location() == 'device'
        actual = got.float32().numpy()
        np.testing.assert_allclose(actual, expected, rtol=0.008, atol=1e-5)
        np.testing.assert_array_equal(shifted.float32().numpy(), history)
        if previous is not None:
            np.testing.assert_array_equal(actual, previous)
        previous = actual


@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16'])
@pytest.mark.parametrize('rank,groups,pointwise,large', [
    (2, 1, False, False), (2, 1, True, False), (2, 2, False, False), (3, 2, False, False),
    pytest.param(2, 1, False, True, id='normal-find'),
])
def test_miopen_convolution_plan_values_and_replay(dtype, rank, groups, pointwise, large):
    from jittor._runtime.backend_libraries import get_library
    # Drive the native direction ops with nonuniform operands; the 2D op
    # requires a bounded vendor plan and the volume op may fall back to HIP.
    query = getattr(get_library('hipblas'), 'miopen_conv_transpose2d_available', None)
    ops = get_library_ops('hipblas')
    if query is None or not hasattr(ops, 'miopen_conv2d'):
        pytest.skip('MIOpen provider unavailable')
    rng = np.random.default_rng(7181)
    shape = (2, 8, 14, 12) if rank == 2 else (2, 8, 5, 8, 9)
    # Larger dense geometry crosses the Normal Find work threshold without
    # depending on a particular solver, accelerator generation or model.
    if large:
        shape = (4, 64, 42, 40)
    kernel = (1, 1) if pointwise else (3, 3) if rank == 2 else (2, 3, 2)
    wshape = (64 if large else 12, shape[1] // groups, *kernel)
    stride = (1, 1) if pointwise else (2, 1) if rank == 2 else (1, 2, 1)
    padding = (0 if pointwise else 1,) * rank
    dilation = (1,) * rank
    spatial = tuple((n + 2*p - k) // s + 1 for n, p, k, s in zip(shape[2:], padding, kernel, stride))
    yshape = (shape[0], wshape[0], *spatial)
    extra = tuple((n + 2*p - k) % s for n, p, k, s in zip(shape[2:], padding, kernel, stride))
    weights = rng.integers(-7, 8, wshape).astype('float32') / 64
    weight = jt.array(weights).cast(dtype).sync()
    tol = {'float32': 2e-5, 'float16': .001, 'bfloat16': .008}[dtype]
    if rank == 2:
        _, device = jt.core.dispatch_context([weight])
        if not query(yshape, wshape, shape, dtype, device, stride, padding, dilation, groups):
            pytest.skip('SDK has no bounded transpose plan for this geometry')

    def step(x, dy):
        if rank == 2:
            y = ops.miopen_conv2d(x, weight, yshape, stride, padding, dilation, 0, groups)
            dx = ops.miopen_conv2d(dy, weight, shape, stride, padding, dilation, 1, groups)
            dw = ops.miopen_conv2d(dy, x, wshape, stride, padding, dilation, 2, groups)
            with jt.no_grad():
                transpose = jt.nn.conv_transpose2d(dy, weight, stride=stride, padding=padding,
                                                   output_padding=extra, groups=groups)
            return y, dx, dw, transpose
        return tuple(ops.rocm_conv3d(a, b, out, stride, padding, dilation, groups, i)
                     for i, (a, b, out) in enumerate(((x, weight, yshape), (dy, weight, shape), (dy, x, wshape))))

    cap = jt.capture_step(step, record=True)
    try:
        for _ in range(5):
            raw = rng.integers(-7, 8, shape).astype('float32') / 32
            seed = rng.integers(-7, 8, yshape).astype('float32') / 64
            x, dy = (jt.array(v).cast(dtype).sync() for v in (raw, seed))
            out = cap(x, dy)
            want = _vol_conv_reference(raw, weights, seed, stride, padding, dilation, groups)
            if rank == 2:
                want += (want[1],)
            for actual, expected in zip(out, want):
                assert actual.sync().location() == 'device'
                assert str(actual.dtype) == dtype
                np.testing.assert_allclose(actual.float32().numpy(), expected, rtol=tol, atol=tol)
            for actual, expected in ((x, raw), (dy, seed)):
                np.testing.assert_array_equal(actual.float32().numpy(), expected)
        assert cap.refused is None and cap.stats['graph'] > 0, cap.graph_refused
        np.testing.assert_array_equal(weight.float32().numpy(), weights)
    finally:
        cap.invalidate()


def test_miopen_large_weight_gradient_replay():
    ops = get_library_ops('hipblas')
    if not hasattr(ops, 'miopen_conv2d'):
        pytest.skip('MIOpen provider unavailable')
    # The maximum trial workspace can exceed the execution budget even
    # when a weight-gradient solver needs much less. Use an independent
    # sparse-seed reference to exercise this regime without a huge CPU conv.
    rng = np.random.default_rng(7238)
    shape = (16, 128, 64, 64)
    wshape = (128, 128, 3, 3)
    raw = rng.integers(-4, 5, shape).astype(np.float32) / 32
    x = jt.array(raw).sync()

    def step(seed, activation):
        return ops.miopen_conv2d(seed, activation, wshape, (1, 1), (1, 1), (1, 1), 2)

    cap = jt.capture_step(step, record=True)
    try:
        for i in range(6):
            row, col = 10 + i, 20 - i
            values = rng.integers(-4, 5, (shape[0], wshape[0])).astype(np.float32) / 32
            seed = np.zeros(shape, dtype=np.float32)
            seed[:, :, row, col] = values
            expected = np.einsum('no,nchw->ochw', values, raw[:, :, row-1:row+2, col-1:col+2])
            dy = jt.array(seed).sync()
            actual = cap(dy, x).sync()
            assert actual.location() == 'device'
            np.testing.assert_allclose(actual.numpy(), expected, rtol=2e-5, atol=2e-5)
            np.testing.assert_array_equal(dy.numpy(), seed)
        assert cap.refused is None and cap.stats['graph'] > 0, cap.graph_refused
        np.testing.assert_array_equal(x.numpy(), raw)
    finally:
        cap.invalidate()


@pytest.mark.parametrize('channels,height,width', [(4, 11, 13), (64, 58, 61)])
def test_miopen_cold_execution_refuses_graph_then_warms(channels, height, width):
    ops = get_library_ops('hipblas')
    if not hasattr(ops, 'miopen_conv2d'):
        pytest.skip('MIOpen provider unavailable')
    # Constructing the Op admits the geometry without executing it. A raw
    # recording of that first execution must not trigger compilation or timing.
    with jt.flag_scope(eager_other_op_dispatch=0, keep_graph=2):
        x = jt.ones((2, channels, height, width)).sync()
        out_channels = 2 * channels
        w = jt.ones((out_channels, channels, 3, 3)).sync()

        def forward():
            shape = (2, out_channels, height - 2, width - 2)
            return ops.miopen_conv2d(x, w, shape, (1, 1), (0, 0), (1, 1), 0)

        first = forward()
        assert jt.core.graph_capture_begin()
        try:
            jt.sync([first], False, False)
        finally:
            assert jt.core.graph_capture_end() == 0
        assert jt.core.graph_capture_refusal() == 'retryable: MIOpen convolution plan requires warmup'
        actual = forward().sync()
        assert actual.location() == 'device'
        np.testing.assert_allclose(actual.numpy(), 9 * channels, rtol=1e-6, atol=1e-6)


def test_causal_conv1d_decode_declines_multi_token_and_autograd():
    state = jt.ones((1, 32, 4)).stop_grad()
    weight = jt.ones((32, 4)).stop_grad()
    assert try_causal_conv1d_decode(jt.ones((1, 32, 2)).stop_grad(), state, weight) is None
    x = jt.ones((1, 32, 1))
    assert try_causal_conv1d_decode(x, state, weight) is None


def test_rocm_depthwise_conv2d_training_grad():
    rng = np.random.default_rng(71)
    x_np = rng.normal(size=(2, 8, 6, 1)).astype(np.float32)
    w_np = rng.normal(size=(8, 1, 3, 1)).astype(np.float32)
    b_np = rng.normal(size=(8,)).astype(np.float32)
    dy_np = rng.normal(size=(2, 8, 6, 1)).astype(np.float32)

    x = jt.array(x_np).start_grad()
    w = jt.array(w_np).start_grad()
    b = jt.array(b_np).start_grad()
    y = jt.nn.conv2d(x, w, b, stride=1, padding=(1, 0), groups=8)
    dx, dw, db = jt.grad((y * jt.array(dy_np)).sum(), [x, w, b])
    jt.sync([y, dx, dw, db], True)
    assert y.location() == dx.location() == dw.location() == db.location() == 'device'

    with jt.flag_scope(use_cuda=0):
        xc = jt.array(x_np).start_grad()
        wc = jt.array(w_np).start_grad()
        bc = jt.array(b_np).start_grad()
        yc = jt.nn.conv2d(xc, wc, bc, stride=1, padding=(1, 0), groups=8)
        dxc, dwc, dbc = jt.grad((yc * jt.array(dy_np)).sum(), [xc, wc, bc])
        jt.sync([yc, dxc, dwc, dbc], True)

    np.testing.assert_allclose(y.numpy(), yc.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(dx.numpy(), dxc.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(dw.numpy(), dwc.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(db.numpy(), dbc.numpy(), rtol=1e-5, atol=1e-5)
