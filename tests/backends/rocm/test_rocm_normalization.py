"""ROCm BatchNorm, LayerNorm, GroupNorm (standard/dense/wide), and RMSNorm tests."""

import pytest
import jittor as jt

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


# ========================================================================
# test_rocm_normalization.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm
from jittor._runtime.dispatch import select_kernel



def normalized(raw, kind, extent, eps=1e-5):
    wide = raw.astype('float64')
    shape = raw.shape
    if kind == 'group':
        wide = wide.reshape(shape[0], extent, -1)
        axes = (-1,)
    else:
        axes = tuple(range(wide.ndim - len(extent), wide.ndim))
    with np.errstate(invalid='ignore', divide='ignore'):
        centered = wide - wide.mean(axes, keepdims=True)
        inverse = 1 / np.sqrt((centered**2).mean(axes, keepdims=True) + eps)
    return (centered * inverse).reshape(shape), inverse


def affine_shape(raw, kind, extent):
    return (raw.shape[1],) if kind == 'group' else extent


def broadcast(value, raw, kind):
    return value.reshape((1, -1) + (1,) * (raw.ndim - 2)) if kind == 'group' else value


def public(kind):
    return jt.nn.group_norm if kind == 'group' else jt.nn.layer_norm


def operation(kind):
    return 'nn.group_norm' if kind == 'group' else 'nn.layer_norm.inference'


@pytest.mark.parametrize('kind,shape,extent', [
    ('group', (2, 6), 3), ('group', (2, 6, 7), 3),
    ('group', (2, 8, 5, 7), 4), ('group', (2, 8, 3, 5, 7), 4),
    ('group', (2, 8, 127, 129), 1),
    ('layer', (3, 65), (65,)), ('layer', (2, 3, 65), (65,)),
    ('layer', (2, 3, 5, 7), (5, 7)), ('layer', (2, 1), (1,)),
    ('layer', (2, 8193), (8193,)),
])
def test_public_inference_matches_wide_reference(kind, shape, extent):
    rng = np.random.RandomState(121)
    raw = rng.normal(size=shape).astype('float32')
    weights = rng.normal(size=affine_shape(raw, kind, extent)).astype('float32')
    biases = rng.normal(size=weights.shape).astype('float32')
    expected, _ = normalized(raw, kind, extent)
    expected = expected * broadcast(weights, raw, kind) + broadcast(biases, raw, kind)
    with jt.no_grad():
        x, w, b = map(jt.array, (raw, weights, biases))
        assert select_kernel(operation(kind), x, extent, w, b, 1e-5) is not None
        out = public(kind)(x, extent, w, b)
        out.sync()
        assert out.location() == 'device' and not out.requires_grad
        assert str(out.dtype) == 'float32'
        np.testing.assert_allclose(out.numpy(), expected, rtol=2e-5, atol=3e-6)
        for value, original in [(x, raw), (w, weights), (b, biases)]:
            np.testing.assert_array_equal(value.numpy(), original)


@pytest.mark.parametrize('kind', ['group', 'layer'])
@pytest.mark.parametrize('tensor_weight,tensor_bias', [(False, False), (True, False), (False, True)])
def test_scalar_and_optional_affine(kind, tensor_weight, tensor_bias):
    rng = np.random.RandomState(122)
    raw = rng.normal(size=(2, 6, 7)).astype('float32')
    extent = 3 if kind == 'group' else (7,)
    shape = affine_shape(raw, kind, extent)
    w = rng.normal(size=shape).astype('float32') if tensor_weight else 1.5
    b = rng.normal(size=shape).astype('float32') if tensor_bias else -0.2
    expected, _ = normalized(raw, kind, extent)
    expected = expected * (broadcast(w, raw, kind) if tensor_weight else w)
    expected += broadcast(b, raw, kind) if tensor_bias else b
    with jt.no_grad():
        out = public(kind)(jt.array(raw), extent,
                           jt.array(w) if tensor_weight else w,
                           jt.array(b) if tensor_bias else b)
        out.sync()
        assert out.location() == 'device'
        np.testing.assert_allclose(out.numpy(), expected, rtol=2e-5, atol=3e-6)


@pytest.mark.parametrize('kind', ['group', 'layer'])
def test_transpose_and_affine_slices_do_not_mutate_base(kind):
    rng = np.random.RandomState(123)
    raw = rng.normal(size=(2, 6, 5, 7)).astype('float32')
    extent = 3 if kind == 'group' else (7,)
    weights = rng.normal(size=2 * (6 if kind == 'group' else 7)).astype('float32')
    with jt.no_grad():
        base = jt.array(raw.transpose(0, 1, 3, 2).copy())
        wb, bb = jt.array(weights), jt.array(weights[::-1].copy())
        x, w, b = base.transpose((0, 1, 3, 2)), wb[::2], bb[::2]
        out = public(kind)(x, extent, w, b)
        out.sync()
        assert out.location() == 'device'
        expected, _ = normalized(raw, kind, extent)
        expected = expected * broadcast(weights[::2], raw, kind) + broadcast(weights[::-1][::2], raw, kind)
        np.testing.assert_allclose(out.numpy(), expected, rtol=2e-5, atol=3e-6)
        np.testing.assert_array_equal(base.numpy(), raw.transpose(0, 1, 3, 2))
        np.testing.assert_array_equal(wb.numpy(), weights)
        np.testing.assert_array_equal(bb.numpy(), weights[::-1])


@pytest.mark.parametrize('kind', ['group', 'layer'])
@pytest.mark.parametrize('with_affine', [False, True])
def test_large_offsets_overflow_and_nonfinite_rows(kind, with_affine):
    raw = np.array([[1e6, 1e6+.125, 1e6-.25, 1e6+.0625, 1e6],
                    [1e20, -1e20, 0, 2e20, -2e20],
                    [3e38, -3e38, 0, 2e38, -2e38],
                    [np.inf, 0, 1, 2, 3], [np.nan, 0, 1, 2, 3],
                    [3, 3, 3, 3, 3]], dtype='float32')
    if kind == 'group':
        raw = raw.reshape(6, 1, 5)
    extent = 1 if kind == 'group' else (5,)
    expected, _ = normalized(raw, kind, extent)
    shape = affine_shape(raw, kind, extent)
    weights = np.linspace(-.5, 1.5, np.prod(shape)).astype('float32').reshape(shape)
    biases = np.linspace(.1, .3, np.prod(shape)).astype('float32').reshape(shape)
    if with_affine:
        expected = expected * broadcast(weights, raw, kind) + broadcast(biases, raw, kind)
    with jt.no_grad():
        out = public(kind)(jt.array(raw), extent, jt.array(weights), jt.array(biases)) if with_affine else public(kind)(jt.array(raw), extent)
        out.sync()
        assert out.location() == 'device'
        np.testing.assert_allclose(out.numpy(), expected, rtol=3e-5, atol=3e-6, equal_nan=True)


@pytest.mark.parametrize('kind', ['group', 'layer'])
def test_training_declines_and_preserves_all_nonuniform_gradients(kind):
    rng = np.random.RandomState(124)
    raw = rng.normal(size=(2, 6, 5, 7)).astype('float32')
    extent = 3 if kind == 'group' else (5, 7)
    weights = rng.normal(size=affine_shape(raw, kind, extent)).astype('float32')
    biases = rng.normal(size=weights.shape).astype('float32')
    seed = rng.normal(size=raw.shape).astype('float32')
    x, w, b = map(jt.array, (raw, weights, biases))
    assert select_kernel(operation(kind), x, extent, w, b, 1e-5) is None
    out = public(kind)(x, extent, w, b)
    grads = jt.grad((out * jt.array(seed)).sum(), [x, w, b])
    xhat, inverse = normalized(raw, kind, extent)
    weighted = seed * broadcast(weights, raw, kind)
    if kind == 'group':
        h, g = xhat.reshape(2, extent, -1), weighted.reshape(2, extent, -1)
        dx = (inverse * (g - g.mean(-1, keepdims=True) - h * (g*h).mean(-1, keepdims=True))).reshape(raw.shape)
        reduce = (0, 2, 3)
    else:
        dx = inverse * (weighted - weighted.mean((-2, -1), keepdims=True)
                        - xhat * (weighted*xhat).mean((-2, -1), keepdims=True))
        reduce = (0, 1)
    wanted = [dx, (seed*xhat).sum(reduce), seed.sum(reduce)]
    for actual, expected in zip(grads, wanted):
        actual.sync()
        assert actual.location() == 'device'
        np.testing.assert_allclose(actual.numpy(), expected, rtol=4e-5, atol=2e-5)
    # A frozen activation alone does not permit inference if affine gradients
    # are needed. Every input participates in the provider's gradient guard.
    x.stop_grad()
    assert select_kernel(operation(kind), x, extent, w, b, 1e-5) is None
    w.stop_grad()
    assert select_kernel(operation(kind), x, extent, w, b, 1e-5) is None


def test_group_norm_silu_offer_and_fresh_affine_values():
    raw = np.random.RandomState(125).normal(size=(2, 8, 5, 7)).astype('float32')
    xhat, _ = normalized(raw, 'group', 4)
    with jt.no_grad():
        x, w, b = jt.array(raw), jt.ones(8), jt.zeros(8)
        raw_out = jt.nn.group_norm(x, 4, w, b)
        activated = jt.nn.silu(raw_out)
        activated.sync()
        assert activated.location() == 'device'
        np.testing.assert_allclose(activated.numpy(), xhat/(1+np.exp(-xhat)), rtol=2e-5, atol=3e-6)
        np.testing.assert_allclose(raw_out.numpy(), xhat, rtol=2e-5, atol=3e-6)
        w.assign(jt.full((8,), 2.0))
        b.assign(jt.full((8,), -0.5))
        changed = jt.nn.group_norm(x, 4, w, b)
        changed.sync()
        np.testing.assert_allclose(changed.numpy(), xhat*2-.5, rtol=2e-5, atol=3e-6)


def test_wide_group_norm_uses_parallel_reduction():
    from jittor.backends.rocm.kernels.normalization import (
        _wide_group_norm_eligible, supports_group_norm,
    )
    rng = np.random.RandomState(133)
    raw = rng.normal(size=(1, 128, 256, 256)).astype("float32")
    weights = np.linspace(.5, 1.5, 128, dtype="float32")
    biases = np.linspace(-.1, .1, 128, dtype="float32")
    expected, _ = normalized(raw, "group", 32)
    expected = expected * weights.reshape(1, -1, 1, 1) + biases.reshape(1, -1, 1, 1)
    with jt.no_grad():
        x, w, b = map(jt.array, (raw, weights, biases))
        assert _wide_group_norm_eligible(x, 32, w, b, 1e-5)
        assert supports_group_norm(x, 32, w, b)
        assert select_kernel("nn.group_norm", x, 32, w, b, 1e-5) is not None
        out = jt.nn.group_norm(x, 32, w, b)
        out_silu = jt.nn.silu(jt.nn.group_norm(x, 32, w, b))
        out.sync()
        out_silu.sync()
        assert out.location() == "device" and not out.requires_grad
        assert out_silu.location() == "device" and not out_silu.requires_grad
        np.testing.assert_allclose(out.numpy(), expected, rtol=2e-5, atol=3e-6)
        np.testing.assert_allclose(
            out_silu.numpy(), expected / (1.0 + np.exp(-expected)), rtol=2e-5, atol=3e-6
        )
        # Verify shifted FP32 offset (1e6) and finite extreme (1e30) accuracy
        for raw_edge in (
            (np.float32(1e6) + rng.normal(size=(1, 32, 256, 256)).astype("float32")),
            (np.float32(1e30) * rng.normal(size=(1, 32, 256, 256)).astype("float32")),
        ):
            exp_e, _ = normalized(raw_edge, "group", 8)
            out_e = jt.nn.group_norm(jt.array(raw_edge), 8)
            out_e.sync()
            np.testing.assert_allclose(out_e.numpy(), exp_e, rtol=3e-5, atol=3e-6)
        batched = jt.zeros((2, 128, 256, 256))
        assert not _wide_group_norm_eligible(batched, 32, w, b, 1e-5)
        assert supports_group_norm(batched, 32, w, b)
        assert select_kernel("nn.group_norm", batched, 32, w, b, 1e-5) is not None


def test_empty_shapes_and_precision_policy():
    from jittor.backends.rocm.kernels.normalization import supports_group_norm, supports_layer_norm
    with jt.no_grad():
        x, w, b = jt.ones((0, 8, 7)), jt.ones(8), jt.zeros(8)
        assert tuple(jt.nn.group_norm(x, 4, w, b).shape) == (0, 8, 7)
        assert tuple(jt.nn.layer_norm(x, (7,)).shape) == (0, 8, 7)
        assert supports_group_norm(x.half(), 4, w.half(), b.half())
        assert not supports_group_norm(x, 4, w.float64(), b)
        for eps in [0, -1, float('nan'), float('inf')]:
            assert not supports_group_norm(x, 4, w, b, eps)
            assert not supports_layer_norm(x, (7,), 1, 0, eps)
        with jt.flag_scope(amp_reg=18):
            assert select_kernel('nn.group_norm', x, 4, w, b, 1e-5) is None
            assert select_kernel('nn.layer_norm.inference', x, (7,), 1, 0, 1e-5) is None


@pytest.mark.parametrize('kind', ['group', 'layer'])
def test_native_selection_matches_python_predicate(kind):
    from jittor.backends.rocm.kernels.normalization import supports_group_norm, supports_layer_norm
    predicate = supports_group_norm if kind == 'group' else supports_layer_norm
    extent = 2 if kind == 'group' else (5, 7)
    x = jt.ones((2, 4, 5, 7))
    shape = (4,) if kind == 'group' else (5, 7)
    w, b = jt.ones(shape), jt.zeros(shape)
    for no_grad in (0, 1):
        for amp in (0, 18):
            for epsilon in (1e-5, 0.0, -1.0, float('nan'), float('inf')):
                with jt.flag_scope(no_grad=no_grad, amp_reg=amp):
                    expected = predicate(x, extent, w, b, epsilon)
                    assert (select_kernel(operation(kind), x, extent, w, b, epsilon) is not None) == expected
    with jt.no_grad():
        for weights, biases in [(w, 0.0), (1.0, b), (1.0, 0.0)]:
            assert (select_kernel(operation(kind), x, extent, weights, biases, 1e-5) is not None) == predicate(x, extent, weights, biases, 1e-5)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("kind", ["group", "layer"])
def test_low_precision_norm_uses_fp32_statistics(dtype, kind):
    rng = np.random.RandomState(183)
    raw = rng.normal(size=(2, 6, 7)).astype("float32")
    extent = 3 if kind == "group" else (7,)
    shape = affine_shape(raw, kind, extent)
    with jt.no_grad():
        x = jt.array(raw).cast(dtype)
        w = jt.array(rng.normal(size=shape).astype("float32")).cast(dtype)
        b = jt.array(rng.normal(size=shape).astype("float32")).cast(dtype)
        xh, wh, bh = (v.numpy().astype("float32") for v in (x, w, b))
        expected, _ = normalized(xh, kind, extent)
        if kind == "group":
            expected = expected * wh.reshape(1, -1, 1) + bh.reshape(1, -1, 1)
            op = "nn.group_norm"
            y = jt.nn.group_norm(x, extent, w, b)
        else:
            expected = expected * wh + bh
            op = "nn.layer_norm.inference"
            y = jt.nn.layer_norm(x, extent, w, b)
        assert select_kernel(op, x, extent, w, b, 1e-5) is not None
        y.sync()
        assert y.location() == "device" and str(y.dtype) == dtype
        np.testing.assert_allclose(y.numpy(), expected, rtol=0.008, atol=0.002)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_low_precision_group_norm_silu_preserves_rounding(dtype):
    rng = np.random.RandomState(185)
    with jt.no_grad():
        x = jt.array(rng.normal(size=(2, 8, 5, 7)).astype("float32")).cast(dtype)
        w, b = jt.ones(8).cast(dtype), jt.zeros(8).cast(dtype)
        normalized_value = jt.nn.group_norm(x, 4, w, b)
        fused = jt.nn.silu(normalized_value)
        fused.sync()
        assert fused.location() == "device" and str(fused.dtype) == dtype
        raw = normalized_value.numpy().astype("float32")
        np.testing.assert_allclose(fused.numpy(), raw / (1 + np.exp(-raw)), rtol=0.008, atol=0.002)


@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_miopen_batchnorm_training_values_gradients_and_running_stats(dtype):
    from jittor._runtime.backend_libraries import get_library_ops
    if not hasattr(get_library_ops("hipblas"), "miopen_bn_forward"):
        pytest.skip("MIOpen development SDK unavailable")
    rng = np.random.RandomState(215)
    raw = rng.normal(size=(2,8,7,9)).astype("float32")
    affine = rng.normal(size=8).astype("float32")
    offset = rng.normal(size=8).astype("float32")
    seed = rng.normal(size=raw.shape).astype("float32")
    x = jt.array(raw).cast(dtype)
    w,b = jt.array(affine),jt.array(offset)
    mean,var = jt.zeros(8).stop_grad(),jt.ones(8).stop_grad()
    z = jt.array(seed).cast(dtype)
    assert select_kernel("nn.batch_norm.training.statistics",x,w,b,1e-5) is not None
    y = jt.nn.batch_norm(x,mean,var,w,b,training=True,momentum=1.)
    gx,gw,gb = jt.grad((y*z).sum(),[x,w,b])
    actual = x.numpy().astype("float32")
    ds = z.numpy().astype("float32")
    axes=(0,2,3);mu=actual.mean(axes,keepdims=True);variance=actual.var(axes,keepdims=True)
    r=1/np.sqrt(variance+1e-5);xhat=(actual-mu)*r
    expected=xhat*affine.reshape(1,-1,1,1)+offset.reshape(1,-1,1,1)
    weighted=ds*affine.reshape(1,-1,1,1)
    dx=r*(weighted-weighted.mean(axes,keepdims=True)-xhat*(weighted*xhat).mean(axes,keepdims=True))
    for value,wanted in ((y,expected),(gx,dx),(gw,(ds*xhat).sum(axes)),(gb,ds.sum(axes))):
        value.sync()
        assert value.location()=="device"
        np.testing.assert_allclose(value.numpy(),wanted,rtol=0.004,atol=0.003)
    np.testing.assert_allclose(mean.numpy(),mu.reshape(-1),rtol=1e-5,atol=1e-6)
    np.testing.assert_allclose(var.numpy(),actual.var(axes,ddof=1),rtol=1e-5,atol=1e-6)


def test_miopen_batchnorm_higher_gradient_matches_generic():
    from jittor._runtime.backend_libraries import get_library_ops
    from jittor._runtime.dispatch import override_kernel
    if not hasattr(get_library_ops("hipblas"), "miopen_bn_forward"):
        pytest.skip("MIOpen development SDK unavailable")
    rng=np.random.RandomState(216)
    raw=rng.normal(size=(2,4,5,7)).astype("float32")
    seed=rng.normal(size=raw.shape).astype("float32")
    cotangent=rng.normal(size=raw.shape).astype("float32")
    def run():
        x,w,b=jt.array(raw),jt.ones(4),jt.zeros(4)
        y=jt.nn.batch_norm(x,jt.zeros(4).stop_grad(),jt.ones(4).stop_grad(),w,b,training=True)
        dx=jt.grad((y*jt.array(seed)).sum(),x)
        result=jt.grad((dx*jt.array(cotangent)).sum(),w)
        result.sync()
        assert result.location()=="device"
        return result.numpy().copy()
    actual=run()
    with override_kernel("nn.batch_norm.training.statistics","rocm",None):
        expected=run()
    np.testing.assert_allclose(actual,expected,rtol=3e-5,atol=3e-5)


# ========================================================================
# test_rocm_rms_norm.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm
from jittor._runtime.dispatch import select_kernel



def _rms_reference(x, weight, epsilon):
    wide = x.astype('float64')
    return wide / np.sqrt(np.mean(wide**2, axis=-1, keepdims=True) + epsilon) * weight


@pytest.mark.parametrize('shape', [(1, 1, 1024), (4, 1, 1024), (4, 8, 128),
                                  (2, 512, 1024), (2, 33), (2, 1), (2, 8192)])
@pytest.mark.parametrize('epsilon', [1e-6, 0.01])
def test_rms_norm_public_inference_matches_wide_reference(shape, epsilon):
    rng = np.random.RandomState(87)
    raw = rng.normal(size=shape).astype('float32')
    weight = rng.normal(size=shape[-1]).astype('float32')
    with jt.no_grad():
        x, w = jt.array(raw), jt.array(weight)
        assert select_kernel('nn.rms_norm.inference', x, w, epsilon) is not None
        y = jt.nn.rms_norm(x, w, epsilon)
        y.sync()
        assert y.location() == 'device' and y.device_id >= 0
        assert str(y.dtype) == 'float32' and not y.requires_grad
        np.testing.assert_allclose(y.numpy(), _rms_reference(raw, weight, epsilon), rtol=2e-5, atol=2e-5)
        np.testing.assert_array_equal(x.numpy(), raw)
        np.testing.assert_array_equal(w.numpy(), weight)


def test_transpose_views_and_weight_slices_are_materialized_without_mutation():
    raw = np.random.RandomState(88).normal(size=(3, 65, 4)).astype('float32')
    weights = np.linspace(-2, 3, 130).astype('float32')
    with jt.no_grad():
        base, wb = jt.array(raw), jt.array(weights)
        x, w = base.transpose((0, 2, 1)), wb[::2]
        y = jt.nn.rms_norm(x, w, 1e-6)
        y.sync()
        assert y.location() == 'device'
        np.testing.assert_allclose(y.numpy(), _rms_reference(raw.transpose(0, 2, 1), weights[::2], 1e-6), rtol=2e-5, atol=2e-5)
        np.testing.assert_array_equal(base.numpy(), raw)
        np.testing.assert_array_equal(wb.numpy(), weights)


def test_training_declines_inference_and_preserves_both_nonuniform_gradients():
    rng = np.random.RandomState(89)
    raw = rng.normal(size=(2, 3, 65)).astype('float32')
    weight = rng.normal(size=65).astype('float32')
    seed = rng.normal(size=raw.shape).astype('float32')
    x, w = jt.array(raw), jt.array(weight)
    assert select_kernel('nn.rms_norm.inference', x, w, 1e-6) is None
    y = jt.nn.rms_norm(x, w, 1e-6)
    dx, dw = jt.grad((y * jt.array(seed)).sum(), [x, w])
    wide = raw.astype('float64')
    inv = 1 / np.sqrt((wide**2).mean(-1, keepdims=True) + 1e-6)
    weighted = seed * weight
    expected_dx = weighted * inv - wide * inv**3 * (weighted * wide).mean(-1, keepdims=True)
    expected_dw = (seed * wide * inv).sum((0, 1))
    for value, expected in [(y, _rms_reference(raw, weight, 1e-6)), (dx, expected_dx), (dw, expected_dw)]:
        value.sync()
        assert value.location() == 'device'
        np.testing.assert_allclose(value.numpy(), expected, rtol=3e-5, atol=3e-5)


def test_unsupported_dtype_amp_empty_and_epsilon_contracts():
    from jittor.backends.rocm.kernels.rms_norm import supported
    with jt.no_grad():
        x, w = jt.ones((0, 128)), jt.ones(128)
        y = jt.nn.rms_norm(x, w, 1e-6)
        assert tuple(y.shape) == (0, 128)
        assert supported(x.half(), w.half())
        assert supported(x.bfloat16(), w.bfloat16())
        assert not supported(x.half(), w)
        assert not supported(x.float64(), w.float64())
        assert not supported(x, jt.ones(64))
        for eps in [0.0, -1.0, float('nan'), float('inf')]:
            assert not supported(x, w, eps)
        with jt.flag_scope(amp_reg=18):
            assert select_kernel('nn.rms_norm.inference', x, w, 1e-6) is None


def test_nonfinite_values_and_fp32_square_overflow_follow_opmath():
    raw = np.array([[0, 0, 0, 0, 0], [1e20]*5, [np.inf, 1, 2, 3, 4],
                    [np.nan, 1, 2, 3, 4]], dtype='float32')
    weight = np.linspace(-2, 2, 5).astype('float32')
    with np.errstate(over='ignore', invalid='ignore'):
        expected = raw / np.sqrt(np.mean(raw * raw, axis=-1, keepdims=True) + np.float32(1e-6)) * weight
    with jt.no_grad():
        y = jt.nn.rms_norm(jt.array(raw), jt.array(weight), 1e-6)
        y.sync()
        assert y.location() == 'device'
        np.testing.assert_allclose(y.numpy(), expected, rtol=2e-5, atol=2e-5, equal_nan=True)


@pytest.mark.parametrize('dtype,weight_value,rounded', [
    ('float16', 2.1, 0.8720703125), ('bfloat16', 1.1, 0.458984375),
])
def test_low_precision_rounds_before_weight(dtype, weight_value, rounded):
    # Normalizing 0.25 with eps=0.3 separates single and double rounding.
    # Expected values are exact half/bfloat16 numbers, independent of
    # reduction order (there is just one element).
    with jt.no_grad():
        x = jt.array([[0.25]]).cast(dtype)
        w = jt.array([weight_value]).cast(dtype)
        assert select_kernel('nn.rms_norm.inference', x, w, 0.3) is not None
        y = jt.nn.rms_norm(x, w, 0.3)
        y.sync()
        assert y.location() == 'device' and str(y.dtype) == dtype
        np.testing.assert_array_equal(y.float32().numpy(), [[rounded]])


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
@pytest.mark.parametrize('shape', [(1, 1, 1024), (1, 1, 2048), (1, 1, 16, 128), (1, 1, 8, 128)])
def test_low_precision_matches_generic_rmsnorm(dtype, shape):
    from jittor._runtime.dispatch import override_kernel

    rng = np.random.RandomState(97)
    with jt.no_grad():
        x = jt.array(rng.normal(size=shape).astype('float32')).cast(dtype)
        w = jt.array(rng.normal(size=shape[-1]).astype('float32')).cast(dtype)
        assert select_kernel('nn.rms_norm.inference', x, w, 1e-6) is not None
        fused = jt.nn.rms_norm(x, w, 1e-6)
        with override_kernel('nn.rms_norm.inference', 'rocm', None):
            generic = jt.nn.rms_norm(x, w, 1e-6)
        for y in (fused, generic):
            y.sync()
            assert y.location() == 'device' and str(y.dtype) == dtype
        np.testing.assert_allclose(fused.float32().numpy(), generic.float32().numpy(),
                                   rtol=0.008 if dtype == 'bfloat16' else 0.002, atol=0.002)


@pytest.mark.parametrize('dtype,offset,weight_value,expected', [
    ('float16', 0.0, 0.3, 0.12457275390625), ('float16', 1.0, 1.1, 0.87158203125),
    ('bfloat16', 0.0, 0.1, 0.04150390625), ('bfloat16', 1.0, 0.13, 0.46875),
])
def test_single_round_weight_in_fp32(dtype, offset, weight_value, expected):
    from jittor.nn.serving_ops import rms_norm

    x = jt.array([[0.25]]).cast(dtype)
    w = jt.array([weight_value]).cast(dtype)
    operation = 'nn.rms_norm.single_round.inference'
    assert select_kernel(operation, x, w, 0.3, offset) is None
    with jt.no_grad():
        assert select_kernel(operation, x, w, 0.3, offset) is not None
        y = rms_norm(x, w, 0.3, round_before_weight=False, weight_offset=offset)
        y.sync()
        assert y.location() == 'device' and str(y.dtype) == dtype
        np.testing.assert_array_equal(y.float32().numpy(), [[expected]])


@pytest.mark.parametrize('dtype,wval,gval,expected', [
    ('float16', -1.8806451612903226, 1.303225806451613, -0.80126953125),
    ('bfloat16', -3.1, 1.9161290322580644, -2.15625),
])
def test_gated_rms_norm_rounds_normalization_and_affine_product(dtype, wval, gval, expected):
    from jittor.nn.serving_ops import rms_norm_gated

    x = jt.array([[0.25]]).cast(dtype)
    w = jt.array([wval]).cast(dtype)
    gate = jt.array([[gval]]).cast(dtype)
    operation = 'nn.rms_norm.gated.inference'
    assert select_kernel(operation, x, w, gate, 0.3) is None
    with jt.no_grad():
        assert select_kernel(operation, x, w, gate, 0.3) is not None
        for _ in range(3):
            y = rms_norm_gated(x, w, gate, 0.3)
            y.sync()
            assert y.location() == 'device' and str(y.dtype) == dtype and not y.requires_grad
            np.testing.assert_array_equal(y.float32().numpy(), [[expected]])


def test_gated_rms_norm_declines_unsupported_operands_and_gate_grad():
    from jittor.backends.rocm.kernels.rms_norm import supports_gated

    x, weight = jt.ones((2, 128)).bfloat16().stop_grad(), jt.ones((128,)).bfloat16().stop_grad()
    gate = jt.ones(x.shape)
    assert not supports_gated(x, weight, gate)
    with jt.no_grad():
        assert supports_gated(x, weight, gate)
        assert not supports_gated(x, weight.float32(), gate)
        assert not supports_gated(x, weight, gate[:1])
        assert not supports_gated(x, weight, gate.float64())


@pytest.mark.parametrize('dtype', ['float16','bfloat16','float32'])
@pytest.mark.parametrize('width', [33,2048])
def test_single_round_residual_norm_fuses_only_exact_lazy_add(dtype,width):
    from jittor.nn.serving_ops import rms_norm
    from jittor.backends.rocm.kernels.rms_norm import _residual_operands
    rng=np.random.default_rng(314)
    with jt.no_grad():
        a=jt.array(rng.normal(size=(2,3,width)).astype('float32')).cast(dtype)
        b=jt.array(rng.normal(size=(2,3,width)).astype('float32')).cast(dtype)
        w=jt.array(rng.normal(size=width).astype('float32')).cast(dtype)
        aa,bb,ww=[v.float32().numpy().copy() for v in (a,b,w)]
        rounded=jt.array(aa+bb).cast(dtype).float32().numpy()
        expected=jt.array(_rms_reference(rounded,ww,1e-6).astype('float32')).cast(dtype).float32().numpy()
        h=a+b
        assert _residual_operands(h) is not None
        fused=rms_norm(h,w,1e-6,round_before_weight=False)
        assert len(fused._inputs())==3
        fused.sync()
        assert fused.location()=='device' and not fused.requires_grad
        tol=0.008 if dtype=='bfloat16' else 0.002 if dtype=='float16' else 2e-5
        np.testing.assert_allclose(fused.float32().numpy(),expected,atol=tol,rtol=tol)
        h.sync();assert _residual_operands(h) is None
        materialized=rms_norm(h,w,1e-6,round_before_weight=False)
        np.testing.assert_allclose(materialized.float32().numpy(),fused.float32().numpy(),atol=tol,rtol=tol)
        assert _residual_operands(a+b[:1]) is None
        np.testing.assert_array_equal(a.float32().numpy(),aa)
        np.testing.assert_array_equal(b.float32().numpy(),bb)


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
@pytest.mark.parametrize('width', [1028, 1032, 2048, 4096])
def test_packed_residual_norm_matches_materialized(dtype, width):
    from jittor.backends.rocm.kernels.rms_norm import rms_norm_single_round
    rng = np.random.default_rng(width)
    with jt.no_grad():
        a = jt.array(rng.normal(size=(257, width)).astype('float32')).cast(dtype).sync()
        b = jt.array(rng.normal(size=(257, width)).astype('float32')).cast(dtype).sync()
        w = jt.array(rng.normal(size=width).astype('float32')).cast(dtype).sync()
        actual = rms_norm_single_round(a + b, w).sync()
        expected = rms_norm_single_round((a + b).sync(), w).sync()
        assert actual.location() == expected.location() == 'device'
        np.testing.assert_allclose(actual.float32().numpy(), expected.float32().numpy(),
                                   rtol=0.008 if dtype == 'bfloat16' else 0.002, atol=1e-5)


# ========================================================================
# test_rocm_layer_vector.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor._runtime.dispatch import select_kernel



def _layer_vec_reference(raw, w, b, extent):
    rows = raw.astype(np.float64).reshape(-1, int(np.prod(extent)))
    with np.errstate(invalid='ignore'):
        centered = rows - rows.mean(-1, keepdims=True)
        y = centered / np.sqrt((centered * centered).mean(-1, keepdims=True) + 1e-5)
    return (y.reshape(raw.shape) * w + b).astype(np.float32)


@pytest.mark.parametrize('shape,extent', [
    ((4097, 260), (260,)), ((4096, 2, 384), (2, 384)),
    ((4096, 1024), (1024,)), ((4096, 513), (513,)),
    ((4095, 512), (512,)), ((4096, 1028), (1028,)),
    ((257, 1920), (1920,)), ((259, 3072), (3072,)),
])
def test_medium_layer_norm_stable_statistics_and_tails(shape, extent):
    rng = np.random.default_rng(239)
    raw = rng.normal(size=shape).astype(np.float32)
    rows = raw.reshape(-1, int(np.prod(extent)))
    rows[0] += np.float32(1e6)
    rows[1, ::2], rows[1, 1::2] = np.float32(3e38), np.float32(-3e38)
    rows[2, ::2], rows[2, 1::2] = np.float32(1e20), np.float32(-1e20)
    rows[3, 3], rows[4, 7] = np.inf, np.nan
    rows[5] = 3.25
    weight = rng.normal(size=extent).astype(np.float32)
    bias = rng.normal(size=extent).astype(np.float32)
    with jt.no_grad(), forbid_backend_fallbacks():
        x, w, b = map(jt.array, (raw, weight, bias))
        assert select_kernel('nn.layer_norm.inference', x, extent, w, b, 1e-5) is not None
        result = jt.nn.layer_norm(x, extent, w, b).sync()
        assert result.location() == 'device' and str(result.dtype) == 'float32'
        np.testing.assert_allclose(result.numpy(), _layer_vec_reference(raw, weight, bias, extent),
                                   rtol=3e-5, atol=5e-6, equal_nan=True)
        for actual, original in ((x, raw), (w, weight), (b, bias)):
            np.testing.assert_array_equal(actual.numpy(), original)


@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16'])
@pytest.mark.parametrize('layout', ['offset', 'transposed', 'aligned_wide'])
def test_medium_layer_norm_layout_and_dtype_guards(dtype, layout):
    rng = np.random.default_rng(240)
    rows, width = (257, 3072) if layout == 'aligned_wide' else (4096, 260)
    raw = rng.normal(size=(rows, width)).astype(np.float32)
    w, b = (rng.normal(size=width).astype(np.float32) for _ in range(2))
    with jt.no_grad(), forbid_backend_fallbacks():
        if layout == 'offset':
            base = jt.array(np.concatenate((np.zeros(1, dtype=np.float32), raw.flatten()))).cast(dtype)
            x = base[1:].reshape(rows, width)
            weight = jt.array(np.concatenate((np.zeros(1, dtype=np.float32), w))).cast(dtype)[1:]
        elif layout == 'transposed':
            base = jt.array(raw.T.copy()).cast(dtype)
            x = base.transpose((1, 0))
            weight = jt.array(w).cast(dtype)
        else:
            base = x = jt.array(raw).cast(dtype)
            weight = jt.array(w).cast(dtype)
        bias = jt.array(b).cast(dtype)
        actual_x, actual_w, actual_b = (v.float32().numpy() for v in (x, weight, bias))
        original_device = base.float32().numpy().copy()
        out = jt.nn.layer_norm(x, (width,), weight, bias).sync()
        assert out.location() == 'device' and str(out.dtype) == dtype
        np.testing.assert_allclose(out.float32().numpy(),
                                   _layer_vec_reference(actual_x, actual_w, actual_b, (width,)),
                                   rtol=3e-5 if dtype == 'float32' else 0.008,
                                   atol=5e-6 if dtype == 'float32' else 0.007)
        np.testing.assert_array_equal(base.float32().numpy(), original_device)


@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16'])
@pytest.mark.parametrize('width', [32, 47, 64, 65])
def test_short_layer_norm_narrow_rows(dtype, width):
    rng = np.random.default_rng(242)
    raw = rng.normal(size=(4099, width)).astype(np.float32)
    raw[0] = 1000 + rng.normal(0, 2, width)
    raw[1] = 2
    raw[2, 0] = np.inf
    raw[3, -1] = np.nan
    if dtype != 'float16':
        raw[4, ::2], raw[4, 1::2] = 1e20, -1e20
    with jt.no_grad(), forbid_backend_fallbacks():
        x = jt.array(raw).cast(dtype)
        w, b = (jt.array(rng.normal(size=width).astype(np.float32)).cast(dtype)
                for _ in range(2))
        xa, wa, ba = (v.float32().numpy() for v in (x, w, b))
        out = jt.nn.layer_norm(x, (width,), w, b).sync()
        assert out.location() == 'device' and str(out.dtype) == dtype
        np.testing.assert_allclose(out.float32().numpy(),
                                   _layer_vec_reference(xa, wa, ba, (width,)),
                                   rtol=3e-5 if dtype == 'float32' else 0.008,
                                   atol=5e-6 if dtype == 'float32' else 0.007,
                                   equal_nan=True)
        np.testing.assert_array_equal(x.float32().numpy(), xa)


def test_short_layer_norm_narrow_hip_graph():
    rng = np.random.default_rng(243)
    width = 64
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0), forbid_backend_fallbacks():
        w, b = (jt.array(rng.normal(size=width).astype(np.float32)).bfloat16().sync()
                for _ in range(2))
        wa, ba = (v.float32().numpy() for v in (w, b))
        step = jt.capture_step(lambda x: jt.nn.layer_norm(x, (width,), w, b), record=True)
        try:
            for i in range(6):
                raw = rng.normal(size=(4099, width)).astype(np.float32) + i
                x = jt.array(raw).bfloat16().sync()
                out = step(x).sync()
                assert out.location() == 'device'
                np.testing.assert_allclose(out.float32().numpy(),
                                           _layer_vec_reference(x.float32().numpy(), wa, ba, (width,)),
                                           rtol=0.008, atol=0.007)
            assert step.refused is None and step.stats['graph'] > 0, step._graph_refused
        finally:
            step.invalidate()


def test_medium_layer_norm_replay_fresh_values():
    rng = np.random.default_rng(241)
    shape, extent = (4096, 272), (272,)
    w_raw = rng.normal(size=extent).astype(np.float32)
    b_raw = rng.normal(size=extent).astype(np.float32)
    source = rng.normal(size=shape).astype(np.float32)
    with jt.flag_scope(auto_graph_replay=0), jt.no_grad(), forbid_backend_fallbacks():
        w, b = map(jt.array, (w_raw, b_raw))
        step = jt.capture_step(lambda x: jt.nn.layer_norm(x, extent, w, b), record=False)
        try:
            for i in range(6):
                raw = source + np.float32(i / 4)
                out = step(jt.array(raw)).sync()
                assert out.location() == 'device'
                np.testing.assert_allclose(out.numpy(), _layer_vec_reference(raw, w_raw, b_raw, extent),
                                           rtol=3e-5, atol=5e-6)
            assert step.refused is None and step.stats['replayed'] >= 2
        finally:
            step.invalidate()


@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16'])
@pytest.mark.parametrize('width,offset', [(4100, 0), (4100, 1), (4101, 0)])
def test_tiled_loss_normalization_packed_tail(dtype, width, offset):
    from jittor.backends.rocm.kernels import loss_rows

    rng = np.random.default_rng(244)
    rows = 17
    raw = rng.normal(size=(rows, width)).astype(np.float32)
    raw[0, :4096] = -np.inf
    raw[1] = np.nan  # ignored row must produce exactly zero loss and gradient
    labels = rng.integers(0, width, size=rows, dtype=np.int32)
    labels[0] = width - 1
    labels[1] = -100
    storage = jt.array(np.concatenate((np.zeros(offset, dtype=np.float32), raw.ravel()))).cast(dtype).sync()
    x = storage[offset:].reshape(rows, width).detach().start_grad()
    target = jt.array(labels)
    active = labels != -100
    xa = x.float32().numpy().astype(np.float64)
    shift = xa[active] - xa[active].max(axis=1, keepdims=True)
    probability = np.exp(shift)
    total = probability.sum(axis=1, keepdims=True)
    expected = np.zeros(rows, dtype=np.float64)
    expected[active] = np.log(total[:, 0]) - shift[np.arange(active.sum()), labels[active]]
    probability /= total
    probability[np.arange(active.sum()), labels[active]] -= 1
    expected_dx = np.zeros_like(xa)
    expected_dx[active] = probability
    weights = jt.array(active.astype(np.float32)).stop_grad()
    assert loss_rows.supports_cross_entropy(x, target, weights)
    with forbid_backend_fallbacks():
        # Call the provider directly to keep the offset view rather than
        # allowing a public owner to materialize it before dispatch.
        loss = loss_rows.cross_entropy(x, target, weights).sync()
        dx = jt.grad(loss.sum(), x).sync()
        assert loss.location() == dx.location() == 'device'
        np.testing.assert_allclose(loss.float32().numpy(), expected, rtol=3e-6, atol=3e-6)
        np.testing.assert_allclose(dx.float32().numpy(), expected_dx,
                                   rtol={'float32': 4e-6, 'float16': 5e-4, 'bfloat16': 4e-3}[dtype],
                                   atol=4e-7)


# ========================================================================
# test_rocm_dense_group_norm.py
# ========================================================================

import numpy as np
import pytest

import jittor as jt
from _helpers.rocm import native_rocm
from jittor._runtime.dispatch import select_kernel
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.backends.rocm.kernels import group_norm as _rocm_group_norm
from jittor.backends.rocm.kernels.normalization import group_norm as ordinary_group_norm



def tensor(x):
    return jt.array(x.astype(np.float32)).float16()


@pytest.mark.parametrize('shape,groups,silu,offset', [
    ((8, 64, 32, 128), 32, False, 0),       # 256-thread aligned row
    ((8, 96, 33, 63), 24, True, 0),        # odd spatial stride
    ((5, 128, 16, 256), 32, True, 0),     # wide stats, 128-bit channel packs
    ((5, 128, 16, 256), 32, False, 1),    # misaligned wide input
    ((5, 128, 25, 82), 32, False, 0),     # packed half2 but not 128-bit aligned
])
def test_dense_group_norm_statistics_affine_and_activation(shape, groups, silu, offset):
    rng = np.random.default_rng(809)
    raw = rng.normal(size=shape).astype(np.float16)
    rows = raw.reshape(shape[0] * groups, -1)
    rows[0, 0] = np.inf
    rows[1, -1] = -np.inf
    rows[2, 5] = np.nan
    rows[3] = 1000 + np.round(rows[3] * 1.5)
    rows[4] = 65504
    rows[4, 3] = -65504
    rows[5] = -0.0
    rows[6] *= np.float16(2**-18)
    w_raw = rng.uniform(0.5, 1.5, shape[1]).astype(np.float16)
    b_raw = rng.uniform(-0.2, 0.2, shape[1]).astype(np.float16)
    cpg = shape[1] // groups
    w_raw[5 * cpg:6 * cpg] = 1
    b_raw[5 * cpg:6 * cpg] = -0.0
    wide = rows.astype(np.float64)
    with np.errstate(invalid='ignore', over='ignore'):
        centered = wide - wide.mean(-1, keepdims=True)
        normalized = centered / np.sqrt((centered * centered).mean(-1, keepdims=True) + 1e-5)
        ref = (normalized.reshape(shape) * w_raw.reshape(1, -1, 1, 1)
               + b_raw.reshape(1, -1, 1, 1)).astype(np.float16).astype(np.float32)
        if silu:
            ref = (ref / (1 + np.exp(-ref))).astype(np.float16).astype(np.float32)

    with jt.no_grad(), forbid_backend_fallbacks():
        w, b = map(tensor, (w_raw, b_raw))
        x = tensor(np.pad(raw.ravel(), (offset, 0))).sync()
        x = (x[offset:] if offset else x).reshape(shape)
        assert x._storage_offset() == offset
        assert select_kernel('nn.group_norm', x, groups, w, b, 1e-5).__name__ == '_group_norm_dense_group_norm'
        out = jt.nn.group_norm(x, groups, w, b, 1e-5)
        signed_zeros = ordinary_group_norm(x, groups, w, b, 1e-5).float32().numpy()
        normalized_out = out.float32().numpy()
        np.testing.assert_array_equal(normalized_out.reshape(rows.shape)[5], 0)
        np.testing.assert_array_equal(np.signbit(normalized_out.reshape(rows.shape)[5]),
                                      np.signbit(signed_zeros.reshape(rows.shape)[5]))
        if silu:
            out = jt.nn.silu(jt.nn.group_norm(x, groups, w, b, 1e-5))
        out.sync()
        assert out.location() == 'device' and str(out.dtype) == 'float16' and not out.requires_grad
        np.testing.assert_allclose(out.float32().numpy(), ref, atol=3e-4, rtol=2e-3, equal_nan=True)


def test_dense_group_norm_preserves_fallback_boundaries():
    with jt.no_grad():
        x = jt.ones((8, 64, 32, 128)).float16()
        w, b = jt.ones((64,)).float16(), jt.zeros((64,)).float16()
        assert _rocm_group_norm.supports_dense(x, 32, w, b)
        assert not _rocm_group_norm.supports_dense(x.float32(), 32, w.float32(), b.float32())
        assert not _rocm_group_norm.supports_dense(x.bfloat16(), 32, w.bfloat16(), b.bfloat16())
        assert not _rocm_group_norm.supports_dense(x, 32, 1, b)
        assert not _rocm_group_norm.supports_dense(x, 32, w, b, 1e-50)
        view = x._storage_permute((0, 1, 3, 2))
        assert not view._storage_is_contiguous()
        assert not _rocm_group_norm.supports_dense(view, 32, w, b)
        assert not _rocm_group_norm.supports_dense(x[:, :, :8, :].contiguous(), 32, w, b)
        assert not _rocm_group_norm.supports_dense(x[:2].contiguous(), 32, w, b)
        assert _rocm_group_norm.supports_wide(x[:2].contiguous(), 32, w, b)
        with jt.flag_scope(amp_reg=18):
            assert not _rocm_group_norm.supports_dense(x, 32, w, b)
    with jt.enable_grad():
        w.start_grad()
        assert not _rocm_group_norm.supports_dense(x, 32, w, b)


# ========================================================================
# test_rocm_wide_group_norm.py
# ========================================================================

from unittest.mock import patch
import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm
from jittor._runtime.dispatch import select_kernel
from jittor.backends.rocm.kernels import group_norm as _rocm_group_norm_wide



@pytest.mark.parametrize('shape,groups,activation', [((1,16,257,257),4,False),
                                                   ((2,12,256,256),3,True),
                                                   ((2,96,33,85),32,False),
                                                   ((2,80,65,63),16,True),
                                                   ((4,64,129,129),32,True)])
def test_wide_groups_match_centered_reference(shape, groups, activation):
    rng = np.random.default_rng(1047)
    raw = rng.normal(1000., 1., shape).astype('float16')
    scale = np.linspace(.5, 1.5, shape[1]).astype('float16')
    shift = np.linspace(-.25, .25, shape[1]).astype('float16')
    with jt.no_grad():
        x, w, b = [jt.array(v.astype('float32')).float16() for v in (raw,scale,shift)]
        args = (x, groups, w, b, 1e-5)
        assert _rocm_group_norm_wide.supports_wide(*args) and select_kernel('nn.group_norm', *args) is not None
        with patch.object(_rocm_group_norm_wide, 'wide_group_norm', wraps=_rocm_group_norm_wide.wide_group_norm) as called:
            y = jt.nn.group_norm(*args)
            if activation: y = jt.nn.silu(y)
            y.sync(); assert called.call_count==1
        assert y.location()=='device' and str(y.dtype)=='float16' and not y.requires_grad
        ref = raw.astype('float64').reshape(shape[0],groups,-1)
        centered = ref-ref.mean(axis=-1,keepdims=True)
        ref = (centered/np.sqrt((centered*centered).mean(axis=-1,keepdims=True)+1e-5)).reshape(shape)
        ref = (ref*scale.reshape(1,-1,1,1)+shift.reshape(1,-1,1,1)).astype('float16').astype('float64')
        if activation: ref = (ref/(1+np.exp(-ref))).astype('float16').astype('float64')
        np.testing.assert_allclose(y.float32().numpy(),ref,rtol=.002,atol=1e-4)


def test_wide_groups_extremes_and_fallback_boundaries():
    shape=(1,16,256,256);g=4
    raw=np.ones(shape,'float16');raw[:,0,0,0]=np.nan;raw[:,4,0,0]=np.inf
    raw[:,8:12]=65504.;raw[:,8:12,:,::2]=-65504.;raw[:,12:]=321.
    with jt.no_grad():
        x=jt.array(raw.astype('float32')).float16();w=jt.ones((16,)).float16();b=jt.zeros((16,)).float16()
        y=jt.nn.group_norm(x,g,w,b,1e-5);y.sync()
        actual=y.float32().numpy();assert np.isnan(actual[:,:8]).all()
        np.testing.assert_array_equal(actual[:,8:12],np.sign(raw[:,8:12]))
        np.testing.assert_array_equal(actual[:,12:],0.)
        assert not _rocm_group_norm_wide.supports_wide(x.float32(),g,w.float32(),b.float32())
        assert not _rocm_group_norm_wide.supports_wide(x,g,w,0.)
        assert not _rocm_group_norm_wide.supports_wide(x[:, :, :8, :8].contiguous(),16,w,b)
        with jt.flag_scope(amp_reg=18): assert not _rocm_group_norm_wide.supports_wide(x,g,w,b)
    with jt.enable_grad():
        x.start_grad();assert not _rocm_group_norm_wide.supports_wide(x,g,w,b)


@pytest.mark.parametrize('kind,dtype,width,rows,affine', [
    ('rms', 'float32', 65, 5, 'trainable'),
    ('rms', 'float16', 256, 131, 'frozen'),
    ('rms', 'bfloat16', 2048, 129, 'trainable'),
    ('rms', 'float32', 33, 5, 'none'),
    ('layer', 'float32', 768, 1025, 'trainable'),
    ('layer', 'float16', 256, 129, 'trainable'),
    ('layer', 'bfloat16', 65, 5, 'none'),
])
def test_fused_rocm_row_training(kind, dtype, width, rows, affine):
    from pathlib import Path
    from jittor._runtime.dispatch import override_kernel, try_dispatch

    rng = np.random.default_rng(1794)
    # The odd widths exercise scalar tails and a strided activation.
    raw = rng.normal(size=(width, rows)).astype('float32')
    seed = rng.normal(size=(rows, width)).astype('float32')
    wr, br = (rng.normal(size=width).astype('float32') for _ in range(2))
    op = f'nn.{kind}_norm.training'

    def run(fused):
        x = jt.array(raw).cast(dtype).transpose(1, 0)
        w = jt.array(wr).cast(dtype) if affine != 'none' else None
        b = jt.array(br).cast(dtype) if kind == 'layer' and affine == 'trainable' else None
        if affine == 'frozen':
            w.stop_grad()
        dy = jt.array(seed).cast(dtype).stop_grad()
        args = (x, w, 1e-5) if kind == 'rms' else (x, (width,), w, b, 1e-5)
        assert (select_kernel(op, *args) is not None) == fused
        if kind == 'layer':
            y = jt.nn.layer_norm(*args)
        elif w is not None:
            y = jt.nn.rms_norm(*args)
        elif fused:
            y = try_dispatch(op, *args)
        else:
            wide = x.float32()
            y = (wide * (wide.sqr().mean(-1, keepdims=True) + 1e-5).rsqrt()).cast(dtype)
        assert y.requires_grad
        grad_inputs = [t for t in (x, w, b) if t is not None and t.requires_grad]
        grads = jt.grad((y * dy).sum(), grad_inputs)
        values = [v.sync() for v in (y, *grads)]
        assert all(v.location() == 'device' for v in values)
        return [v.float32().numpy().copy() for v in values], (x, w, b, dy)

    with jt.profile_scope() as report:
        actual, inputs = run(True)
    generated = '\n'.join(Path(row[1]).read_text() for row in report[1:]
                          if len(row) > 1 and Path(row[1]).is_file())
    assert f'hip_{kind}_norm_forward' in generated
    assert f'hip_{kind}_norm_backward' in generated
    assert ('hip_norm_affine_finish' in generated) == (affine == 'trainable')
    with override_kernel(op, 'rocm', None):
        expected, _ = run(False)
    tol = {'float32': 5e-5, 'float16': .003, 'bfloat16': .02}[dtype]
    # The unfused path can round every affine contribution before its sum.
    # Check affine VJPs against FP32 accumulation, including cancellation
    # near zero (where agreement with the narrow sum is not meaningful).
    for a, e in zip(actual[:2], expected[:2]):
        np.testing.assert_allclose(a, e, rtol=tol, atol=tol)
    if affine == 'trainable':
        x, w, b, dy = (v.float32().numpy() if v is not None else None for v in inputs)
        if kind == 'rms':
            h = _rms_reference(x, 1.0, 1e-5)
            h = jt.array(h.astype('float32')).cast(dtype).float32().numpy()
        else:
            h, _ = normalized(x, 'layer', (width,))
        ref = [jt.array((dy * h).sum(0).astype('float32')).cast(dtype).float32().numpy()]
        if b is not None:
            ref.append(jt.array(dy.sum(0)).cast(dtype).float32().numpy())
        for a, e in zip(actual[2:], ref):
            np.testing.assert_allclose(a, e, rtol=tol, atol=tol)


@pytest.mark.parametrize('kind', ['rms', 'layer', 'residual'])
def test_fused_rocm_row_training_higher_derivative(kind):
    from jittor._runtime.dispatch import override_kernel
    rng = np.random.default_rng(1795)
    raw, residual, seed, probe = (rng.normal(size=(3, 65)).astype('float32') for _ in range(4))
    wr = rng.normal(size=65).astype('float32')
    op = {'rms': 'nn.rms_norm.training', 'layer': 'nn.layer_norm.training',
          'residual': 'nn.add_rms_norm.training'}[kind]

    def run():
        x, r, w = map(jt.array, (raw, residual, wr))
        d, p = (jt.array(t).stop_grad() for t in (seed, probe))
        if kind == 'rms':
            y = jt.nn.rms_norm(x, w)
        elif kind == 'layer':
            y = jt.nn.layer_norm(x, (65,), w, None)
        else:
            y, total = jt.nn.fused_add_rms_norm(x, r, w)
            y = y + total * 0.25
        dx, dw = jt.grad((y * d).sum(), [x, w])
        second = jt.grad((dx * p).sum() + dw.sum() * .125, [x, w])
        return [v.numpy().copy() for v in (y, dx, dw, *second)]

    actual = run()
    from contextlib import ExitStack
    with ExitStack() as stack:
        for name in {op, 'nn.rms_norm.training'}:
            stack.enter_context(override_kernel(name, 'rocm', None))
        expected = run()
    for a, e in zip(actual, expected):
        np.testing.assert_allclose(a, e, rtol=5e-5, atol=2e-5)


def test_fused_rocm_residual_rms_inference_and_multihead():
    from jittor._runtime.dispatch import try_dispatch
    rng = np.random.default_rng(1796)
    with jt.no_grad():
        x = jt.array(rng.normal(size=(2, 3, 128)).astype('float32')).bfloat16()
        r = jt.array(rng.normal(size=x.shape).astype('float32')).bfloat16()
        w = jt.array(rng.normal(size=128).astype('float32')).bfloat16()
        total = x + r
        for single_round in (False, True):
            op = 'nn.add_rms_norm.' + ('single_round.' if single_round else '') + 'inference'
            assert select_kernel(op, x, r, w, 1e-6) is not None
            y, saved = jt.nn.fused_add_rms_norm(x, r, w, round_before_weight=not single_round)
            wide = total.float32()
            unit = wide * (wide.sqr().mean(-1, keepdims=True) + 1e-6).rsqrt()
            ref = (unit * w.float32()).bfloat16() if single_round else unit.bfloat16() * w
            np.testing.assert_array_equal(saved.float32().numpy(), total.float32().numpy())
            np.testing.assert_allclose(y.float32().numpy(), ref.float32().numpy(), rtol=.008, atol=.001)
        weightless = try_dispatch('nn.rms_norm.weightless.inference', total, 1e-6)
        np.testing.assert_allclose(weightless.float32().numpy(), unit.bfloat16().float32().numpy(), rtol=.008, atol=.001)
        mw = jt.array(rng.normal(size=(3, 128)).astype('float32'))
        y = jt.nn.multihead_rms_norm_cuda(x, mw, scale=2.0, min_norm=16.0)
        x_np = x.float32().numpy()
        ref = x_np * mw.numpy() * (2.0 / np.maximum(16.0, np.linalg.norm(x_np, axis=-1, keepdims=True)))
        assert y.sync().location() == 'device' and not y.requires_grad
        np.testing.assert_allclose(y.float32().numpy(), ref, rtol=.005, atol=1e-4)


def test_fused_rocm_residual_layer_norm_amp():
    from jittor._runtime.dispatch import try_dispatch
    rng = np.random.default_rng(1812)
    a = jt.array(rng.normal(size=(129, 256)).astype('float32')).bfloat16()
    b = jt.array(rng.normal(size=a.shape).astype('float32')).bfloat16().stop_grad()
    w = jt.array(rng.normal(size=256).astype('float32'))
    beta = jt.array(rng.normal(size=256).astype('float32'))
    seed = jt.array(rng.normal(size=a.shape).astype('float32')).stop_grad()
    total = a + b
    value = try_dispatch('nn.add_layer_norm.amp_training', total, (256,), w, beta, 1e-5)
    assert value is not None and str(value.dtype) == 'float32'
    grads = jt.grad((value * seed).sum() + total.float32().sum(), [a, w, beta])
    xhat, inverse = normalized(total.float32().numpy(), 'layer', (256,))
    g = seed.numpy() * w.numpy()
    dx = inverse * (g - g.mean(-1, keepdims=True) - xhat * (g * xhat).mean(-1, keepdims=True))
    # The VJP of the normalization is cast before adding the residual cotangent.
    dx = (jt.array(dx.astype('float32')).bfloat16() + 1).float32().numpy()
    for v, ref, atol in zip((value, *grads), (xhat*w.numpy()+beta.numpy(), dx,
                            (seed.numpy()*xhat).sum(0), seed.numpy().sum(0)), (5e-5, .015, 5e-5, 5e-5)):
        assert v.sync().location() == 'device'
        np.testing.assert_allclose(v.float32().numpy(), ref, rtol=atol, atol=atol)


def test_fused_rocm_training_hip_graph_replay():
    assert jt.core.graph_capture_supported()
    rng = np.random.default_rng(1813)
    weight = jt.array(rng.normal(size=256).astype('float32')).sync()
    seed = jt.array(rng.normal(size=(129, 256)).astype('float32')).stop_grad().sync()

    def train(x):
        y = jt.nn.rms_norm(x, weight)
        return jt.grad((y * seed).sum(), [x, weight])

    cap = jt.capture_step(train, record=True)
    try:
        for _ in range(6):
            raw = rng.normal(size=seed.shape).astype('float32')
            dx, dw = cap(jt.array(raw))
            h = _rms_reference(raw, 1.0, 1e-6)
            r = 1.0 / np.sqrt((raw.astype('float64')**2).mean(-1, keepdims=True) + 1e-6)
            g = seed.numpy() * weight.numpy()
            np.testing.assert_allclose(dx.numpy(), r * (g - h * (h*g).mean(-1, keepdims=True)), rtol=4e-5, atol=4e-5)
            np.testing.assert_allclose(dw.numpy(), (seed.numpy() * h).sum(0), rtol=4e-5, atol=4e-5)
        assert cap.refused is None and cap.stats['graph'] > 0, cap._graph_refused
    finally:
        cap.invalidate()


@pytest.mark.parametrize('dtype,shape,groups,offset', [
    ('float32', (2, 6, 5, 7), 3, 1),
    ('float32', (2, 8, 32, 64), 4, 0),
    ('float16', (3, 12, 13, 16), 4, 0),
    ('bfloat16', (2, 6, 9, 9), 2, 1),
])
def test_group_norm_training_tiled_gradients(dtype, shape, groups, offset):
    rng = np.random.default_rng(2891)
    raw = rng.normal(size=int(np.prod(shape)) + offset).astype('float32')
    x = jt.array(raw).cast(dtype)[offset:].reshape(shape).start_grad()
    w, b = [jt.array(rng.normal(size=shape[1]).astype('float32')).cast(dtype) for _ in range(2)]
    dy = jt.array(rng.normal(size=shape).astype('float32')).cast(dtype).stop_grad()
    assert select_kernel('nn.group_norm.training', x, groups, w, b, 1e-5) is not None
    y = jt.nn.group_norm(x, groups, w, b)
    grads = jt.grad((y * dy).sum(), [x, w, b])
    raw, scale, shift, seed = [t.float32().numpy() for t in (x, w, b, dy)]
    h, inv = normalized(raw, 'group', groups)
    g = (seed * scale.reshape(1, -1, 1, 1)).reshape(shape[0], groups, -1)
    hg = h.reshape(g.shape)
    dx = (inv * (g - g.mean(-1, keepdims=True) - hg * (g * hg).mean(-1, keepdims=True))).reshape(shape)
    expected = [h * scale.reshape(1, -1, 1, 1) + shift.reshape(1, -1, 1, 1), dx,
                (seed * h).sum((0, 2, 3)), seed.sum((0, 2, 3))]
    tol = {'float32': 5e-5, 'float16': .003, 'bfloat16': .02}[dtype]
    for actual, wanted in zip((y, *grads), expected):
        actual.sync()
        assert actual.location() == 'device' and actual.dtype == x.dtype
        np.testing.assert_allclose(actual.float32().numpy(), wanted, rtol=tol, atol=tol)


def test_group_norm_training_higher_derivative_and_graph():
    from jittor._runtime.dispatch import override_kernel
    rng = np.random.default_rng(2892)
    shape = (2, 6, 5, 7)
    w, b = [jt.array(rng.normal(size=6).astype('float32')).sync() for _ in range(2)]
    seed, probe = [jt.array(rng.normal(size=shape).astype('float32')).stop_grad().sync() for _ in range(2)]

    def train(x):
        y = jt.nn.group_norm(x, 3, w, b)
        return jt.grad((y * seed).sum(), [x, w, b])

    raw = rng.normal(size=shape).astype('float32')
    def second():
        x = jt.array(raw)
        dx, dw, db = train(x)
        return [v.numpy() for v in jt.grad((dx * probe).sum() + dw.sum() * .125 + db.sum(), [x, w])]

    actual = second()
    with override_kernel('nn.group_norm.training', 'rocm', None):
        expected = second()
    for a, e in zip(actual, expected):
        np.testing.assert_allclose(a, e, rtol=1e-4, atol=1e-4)

    cap = jt.capture_step(train, record=True)
    try:
        for _ in range(6):
            raw = rng.normal(size=shape).astype('float32')
            grads = cap(jt.array(raw))
            with override_kernel('nn.group_norm.training', 'rocm', None):
                ref = train(jt.array(raw))
            for a, e in zip(grads, ref):
                np.testing.assert_allclose(a.numpy(), e.numpy(), rtol=5e-5, atol=5e-5)
        assert cap.refused is None and cap.stats['graph'] > 0, cap._graph_refused
    finally:
        cap.invalidate()
