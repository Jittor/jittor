"""910B spatial operators and direct writes through private gradient views."""
import itertools

import jittor as jt
import numpy as np
import pytest

from _helpers import capability
from _helpers.grid_sample_reference import bilinear_grid_sample
from _helpers.spatial_reference import bilinear_resize, conv_transpose2d
from jittor.backends.acl.kernels._soc import soc_name


@pytest.fixture(autouse=True)
def acl():
    if not capability.check_accelerator("acl", backend=jt).enabled or not soc_name().startswith("Ascend910B"):
        pytest.skip("requires Ascend910B")
    with jt.flag_scope(use_cuda=1, auto_graph_replay=0, acl_allow_hf32=0):
        yield
        jt.sync_all(True)
        assert jt.core.backend_fallback_count() == 0


def spatial_case(name, variant, dtype):
    rng = np.random.RandomState(25)

    def values(shape):
        return rng.uniform(-.7, .7, shape).astype(dtype)

    if name == "grid":
        shape = (1, 2, 1, 4) if variant else (2, 1, 3, 2)
        grid = values((shape[0], 2, 3, 2))
        grid[..., 0] += .7
        return jt.nn.grid_sample, bilinear_grid_sample, [values(shape), grid]
    if name == "resize":
        size = (1, 5) if variant else (4, 2)
        return (lambda x: jt.nn.interpolate(x, size=size, mode="bilinear", align_corners=variant),
                lambda x: bilinear_resize(x, size, variant), [values((1, 2, 3, 4))])
    groups = 2 if variant else 1
    stride, padding, extra, dilation = (2, 1), (1, 0), (1, 0), (1, 2)
    return (lambda x, w, b: jt.nn.conv_transpose2d(x, w, b, stride, padding, extra, groups, dilation),
            lambda x, w, b: conv_transpose2d(x, w, b, stride, padding, extra, dilation, groups),
            [values((1, 2, 3, 2)), values((2, 2, 2, 2)), values((2 * groups,))])


def reference_gradients(fn, inputs, cotangent):
    work = [x.astype(np.float64) for x in inputs]
    result = []
    for tensor in work:
        grad = np.empty_like(tensor)
        for idx in np.ndindex(tensor.shape):
            saved = tensor[idx]
            tensor[idx] = saved + 1e-5
            plus = fn(*work)
            tensor[idx] = saved - 1e-5
            minus = fn(*work)
            tensor[idx] = saved
            grad[idx] = ((plus - minus) * cotangent).sum() / 2e-5
        result.append(grad)
    return result


@pytest.mark.parametrize("name,dtype,variant", itertools.product(
    ("conv", "grid", "resize"), ("float16", "float32"), (False, True)))
def test_spatial_gradient_replay(name, dtype, variant):
    operation, reference, inputs = spatial_case(name, variant, dtype)
    weights = np.random.RandomState(41).normal(size=reference(*inputs).shape).astype(dtype)

    def step(coeff, *args):
        y = operation(*args)
        return (y, *jt.grad((y * coeff).sum(), list(args)))

    run = jt.capture_step(step)
    try:
        for i in range(7):
            args = [np.roll(x, i % 2, axis=-2) if x.ndim >= 2 else x for x in inputs]
            result = run(jt.array(weights), *[jt.array(x) for x in args])
            expected = [reference(*args), *reference_gradients(reference, args, weights)]
            assert len(result) == len(expected)
            tol = .006 if dtype == "float16" else 3e-5
            for actual, ref in zip(result, expected):
                actual.sync(True)
                assert actual.location() == "device"
                np.testing.assert_allclose(actual.numpy(), ref, atol=tol, rtol=tol)
        assert run.stats["graph"] > 0
    finally:
        run.invalidate()


@pytest.mark.parametrize("keep_view", [False, True])
def test_sliced_attention_keys_preserve_gradients_and_live_views(keep_view):
    rng = np.random.RandomState(53)
    source = rng.normal(size=(3, 2, 3, 5)).astype("float32")
    x = jt.array(source)
    q, k, v = (x[i] for i in range(3))
    kt = k.transpose(0, 2, 1)
    a = jt.matmul(q, kt)
    y = jt.matmul(a, v).sum()
    if keep_view:
        y = y + kt.sum()
    qn, kn, vn = source
    da = np.ones_like(vn) @ vn.swapaxes(-1, -2)
    ref = np.stack((da @ kn, da.swapaxes(-1, -2) @ qn + int(keep_view),
                    (qn @ kn.swapaxes(-1, -2)).swapaxes(-1, -2) @ np.ones_like(vn)))
    np.testing.assert_allclose(jt.grad(y, x).numpy(), ref, atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(kt.numpy(), kn.swapaxes(-1, -2))


@pytest.mark.parametrize("name", ["conv", "resize", "grid"])
def test_spatial_inference_graph_reads_new_inputs(name):
    operation, reference, inputs = spatial_case(name, True, "float32")

    class Model(jt.Module):
        def execute(self, *args):
            return operation(*args)

    with jt.no_grad():
        model = jt.graph_replay(Model())
        try:
            for i in range(8):
                args = [x * (1 - .01 * i) for x in inputs]
                y = model(*map(jt.array, args))
                np.testing.assert_allclose(y.numpy(), reference(*args), rtol=3e-5, atol=3e-5)
            assert model.stats["graph"] > 0
        finally:
            model.invalidate()


@pytest.mark.parametrize("name", ["conv", "resize", "grid"])
def test_spatial_hessian_vector_product(name):
    operation, reference, inputs = spatial_case(name, False, "float32")
    rng = np.random.RandomState(73)
    directions = [rng.uniform(-.3, .3, x.shape) for x in inputs]
    x = [jt.array(v) for v in inputs]
    out = operation(*x)
    first = jt.grad(out.sqr().sum(), x, retain_graph=True)
    contraction = sum((v * jt.array(d.astype("float32"))).sum()
                      for v, d in zip(first, directions))
    hessian = jt.grad(contraction, x)

    def gradient_at(delta):
        args = [v.astype(np.float64) + delta * d for v, d in zip(inputs, directions)]
        return reference_gradients(reference, args, 2 * reference(*args))

    eps = 1e-4
    for actual, plus, minus in zip(hessian, gradient_at(eps), gradient_at(-eps)):
        np.testing.assert_allclose(actual.numpy(), (plus - minus) / (2 * eps),
                                   rtol=3e-4, atol=4e-4)


def test_linear_layout_and_provider_override():
    from jittor._runtime.dispatch import override_kernel, select_kernel
    from jittor.backends.acl.kernels.neural import linear_bias_acl

    x, w, b = jt.ones((3, 4)), jt.ones((5, 4)), jt.ones(5)
    select = lambda *args: select_kernel("linear_bias_accumulator", *args)
    assert select(x, w, b) is linear_bias_acl
    assert select(x.reshape(1, 3, 1, 4), w, b) is linear_bias_acl
    assert select(x, w, b.float16()) is None
    assert select(x, w, jt.ones(4)) is None
    assert select(jt.empty((0, 4)), w, b) is None
    with jt.flag_scope(transpose_storage_view=1):
        strided = jt.core.ops.transpose(jt.ones((4, 3)), (1, 0))
        assert not strided._storage_is_contiguous()
        assert select(strided, w, b) is None

    def override(x, w, b):
        return x.sum()

    with override_kernel("linear_bias_accumulator", "acl", override):
        assert jt.nn.linear(x, w, b).item() == 12
    assert select(x, w, b) is linear_bias_acl


@pytest.mark.parametrize("name", ["conv", "grid", "resize"])
def test_spatial_strided_inputs(name):
    fn, reference, inputs = spatial_case(name, True, "float32")
    with jt.flag_scope(transpose_storage_view=1):
        args = []
        for values in inputs:
            if values.ndim >= 2:
                axes = list(range(values.ndim))
                axes[-2], axes[-1] = axes[-1], axes[-2]
                base = jt.array(values.swapaxes(-1, -2).copy())
                args.append(jt.core.ops.transpose(base, axes))
            else:
                args.append(jt.array(values))
        assert any(not x._storage_is_contiguous() for x in args)
        out = fn(*args)
        coeff = np.random.RandomState(19).uniform(-1, 1, out.shape).astype("float32")
        grads = jt.grad((out * jt.array(coeff)).sum(), args)
        for got, ref in zip((out, *grads), (reference(*inputs), *reference_gradients(reference, inputs, coeff))):
            np.testing.assert_allclose(got.numpy(), ref, atol=3e-5, rtol=3e-5)
