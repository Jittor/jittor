"""BatchNorm inference dispatch, coefficient lifetime and convolution offers."""

from types import SimpleNamespace

import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime.dispatch import override_kernel, register_kernel, unregister_kernel
from jittor.nn.functional import normalization as norm
from jittor.nn.functional._layout import channels_last_view


@pytest.fixture(params=[0, pytest.param(1, marks=pytest.mark.cuda)], ids=["cpu", "cuda"])
def device(request):
    if request.param:
        capability.require_accelerator("cuda")
    with jt.flag_scope(use_cuda=request.param, auto_convert_64_to_32=0,
                       amp_reg=0, backend_fallback="error"):
        yield request.param


def _read(x, device):
    x.sync()
    if device:
        assert x.location() == "device"
    return (x.float32() if str(x.dtype) == "bfloat16" else x).numpy()


@pytest.mark.parametrize("shape,last", [
    ((4, 3), False), ((2, 3, 5), False), ((2, 3, 4, 5), False),
    ((2, 3, 4, 5), True), ((2, 3, 2, 4, 5), False),
])
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16", "float64"])
@pytest.mark.parametrize("affine", [False, True])
def test_eval_and_backward(device, shape, last, dtype, affine):
    # Dyadic values make both the definition and scale/shift exact, including
    # the final cast. A unit cotangent gives exact reductions in FP32.
    data = (np.arange(np.prod(shape)).reshape(shape) % 9 - 4).astype("float32") / 4
    cls = {2: jt.nn.BatchNorm1d, 3: jt.nn.BatchNorm1d,
           4: jt.nn.BatchNorm2d, 5: jt.nn.BatchNorm3d}[len(shape)]
    bn = cls(3, eps=0.25, affine=affine).eval()
    mean = np.array([0.5, -0.25, 0], "float32")
    var = np.array([0.75, 3.75, 0.75], "float32")
    weight = np.array([1, -2, 0.5], "float32") if affine else np.ones(3)
    bias = np.array([-1, 0.5, 0.25], "float32") if affine else np.zeros(3)
    param_dtype = "float64" if dtype == "float64" else "float32"
    bn.running_mean = jt.array(mean).cast(param_dtype).stop_grad()
    bn.running_var = jt.array(var).cast(param_dtype).stop_grad()
    if affine:
        bn.weight = jt.array(weight).cast(param_dtype).start_grad()
        bn.bias = jt.array(bias).cast(param_dtype).start_grad()
    if last:
        storage = jt.array(data.transpose(0, 2, 3, 1).copy()).cast(dtype).sync()
        x = channels_last_view(storage)
    else:
        x = jt.array(data).cast(dtype)
    x.start_grad()
    axes = (0,) + tuple(range(2, len(shape)))
    view = (1, 3) + (1,) * (len(shape) - 2)
    std = np.sqrt(var + bn.eps)
    xhat = (data - mean.reshape(view)) / std.reshape(view)
    expected = xhat * weight.reshape(view) + bias.reshape(view)
    with jt.no_grad():
        y = norm.batch_norm(x, bn.running_mean, bn.running_var,
                            bn.weight if affine else None, bn.bias if affine else None, eps=bn.eps)
        assert y.is_stop_grad() and str(y.dtype) == dtype
        np.testing.assert_array_equal(_read(y, device), expected)
        again = bn(x)
        if last:
            assert again._storage_strides()[1] == 1
        np.testing.assert_array_equal(_read(again, device), expected)
    y = bn(x)
    assert str(y.dtype) == dtype
    targets = [x] + ([bn.weight, bn.bias] if affine else [])
    grads = jt.grad(y.sum(), targets)
    np.testing.assert_array_equal(_read(y, device), expected)
    np.testing.assert_array_equal(_read(grads[0], device),
                                  np.broadcast_to((weight / std).reshape(view), shape))
    if affine:
        np.testing.assert_array_equal(_read(grads[1], device), xhat.sum(axes))
        np.testing.assert_array_equal(_read(grads[2], device), np.ones(shape).sum(axes))


@pytest.mark.parametrize("affine", [False, True])
def test_untracked_eval_uses_batch_statistics(device, affine):
    bn = jt.nn.BatchNorm2d(3, track_running_stats=False, affine=affine).eval()
    data = np.random.default_rng(51).normal(size=(2, 3, 4, 5)).astype("float32")
    axes = (0, 2, 3)
    for no_grad in (True, False):
        with jt.flag_scope(no_grad=int(no_grad)):
            a = data + 4 if no_grad else data * 2
            x = jt.array(a)
            y = bn(x)
            std = np.sqrt(a.var(axes, keepdims=True) + bn.eps)
            expected = (a - a.mean(axes, keepdims=True)) / std
            np.testing.assert_allclose(_read(y, device), expected, rtol=1e-5, atol=1e-5)
            if not no_grad:
                dx = jt.grad((y * x).sum(), x)
                np.testing.assert_allclose(_read(dx, device), expected * (1 + bn.eps / std**2),
                                           rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(bn.running_mean.numpy(), np.zeros(3))
    np.testing.assert_array_equal(bn.running_var.numpy(), np.ones(3))


@pytest.mark.parametrize("index", range(4), ids=["mean", "variance", "weight", "bias"])
def test_cache_invalidation(device, index):
    with jt.no_grad():
        x = jt.full((2, 3), 5.)
        values = [jt.full((3,), float(i)).contiguous().sync() for i in (1, 2, 3, 4)]
        expected = np.array([[i] * 3 for i in (1, 2, 3, 4)], dtype="float32")

        def check(eps=1e-5):
            m, v, w, b = expected
            ref = (5 - m) / np.sqrt(v + eps) * w + b
            out = norm.batch_norm(x, *values, eps=eps)
            np.testing.assert_allclose(_read(out, device), np.tile(ref, (2, 1)),
                                       rtol=2e-6, atol=2e-6)

        check()
        cached = getattr(values[1], norm._EVAL_COEFFICIENTS)
        check()
        assert getattr(values[1], norm._EVAL_COEFFICIENTS) is cached
        values[index]._copy_into(jt.full((3,), 6.).sync(), False)
        expected[index] = 6
        check()
        values[index].update(jt.full((3,), 7.))
        expected[index] = 7
        check()
        values[index].assign(jt.full((3,), 8.))
        expected[index] = 8
        check()
        values[index] += 1
        expected[index] += 1
        check()
        values[index][1] = 10.
        expected[index, 1] = 10
        check()
        values[index] = jt.full((3,), 11.)
        expected[index] = 11
        check()
        check(0.5)
        values[index] = values[index].float64() + 1
        expected[index] += 1
        check()


@pytest.mark.parametrize("backend", ["specific", "*"])
def test_no_grad_dispatch_override(device, backend):
    # The legacy backend hook is a read-only proxy for this registry.
    if backend == "specific":
        backend = "cuda" if device else "cpu"
    with jt.no_grad():
        args = jt.ones((2, 3)), jt.zeros(3), jt.ones(3)
        baseline = norm.batch_norm(*args)
        sentinel = jt.zeros((2, 3))

        def custom(x, w, b, m, v, eps):
            assert m is args[1] and v is args[2]
            return sentinel

        op = "nn.batch_norm.eval"
        register_kernel(op, backend, custom, priority=100)
        try:
            assert norm.batch_norm(*args) is sentinel
        finally:
            unregister_kernel(op, backend, custom)
        np.testing.assert_array_equal(_read(norm.batch_norm(*args), device), baseline.numpy())
        with override_kernel(op, backend, custom):
            assert norm.batch_norm(*args) is sentinel


def test_explicit_eval_hook_precedes_dispatch(device, monkeypatch):
    # Replace the module reference locally. Its published attributes are read-only.
    x, m, v = jt.ones((2, 3)), jt.zeros(3), jt.ones(3)
    sentinel = jt.zeros_like(x)

    def hook(value, weight, bias, mean, variance, eps):
        assert value is x and mean is m and variance is v
        return sentinel

    monkeypatch.setattr(norm, "_backend_hooks", SimpleNamespace(batch_norm_eval_cuda=hook))
    with override_kernel("nn.batch_norm.eval", "*", lambda *args: x, priority=100):
        with jt.no_grad():
            assert norm.batch_norm(x, m, v) is sentinel
        assert norm.batch_norm(x, m, v) is sentinel


def test_writable_external_storage_bypasses_cache():
    with jt.flag_scope(use_cuda=0), jt.no_grad():
        x, m, v = jt.ones((2, 3)), jt.zeros(3).contiguous(), jt.ones(3)
        norm.batch_norm(x, m, v).sync()
        writable = m.data
        for value in (4., 7.):
            writable[1] = value
            expected = np.array([1, 1 - value, 1]) / np.sqrt(1 + 1e-5)
            np.testing.assert_allclose(norm.batch_norm(x, m, v).numpy(),
                                       np.tile(expected, (2, 1)), rtol=1e-6)


@pytest.mark.cuda
@pytest.mark.parametrize("depthwise,act", [(False, "relu"), (False, "silu"), (True, "silu")])
def test_conv_affine_offer(depthwise, act):
    capability.require_accelerator("cuda")
    # Fewer than 16 channels takes the depthwise path that offers an affine.
    channels = 8 if depthwise else 64
    with jt.flag_scope(use_cuda=1, backend_fallback="error", amp_reg=0), jt.no_grad():
        x = channels_last_view(jt.randn((4, 16, 16, channels)).float16().sync())
        conv = jt.nn.Conv2d(channels, channels, 3, padding=1, bias=False,
                            groups=channels if depthwise else 1)
        conv.weight = conv.weight.float16().sync()
        bn = jt.nn.BatchNorm2d(channels, eps=0.25).eval()
        dtype = "float16" if depthwise else "float32"
        for name, value in (("weight", 0.5), ("bias", -0.25),
                            ("running_mean", 0.5), ("running_var", 0.75)):
            setattr(bn, name, jt.full((channels,), value).cast(dtype))
        y = conv(x)
        key = "_jt_depthwise_affine" if depthwise else "_jt_conv_affine"
        token, build = y.__dict__[key]
        calls = []

        def record(*args, **kwargs):
            calls.append(kwargs)
            return build(*args, **kwargs)

        y.__dict__[key] = token, record
        z = bn(y)
        assert calls
        offered = "_fuse_activation" in z.__dict__
        result = getattr(jt.nn, act)(z)
        if offered:
            if depthwise:
                assert calls[-1].get("silu")
            else:
                assert calls[-1].get("act") == act
        else:
            # cuDNN Frontend can decline a particular engine or runtime.
            assert not depthwise
        actual = _read(result, 1)
        ref = y.float32().numpy() * 0.5 - 0.5
        ref = np.maximum(ref, 0) if act == "relu" else ref / (1 + np.exp(-ref))
        np.testing.assert_allclose(actual, ref, rtol=3e-3, atol=2e-3)


@pytest.mark.cuda
def test_cache_does_not_cross_device_scopes():
    capability.require_accelerator("cuda")
    with jt.no_grad():
        with jt.flag_scope(use_cuda=0):
            m, v = jt.zeros(3), jt.ones(3)
            cpu_scale, _ = norm._batch_norm_eval_coefficients(m, v, None, None, 1e-5)
            cpu_scale.sync()
        with jt.flag_scope(use_cuda=1, backend_fallback="error"):
            gpu_scale, _ = norm._batch_norm_eval_coefficients(m, v, None, None, 1e-5)
            assert gpu_scale is not cpu_scale
            np.testing.assert_allclose(_read(gpu_scale, 1), 1 / np.sqrt(1 + 1e-5), rtol=1e-6)


def test_conv_residual_offer_and_version_guard(device):
    # Exercise the residual callback even where cuDNN has no suitable plan.
    with jt.no_grad():
        raw = jt.ones((2, 4, 5, 3)).contiguous().sync()
        x = channels_last_view(raw + 1.)  # Offers require a pending producer.
        calls = []

        def build(*, scale, shift, residual=None, act=""):
            calls.append((scale, act, residual))
            storage = (raw + 1.) * scale + shift
            if residual is not None:
                storage = storage + residual
            if act == "relu":
                storage = jt.nn.relu(storage)
            return channels_last_view(storage), storage

        x.__dict__["_jt_conv_affine"] = x.id, build
        y = norm.batch_norm(x, jt.zeros(3), jt.ones(3), eps=0.)
        z = jt.nn.relu(y + channels_last_view(raw))
        assert calls[-1][1] == "relu" and calls[-1][2] is not None
        np.testing.assert_array_equal(_read(z, device), np.full(x.shape, 3.))
        callback = y.__dict__["_fuse_activation"][1]
        calls[0][0].assign(jt.zeros(3))
        assert callback("relu") is None


def test_eval_cache_scalar_var_transitions_and_state_invalidation(device):
    with jt.no_grad():
        x = jt.full((2, 3, 2, 2), 2.0, dtype="float32")
        mean = jt.zeros(3, dtype="float32").stop_grad()
        var = jt.ones(3, dtype="float32").stop_grad()
        weight = jt.full((3,), 3.0, dtype="float32").stop_grad()
        bias = jt.full((3,), 1.0, dtype="float32").stop_grad()

        # Var -> NumPy scalar -> Python scalar -> None -> Var transitions
        # must never raise ValueError on list == numpy.generic comparison.
        for w_arg, b_arg, w_val, b_val in (
            (weight, bias, 3.0, 1.0),
            (np.float32(2.0), np.float32(0.5), 2.0, 0.5),
            (np.float64(2.0), np.array(0.25, dtype=np.float32), 2.0, 0.25),
            (1.5, -0.5, 1.5, -0.5),
            (None, None, 1.0, 0.0),
            (weight, bias, 3.0, 1.0),
        ):
            out = norm.batch_norm(x, mean, var, w_arg, b_arg, training=False, eps=0.0)
            np.testing.assert_allclose(
                _read(out, device),
                np.full(x.shape, 2.0 * w_val + b_val, dtype=np.float32),
                rtol=1e-5, atol=1e-5,
            )

        # Equal-valued 0-D ndarrays with different dtypes must produce distinct cache keys.
        a_i64 = np.array(2**32 + 1, dtype=np.int64)
        a_f64 = np.array(2**32 + 1, dtype=np.float64)
        assert norm._eval_scalar_token(a_i64) != norm._eval_scalar_token(a_f64)
        s_i64, _ = norm._batch_norm_eval_coefficients(mean, var, a_i64, 0.0, 1e-5)
        s_f64, _ = norm._batch_norm_eval_coefficients(mean, var, a_f64, 0.0, 1e-5)
        assert s_i64 is not s_f64

        # Repeated calls with the exact same NaN eps object must not hit cache.
        nan_eps = float("nan")
        s1, _ = norm._batch_norm_eval_coefficients(mean, var, weight, bias, nan_eps)
        s2, _ = norm._batch_norm_eval_coefficients(mean, var, weight, bias, nan_eps)
        assert s1 is not s2

        # amp_reg transitions in both directions invalidate and restore cleanly.
        s_off1, _ = norm._batch_norm_eval_coefficients(mean, var, weight, bias, 1e-5)
        with jt.flag_scope(amp_reg=jt.amp_flags.prefer16):
            s_on, _ = norm._batch_norm_eval_coefficients(mean, var, weight, bias, 1e-5)
            assert s_on is not s_off1
        s_off2, _ = norm._batch_norm_eval_coefficients(mean, var, weight, bias, 1e-5)
        assert s_off2 is not s_on

        # External writable storage acquired after warming the cache must clear
        # the cached entry instead of reusing stale values.
        _ = norm._batch_norm_eval_coefficients(mean, var, weight, bias, 1e-5)
        assert hasattr(var, norm._EVAL_COEFFICIENTS)
        _ = var._storage_address
        s_ext1, _ = norm._batch_norm_eval_coefficients(mean, var, weight, bias, 1e-5)
        assert not hasattr(var, norm._EVAL_COEFFICIENTS)
        s_ext2, _ = norm._batch_norm_eval_coefficients(mean, var, weight, bias, 1e-5)
        assert s_ext2 is not s_ext1

    # Stopped parameters across grad-mode transitions must not cross-reuse.
    mean2 = jt.zeros(3, dtype="float32").stop_grad()
    var2 = jt.ones(3, dtype="float32").stop_grad()
    with jt.no_grad():
        s_ng, _ = norm._batch_norm_eval_coefficients(mean2, var2, 1.0, 0.0, 1e-5)
    with jt.enable_grad():
        s_eg, _ = norm._batch_norm_eval_coefficients(mean2, var2, 1.0, 0.0, 1e-5)
        assert s_eg is not s_ng


def test_eval_bypass_honors_hook_objects_selectors_and_dispatch_context(device):
    with jt.no_grad():
        x = jt.ones((2, 3, 2, 2), dtype="float32")
        mean = jt.zeros(3, dtype="float32").stop_grad()
        var = jt.ones(3, dtype="float32").stop_grad()
        weight = jt.ones(3, dtype="float32").stop_grad()
        bias = jt.zeros(3, dtype="float32").stop_grad()
        sentinel = x + 42.0

        # 1. Class-method replacement on _backend_hooks (not in instance __dict__)
        seen = []

        class MethodHooks:
            def batch_norm_eval_cuda(self, *args):
                seen.append("method")
                return sentinel

        orig_hooks = norm._backend_hooks
        norm._backend_hooks = MethodHooks()
        try:
            out = norm.batch_norm(x, mean, var, weight, bias, training=False, eps=1e-5)
        finally:
            norm._backend_hooks = orig_hooks
        assert seen == ["method"] and out is sentinel

        # 2. __slots__ replacement on _backend_hooks (no __dict__ at all)
        seen.clear()

        class SlotsHooks:
            __slots__ = ("batch_norm_eval_cuda",)

            def __init__(self):
                self.batch_norm_eval_cuda = lambda *args: (seen.append("slots") or sentinel)

        norm._backend_hooks = SlotsHooks()
        try:
            out = norm.batch_norm(x, mean, var, weight, bias, training=False, eps=1e-5)
        finally:
            norm._backend_hooks = orig_hooks
        assert seen == ["slots"] and out is sentinel

        # 3. Module-level _batch_norm_eval_cuda replacement
        seen.clear()
        orig_eval = norm._batch_norm_eval_cuda
        norm._batch_norm_eval_cuda = lambda *args: (seen.append("eval_fn") or sentinel)
        try:
            out = norm.batch_norm(x, mean, var, weight, bias, training=False, eps=1e-5)
        finally:
            norm._batch_norm_eval_cuda = orig_eval
        assert seen == ["eval_fn"] and out is sentinel

        # 4. Patched _dispatch.select_kernel & _dispatch.dispatch_context
        seen.clear()
        orig_select = norm._dispatch.select_kernel
        norm._dispatch.select_kernel = lambda op, *a, **kw: (
            (lambda *args: (seen.append("select") or sentinel))
            if op == "nn.batch_norm.eval" else orig_select(op, *a, **kw)
        )
        try:
            out = norm.batch_norm(x, mean, var, weight, bias, training=False, eps=1e-5)
        finally:
            norm._dispatch.select_kernel = orig_select
        assert seen == ["select"] and out is sentinel

        seen.clear()
        orig_ctx = norm._dispatch.dispatch_context

        def spy_ctx(*args, **kwargs):
            seen.append(len(args))
            return orig_ctx(*args, **kwargs)

        norm._dispatch.dispatch_context = spy_ctx
        try:
            _ = norm.batch_norm(x, mean, var, weight, bias, training=False, eps=1e-5)
        finally:
            norm._dispatch.dispatch_context = orig_ctx
        assert any(argc >= 6 for argc in seen), f"expected 6-arg eval dispatch call, saw {seen}"
        assert 0 in seen, f"expected 0-arg eval coefficients dispatch_context call, saw {seen}"
