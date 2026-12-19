"""Torch-compat ROCm vision, conv2d/transpose, bicubic/interpolate, pooling, and spatial pointwise tests."""

import pytest
import jittor as jt

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


# ========================================================================
# test_rocm_vision_module_dispatch.py
# ========================================================================

import math
from unittest import mock

import numpy as np
import pytest
import jittor as jt
import torch
from _helpers.rocm import native_rocm
from jittor._runtime.dispatch import registered_kernel, override_kernel



@pytest.fixture(autouse=True)
def eager_inference():
    with jt.flag_scope(auto_graph_replay=0):
        yield


def fixture(kind, strided=False):
    if kind == 'conv':
        layer = torch.nn.Conv2d(4, 6, 3, padding=1).cuda()
        shape = (2, 4, 5, 7)
    elif kind == 'group':
        layer = torch.nn.GroupNorm(2, 4).cuda()
        shape = (2, 4, 5, 7)
    else:
        layer = torch.nn.LayerNorm(7).cuda()
        shape = (2, 4, 5, 7)
    raw = np.random.RandomState(131).normal(size=shape).astype('float32')
    x = torch.tensor(raw.transpose(0, 1, 3, 2).copy(), device='cuda').transpose(-1, -2) if strided else torch.tensor(raw, device='cuda')
    return layer, torch.nn.Sequential(layer), x


def functional(kind, layer, x):
    if kind == 'conv':
        return jt.nn.conv2d(x, layer.weight, layer.bias, layer.stride,
                            layer.padding, layer.dilation, layer.groups)
    if kind == 'group':
        return jt.nn.group_norm(x, layer.num_groups, layer.weight, layer.bias, layer.eps)
    return jt.nn.layer_norm(x, layer.normalized_shape, layer.weight, layer.bias, layer.eps)


def op(kind):
    return {'conv': 'conv2d', 'group': 'nn.group_norm', 'layer': 'nn.layer_norm.inference'}[kind]


@pytest.mark.parametrize('kind', ['conv', 'group', 'layer'])
@pytest.mark.parametrize('strided', [False, True])
def test_native_module_builds_same_kernel_without_python_provider(kind, strided):
    from jittor.backends.rocm.kernels import convolution, normalization
    owner = convolution if kind == 'conv' else normalization
    name = {'conv': 'conv2d', 'group': 'group_norm', 'layer': 'layer_norm'}[kind]
    with torch.no_grad():
        layer, outer, x = fixture(kind, strided)
        expected = functional(kind, layer, x).cpu().numpy().copy()
        outer(x).sync()
        with mock.patch.object(owner, name, side_effect=AssertionError('Python provider reached')):
            actual = outer(x)
            actual.sync()
        assert isinstance(actual, torch.Tensor) and actual.device.type == 'cuda'
        assert actual.location() == 'device' and actual.dtype == torch.float32
        assert not actual.requires_grad
        np.testing.assert_allclose(actual.cpu().numpy(), expected, rtol=2e-5, atol=3e-6)


@pytest.mark.parametrize('spatial,channels_per_group', [(4096, 4), (2050, 8)])
def test_torch_dense_half_group_norm_and_silu(spatial, channels_per_group):
    from jittor.backends.rocm.kernels import group_norm
    groups = 32
    shape = (5, groups * channels_per_group, 1, spatial)
    rng = np.random.default_rng(845)
    raw = rng.normal(size=shape).astype(np.float16)
    raw[0, :channels_per_group] += np.float16(1000)
    flat = raw.reshape(shape[0], groups, -1).astype(np.float64)
    centered = flat - flat.mean(-1, keepdims=True)
    normalized = centered / np.sqrt((centered**2).mean(-1, keepdims=True) + 1e-5)
    with torch.no_grad():
        x = torch.tensor(raw, device='cuda', dtype=torch.float16)
        weight = torch.full((shape[1],), .75, device='cuda', dtype=torch.float16)
        bias = torch.full((shape[1],), .125, device='cuda', dtype=torch.float16)
        assert group_norm.supports_dense(x, groups, weight, bias)
        with mock.patch.object(group_norm, 'dense_group_norm', wraps=group_norm.dense_group_norm) as used:
            y = torch.nn.functional.silu(torch.nn.functional.group_norm(x, groups, weight, bias)).sync()
            assert used.called
        assert y.location() == 'device' and jt.core.dispatch_context([y])[0] == 'rocm'
        assert y.dtype == torch.float16 and not y.requires_grad
        rounded = (normalized.reshape(shape) * .75 + .125).astype(np.float16).astype(np.float64)
        expected = (rounded / (1 + np.exp(-rounded))).astype(np.float16)
        np.testing.assert_allclose(y.float().cpu().numpy(), expected, rtol=.002, atol=.0003)


def test_native_layer_norm_keeps_the_vector_kernel_header():
    from jittor.backends.rocm.kernels import normalization
    raw = np.random.default_rng(242).normal(size=(4096, 260)).astype('float32')
    with torch.no_grad():
        layer = torch.nn.LayerNorm(260).cuda()
        outer = torch.nn.Sequential(layer)
        x = torch.tensor(raw, device='cuda')
        layer.weight.copy_(torch.linspace(.5, 1.5, 260, device='cuda'))
        layer.bias.fill_(.125)
        expected = torch.nn.functional.layer_norm(x, (260,), layer.weight, layer.bias).cpu().numpy().copy()
        outer(x).sync()
        with mock.patch.object(normalization, 'layer_norm', side_effect=AssertionError('Python provider reached')):
            out = outer(x).sync()
        assert isinstance(out, torch.Tensor) and out.location() == 'device' and not out.requires_grad
        np.testing.assert_allclose(out.cpu().numpy(), expected, rtol=2e-5, atol=3e-6)


@pytest.mark.parametrize('kind', ['conv', 'group', 'layer'])
def test_registered_override_and_predicate_error_are_not_bypassed(kind):
    with torch.no_grad():
        layer, outer, x = fixture(kind)
        expected = outer(x).cpu().numpy().copy()
        original = registered_kernel(op(kind), 'rocm')
        calls = []
        def traced(*args, **kwargs):
            calls.append(True)
            return original(*args, **kwargs)
        with override_kernel(op(kind), 'rocm', traced):
            actual = outer(x)
            actual.sync()
        assert len(calls) == 1
        np.testing.assert_allclose(actual.cpu().numpy(), expected, rtol=2e-5, atol=3e-6)
        checks = []
        def fail(*args, **kwargs):
            checks.append(True)
            raise RuntimeError('vision provider predicate failed')
        with override_kernel(op(kind), 'rocm', traced, supports=fail):
            with pytest.raises(RuntimeError, match='vision provider predicate failed'):
                outer(x)
        assert len(checks) == 1
        np.testing.assert_allclose(outer(x).cpu().numpy(), expected, rtol=2e-5, atol=3e-6)


@pytest.mark.parametrize('kind', ['conv', 'group', 'layer'])
def test_public_function_replacement_and_module_hooks_keep_ownership(kind):
    name = {'conv': 'conv2d', 'group': 'group_norm', 'layer': 'layer_norm'}[kind]
    with torch.no_grad():
        layer, outer, x = fixture(kind)
        expected = outer(x).cpu().numpy().copy()
        replacement = torch.full(tuple(expected.shape), 3.0, device='cuda')
        with mock.patch.object(jt.nn, name, return_value=replacement) as changed:
            np.testing.assert_array_equal(outer(x).cpu().numpy(), np.full(expected.shape, 3.0))
            assert changed.call_count == 1
        handle = layer.register_forward_hook(lambda module, args, output: output + 2)
        try:
            np.testing.assert_allclose(outer(x).cpu().numpy(), expected + 2, rtol=2e-5, atol=3e-6)
        finally:
            handle.remove()
        layer.forward = lambda value: replacement
        np.testing.assert_array_equal(outer(x).cpu().numpy(), np.full(expected.shape, 3.0))


def test_conv_forward_and_attribute_descriptors_are_resolved_normally():
    class CustomConv(torch.nn.Conv2d):
        def _conv_forward(self, value, weight, bias):
            return value * 5
    class CustomNorm(torch.nn.LayerNorm):
        @property
        def eps(self):
            return self._epsilon * 100
        @eps.setter
        def eps(self, value):
            self._epsilon = value
    with torch.no_grad():
        _, _, x = fixture('conv')
        layer = CustomConv(4, 6, 3, padding=1).cuda()
        np.testing.assert_allclose(torch.nn.Sequential(layer)(x).cpu().numpy(), x.cpu().numpy()*5)
        norm = CustomNorm(7).cuda()
        expected = jt.nn.layer_norm(x, (7,), norm.weight, norm.bias, norm.eps)
        np.testing.assert_allclose(torch.nn.Sequential(norm)(x).cpu().numpy(), expected.cpu().numpy(), rtol=2e-5, atol=3e-6)


def test_silu_offer_reuses_native_source_and_mutable_parameters():
    from jittor.backends.rocm.kernels import normalization
    with torch.no_grad():
        layer, _, x = fixture('group', True)
        outer = torch.nn.Sequential(layer, torch.nn.SiLU())
        outer(x).sync()
        for scale in [1.0, -1.5]:
            layer.weight.fill_(scale)
            layer.bias.fill_(.25)
            expected = jt.nn.silu(functional('group', layer, x)).cpu().numpy().copy()
            with mock.patch.object(normalization, '_normalize', side_effect=AssertionError('Python norm builder reached')):
                actual = outer(x)
                actual.sync()
            assert actual.location() == 'device'
            np.testing.assert_allclose(actual.cpu().numpy(), expected, rtol=2e-5, atol=3e-6)


def test_custom_attribute_lookup_keeps_its_epsilon():
    class DynamicNorm(torch.nn.LayerNorm):
        def __getattribute__(self, name):
            value = super().__getattribute__(name)
            return value * 100 if name == 'eps' else value
    with torch.no_grad():
        _, _, x = fixture('layer')
        layer = DynamicNorm(7).cuda()
        expected = functional('layer', layer, x).cpu().numpy().copy()
        outer = torch.nn.Sequential(layer)
        outer(x).sync()
        np.testing.assert_allclose(outer(x).cpu().numpy(), expected, rtol=2e-5, atol=3e-6)


@pytest.mark.parametrize('kind', ['conv', 'group', 'layer'])
def test_dynamic_code_output_uses_actual_shape(kind):
    with torch.no_grad():
        layer, outer, x = fixture(kind)
        outer(x).sync()
        # The declared first dimension is an allocation bound. Execution sets
        # the actual length before the normalization/convolution consumes it.
        dynamic = jt.code((-2, 4, 5, 7), 'float32', [x],
            cuda_header='#include <hip/hip_runtime.h>',
            cuda_src='out0->set_shape({1,4,5,7}); CHECK(hipMemcpyAsync(out0_p,in0_p,4*5*7*sizeof(float),hipMemcpyDeviceToDevice)==hipSuccess);')
        assert tuple(dynamic.shape) == (1, 4, 5, 7)
        actual = outer(dynamic)
        actual.sync()
        assert actual.location() == 'device'
        expected = functional(kind, layer, x[:1])
        np.testing.assert_allclose(actual.cpu().numpy(), expected.cpu().numpy(), rtol=2e-5, atol=3e-6)


@pytest.mark.parametrize('kind', ['conv', 'group', 'layer'])
def test_gradient_enabled_call_keeps_all_requested_derivatives(kind):
    layer, outer, x = fixture(kind)
    with torch.no_grad():
        outer(x).sync()
    x = x.detach().clone().requires_grad_(True)
    y = outer(x)
    seed = torch.tensor(np.random.RandomState(132).normal(size=tuple(y.shape)).astype('float32'), device='cuda')
    loss = (y*seed).sum()
    grads = torch.autograd.grad(loss, (x, layer.weight, layer.bias))
    reference = functional(kind, layer, x)
    wanted = torch.autograd.grad((reference*seed).sum(), (x, layer.weight, layer.bias))
    for actual, expected in zip(grads, wanted):
        actual.sync()
        expected.sync()
        assert actual is not None and actual.location() == 'device'
        np.testing.assert_allclose(actual.detach().cpu().numpy(), expected.detach().cpu().numpy(), rtol=3e-5, atol=3e-5)


def test_rocm_native_linear_bias_provider_and_override():
    from jittor.backends.rocm.libraries import install as rocm_libraries
    with torch.no_grad():
        layer = torch.nn.Linear(7, 11).cuda()
        outer = torch.nn.Sequential(layer)
        x = torch.tensor(np.random.RandomState(137).normal(size=(2, 3, 7)).astype("float32"),
                         device="cuda")
        expected = jt.nn.linear(x, layer.weight, layer.bias).cpu().numpy().copy()
        outer(x).sync()
        with mock.patch.object(rocm_libraries, "_hipblas_matmul",
                               side_effect=AssertionError("Python provider reached")):
            for run in (lambda: outer(x), lambda: layer(x),
                        lambda: jt.nn.linear(x, layer.weight, layer.bias)):
                actual = run()
                actual.sync()
                assert actual.location() == "device" and not actual.requires_grad
                np.testing.assert_allclose(actual.cpu().numpy(), expected, rtol=3e-5, atol=3e-6)
        original = registered_kernel("linear_bias_accumulator", "rocm")
        calls = []
        def traced(*args, **kwargs):
            calls.append(True)
            return original(*args, **kwargs)
        with override_kernel("linear_bias_accumulator", "rocm", traced):
            for run in (lambda: outer(x), lambda: layer(x),
                        lambda: jt.nn.linear(x, layer.weight, layer.bias)):
                actual = run()
                actual.sync()
                np.testing.assert_allclose(actual.cpu().numpy(), expected, rtol=3e-5, atol=3e-6)
        assert len(calls) == 3


@pytest.mark.parametrize('dtype,delta', [(torch.float16, 2**-11), (torch.bfloat16, 2**-8)])
def test_rocm_native_narrow_linear_default_path_and_override(dtype, delta):
    from jittor.backends.rocm.libraries import install as rocm_libraries
    with torch.no_grad():
        layer = torch.nn.Linear(2,5).cuda().to(dtype=dtype)
        layer.weight.copy_(torch.tensor(np.tile([1.0,delta], (5,1)), device='cuda', dtype=dtype))
        layer.bias.fill_(delta)
        outer = torch.nn.Sequential(layer)
        x = torch.ones((2,3,2), device='cuda', dtype=dtype)
        expected = np.full((2,3,5), 1+2*delta, 'float32')
        runs = (lambda: outer(x), lambda: layer(x), lambda: torch.nn.functional.linear(x,layer.weight,layer.bias))
        with mock.patch.object(rocm_libraries, '_hipblas_matmul', side_effect=AssertionError('double rounding route reached')):
            for run in runs:
                actual = run()
                actual.sync()
                assert actual.location()=='device' and not actual.requires_grad and actual.dtype==dtype
                np.testing.assert_array_equal(actual.float().cpu().numpy(), expected)
        original = registered_kernel('linear_bias_accumulator', 'rocm')
        calls = []
        def traced(*args, **kwargs):
            calls.append(True)
            return original(*args, **kwargs)
        with override_kernel('linear_bias_accumulator', 'rocm', traced):
            for run in runs:
                np.testing.assert_array_equal(run().float().cpu().numpy(), expected)
        assert len(calls)==3
        layer.bias.fill_(-delta)
        np.testing.assert_array_equal(outer(x).float().cpu().numpy(), np.ones((2,3,5),'float32'))


def test_rocm_native_linear_respects_bias_descriptor():
    class CustomLinear(torch.nn.Linear):
        pass

    with torch.no_grad():
        layer = CustomLinear(7, 11).cuda()
        outer = torch.nn.Sequential(layer)
        x = torch.tensor(np.random.RandomState(139).normal(size=(2, 3, 7)).astype("float32"),
                         device="cuda")
        expected = outer(x).cpu().numpy().copy()
        with mock.patch.object(CustomLinear, "bias",
                               property(lambda self: self.__dict__["bias"] + 2), create=True):
            actual = outer(x)
            actual.sync()
            assert actual.location() == "device"
            np.testing.assert_allclose(actual.cpu().numpy(), expected + 2, rtol=3e-5, atol=3e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_rocm_exact_gelu_inference_on_device(dtype):
    raw = np.random.RandomState(138).uniform(-6., 6., (4, 197, 23)).astype("float32")
    with torch.no_grad():
        x = torch.tensor(raw, device="cuda", dtype=dtype)
        values = x.float().cpu().numpy()
        expected = values * 0.5 * (1. + np.vectorize(math.erf)(values / math.sqrt(2.)))
        y = torch.nn.functional.gelu(x)
        y.sync()
        assert y.location() == "device" and not y.requires_grad and y.dtype == dtype
        tolerance = 3e-5 if dtype == torch.float32 else 0.008
        np.testing.assert_allclose(y.float().cpu().numpy(), expected, rtol=tolerance, atol=2e-6)


def test_rocm_int_mm_uses_int32_and_preserves_out():
    rng = np.random.RandomState(180)
    a = rng.randint(-17, 18, size=(19, 32)).astype("int8")
    b = rng.randint(-17, 18, size=(32, 23)).astype("int8")
    x = torch.tensor(a, device="cuda")
    y = torch.tensor(b.T.copy(), device="cuda").t()
    expected = a.astype("int32") @ b.astype("int32")
    z = torch._int_mm(x, y)
    z.sync()
    assert z.location() == "device" and z.dtype == torch.int32
    np.testing.assert_array_equal(z.cpu().numpy(), expected)
    out = torch.empty((19, 23), dtype=torch.int32, device="cuda")
    assert torch._int_mm(x, y, out=out) is out
    np.testing.assert_array_equal(out.cpu().numpy(), expected)
    with pytest.raises(RuntimeError, match="int8"):
        torch._int_mm(x.float(), y)


def test_rocm_tf32_policy_does_not_leak_to_strict_matmul():
    rng = np.random.RandomState(181)
    a = rng.normal(size=(128, 128)).astype("float32")
    b = rng.normal(size=(128, 128)).astype("float32")
    x, y = torch.tensor(a, device="cuda"), torch.tensor(b, device="cuda")
    old = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        strict = (x @ y).cpu().numpy().copy()
        torch.backends.cuda.matmul.allow_tf32 = True
        relaxed = (x @ y).cpu().numpy().copy()
        torch.backends.cuda.matmul.allow_tf32 = False
        strict_again = (x @ y).cpu().numpy().copy()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old
    np.testing.assert_array_equal(strict, strict_again)
    ref = a.astype("float64") @ b.astype("float64")
    np.testing.assert_allclose(strict, ref, rtol=3e-5, atol=2e-5)
    # Hardware that cannot provide XF32 can legally retain full precision.
    assert np.linalg.norm(relaxed-ref)/np.linalg.norm(ref) < 0.005


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rocm_autocast_matmul_linear_and_batched(dtype):
    x = torch.ones(2, 8, 64, device="cuda")
    w = torch.ones(64, 17, device="cuda")
    batched = torch.ones(2, 64, 17, device="cuda")
    layer = torch.nn.Linear(64, 17).cuda().eval()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=dtype):
        for value in (x[0] @ w, x @ w, x @ batched, layer(x)):
            value.sync()
            assert value.location() == "device" and value.dtype == dtype
        np.testing.assert_array_equal((x @ w).float().cpu().numpy(), np.full((2, 8, 17), 64))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rocm_low_precision_native_linear_preserves_dispatch(dtype):
    from jittor.backends.rocm.libraries import install as rocm_libraries
    with torch.no_grad():
        layer = torch.nn.Linear(7, 11).to(device="cuda", dtype=dtype)
        outer = torch.nn.Sequential(layer)
        x = torch.tensor(np.random.RandomState(191).normal(size=(2, 3, 7)).astype("float32"),
                         device="cuda", dtype=dtype)
        expected = outer(x).float().cpu().numpy().copy()
        calls = (lambda: outer(x),
                 lambda: torch.nn.functional.linear(x, layer.weight, layer.bias))
        with mock.patch.object(rocm_libraries, "_matmul_operands",
                               side_effect=AssertionError("Python matmul provider reached")):
            for run in calls:
                y = run()
                y.sync()
                assert y.location() == "device" and y.dtype == dtype
                np.testing.assert_array_equal(y.float().cpu().numpy(), expected)
        original = registered_kernel("matmul", "rocm")
        # A custom matmul owns its narrow output; the default fused linear
        # instead rounds GEMM+bias once. Assert exact composition for the
        # override without imposing the default epilogue on custom kernels.
        expected_override = (original(x, layer.weight, False, True) + layer.bias).float().cpu().numpy().copy()
        traced_calls = []
        def traced(*args, **kwargs):
            traced_calls.append(True)
            return original(*args, **kwargs)
        with override_kernel("matmul", "rocm", traced):
            for run in calls:
                np.testing.assert_array_equal(run().float().cpu().numpy(), expected_override)
        assert len(traced_calls) == len(calls)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_rocm_native_unbiased_linear_preserves_dispatch(dtype):
    from jittor.backends.rocm.libraries import install as rocm_libraries
    with torch.no_grad():
        layer = torch.nn.Linear(64, 128, bias=False).to(device="cuda", dtype=dtype)
        outer = torch.nn.Sequential(layer)
        x = torch.tensor(np.random.RandomState(193).normal(size=(2, 3, 64)).astype("float32"),
                         device="cuda", dtype=dtype)
        expected = rocm_libraries._hipblas_matmul(x, layer.weight, False, True).float().cpu().numpy().copy()
        outer(x).sync()
        calls = (lambda: outer(x), lambda: layer(x),
                 lambda: torch.nn.functional.linear(x, layer.weight))
        with mock.patch.object(rocm_libraries, "_matmul_operands",
                               side_effect=AssertionError("Python matmul provider reached")):
            for run in calls:
                y = run()
                y.sync()
                assert y.location() == "device" and y.dtype == dtype and not y.requires_grad
                np.testing.assert_array_equal(y.float().cpu().numpy(), expected)
        original = registered_kernel("matmul", "rocm")
        traced_calls = []
        def traced(*args, **kwargs):
            traced_calls.append(True)
            return original(*args, **kwargs)
        with override_kernel("matmul", "rocm", traced):
            for run in calls:
                np.testing.assert_array_equal(run().float().cpu().numpy(), expected)
        assert len(traced_calls) == len(calls)
        # Public helper overrides remain visible through the normal route.
        original_transpose = jt.nn.matmul_transpose
        with mock.patch.object(jt.nn, "matmul_transpose", wraps=original_transpose) as traced_transpose:
            np.testing.assert_array_equal(outer(x).float().cpu().numpy(), expected)
            assert traced_transpose.call_count == 1


def test_rocm_relaxed_math_shape_choice_is_stable_and_isolated():
    rng = np.random.RandomState(192)
    a = rng.normal(size=(257, 257)).astype("float32") / 4
    b = rng.normal(size=(257, 257)).astype("float32") / 4
    x, y = torch.tensor(a, device="cuda"), torch.tensor(b, device="cuda")
    old = torch.backends.cuda.matmul.allow_tf32
    try:
        with torch.no_grad():
            torch.backends.cuda.matmul.allow_tf32 = False
            strict = (x @ y).cpu().numpy().copy()
            torch.backends.cuda.matmul.allow_tf32 = True
            relaxed = (x @ y).cpu().numpy().copy()
            repeated = (x @ y).cpu().numpy().copy()
            torch.backends.cuda.matmul.allow_tf32 = False
            strict_again = (x @ y).cpu().numpy().copy()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old
    np.testing.assert_array_equal(relaxed, repeated)
    np.testing.assert_array_equal(strict, strict_again)
    expected = a.astype("float64") @ b.astype("float64")
    assert np.linalg.norm(relaxed-expected)/np.linalg.norm(expected) < 0.005


def test_rocm_native_int_mm_preserves_provider_override():
    from jittor._runtime import backend_libraries
    rng = np.random.RandomState(194)
    a = rng.randint(-4, 5, size=(19, 32)).astype("int8")
    b = rng.randint(-4, 5, size=(32, 23)).astype("int8")
    x, y = torch.tensor(a, device="cuda"), torch.tensor(b, device="cuda")
    expected = a.astype("int32") @ b.astype("int32")
    with mock.patch.object(backend_libraries, "get_library_ops",
                           side_effect=AssertionError("Python INT8 provider reached")):
        actual = torch._int_mm(x, y)
        actual.sync()
        assert actual.location() == "device" and actual.dtype == torch.int32
    np.testing.assert_array_equal(actual.cpu().numpy(), expected)
    original = registered_kernel("int8_matmul", "rocm")
    calls = []
    def traced(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)
    with override_kernel("int8_matmul", "rocm", traced):
        np.testing.assert_array_equal(torch._int_mm(x, y).cpu().numpy(), expected)
    assert len(calls) == 1


@pytest.mark.parametrize('dtype', [torch.float16,torch.bfloat16])
@pytest.mark.parametrize('kernel,strided', [(1,False),(3,True)])
def test_bias_free_narrow_conv_native_module_and_override(dtype,kernel,strided):
    from jittor.backends.rocm.kernels import convolution
    rng=np.random.default_rng(539)
    raw=rng.integers(-8,9,size=(2,4,5,7)).astype('float32')/16
    weights=rng.integers(-8,9,size=(6,4,kernel,kernel)).astype('float32')/16
    with torch.no_grad():
        layer=torch.nn.Conv2d(4,6,kernel,padding=kernel//2,bias=False).cuda().to(dtype=dtype)
        layer.weight.copy_(torch.tensor(weights,device='cuda',dtype=dtype))
        x=(torch.tensor(raw.transpose(0,1,3,2).copy(),device='cuda',dtype=dtype).transpose(-1,-2)
           if strided else torch.tensor(raw,device='cuda',dtype=dtype))
        outer=torch.nn.Sequential(layer)
        def expected():
            return functional('conv',layer,x).float().cpu().numpy().copy()
        def verify(result,wanted):
            result.sync()
            assert result.location()=='device' and result.device.type=='cuda'
            assert result.dtype==dtype and not result.requires_grad
            np.testing.assert_array_equal(result.float().cpu().numpy(),wanted)
        # A weight update must use its current storage/values, even when the
        # provider or MIOpen plan geometry is unchanged.
        for sign in (1,-1):
            layer.weight.copy_(torch.tensor(sign*weights,device='cuda',dtype=dtype))
            wanted=expected()
            # The first module call publishes its leaves/type information.
            # Check steady-state native construction, like the FP32 test.
            if sign == 1:
                verify(outer(x),wanted)
            with mock.patch.object(convolution,'conv2d',side_effect=AssertionError('Python provider reached')):
                verify(outer(x),wanted)
            # With C++ fast module call, a published root Conv2d call also
            # takes the native shortcut while F.conv2d reaches the provider.
            with mock.patch.object(convolution,'conv2d',side_effect=AssertionError('Python provider reached')):
                verify(layer(x),wanted)
            with mock.patch.object(convolution,'conv2d',wraps=convolution.conv2d) as public_provider:
                verify(functional('conv',layer,x),wanted)
            assert public_provider.call_count == 1
        original=registered_kernel('conv2d','rocm')
        calls=[]
        def traced(*args,**kwargs):
            calls.append(True)
            return original(*args,**kwargs)
        with override_kernel('conv2d','rocm',traced):
            verify(outer(x),wanted)
        assert calls==[True]
        def fail(*args,**kwargs):
            raise RuntimeError('narrow conv predicate failed')
        with override_kernel('conv2d','rocm',traced,supports=fail):
            with pytest.raises(RuntimeError,match='narrow conv predicate failed'):
                outer(x)
        handle=layer.register_forward_hook(lambda module,args,output:output+1)
        try:
            # Compare to the actual narrow add policy, not wide NumPy add.
            changed=(torch.tensor(wanted,device='cuda',dtype=dtype)+1).float().cpu().numpy()
            verify(outer(x),changed)
        finally:
            handle.remove()
        replacement=torch.full(tuple(wanted.shape),3,device='cuda',dtype=dtype)
        with mock.patch.object(jt.nn,'conv2d',return_value=replacement) as changed:
            verify(outer(x),np.full(wanted.shape,3,'float32'))
            assert changed.call_count==1


@pytest.mark.parametrize('dtype', [torch.float16,torch.bfloat16])
def test_biased_or_training_narrow_conv_retains_python_owner(dtype):
    from jittor.backends.rocm.kernels import convolution
    layer=torch.nn.Conv2d(3,4,1,bias=True).cuda().to(dtype=dtype)
    x=torch.ones((1,3,4,5),device='cuda',dtype=dtype,requires_grad=True)
    with torch.no_grad():
        layer.weight.fill_(1); layer.bias.fill_(1)
        with mock.patch.object(convolution,'conv2d',wraps=convolution.conv2d) as wrapped:
            actual=layer(x)
            actual.sync()
            assert wrapped.call_count==1
        assert actual.location()=='device' and actual.dtype==dtype
        np.testing.assert_array_equal(actual.float().cpu().numpy(),np.full((1,4,4,5),4,'float32'))
    layer=torch.nn.Conv2d(3,4,1,bias=False).cuda().to(dtype=dtype)
    with torch.no_grad(): layer.weight.fill_(1)
    with mock.patch.object(convolution,'conv2d',wraps=convolution.conv2d) as wrapped:
        out=layer(x)
        dx,dw=torch.autograd.grad(out.sum(),(x,layer.weight))
        dx.sync(); dw.sync()
        assert wrapped.call_count==1
    assert dx.location()==dw.location()=='device'
    np.testing.assert_array_equal(dx.float().cpu().numpy(),np.full(tuple(x.shape),4,'float32'))
    np.testing.assert_array_equal(dw.float().cpu().numpy(),np.full(tuple(layer.weight.shape),20,'float32'))


def test_rocm_fp32_expansion_linear_public_module_and_matmul_override():
    rng = np.random.RandomState(250)
    rows,k,n=1024,257,1024
    raw=rng.uniform(-.5,.5,size=(2,rows//2,k)).astype('float32')
    weight=rng.uniform(-.5,.5,size=(n,k)).astype('float32')
    bias=rng.uniform(-.5,.5,size=n).astype('float32')
    previous=torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision('highest')
        with torch.no_grad():
            layer=torch.nn.Linear(k,n).cuda()
            layer.weight.copy_(torch.tensor(weight,device='cuda'))
            layer.bias.copy_(torch.tensor(bias,device='cuda'))
            model=torch.nn.Sequential(layer)
            x=torch.tensor(raw,device='cuda')
            expected=(raw.astype('float64') @ weight.astype('float64').T).astype('float32')+bias
            calls=(lambda: model(x),lambda: layer(x),lambda: torch.nn.functional.linear(x,layer.weight,layer.bias))
            for run in calls:
                y=run().sync()
                assert y.location()=='device' and not y.requires_grad
                np.testing.assert_allclose(y.cpu().numpy(),expected,rtol=3e-5,atol=3e-5)
            original=registered_kernel('matmul','rocm')
            seen=[]
            def adjusted(*args,**kwargs):
                seen.append(True)
                return original(*args,**kwargs)+2
            with override_kernel('matmul','rocm',adjusted):
                for run in calls:
                    y=run().sync()
                    np.testing.assert_allclose(y.cpu().numpy(),expected+2,rtol=3e-5,atol=3e-5)
            assert len(seen)==3
    finally:
        torch.set_float32_matmul_precision(previous)


# ========================================================================
# test_torch_rocm_conv_module_shortcut.py
# ========================================================================

from unittest.mock import patch

import jittor as jt
import numpy as np
import pytest
import torch
import torch.nn.functional as _torch_F

from _helpers.rocm import assert_torch_rocm_tensor, native_rocm
from jittor.backends.rocm.kernels import convolution as _conv_provider
from jittor._runtime.dispatch import override_kernel




def test_batched_shortcut_and_dynamic_binding_changes():
    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0):
        layer = torch.nn.Conv2d(2, 4, (3, 2), padding=(1, 0), bias=False).cuda().half().eval()
        layer.weight.fill_(.125)
        x = torch.tensor(np.arange(60, dtype=np.float32).reshape(1, 2, 5, 6) / 16,
                         device='cuda', dtype=torch.float16)
        expected = _torch_F.conv2d(x, layer.weight, padding=(1, 0)).float().cpu().numpy()
        # The native frontend shortcut is used after a module has published
        # its parameters and runs within an active parent module call.
        model = torch.nn.Sequential(layer)
        model(x).sync()
        calls = []
        original = _conv_provider.conv2d

        def track(*args, **kwargs):
            calls.append(True)
            return original(*args, **kwargs)

        with patch.object(_conv_provider, 'conv2d', track):
            actual = model(x)
            assert_torch_rocm_tensor(actual)
            np.testing.assert_array_equal(actual.float().cpu().numpy(), expected)
            assert calls == []
            unbatched = layer(x[0])
            assert_torch_rocm_tensor(unbatched)
            np.testing.assert_array_equal(unbatched.float().cpu().numpy(), expected[0])
            assert calls == [True]

        def transform(value, *_):
            return value + 2

        with patch.object(_torch_F, 'conv2d', transform):
            np.testing.assert_array_equal(model(x).cpu().numpy(), (x + 2).cpu().numpy())
        with patch.object(jt.nn, 'conv2d', transform):
            np.testing.assert_array_equal(model(x).cpu().numpy(), (x + 2).cpu().numpy())
        with override_kernel('conv2d', 'rocm', lambda value, *_a, **_k: value + 4):
            np.testing.assert_array_equal(model(x).cpu().numpy(), (x + 4).cpu().numpy())

    class CustomConv(torch.nn.Conv2d):
        def _conv_forward(self, input, weight, bias):
            return input

    with torch.no_grad():
        custom = CustomConv(2, 4, 1, bias=False).cuda().half()
        assert custom(x) is x


# ========================================================================
# test_torch_rocm_conv_transpose_provider.py
# ========================================================================

from unittest import mock
import numpy as np
import pytest
import torch
import jittor as jt
from _helpers.rocm import assert_torch_rocm_tensor, native_rocm
from jittor.backends.rocm.kernels import convolution_transpose as provider
from jittor._runtime.backend_libraries import get_library_ops



@pytest.mark.parametrize('dtype',[torch.float32,torch.float16,torch.bfloat16])
def test_torch_conv_transpose_module_functional_and_replay(dtype):
    if not hasattr(get_library_ops('hipblas'),'miopen_conv_transpose2d'):
        pytest.skip('MIOpen unavailable')
    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0):
        model=torch.nn.ConvTranspose2d(8,6,2,stride=2,bias=True,groups=2).to(device='cuda',dtype=dtype).eval()
        model.weight.fill_(0.25);model.bias.fill_(1.)
        inputs=[torch.full((2,8,6,8),i,device='cuda',dtype=dtype) for i in (1.,2.,3.)]
        with mock.patch.object(provider,'conv_transpose2d',wraps=provider.conv_transpose2d) as traced:
            a=model(inputs[0]);b=torch.nn.functional.conv_transpose2d(inputs[0],model.weight,model.bias,2,groups=2)
            assert traced.call_count == 2
        for x in (a,b):
            assert_torch_rocm_tensor(x);assert x.dtype==dtype and not x.requires_grad
            np.testing.assert_array_equal(x.float().cpu().numpy(),np.full((2,6,12,16),2.,np.float32))
        def forward(x):
            return model(x)
        run=torch.compile(forward,mode='reduce-overhead')
        saved=[]
        for i in range(6):
            result=run(inputs[i%3]);assert_torch_rocm_tensor(result)
            expected=np.full((2,6,12,16),2.+i%3,np.float32)
            np.testing.assert_array_equal(result.float().cpu().numpy(),expected)
            saved.append((result,expected))
        model.weight.mul_(2);model.bias.add_(2)
        result=run(inputs[0]);assert_torch_rocm_tensor(result)
        np.testing.assert_array_equal(result.float().cpu().numpy(),np.full((2,6,12,16),5.,np.float32))
        for old,expected in saved:np.testing.assert_array_equal(old.float().cpu().numpy(),expected)
        assert run.stats['replayed']>0


def test_torch_conv_transpose_packs_strided_input():
    from _helpers.convolution import transposed_convolution_reference

    with torch.no_grad():
        raw = np.arange(4 * 6 * 8, dtype=np.float32).reshape(1, 8, 4, 6) / 64
        x = torch.tensor(raw, device='cuda').transpose(-2, -1)
        w = torch.ones((8, 4, 3, 3), device='cuda')
        assert not x._storage_is_contiguous()
        stride, padding, extra, dilation = (1, 1), (1, 1), (0, 0), (1, 1)
        assert provider.supported(x, w, None, stride, padding, extra, dilation, 1)
        y = torch.nn.functional.conv_transpose2d(x, w, padding=padding)
        assert_torch_rocm_tensor(y)
        reference, _, _ = transposed_convolution_reference(
            raw.swapaxes(-2, -1), np.ones((8, 4, 3, 3)), stride, padding, extra, dilation, 1)
        np.testing.assert_array_equal(y.cpu().numpy(), reference)


# ========================================================================
# test_torch_rocm_bicubic.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
import torch
from torch.nn import functional as F
from _helpers.rocm import native_rocm, assert_torch_rocm_tensor
from jittor._runtime.dispatch import select_kernel



def _matrix(src, dest, align, factor=None):
    # Keys cubic with a=-0.75 and replicated edges. Double coefficients in
    # the oracle avoid duplicating the kernel's FP32 implementation.
    ratio=(src-1)/max(1,dest-1) if align else (src/dest if factor is None else 1/factor)
    m=np.zeros((dest,src),np.float64)
    if src==dest:
        np.fill_diagonal(m,1.)
        return m
    for i in range(dest):
        x=i*ratio if align else (i+.5)*ratio-.5
        base=int(np.floor(x))
        for j in range(base-1,base+3):
            u=abs(x-j)
            a=-.75
            c=(a+2)*u**3-(a+3)*u*u+1 if u<=1 else a*u**3-5*a*u*u+8*a*u-4*a
            m[i,max(0,min(j,src-1))]+=c
    return m


@pytest.mark.parametrize('dtype',[torch.float32,torch.float16,torch.bfloat16])
@pytest.mark.parametrize('shape,kwargs', [((2,7,5,8),dict(size=(3,13))), ((1,6,1,4),dict(size=(11,1))),
    ((2,5,7,9),dict(scale_factor=(2.17,.73))), ((1,3,8,5),dict(scale_factor=(1.37,1.61),recompute_scale_factor=True)),
    ((1,4,7,3),dict(size=(7,3)))])
@pytest.mark.parametrize('align',[False,True])
@pytest.mark.parametrize('channel_last',[False,True])
def test_bicubic_hip_dtype_layout_values(dtype,shape,kwargs,align,channel_last):
    rng=np.random.default_rng(703)
    nchw=rng.normal(size=shape).astype(np.float32)/4
    with torch.no_grad():
        x=(torch.tensor(nchw.transpose(0,2,3,1).copy(),device='cuda',dtype=dtype).permute(0,3,1,2) if channel_last else torch.tensor(nchw,device='cuda',dtype=dtype))
        source=x.float().cpu().numpy()
        size,scale=kwargs.get('size'),kwargs.get('scale_factor')
        assert select_kernel('nn.interpolate.inference',x,size,scale,'bicubic',align,kwargs.get('recompute_scale_factor')) is not None
        y=F.interpolate(x,mode='bicubic',align_corners=align,**kwargs)
        assert_torch_rocm_tensor(y)
        expected_shape=size if size is not None else tuple(int(v*s) for v,s in zip(shape[-2:],scale))
        assert tuple(y.shape[-2:])==tuple(expected_shape) and y.dtype==dtype
        assert y._storage_is_contiguous() != channel_last or y.shape[1]==1
        factors=(None,None) if scale is None or kwargs.get('recompute_scale_factor') else scale
        mh=_matrix(shape[-2],y.shape[-2],align,factors[0]);mw=_matrix(shape[-1],y.shape[-1],align,factors[1])
        expected=mh@source.astype(np.float64)@mw.T
        tol={torch.float32:2e-5,torch.float16:8e-4,torch.bfloat16:4e-3}[dtype]
        np.testing.assert_allclose(y.float().cpu().numpy(),expected,rtol=tol,atol=tol)


def test_bicubic_stays_on_existing_autograd_contract():
    x=torch.ones((1,3,5,7),device='cuda').requires_grad_()
    assert select_kernel('nn.interpolate.inference',x,(11,13),None,'bicubic',False,None) is None
    y=F.interpolate(x,size=(11,13),mode='bicubic')
    np.testing.assert_allclose(y.detach().cpu().numpy(),1.,atol=2e-5,rtol=2e-5)
    y.sum().backward()
    assert_torch_rocm_tensor(x.grad)
    np.testing.assert_allclose(x.grad.sum().item(),3*11*13,rtol=2e-5)


# ========================================================================
# test_torch_rocm_interpolate_shape.py
# ========================================================================

import jittor as jt
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from _helpers.rocm import assert_torch_rocm_tensor, native_rocm



@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize('aligned', [False, True])
def test_interpolate_accepts_spatial_shape_slice(dtype, aligned):
    rng = np.random.default_rng(176)
    source = rng.normal(size=(2, 3, 3, 5)).astype('float32')
    with torch.no_grad():
        x = torch.tensor(source, dtype=dtype, device='cuda')
        reference = torch.empty((2, 3, 5, 7), dtype=dtype, device='cuda')
        spatial_size = reference.shape[2:]
        assert isinstance(spatial_size, jt.NanoVector)
        y = F.interpolate(x, size=spatial_size, mode='bilinear', align_corners=aligned)
        expected = F.interpolate(x, size=tuple(spatial_size), mode='bilinear', align_corners=aligned)
        assert_torch_rocm_tensor(y)
        assert y.dtype == expected.dtype == dtype
        assert tuple(y.shape) == (2, 3, 5, 7)
        np.testing.assert_array_equal(y.float().cpu().numpy(), expected.float().cpu().numpy())


def test_interpolate_size_from_second_input_replays_live_values():
    def resample(x, other):
        return F.interpolate(x, size=other.shape[2:], mode='bilinear', align_corners=True)

    with torch.no_grad():
        run = torch.compile(resample, mode='reduce-overhead')
        pool = [torch.full((1, 3, 5, 7), float(i), dtype=torch.float16, device='cuda') for i in range(1, 4)]
        target = torch.empty((1, 3, 11, 13), device='cuda')
        saved = []
        for step in range(7):
            y = run(pool[step % len(pool)], target)
            assert_torch_rocm_tensor(y)
            assert y.dtype == torch.float16 and tuple(y.shape[-2:]) == (11, 13)
            saved.append((y, step % len(pool) + 1))
        for y, value in saved:
            np.testing.assert_array_equal(y.float().cpu().numpy(), np.full(y.shape, value, np.float32))
        assert run.stats['replayed'] > 0


# ========================================================================
# test_torch_rocm_resize_pooling.py
# ========================================================================

from unittest import mock

import jittor as jt
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from _helpers.rocm import assert_torch_rocm_tensor, native_rocm
from jittor._runtime.dispatch import select_kernel
from jittor.backends.rocm.kernels import resize



def _torch_bilinear_reference(x, size, aligned, scale=None):
    """Independent separable coordinate map and single FP32 blend."""
    h,w=x.shape[-2:]
    H,W=size
    if (h,w)==size:
        return x.copy()
    def coordinates(n, out, factor):
        if aligned:
            ratio=np.float32((n-1)/(out-1)) if out>1 else np.float32(0)
            position=ratio*np.arange(out,dtype='float32')
        else:
            ratio=np.float32(n/out if factor is None else 1/factor)
            position=np.maximum(ratio*(np.arange(out,dtype='float32')+np.float32(.5))-np.float32(.5),np.float32(0))
        low=np.minimum(position.astype('int64'),n-1)
        high=np.minimum(low+1,n-1)
        frac=position-low.astype('float32')
        return low,high,frac
    yi,yj,dy=coordinates(h,H,None if scale is None else scale[0]);xi,xj,dx=coordinates(w,W,None if scale is None else scale[1])
    with np.errstate(invalid='ignore'):
        top=x[:,:,yi[:,None],xi[None,:]]*(1-dx)+x[:,:,yi[:,None],xj[None,:]]*dx
        bottom=x[:,:,yj[:,None],xi[None,:]]*(1-dx)+x[:,:,yj[:,None],xj[None,:]]*dx
        return top*(1-dy[:,None])+bottom*dy[:,None]


def _round_for_test(values,dtype):
    if dtype==torch.float16:
        return values.astype('float16').astype('float32')
    if dtype==torch.bfloat16:
        bits=values.astype('float32').view('uint32')
        rounded=((bits+np.uint32(0x7fff)+((bits>>16)&1))&np.uint32(0xffff0000)).view('float32')
        return np.where(np.isfinite(values),rounded,values)
    return values.astype('float32')


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16,torch.float32])
@pytest.mark.parametrize('kwargs,size,scale,aligned',[
    ({'scale_factor':2.0},(8,10),None,False),
    ({'size':(7,8)},(7,8),None,False),
    ({'scale_factor':(1.4,1.6)},(5,8),(1.4,1.6),False),
    ({'scale_factor':(1.4,1.6),'recompute_scale_factor':True},(5,8),None,False),
    ({'scale_factor':2.01},(8,10),(2.01,2.01),False),
    ({'size':(3,9),'align_corners':True},(3,9),None,True),
    ({'size':(1,7),'align_corners':True},(1,7),None,True),
    ({'size':(3,3)},(3,3),None,False),
    ({'size':(4,5)},(4,5),None,False),
])
def test_torch_bilinear_rounds_once_with_original_scale(dtype,kwargs,size,scale,aligned):
    raw=np.random.default_rng(614).normal(size=(2,3,4,5)).astype('float32')
    raw[0,1,0,0]=np.nan;raw[0,2,-1,-1]=-np.inf
    # Exercise signed zero and half-way narrow rounding without relying on
    # the benchmark's broad output tolerance.
    raw[1,0]=[[-0.]*5]*4
    with torch.no_grad():
        x=torch.tensor(raw,device='cuda',dtype=dtype)
        source=x.float().cpu().numpy();expected=_round_for_test(_torch_bilinear_reference(source,size,aligned,scale),dtype)
        with mock.patch.object(resize,'interpolate',wraps=resize.interpolate) as provider:
            y=F.interpolate(x,mode='bilinear',**kwargs)
            assert_torch_rocm_tensor(y)
            assert provider.call_count==1
        assert y.dtype==dtype and tuple(y.shape)==(2,3,*size) and not y.requires_grad
        result=y.float().cpu().numpy()
        np.testing.assert_allclose(result,expected,atol=2e-6,rtol=2e-6,equal_nan=True)
        np.testing.assert_array_equal(np.signbit(result[result==0]),np.signbit(expected[expected==0]))


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16,torch.float32])
@pytest.mark.parametrize('shape',[(1,2,1,1),(2,3,1,2),(2,3,7,9),(2,16,128,256)])
def test_torch_bilinear_twice_integer_neighbors_and_packed_rows(dtype,shape):
    # The largest geometry exercises the paired source-pixel packed writes
    # for narrow outputs. Odd rows and singleton axes use the scalar owner.
    raw=np.random.default_rng(498).normal(size=shape).astype('float32')
    raw[0,0,:,:]=-0.
    values=[0.,-0.,np.nan,np.inf,-np.inf,1.,-1.]
    raw[0,1].reshape(-1)[:min(raw[0,1].size,len(values))]=values[:min(raw[0,1].size,len(values))]
    with torch.no_grad():
        x=torch.tensor(raw,device='cuda',dtype=dtype)
        source=x.float().cpu().numpy()
        size=(shape[2]*2,shape[3]*2)
        expected=_round_for_test(_torch_bilinear_reference(source,size,False),dtype)
        y=F.interpolate(x,scale_factor=2.,mode='bilinear',align_corners=False)
        assert_torch_rocm_tensor(y)
        assert y.dtype==dtype and tuple(y.shape)==(*shape[:2],*size)
        result=y.float().cpu().numpy()
        np.testing.assert_allclose(result,expected,atol=2e-6,rtol=2e-6,equal_nan=True)
        zeros=expected==0
        np.testing.assert_array_equal(np.signbit(result[zeros]),np.signbit(expected[zeros]))


@pytest.mark.parametrize('mode',['nearest','nearest-exact'])
def test_torch_nearest_twice_snapshots_and_live_replay(mode):
    with jt.flag_scope(auto_graph_replay=0),torch.no_grad():
        run=torch.compile(lambda x:F.interpolate(x,scale_factor=2.,mode=mode),mode='reduce-overhead')
        xs=[torch.arange(2*4*5,device='cuda',dtype=torch.float16).reshape(1,2,4,5)+i for i in range(3)]
        old=[]
        for i in range(7):
            x=xs[i%3];out=run(x);assert_torch_rocm_tensor(out)
            expected=np.repeat(np.repeat(x.float().cpu().numpy(),2,-2),2,-1)
            np.testing.assert_array_equal(out.float().cpu().numpy(),expected)
            old.append((out,expected))
        xs[0].add_(3)
        out=run(xs[0]);assert_torch_rocm_tensor(out)
        np.testing.assert_array_equal(out.float().cpu().numpy(),np.repeat(np.repeat(xs[0].float().cpu().numpy(),2,-2),2,-1))
        for saved,expected in old:np.testing.assert_array_equal(saved.float().cpu().numpy(),expected)
        assert run.stats['replayed']>0


def test_torch_bilinear_replay_with_distinct_same_size_scales():
    with jt.flag_scope(auto_graph_replay=0),torch.no_grad():
        xs=[torch.arange(20,device='cuda',dtype=torch.float16).reshape(1,1,4,5)+i for i in range(3)]
        # A Python float input is an unsupported capture signature. Two
        # fixed closures still test the same compiled CodeOp key with live
        # distinct ratios and actual graph replay across input pools.
        def runner(factor):
            return torch.compile(lambda x:F.interpolate(x,scale_factor=factor,mode='bilinear',align_corners=False),mode='reduce-overhead')
        factors=(2.01,2.07)
        runners=[runner(f) for f in factors]
        dynamic=torch.compile(lambda x,f:F.interpolate(x,scale_factor=f,mode='bilinear',align_corners=False),mode='reduce-overhead')
        saved=[]
        for i in range(7):
            x=xs[i%3]
            source=x.float().cpu().numpy()
            for factor,run in zip(factors,runners):
                expected=_round_for_test(_torch_bilinear_reference(source,(8,10),False,(factor,factor)),torch.float16)
                y=run(x);assert_torch_rocm_tensor(y)
                np.testing.assert_array_equal(y.float().cpu().numpy(),expected)
                np.testing.assert_array_equal(dynamic(x,factor).float().cpu().numpy(),expected)
                saved.append((y,expected))
        for y,expected in saved:np.testing.assert_array_equal(y.float().cpu().numpy(),expected)
        assert all(run.stats['replayed']>0 for run in runners)


def test_torch_interpolate_declines_autograd_and_preserves_gradient():
    x=torch.arange(20,device='cuda',dtype=torch.float32).reshape(1,1,4,5).detach().requires_grad_()
    args=(None,2.,'bilinear',False,None)
    assert select_kernel('nn.interpolate.inference',x,*args) is None
    y=F.interpolate(x,scale_factor=2.,mode='bilinear',align_corners=False)
    y.sum().backward();assert_torch_rocm_tensor(x.grad)
    np.testing.assert_allclose(x.grad.cpu().numpy(),4.,atol=1e-6,rtol=0.)
    with torch.no_grad():
        view=x.transpose(2,3)
        assert not view._storage_is_contiguous()
        assert select_kernel('nn.interpolate.inference',view,*args) is None
        result=F.interpolate(view,scale_factor=2.,mode='nearest')
        assert_torch_rocm_tensor(result)
        np.testing.assert_array_equal(result.cpu().numpy(),np.repeat(np.repeat(view.cpu().numpy(),2,-2),2,-1))
        assert select_kernel('nn.interpolate.inference',x,None,1.7,'nearest',False,None) is None
        assert select_kernel('nn.interpolate.inference',x,(8,10),None,'bicubic',False,None) is not None
        assert select_kernel('nn.interpolate.inference',x,(8,10),None,'bilinear',False,True) is None
        assert select_kernel('nn.interpolate.inference',x,(8,10),2.,'bilinear',False,None) is None
        assert select_kernel('nn.interpolate.inference',x,None,0.,'bilinear',False,None) is None


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
def test_torch_pool_then_bilinear_remains_narrow(dtype):
    raw=np.random.default_rng(101).normal(size=(2,3,10,12)).astype('float32')
    with torch.no_grad():
        x=torch.tensor(raw,device='cuda',dtype=dtype)
        from jittor.backends.rocm.kernels import pooling
        with mock.patch.object(pooling,'torch_values',wraps=pooling.torch_values) as provider:
            down=F.max_pool2d(x,kernel_size=2,stride=2)
            assert_torch_rocm_tensor(down)
            assert provider.call_count==1
        expected=x.float().cpu().numpy().reshape(2,3,5,2,6,2).max((3,5))
        np.testing.assert_array_equal(down.float().cpu().numpy(),expected)
        up=F.interpolate(down,scale_factor=2.,mode='bilinear',align_corners=False)
        assert_torch_rocm_tensor(up)
        assert down.dtype==up.dtype==dtype and tuple(up.shape)==tuple(x.shape)
        want=_round_for_test(_torch_bilinear_reference(expected,(10,12),False),dtype)
        np.testing.assert_array_equal(up.float().cpu().numpy(),want)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize('kwargs,target,scale,aligned', [
    ({'size': (3, 5)}, (3, 5), None, False),
    ({'size': (7, 11)}, (7, 11), None, False),
    ({'scale_factor': (1.4, 2.1)}, (4, 10), (1.4, 2.1), False),
    ({'size': (2, 8), 'align_corners': True}, (2, 8), None, True),
])
def test_bilinear_channels_last_preserves_layout_and_values(dtype, kwargs, target, scale, aligned):
    rng = np.random.default_rng(326)
    physical = rng.normal(size=(2, 3, 5, 7)).astype('float32')
    physical[0, 1, 2, 0] = np.nan
    physical[1, 2, 3, 1] = -np.inf
    with torch.no_grad():
        base = torch.tensor(physical, device='cuda', dtype=dtype)
        x = base.permute(0, 3, 1, 2)
        raw = x.float().cpu().numpy()
        expected = _round_for_test(_torch_bilinear_reference(raw, target, aligned, scale), dtype)
        y = F.interpolate(x, mode='bilinear', **kwargs)
        assert_torch_rocm_tensor(y)
        assert y.dtype == dtype and tuple(y.shape) == (2, 7, *target)
        H, W = target
        assert tuple(y._storage_strides()) == (H * W * 7, 1, W * 7, 7)
        np.testing.assert_allclose(y.float().cpu().numpy(), expected, rtol=2e-6, atol=2e-6, equal_nan=True)
        saved = y.float().cpu().numpy().copy()
        base.fill_(42)
        np.testing.assert_array_equal(y.float().cpu().numpy(), saved)


def test_channels_last_interpolation_replay_updates_all_batches():
    with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
        run = torch.compile(lambda x: F.interpolate(x, size=(8, 9), mode='bilinear', align_corners=False),
                            mode='reduce-overhead')
        xs = [torch.full((2, 3, 7, 4), float(i + 1), dtype=torch.float16, device='cuda').permute(0, 3, 1, 2)
              for i in range(3)]
        saved = []
        for i in range(7):
            out = run(xs[i % 3]); assert_torch_rocm_tensor(out)
            saved.append((out, float(i % 3 + 1)))
        xs[1].fill_(5)
        np.testing.assert_allclose(run(xs[1]).float().cpu().numpy(), 5., rtol=0, atol=0)
        for out, expected in saved:
            np.testing.assert_allclose(out.float().cpu().numpy(), expected, rtol=0, atol=0)
        assert run.stats['replayed'] > 0


# ========================================================================
# test_torch_rocm_window_pool.py
# ========================================================================

from unittest.mock import patch
import jittor as jt
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from _helpers.rocm import assert_torch_rocm_tensor, native_rocm
from jittor.backends.rocm.kernels import pooling



def reference(raw, kernel, stride, padding, ceil):
    def length(size, k, s, p):
        out = (size + 2 * p - k + (s - 1 if ceil else 0)) // s + 1
        return out - int(ceil and (out - 1) * s >= size + p)
    kh, kw = kernel; sh, sw = stride; ph, pw = padding
    n, c, h, w = raw.shape
    output = np.empty((n, c, length(h,kh,sh,ph), length(w,kw,sw,pw)), dtype=raw.dtype)
    for i in range(output.shape[2]):
        for j in range(output.shape[3]):
            window = raw[:,:,max(0,i*sh-ph):min(h,i*sh-ph+kh),max(0,j*sw-pw):min(w,j*sw-pw+kw)]
            v = np.full((n,c), -np.inf, dtype=raw.dtype)
            for a in range(window.shape[-2]):
                for b in range(window.shape[-1]):
                    elem = window[:,:,a,b]
                    v = np.where((elem > v) | np.isnan(elem), elem, v)
            output[:,:,i,j] = v
    return output


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('shape,kernel,stride,padding,ceil', [
    ((2,4,8,10), (2,2), (2,2), (0,0), False),  # Preserve the old fast geometry and Torch ties.
    ((2,4,7,9), (3,5), (1,2), (1,2), False),
    ((1,4,8,10), (3,3), (2,2), (1,1), True),
    ((1,4,3,4), (2,2), (3,3), (1,1), True),
    ((1,4,2,2), (3,3), (2,2), (0,0), True),
    ((1,4,8,9), (13,13), (1,1), (6,6), False),
])
def test_public_padded_pool_values(shape,kernel,stride,padding,ceil,dtype):
    raw=np.random.default_rng(832).normal(size=shape).astype('float32')
    raw[0,0]=0.;raw[0,0,1::2,::2]=-0.;raw[0,1]=-np.inf
    raw[0,2,0,0]=np.nan;raw[0,2,1,1]=np.inf;raw[0,3,-1,-1]=np.nan
    with torch.no_grad():
        x=torch.tensor(raw,device='cuda',dtype=dtype)
        expected=reference(x.float().cpu().numpy(),kernel,stride,padding,ceil)
        with patch.object(pooling,'torch_values', wraps=pooling.torch_values) as selected:
            f=F.max_pool2d(x,kernel,stride,padding,ceil_mode=ceil)
            m=torch.nn.MaxPool2d(kernel,stride,padding,ceil_mode=ceil)(x)
            assert selected.call_count==2
        for y in (f,m):
            assert_torch_rocm_tensor(y);out=y.float().cpu().numpy()
            assert y.dtype==dtype
            np.testing.assert_array_equal(out,expected)
            np.testing.assert_array_equal(np.signbit(out[out==0]),np.signbit(expected[expected==0]))


def test_indexed_and_training_pool_use_existing_owners():
    raw=np.array([[[[1.,2.,3.],[4.,5.,6.],[7.,8.,9.]]]],np.float32)
    with patch.object(pooling,'torch_values',side_effect=AssertionError('indices or gradient entered inference')):
        with torch.no_grad():
            x=torch.tensor(raw,device='cuda',dtype=torch.float16)
            values,indices=F.max_pool2d(x,3,1,1,return_indices=True)
            np.testing.assert_array_equal(indices.cpu().numpy(),np.array([[[[4,5,5],[7,8,8],[7,8,8]]]]))
        with torch.enable_grad():
            x=torch.tensor(raw,device='cuda',dtype=torch.float16,requires_grad=True)
            y=F.max_pool2d(x,3,1,1)
            grad,=torch.autograd.grad(y.sum(),(x,))
            np.testing.assert_array_equal(grad.float().cpu().numpy(),np.array([[[[0,0,0],[0,1,2],[0,2,4]]]]))


def test_pool_guard_keeps_unverified_geometries_and_types_outside_fast_path():
    with torch.no_grad():
        x = torch.ones((1, 4, 23, 21), device='cuda', dtype=torch.float16)
        assert pooling.supports_torch_values(x, (3,5), (2,1), (1,2), True)
        rejected = [
            (x, (16,16), (1,1), (7,7), False),  # beyond the proven kernel extent
            (x, (9,9), (2,1), (4,4), False),  # no overlapping rows to amortize the two passes
            (x, (2,2), (1,1), (2,0), False),  # invalid excessive padding
            (x, (3,3), (0,1), (1,1), False),
            (x.transpose(2,3), (3,3), (1,1), (1,1), False),
            (x.float(), (3,3), (1,1), (1,1), False),
        ]
        for args in rejected:
            assert not pooling.supports_torch_values(*args)
        with jt.flag_scope(amp_reg=18):
            assert not pooling.supports_torch_values(x, (3,3), (1,1), (1,1), False)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_rocm_max_pool2d_preserves_unbatched_scope_and_validation(dtype):
    raw = np.random.default_rng(911).normal(size=(4, 7, 9)).astype('float32')
    raw[0] = 0.0
    raw[0, 1::2, ::2] = -0.0
    raw[1, 0, 0] = np.nan
    with torch.no_grad():
        x3 = torch.tensor(raw, device='cuda', dtype=dtype)
        expected = reference(x3.float().cpu().numpy()[None], (3, 3), (2, 2), (1, 1), True)[0]
        with patch.object(pooling, 'torch_values', wraps=pooling.torch_values) as selected:
            f = F.max_pool2d(x3, 3, 2, 1, ceil_mode=1)
            m = torch.nn.MaxPool2d(3, 2, 1, ceil_mode=1)(x3)
            assert selected.call_count == 2
        for y in (f, m):
            assert_torch_rocm_tensor(y)
            assert y.dtype == dtype and tuple(y.shape) == expected.shape
            out = y.float().cpu().numpy()
            np.testing.assert_array_equal(out, expected)
            np.testing.assert_array_equal(np.signbit(out[out == 0]), np.signbit(expected[expected == 0]))

        vals, idxs = F.max_pool2d(x3, 2, 2, return_indices=True)
        assert vals.ndim == 3 and idxs.ndim == 3

        cpu_x = torch.arange(16, dtype=torch.float32, device='cpu').reshape(1, 1, 4, 4)
        for cpu_y in (F.max_pool2d(cpu_x, 2), torch.nn.MaxPool2d(2)(cpu_x)):
            cpu_y.sync()
            assert cpu_y.device.type == 'cpu' and cpu_y.location() != 'device'

        for bad_call in (
            lambda: F.max_pool2d(x3, 2, stride=0),
            lambda: torch.nn.MaxPool2d(2, stride=0)(x3),
        ):
            with pytest.raises(RuntimeError, match='stride'):
                bad_call()

        for bad_tuple in (
            lambda: F.max_pool2d(x3, (2, 2, 2)),
            lambda: F.max_pool2d(x3, 2, stride=(2,)),
            lambda: F.max_pool2d(x3, 2, padding=(0, 0, 0)),
            lambda: F.max_pool2d(x3, 2, dilation=(1, 1, 1)),
            lambda: torch.nn.MaxPool2d((2, 2, 2))(x3),
        ):
            with pytest.raises(ValueError, match='expects 2 elements'):
                bad_tuple()


def test_rocm_eager_load_does_not_cache_none_when_builds_forbidden():
    from jittor.backends.rocm import eager
    from jittor.compat.torch.installers import factories

    saved_factory = factories._ROCM_FACTORY
    try:
        eager.load.cache_clear()
        factories._ROCM_FACTORY = None
        with patch.object(jt.compiler, 'build_is_allowed', return_value=False):
            assert eager.load() is None
            fallback = torch.zeros((2, 3), device='cuda', dtype=torch.float32)
            fallback.sync()
            assert_torch_rocm_tensor(fallback)
        assert factories._ROCM_FACTORY is None
        mod = eager.load()
        assert mod is not None
        fast = torch.zeros((2, 3), device='cuda', dtype=torch.float32)
        fast.sync()
        assert_torch_rocm_tensor(fast)
        assert factories._ROCM_FACTORY is mod.factory
    finally:
        factories._ROCM_FACTORY = saved_factory


# ========================================================================
# test_torch_rocm_spatial_pointwise.py
# ========================================================================

from unittest import mock

import numpy as np
import pytest
import torch
import jittor as jt
from _helpers.rocm import assert_torch_rocm_tensor, native_rocm
from jittor.backends.rocm.kernels import convolution, spatial_mean



def _rounded(values, dtype):
    return torch.tensor(values.astype('float32'), device='cuda', dtype=dtype).float().cpu().numpy()


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_spatial_mean_and_pointwise_default_route(dtype):
    rng = np.random.default_rng(229)
    raw = rng.integers(-8, 9, (2, 17, 7, 7)).astype('float32') / 8
    weights = rng.integers(-8, 9, (13,17,1,1)).astype('float32') / 16
    biases = rng.integers(-8,9,(13,)).astype('float32') / 16
    with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
        x = torch.tensor(raw, device='cuda', dtype=dtype)
        weight = torch.tensor(weights, device='cuda', dtype=dtype)
        bias = torch.tensor(biases, device='cuda', dtype=dtype)
        ref = _rounded(raw.astype('float64').mean((2,3), keepdims=True), dtype)
        expected = _rounded(_rounded(ref.reshape(2,17).astype('float64') @
                            weights.reshape(13,17).astype('float64').T, dtype) + biases, dtype)
        with mock.patch.object(spatial_mean, 'spatial_mean', wraps=spatial_mean.spatial_mean) as mean, \
             mock.patch.object(convolution, '_pointwise_vector', wraps=convolution._pointwise_vector) as conv:
            y = x.mean((2,3), keepdim=True)
            z = torch.mean(x, dim=[-2,-1], keepdim=True)
            out = torch.nn.functional.conv2d(y, weight, bias)
            for v in (y, z, out):
                assert_torch_rocm_tensor(v)
                assert v.dtype == dtype and not v.requires_grad
            assert mean.call_count == 2 and conv.call_count == 1
            np.testing.assert_array_equal(y.float().cpu().numpy(), ref)
            np.testing.assert_array_equal(z.float().cpu().numpy(), ref)
            np.testing.assert_array_equal(out.float().cpu().numpy(), expected[...,None,None])


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_pointwise_spatial_mean_replay_live_input_weight_bias(dtype):
    with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
        def forward(x,w,b):
            return torch.nn.functional.conv2d(x.mean((2,3),keepdim=True),w,b)
        run = torch.compile(forward, mode='reduce-overhead')
        pool = [torch.full((1,17,7,7),float(i),device='cuda',dtype=dtype) for i in (1,2,3)]
        w = torch.ones((13,17,1,1),device='cuda',dtype=dtype)
        b = torch.ones((13,),device='cuda',dtype=dtype)
        saved = []
        for step in range(7):
            i = step % 3
            value = run(pool[i],w,b)
            assert_torch_rocm_tensor(value)
            expected = np.full((1,13,1,1),17*(i+1)+1, dtype='float32')
            np.testing.assert_array_equal(value.float().cpu().numpy(),expected)
            saved.append((value,expected))
        w.mul_(2); b.add_(3); pool[0].add_(1)
        value = run(pool[0],w,b)
        assert_torch_rocm_tensor(value)
        np.testing.assert_array_equal(value.float().cpu().numpy(),np.full((1,13,1,1),72,np.float32))
        for old,expected in saved:
            np.testing.assert_array_equal(old.float().cpu().numpy(),expected)
        assert run.stats['replayed'] > 0


def test_hip_fp32_depthwise_conv1d_short_filter():
    from jittor.backends.rocm.kernels import convolution

    rng = np.random.default_rng(47)
    x = rng.integers(-8, 9, (2, 17, 64)).astype('float32') / 16
    w = rng.integers(-8, 9, (17, 1, 4)).astype('float32') / 16
    b = rng.integers(-8, 9, (17,)).astype('float32') / 16
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(x, ((0, 0), (0, 0), (3, 3))), 4, axis=-1)
    want = (windows * w[None]).sum(-1) + b[None, :, None]
    with torch.no_grad(), mock.patch.object(
            convolution, '_depthwise_conv2d', wraps=convolution._depthwise_conv2d) as called:
        # The input axes match the projected activation layout used by Mamba.
        sample = torch.tensor(x.transpose(0, 2, 1).copy(), device='cuda').transpose(1, 2)
        y = torch.nn.functional.conv1d(sample, torch.tensor(w, device='cuda'),
                                      torch.tensor(b, device='cuda'), padding=3, groups=17)
        assert_torch_rocm_tensor(y)
        assert called.call_count == 1
        np.testing.assert_array_equal(y.cpu().numpy(), want)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32])
def test_strided_concat_graph_reads_live_packed_views(dtype):
    from jittor.backends.rocm.kernels import concatenation
    from jittor._runtime.fallback import forbid_backend_fallbacks

    rng = np.random.default_rng(121)
    raw = rng.integers(-12, 13, size=(2, 40, 1024)).astype(np.float32)
    other = rng.integers(-12, 13, size=(2, 32, 1024)).astype(np.float32)
    with torch.no_grad(), forbid_backend_fallbacks():
        a = torch.tensor(raw, device='cuda', dtype=dtype)
        b = torch.tensor(other, device='cuda', dtype=dtype)

        def join(x, y):
            return torch.cat((x[:, 1::2, :], y[:, 2:-2, :]), dim=1)

        run = torch.compile(join, mode='reduce-overhead')
        with mock.patch.object(concatenation, 'concat_strided_inference',
                               wraps=concatenation.concat_strided_inference) as provider:
            for step in range(7):
                result = run(a, b)
                assert_torch_rocm_tensor(result)
                assert result.dtype == dtype and result.is_contiguous()
                expected = np.concatenate((raw[:, 1::2] + step, other[:, 2:-2] - step), axis=1)
                np.testing.assert_array_equal(result.float().cpu().numpy(), expected)
                a.add_(1)
                b.sub_(1)
        assert provider.call_count > 0
        assert run.stats['graph'] > 0


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('align', [True, False])
def test_narrow_grid_sample_border_dispatch(dtype, align):
    from jittor.backends.rocm.kernels import grid_sample
    from _helpers.grid_sample_reference import bilinear_grid_sample

    rng = np.random.default_rng(109)
    with torch.no_grad():
        x = torch.tensor(rng.normal(size=(2, 5, 7, 11)).astype('float32'), device='cuda', dtype=dtype)
        g = torch.tensor(rng.uniform(-2, 2, size=(2, 257, 1, 2)).astype('float32'), device='cuda', dtype=dtype)
        with mock.patch.object(grid_sample, 'border_sample', wraps=grid_sample.border_sample) as provider:
            y = torch.nn.functional.grid_sample(x, g, padding_mode='border', align_corners=align)
            assert_torch_rocm_tensor(y)
            assert provider.call_count == 1
        assert y.dtype == dtype and not y.requires_grad
        ref = bilinear_grid_sample(x.float().cpu().numpy(), g.float().cpu().numpy(), 'border', align)
        expected = torch.tensor(ref.astype('float32'), device='cuda', dtype=dtype).float().cpu().numpy()
        np.testing.assert_allclose(y.float().cpu().numpy(), expected, rtol=.008, atol=.002)
