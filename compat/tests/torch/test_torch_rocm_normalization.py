"""Torch-compat ROCm RMSNorm and LayerNorm module/functional tests."""

import pytest
import jittor as jt

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


# ========================================================================
# test_stock_rms_norm_rocm.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
import torch
from jittor._runtime import forbid_backend_fallbacks
from jittor._runtime.dispatch import override_kernel, select_kernel



class FixtureRMSNorm(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.linspace(-1.5, 2, width, device='cuda'))
        self.variance_epsilon = 1e-6

    def forward(self, x):
        dtype = x.dtype
        x = x.to(torch.float32)
        return self.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)).to(dtype)


@pytest.mark.parametrize('kind', ['stock', 'standard'])
def test_standard_provider_and_stock_path_preserve_mutable_weights(kind):
    before = jt.core.backend_fallback_count()
    with jt.runtime.scope(use_rocm=1, use_parallel_op_compiler=0, auto_graph_replay=0), forbid_backend_fallbacks(), torch.no_grad():
        raw = np.random.RandomState(91).normal(size=(2, 3, 128)).astype('float32')
        x = torch.tensor(raw, device='cuda')
        if kind == 'stock':
            module = torch.nn.RMSNorm(128, eps=1e-6)
        else:
            module = FixtureRMSNorm(128)
        module.to('cuda')
        actual = select_kernel('nn.rms_norm.inference', x, module.weight, 1e-6)
        assert actual is not None
        calls = []
        def tracked(*args):
            calls.append(True)
            return actual(*args)
        with override_kernel('nn.rms_norm.inference', 'rocm', tracked):
            for scale in [1.0, -2.0]:
                module.weight.fill_(scale)
                y = module(x)
                y.sync()
                assert y.location() == 'device' and y.dtype == torch.float32
                ref = raw.astype('float64')
                ref = ref / np.sqrt((ref**2).mean(-1, keepdims=True) + 1e-6) * scale
                np.testing.assert_allclose(y.cpu().numpy(), ref, rtol=2e-5, atol=2e-5)
        # Stock RMSNorm retains its existing portable path. The standard
        # weighted HF contract is the inference specialization added here.
        assert len(calls) == (2 if kind == "standard" else 0)
    assert jt.core.backend_fallback_count() == before


def test_explicit_forward_override_retains_ownership():
    with jt.runtime.scope(use_rocm=1), forbid_backend_fallbacks(), torch.no_grad():
        x = torch.ones((2, 128), device='cuda')
        module = FixtureRMSNorm(128)
        module.forward = lambda value: value * 3
        np.testing.assert_array_equal(module(x).cpu().numpy(), np.full((2, 128), 3.0))


def test_softmax_frontend_reaches_native_hip_provider():
    before = jt.core.backend_fallback_count()
    with jt.runtime.scope(use_rocm=1, auto_graph_replay=0), forbid_backend_fallbacks(), torch.no_grad():
        raw = np.random.RandomState(109).normal(size=(2, 3, 65)).astype('float32')
        x = torch.tensor(raw, device='cuda')
        kernel = select_kernel('nn.softmax', x, dim=-1)
        assert kernel is not None
        calls = []
        def tracked(*args, **kwargs):
            calls.append(True)
            return kernel(*args, **kwargs)
        with override_kernel('nn.softmax', 'rocm', tracked):
            y = torch.nn.functional.softmax(x, dim=-1, dtype=torch.float32)
        y.sync()
        assert y.location() == 'device' and y.dtype == torch.float32
        expected = raw.astype('float64')
        expected = np.exp(expected - expected.max(-1, keepdims=True))
        expected /= expected.sum(-1, keepdims=True)
        np.testing.assert_allclose(y.cpu().numpy(), expected, rtol=2e-5, atol=2e-6)
        assert len(calls) == 1
    assert jt.core.backend_fallback_count() == before


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_standard_low_precision_hf_module_dispatch(dtype):
    before = jt.core.backend_fallback_count()
    with jt.runtime.scope(use_rocm=1, use_parallel_op_compiler=0, auto_graph_replay=0), forbid_backend_fallbacks(), torch.no_grad():
        raw = np.random.RandomState(115).normal(size=(1, 1, 16, 128)).astype('float32')
        x = torch.tensor(raw, device='cuda', dtype=dtype)
        module = FixtureRMSNorm(128).to(dtype=dtype)
        provider = select_kernel('nn.rms_norm.inference', x, module.weight, module.variance_epsilon)
        assert provider is not None
        calls = []
        def tracked(*args):
            calls.append(True)
            return provider(*args)
        with override_kernel('nn.rms_norm.inference', 'rocm', tracked):
            for scale in [1.3, -2.1]:
                module.weight.fill_(scale)
                reference = module.forward(x)
                actual = module(x)
                actual.sync()
                assert actual.location() == 'device' and actual.dtype == dtype
                np.testing.assert_allclose(actual.float().cpu().numpy(), reference.float().cpu().numpy(),
                                           rtol=0.008 if dtype == torch.bfloat16 else 0.002, atol=0.002)
        assert len(calls) == 2
    assert jt.core.backend_fallback_count() == before


def test_stock_qwen3_5_rms_norm_single_round(monkeypatch):
    pytest.importorskip('transformers')
    from importlib.util import find_spec
    if find_spec('transformers.models.qwen3_5') is None:
        pytest.skip('Transformers Qwen3.5 modules are required')
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm

    before = jt.core.backend_fallback_count()
    with jt.runtime.scope(use_rocm=1, auto_graph_replay=0), forbid_backend_fallbacks(), torch.no_grad():
        x = torch.tensor([[0.25]], device='cuda', dtype=torch.bfloat16)
        module = Qwen3_5RMSNorm(1, eps=0.3).to(device='cuda', dtype=torch.bfloat16).eval()
        module.weight.fill_(0.13)
        operation = 'nn.rms_norm.single_round.inference'
        provider = select_kernel(operation, x, module.weight, module.eps, 1.0)
        assert provider is not None
        calls = []

        def tracked(*args):
            calls.append(True)
            return provider(*args)

        with override_kernel(operation, 'rocm', tracked):
            predicted = module(x)
            predicted.sync()
            assert predicted.location() == 'device' and predicted.dtype == x.dtype
            np.testing.assert_array_equal(predicted.float().cpu().numpy(), [[0.46875]])
            # The genuine class still owns the calculation when either method
            # is replaced by a user or a Transformers integration.
            with monkeypatch.context() as patch:
                patch.setattr(module, '_norm', lambda value: value * 0)
                np.testing.assert_array_equal(module(x).float().cpu().numpy(), [[0.0]])
            with monkeypatch.context() as patch:
                patch.setattr(Qwen3_5RMSNorm, 'forward', lambda self, value: value * 0)
                np.testing.assert_array_equal(module(x).float().cpu().numpy(), [[0.0]])
            impostor = type('Qwen3_5RMSNorm', (Qwen3_5RMSNorm,), {'forward': lambda self, value: value * 0})
            np.testing.assert_array_equal(impostor(1)(x).float().cpu().numpy(), [[0.0]])
        assert len(calls) == 1
    assert jt.core.backend_fallback_count() == before


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16])
def test_stock_qwen3_5_gated_rms_norm(dtype, monkeypatch):
    pytest.importorskip('transformers')
    from importlib.util import find_spec
    if find_spec('transformers.models.qwen3_5') is None:
        pytest.skip('Transformers Qwen3.5 modules are required')
    from transformers import activations
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    if not hasattr(qwen, 'Qwen3_5RMSNormGated'):
        pytest.skip('Transformers Qwen3.5 gated RMSNorm is required')
    rng = np.random.RandomState(184)
    before = jt.core.backend_fallback_count()
    with jt.runtime.scope(use_rocm=1, use_parallel_op_compiler=0, auto_graph_replay=0), forbid_backend_fallbacks(), torch.no_grad():
        x = torch.tensor(rng.normal(size=(48, 128)).astype('float32'), device='cuda', dtype=dtype)
        gate = torch.tensor(rng.normal(size=x.shape).astype('float32'), device='cuda', dtype=dtype)
        cls = qwen.Qwen3_5RMSNormGated
        module = cls(x.shape[-1]).to(device='cuda', dtype=dtype).eval()
        operation = 'nn.rms_norm.gated.inference'
        provider = select_kernel(operation, x, module.weight, gate, module.variance_epsilon)
        assert provider is not None
        calls = []

        def tracked(*args):
            calls.append(True)
            return provider(*args)

        def host(value):
            value.sync()
            assert value.location() == 'device' and value.dtype == dtype
            return value.float().cpu().numpy()

        from jittor.backends.rocm.kernels.rms_norm import supports_gated
        with override_kernel(operation, 'rocm', tracked, supports=supports_gated):
            for scale in (1.3, -2.1):
                module.weight.fill_(scale)
                expected = host(module.forward(x, gate))
                actual = host(module(x, gate))
                np.testing.assert_allclose(actual, expected, rtol=0.008 if dtype == torch.bfloat16 else 0.002, atol=0.002)
                for _ in range(3):
                    np.testing.assert_array_equal(host(module(x, gate)), actual)
            strided = torch.tensor(rng.normal(size=(128, 48)).astype('float32'), device='cuda', dtype=dtype).transpose(0, 1)
            assert not strided._storage_is_contiguous()
            np.testing.assert_array_equal(host(module(x, strided)), host(module.forward(x, strided)))
            with monkeypatch.context() as patch:
                patch.setattr(module, 'activation', 'relu')
                assert not np.array_equal(host(module(x, gate)), actual)
            with monkeypatch.context() as patch:
                patch.setattr(module, 'forward', lambda data, gate: data)
                np.testing.assert_array_equal(host(module(x, gate)), host(x))
            with monkeypatch.context() as patch:
                patch.setattr(activations.SiLUActivation, 'forward', lambda self, value: value * 0)
                assert np.all(host(module(x, gate)) == 0)
            with monkeypatch.context() as patch:
                patch.setattr(qwen, 'ACT2FN', {'silu': lambda value: value * 0})
                assert np.all(host(module(x, gate)) == 0)
            with monkeypatch.context() as patch:
                patch.setattr(torch.nn.functional, 'silu', lambda value: value * 0)
                assert np.all(host(module(x, gate)) == 0)
            with monkeypatch.context() as patch:
                patch.setitem(activations.ACT2FN, 'silu', activations.ReLUActivation if hasattr(activations, 'ReLUActivation') else torch.nn.ReLU)
                np.testing.assert_array_equal(host(module(x, gate)), host(module.forward(x, gate)))
        assert len(calls) == 8
    assert jt.core.backend_fallback_count() == before


# ========================================================================
# test_torch_rocm_rms_norm_functional.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
import torch
from _helpers.rocm import native_rocm
from jittor._runtime.dispatch import registered_kernel, override_kernel, select_kernel



@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
def test_functional_rms_norm_uses_single_round_default(dtype):
    rng=np.random.default_rng(314)
    with jt.flag_scope(auto_graph_replay=0),torch.no_grad():
        a=torch.tensor(rng.normal(size=(2,3,2048)).astype('float32'),device='cuda',dtype=dtype)
        b=torch.tensor(rng.normal(size=(2,3,2048)).astype('float32'),device='cuda',dtype=dtype)
        w=torch.tensor(rng.normal(size=2048).astype('float32'),device='cuda',dtype=dtype)
        rounded=(a+b).float().cpu().numpy().astype('float64'); ww=w.float().cpu().numpy()
        expected=rounded/np.sqrt(np.mean(rounded**2,axis=-1,keepdims=True)+1e-6)*ww
        expected=torch.tensor(expected.astype('float32'),device='cuda',dtype=dtype).float().cpu().numpy()
        provider=registered_kernel('nn.rms_norm.single_round.inference','rocm');assert provider is not None
        calls=[]
        def traced(*args,**kw):calls.append(True);return provider(*args,**kw)
        with override_kernel('nn.rms_norm.single_round.inference','rocm',traced):
            y=torch.nn.functional.rms_norm(a+b,(2048,),w,eps=1e-6); y.sync()
        assert calls==[True] and y.location()=='device' and not y.requires_grad and y.dtype==dtype
        tol=.008 if dtype==torch.bfloat16 else .002
        np.testing.assert_allclose(y.float().cpu().numpy(),expected,atol=tol,rtol=tol)
    x=a.detach().requires_grad_(True)
    w=w.detach().requires_grad_(True)
    assert select_kernel('nn.rms_norm.single_round.inference',x,w,1e-6) is None
    y=torch.nn.functional.rms_norm(x,(2048,),w,eps=1e-6)
    dx,dw=torch.autograd.grad(y.float().sum(),(x,w))
    dx.sync(); dw.sync()
    assert dx.location()=='device' and dw.location()=='device'
    assert np.isfinite(dx.float().cpu().numpy()).all() and np.isfinite(dw.float().cpu().numpy()).all()


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('offset,width', [(0, 1028), (1, 1536), (0, 1537)])
def test_residual_rms_norm_packed_rows_match_scalar(dtype, offset, width, monkeypatch):
    from jittor.backends.rocm.kernels import rms_norm as provider
    from jittor._runtime.fallback import forbid_backend_fallbacks

    rows = 256
    rng = np.random.default_rng(209)

    def tensor(shape, nonfinite=False):
        data = rng.standard_normal(np.prod(shape) + offset, dtype=np.float32)
        if nonfinite:
            data[offset:offset + 4] = [np.nan, -np.inf, np.inf, -0.0]
        storage = torch.tensor(data, dtype=dtype, device='cuda')
        return storage[offset:].view(shape)

    def forward():
        return torch.nn.functional.rms_norm(a + b, (width,), weight, eps=3e-6)

    with forbid_backend_fallbacks(), jt.flag_scope(auto_graph_replay=0), torch.no_grad():
        a = tensor((rows, width), nonfinite=True)
        b = tensor((rows, width))
        weight = tensor((width,))
        actual = forward()
        actual.sync(device_sync=True)
        assert actual.location() == 'device' and actual.dtype == dtype and not actual.requires_grad
        monkeypatch.setattr(provider, '_use_packed_residual', lambda *args: False)
        reference = forward().float().cpu().numpy()
        actual = actual.float().cpu().numpy()
    np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(reference))
    np.testing.assert_allclose(actual, reference, atol=1e-6,
                               rtol=.009 if dtype == torch.bfloat16 else .002)
    zeros = reference == 0
    np.testing.assert_array_equal(np.signbit(actual[zeros]), np.signbit(reference[zeros]))


# ========================================================================
# test_torch_rocm_rmsnorm_module.py
# ========================================================================

import numpy as np
import pytest
import torch
import jittor as jt
from _helpers.rocm import native_rocm
from jittor._runtime.dispatch import registered_kernel, override_kernel



@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
@pytest.mark.parametrize('shape',[(1,77,8,64),(1,1101,8,64),(2,3,2048)])
def test_rmsnorm_module_uses_single_round_default(dtype,shape):
    rng=np.random.default_rng(893)
    with jt.flag_scope(auto_graph_replay=0),torch.no_grad():
        x=torch.tensor(rng.normal(size=shape).astype('float32'),device='cuda',dtype=dtype)
        w=torch.tensor(rng.normal(size=shape[-1]).astype('float32'),device='cuda',dtype=dtype)
        mod=torch.nn.RMSNorm(shape[-1],eps=1e-6).to(device='cuda',dtype=dtype)
        mod.weight.copy_(w)
        a=x.float().cpu().numpy().astype('float64');weight=w.float().cpu().numpy()
        expected=a/np.sqrt(np.mean(a**2,axis=-1,keepdims=True)+1e-6)*weight
        expected=torch.tensor(expected.astype('float32'),device='cuda',dtype=dtype).float().cpu().numpy()
        domain='nn.rms_norm.single_round.inference';provider=registered_kernel(domain,'rocm');assert provider is not None
        calls=[]
        def traced(*args,**kw):calls.append(True);return provider(*args,**kw)
        with override_kernel(domain,'rocm',traced):
            out=mod(x);out.sync()
        assert calls==[True] and out.location()=='device' and not out.requires_grad and out.dtype==dtype
        tol=.008 if dtype==torch.bfloat16 else .002
        np.testing.assert_allclose(out.float().cpu().numpy(),expected,atol=tol,rtol=tol)
        # A replacement weight belongs to the current call, not a cached module result.
        mod.weight.zero_();after=mod(x);after.sync()
        np.testing.assert_array_equal(after.float().cpu().numpy(),0.)
        np.testing.assert_allclose(out.float().cpu().numpy(),expected,atol=tol,rtol=tol)


def test_rmsnorm_module_unsupported_and_gradient_fallback():
    x=torch.ones((2,3,64),device='cuda',dtype=torch.bfloat16)
    domain='nn.rms_norm.single_round.inference'
    def forbidden(*args,**kw):raise AssertionError('unsupported module reached fused inference provider')
    with torch.no_grad(),jt.flag_scope(auto_graph_replay=0),override_kernel(domain,'rocm',forbidden):
        for mod in (torch.nn.RMSNorm((3,64),eps=1e-6),torch.nn.RMSNorm(64,eps=1e-6,elementwise_affine=False)):
            mod=mod.to(device='cuda',dtype=torch.bfloat16);z=mod(x);z.sync()
            np.testing.assert_allclose(z.float().cpu().numpy(),1.)
    mod=torch.nn.RMSNorm(64,eps=1e-6).to(device='cuda',dtype=torch.bfloat16)
    x=x.detach().requires_grad_(True);mod.weight.requires_grad_(True)
    with override_kernel(domain,'rocm',forbidden):
        z=mod(x);dx,dw=torch.autograd.grad(z.float().sum(),(x,mod.weight));dx.sync();dw.sync()
    assert dx.location()=='device' and dw.location()=='device'
    assert np.isfinite(dx.float().cpu().numpy()).all() and np.isfinite(dw.float().cpu().numpy()).all()


# ========================================================================
# test_torch_rocm_bfloat16_module_rms.py
# ========================================================================

import gc
import inspect
import sys

import numpy as np
import pytest
import torch
import jittor as jt
from jittor._runtime import forbid_backend_fallbacks
from jittor._runtime.dispatch import override_kernel, registered_kernel
from jittor.compat.torch.installers.nn import module_methods



class RoundBeforeWeightRMSNorm(torch.nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = torch.nn.Parameter(weight)
        self.variance_epsilon = 0.3

    def forward(self, x):
        value = x.float()
        normalized = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight * normalized.to(x.dtype)


class Nested(torch.nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.norm = norm

    def forward(self, x):
        return self.norm(x)


def _as_array(x):
    x.sync()
    assert x.location() == 'device'
    return x.float().cpu().numpy()


def _standard_calls(callback):
    calls = []
    code = module_methods._standard_rms_norm.__code__

    def profile(frame, event, _):
        if event == 'call' and frame.f_code is code:
            calls.append(type(frame.f_locals['self']))

    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        return callback(), calls
    finally:
        sys.setprofile(previous)


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize('shape', [(1, 1), (3, 7, 129), (1, 16, 128), (2, 1024)])
def test_nested_rmsnorm_matches_default_provider(dtype, shape):
    rng = np.random.RandomState(17)
    with jt.flag_scope(use_cuda=1, auto_graph_replay=0), torch.no_grad(), forbid_backend_fallbacks():
        data = rng.normal(size=shape).astype('float32')
        weight = rng.normal(size=shape[-1]).astype('float32')
        if shape == (1, 1):
            data.fill(.25)
            weight.fill(.47)
        x = torch.tensor(data, device='cuda', dtype=dtype)
        module = Nested(RoundBeforeWeightRMSNorm(torch.tensor(weight, device='cuda', dtype=dtype)))
        provider = registered_kernel('nn.rms_norm.inference', 'rocm')
        assert provider is not None
        _as_array(module(x))
        for epsilon in (0.3, 1e-5):
            module.norm.variance_epsilon = epsilon
            expected = _as_array(provider(x, module.norm.weight, epsilon))
            result, calls = _standard_calls(lambda: module(x))
            assert result.dtype == dtype and not result.requires_grad
            actual = _as_array(result)
            np.testing.assert_array_equal(actual, expected)
            if dtype == torch.bfloat16:
                assert RoundBeforeWeightRMSNorm not in calls
                if shape == (1, 1) and epsilon == 0.3:
                    np.testing.assert_array_equal(actual, [[0.1962890625]])


def test_nested_bfloat16_rmsnorm_observes_live_owners(monkeypatch):
    with jt.flag_scope(use_cuda=1, auto_graph_replay=0), torch.no_grad(), forbid_backend_fallbacks():
        x = torch.full((2, 5), .25, device='cuda', dtype=torch.bfloat16)
        module = Nested(RoundBeforeWeightRMSNorm(torch.full((5,), .47, device='cuda', dtype=x.dtype)))
        _as_array(module(x))
        seen = []

        def supports(value, weight, eps):
            seen.append(('supports', weight, eps))
            return True

        def overridden(value, weight, eps):
            seen.append(('provider', weight, eps))
            return value * 4

        for operation in ('nn.rms_norm.training', 'nn.rms_norm.inference'):
            seen.clear()
            with override_kernel(operation, 'rocm', overridden, supports=supports):
                np.testing.assert_array_equal(_as_array(module(x)), np.ones(x.shape))
            assert [item[0] for item in seen] == ['supports', 'provider']
            assert all(item[1] is module.norm.weight and item[2] == .3 for item in seen)
            _, calls = _standard_calls(lambda: module(x))
            assert RoundBeforeWeightRMSNorm not in calls

        # Module hooks and explicitly supplied forward methods run normally.
        hook = module.norm.register_forward_hook(lambda mod, args, out: x * 8)
        try:
            np.testing.assert_array_equal(_as_array(module(x)), np.full(x.shape, 2))
        finally:
            hook.remove()
        module.norm.forward = lambda value: value * 12
        np.testing.assert_array_equal(_as_array(module(x)), np.full(x.shape, 3))
        del module.norm.forward

        def backend_hook(name):
            if name == 'rms_norm_cuda':
                return overridden
            return original_hook(name)

        hooks = module_methods._backend_hooks
        original_hook = hooks.__getattr__
        with monkeypatch.context() as replacement:
            replacement.setattr(hooks, '__getattr__', backend_hook)
            np.testing.assert_array_equal(_as_array(module(x)), np.ones(x.shape))

        del module.norm.weight
        alternate = torch.ones((5,), dtype=x.dtype, device='cuda')
        with monkeypatch.context() as replacement:
            replacement.setattr(RoundBeforeWeightRMSNorm, 'weight', property(lambda self: alternate), raising=False)
            provider = registered_kernel('nn.rms_norm.inference', 'rocm')
            np.testing.assert_array_equal(_as_array(module(x)), _as_array(provider(x, alternate, .3)))


@pytest.mark.parametrize('hook', ['rms_norm_cuda', 'rms_norm_training_cuda'])
def test_bfloat16_rmsnorm_keeps_live_hook_entries(hook, monkeypatch):
    hooks = module_methods._backend_hooks
    # The production API publishes mapping proxies. Exercise in-place mutation
    # of their backing dictionaries to verify the native binding checks.
    operations, = gc.get_referents(hooks._OPERATIONS)
    calls, = gc.get_referents(hooks._CALLS)
    with jt.flag_scope(use_cuda=1, auto_graph_replay=0), torch.no_grad(), forbid_backend_fallbacks():
        x = torch.full((2, 5), .25, device='cuda', dtype=torch.bfloat16)
        model = Nested(RoundBeforeWeightRMSNorm(torch.full((5,), .47, device='cuda', dtype=x.dtype)))
        expected = _as_array(model(x))
        with monkeypatch.context() as change:
            changed_operation = ('test.unknown_rmsnorm' if hook == 'rms_norm_cuda'
                                 else 'nn.rms_norm.inference')
            change.setitem(operations, hook, changed_operation)
            result, routes = _standard_calls(lambda: model(x))
            assert RoundBeforeWeightRMSNorm in routes
            np.testing.assert_array_equal(_as_array(result), expected)
        with monkeypatch.context() as change:
            change.setitem(calls, hook, lambda value, weight, eps: value * 12)
            if hook == 'rms_norm_training_cuda':
                # Make the ordinary hook lookup return the live training entry.
                change.setitem(operations, hook, 'nn.rms_norm.inference')
            result, routes = _standard_calls(lambda: model(x))
            assert RoundBeforeWeightRMSNorm in routes
            np.testing.assert_array_equal(_as_array(result), np.full((2, 5), 3))


@pytest.mark.parametrize('attribute', ['dtype', 'shape'])
def test_bfloat16_rmsnorm_keeps_live_tensor_lookup(attribute, monkeypatch):
    with jt.flag_scope(use_cuda=1, auto_graph_replay=0), torch.no_grad(), forbid_backend_fallbacks():
        x = torch.full((2, 5), .25, device='cuda', dtype=torch.bfloat16)
        model = Nested(RoundBeforeWeightRMSNorm(torch.full((5,), .47, device='cuda', dtype=x.dtype)))
        expected = _as_array(model(x))
        descriptor = inspect.getattr_static(torch.Tensor, attribute)
        seen = []

        def get(value):
            seen.append(True)
            return descriptor.__get__(value, type(value))

        with monkeypatch.context() as change:
            change.setattr(torch.Tensor, attribute, property(get))
            result, routes = _standard_calls(lambda: model(x))
            assert RoundBeforeWeightRMSNorm in routes
            np.testing.assert_array_equal(_as_array(result), expected)
        assert seen


# ========================================================================
# test_torch_rocm_contract_rmsnorm.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
import torch
from jittor._runtime import forbid_backend_fallbacks
from jittor._runtime.dispatch import override_kernel, select_kernel

ACT2FN = {'silu': torch.nn.functional.silu}


class EncoderGain(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.linspace(-0.4, 1.2, width, device='cuda'))
        self.eps = 0.005

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float())
        output = output * (1.0 + self.weight.float())
        return output.type_as(x)


class MixerGate(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.linspace(-0.4, 1.2, width, device='cuda'))
        self.variance_epsilon = 0.005
        self.activation = 'silu'

    def forward(self, hidden_states, gate):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight * hidden_states.to(input_dtype)
        hidden_states = hidden_states * ACT2FN[self.activation](gate.to(torch.float32))
        return hidden_states.to(input_dtype)


@pytest.mark.parametrize('cls,key', [(EncoderGain, 'nn.rms_norm.single_round.inference'),
                                     (MixerGate, 'nn.rms_norm.gated.inference')])
@pytest.mark.parametrize('width,dtype', [(37, torch.float16), (311, torch.bfloat16)])
def test_independent_module_reaches_provider_and_honors_live_bindings(cls, key, width, dtype, monkeypatch):
    rng = np.random.RandomState(431)
    def tensor():
        return torch.tensor(rng.normal(size=(3, 2, width)).astype('float32'), device='cuda', dtype=dtype)
    before = jt.core.backend_fallback_count()
    with jt.runtime.scope(use_rocm=1, auto_graph_replay=0), forbid_backend_fallbacks(), torch.no_grad():
        module, x = cls(width).to(dtype=dtype).eval(), tensor()
        gated = cls is MixerGate
        args = (x, tensor()) if gated else (x,)
        args_kernel = (x, module.weight, args[1], module.variance_epsilon) if gated else (x, module.weight, module.eps, 1.0)
        kernel = select_kernel(key, *args_kernel)
        assert kernel is not None
        calls, hooks = [], []
        def tracked(*values):
            calls.append(True)
            return kernel(*values)
        def host(y):
            y.sync()
            assert y.location() == 'device' and y.dtype == dtype
            return y.float().cpu().numpy()
        def same(y, ref):
            np.testing.assert_allclose(host(y), host(ref), rtol=.008 if dtype==torch.bfloat16 else .002, atol=.002)
        with override_kernel(key, 'rocm', tracked):
            for weight in (-.7, 1.1):
                module.weight.fill_(weight)
                same(module(*args),module.forward(*args))
            handle = module.register_forward_hook(lambda *a: hooks.append(True))
            try:
                same(module(*args),module.forward(*args))
            finally:
                handle.remove()
            assert hooks == [True] and len(calls) == 3
            # Identical class name/attributes do not authorize a replacement.
            with monkeypatch.context() as mp:
                mp.setattr(cls, 'forward', lambda self, *values: values[0] * 0)
                assert np.all(host(module(*args)) == 0)
            with monkeypatch.context() as mp:
                mp.setattr(torch, 'rsqrt', lambda v: torch.zeros_like(v))
                assert np.all(host(module(*args)) == 0)
            with monkeypatch.context() as mp:
                mp.setattr(torch.Tensor, 'pow', lambda v, exponent: torch.zeros_like(v))
                np.testing.assert_array_equal(host(module(*args)), host(module.forward(*args)))
            if gated:
                with monkeypatch.context() as mp:
                    mp.setitem(ACT2FN,'silu',lambda v: torch.zeros_like(v))
                    assert np.all(host(module(*args)) == 0)
            else:
                with monkeypatch.context() as mp:
                    mp.setattr(module,'_norm',lambda v: torch.zeros_like(v))
                    assert np.all(host(module(*args)) == 0)
                with monkeypatch.context() as mp:
                    mp.setattr(cls,'eps',property(lambda self: .65),raising=False)
                    same(module(*args),module.forward(*args))
            assert len(calls) == 3
    assert jt.core.backend_fallback_count() == before


class PairCaller(torch.nn.Module):
    def __init__(self, child):
        super().__init__()
        self.child = child

    def forward(self, *args):
        return self.child(*args)


@pytest.mark.parametrize('cls,key', [(EncoderGain, 'nn.rms_norm.single_round.inference'),
                                     (MixerGate, 'nn.rms_norm.gated.inference')])
def test_nested_dispatch_and_tensor_subclasses(cls, key, monkeypatch):
    class Wrapped(torch.Tensor):
        def __mul__(self, other):
            return torch.zeros_like(self)

    with jt.runtime.scope(use_rocm=1, auto_graph_replay=0), forbid_backend_fallbacks(), torch.no_grad():
        m = cls(117).to(dtype=torch.float16).eval()
        caller = PairCaller(m).eval()
        x = torch.ones((2,117),device='cuda',dtype=torch.float16)
        gated = cls is MixerGate
        args = (x, x) if gated else (x,)
        kargs = (x,m.weight,x,m.variance_epsilon) if gated else (x,m.weight,m.eps,1.0)
        kernel = select_kernel(key, *kargs)
        assert kernel is not None
        caller(*args).sync()
        calls = []
        def tracked(*values):
            calls.append(True)
            return kernel(*values)
        with override_kernel(key, 'rocm', tracked):
            caller(*args).sync()
            assert calls == [True]
            # Compare in the same module-call frontend scope. A direct
            # .forward call has different frontend propagation for intermediates.
            wrapped = torch.Tensor._make_subclass(Wrapped, x, False)
            values = (wrapped, x) if gated else (wrapped,)
            actual = caller(*values).float().cpu().numpy()
            assert calls == [True]
            with override_kernel(key, 'rocm', None):
                expected = caller(*values).float().cpu().numpy()
            np.testing.assert_array_equal(actual, expected)
            with monkeypatch.context() as mp:
                mp.setattr(cls, 'forward', lambda self, *v: v[0]*0)
                assert np.all(caller(*args).float().cpu().numpy() == 0)
            assert calls == [True]


class WeightedEncoderNorm(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.linspace(-0.4, 1.2, width, device='cuda'))
        self.variance_epsilon = 1e-6

    def forward(self, hidden_states):
        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        if self.weight.dtype in [torch.float16, torch.bfloat16]:
            hidden_states = hidden_states.to(self.weight.dtype)
        return self.weight * hidden_states


@pytest.mark.parametrize('width', [37, 768])
def test_fp32_weighted_module_keeps_live_rms_contract(width, monkeypatch):
    rng = np.random.default_rng(52)
    data = rng.normal(size=(2, 9, width)).astype(np.float32)
    data[0, 0, 0] = np.inf
    data[0, 1, 0] = np.nan
    with jt.runtime.scope(use_rocm=1, auto_graph_replay=0), forbid_backend_fallbacks(), torch.no_grad():
        module = WeightedEncoderNorm(width).eval()
        x = torch.tensor(data, device='cuda')
        key = 'nn.rms_norm.single_round.inference'
        kernel = select_kernel(key, x, module.weight, module.variance_epsilon)
        assert kernel is not None
        calls = []

        def tracked(*args):
            calls.append(True)
            return kernel(*args)

        def same(value):
            result = module(value)
            result.sync()
            assert result.location() == 'device'
            np.testing.assert_allclose(result.cpu().numpy(), module.forward(value).cpu().numpy(),
                                       atol=1e-6, rtol=1e-5)

        with override_kernel(key, 'rocm', tracked):
            same(x)
            module.weight.fill_(0.75)
            module.variance_epsilon = 0.00025
            same(x)
            assert calls == [True, True]
            with monkeypatch.context() as patch:
                patch.setattr(torch.Tensor, 'pow', lambda value, exponent: torch.ones_like(value))
                same(x)
            with monkeypatch.context() as patch:
                patch.setattr(WeightedEncoderNorm, 'variance_epsilon', property(lambda _: 0.005), raising=False)
                same(x)
            assert calls == [True, True]


# ========================================================================
# test_torch_rocm_cached_layer_norm.py
# ========================================================================

import numpy as np
import pytest
import torch
import jittor as jt
from _helpers.rocm import native_rocm, assert_torch_rocm_tensor



@pytest.mark.parametrize('dtype,shape,normalized,strided', [
    ('float32', (4097, 769), (769,), False),
    ('float16', (4098, 17, 17), (17, 17), True),
    ('bfloat16', (4101, 1023), (1023,), False),
    ('float16', (64, 256), (256,), False),
    ('bfloat16', (1025, 1024), (1024,), False),
])
def test_medium_row_layer_norm_values_module_and_function(dtype, shape, normalized, strided):
    rng = np.random.default_rng(8107)
    raw = rng.normal(size=shape).astype(np.float32)
    # Include unusual magnitudes that previously exercised the stable two-pass
    # algorithm. FP16/BF16 use exactly representable centers and deltas.
    width = int(np.prod(normalized))
    flat = raw.reshape((-1, width))
    flat[0] = (1e6 if dtype == 'float32' else 32.) + (np.arange(width)%5-2)*.25
    flat[1] = np.inf
    flat[2, 3] = np.nan
    if dtype == 'float32':
        flat[3] = np.where(np.arange(width)%2, 3.e38, -3.e38)
    flat[4] = 2.
    weights = rng.normal(size=normalized).astype(np.float32)/4 + 1
    shifts = rng.normal(size=normalized).astype(np.float32)/4
    dt = getattr(torch, dtype)
    with torch.no_grad():
        if strided:
            x = torch.tensor(np.ascontiguousarray(raw.swapaxes(-1, -2)), dtype=dt, device='cuda').transpose(-1, -2)
        else:
            x = torch.tensor(raw, dtype=dt, device='cuda')
        w = torch.tensor(weights, dtype=dt, device='cuda')
        b = torch.tensor(shifts, dtype=dt, device='cuda')
        rounded = x.float().cpu().numpy().astype(np.float64).reshape((-1, width))
        with np.errstate(invalid='ignore'):
            xc = rounded - rounded.mean(-1, keepdims=True)
            expected = (xc / np.sqrt(np.mean(xc*xc, -1, keepdims=True) + 1.e-5)).reshape(shape)
        expected = expected * w.float().cpu().numpy().astype(np.float64) + b.float().cpu().numpy().astype(np.float64)
        # Round once to the destination dtype, then compare all values and
        # nonfinite classifications to the same independent reference.
        expected = torch.tensor(expected.astype(np.float32), dtype=dt).float().cpu().numpy()
        layer = torch.nn.LayerNorm(normalized).to(device='cuda', dtype=dt).eval()
        layer.weight.copy_(w)
        layer.bias.copy_(b)
        for y in (layer(x), torch.nn.functional.layer_norm(x, normalized, w, b)):
            assert_torch_rocm_tensor(y)
            assert y.dtype == dt and tuple(y.shape) == shape
            if dtype == 'float32':
                rtol, atol = 3.e-5, 4.e-6
            elif dtype == 'float16':
                rtol, atol = .002, .001
            else:
                rtol, atol = .01, .005
            np.testing.assert_allclose(y.float().cpu().numpy(), expected, rtol=rtol, atol=atol, equal_nan=True)


# ========================================================================
# test_torch_rocm_short_layer_norm.py
# ========================================================================

import numpy as np
import pytest
import torch
import jittor as jt
from _helpers.rocm import assert_torch_rocm_tensor
from jittor._runtime.fallback import forbid_backend_fallbacks



def fixture(rows, normalized):
    width = int(np.prod(normalized))
    rng = np.random.default_rng(9277)
    raw = rng.normal(size=(rows,) + normalized).astype(np.float32)
    flat = raw.reshape((rows, width))
    flat[0] = 1e6 + (np.arange(width)%7-3)*.125
    flat[1] = np.where(np.arange(width)%2, 3e38, -3e38)
    flat[2, 3] = np.nan
    flat[3, 4] = -np.inf
    flat[4] = 2
    flat[5] = np.where(np.arange(width)%2, -0., 0.)
    flat[6] = np.where(np.arange(width)%3, 1e20, -1e20)
    weight = (rng.normal(size=normalized)*.25+1).astype(np.float32)
    bias = (rng.normal(size=normalized)*.25).astype(np.float32)
    return raw, weight, bias


def expected(raw, weight, bias, eps=1.e-5):
    dims = tuple(range(1, raw.ndim))
    wide=raw.astype(np.float64)
    with np.errstate(invalid='ignore'):
        d=wide-wide.mean(dims,keepdims=True)
        y=d/np.sqrt((d*d).mean(dims,keepdims=True)+eps)
    if weight is not None:
        y *= weight.astype(np.float64)
    if bias is not None:
        y += bias.astype(np.float64)
    return y


@pytest.mark.parametrize('rows,normalized,layout', [
    (4096,(33,),'dense'),
    (65537,(64,),'dense'),
    (4097,(65,),'transpose'),
    (16385,(128,),'offset'),
    (4097,(127,),'dense'),
    (4097,(7,9),'dense'),
    (4095,(64,),'dense'),
    (4097,(129,),'dense'),
])
@torch.no_grad()
def test_many_narrow_rows_values_module_and_function(rows, normalized, layout):
    raw, weight, bias = fixture(rows, normalized)
    with forbid_backend_fallbacks(), jt.flag_scope(auto_graph_replay=0):
        if layout=='transpose':
            base = torch.tensor(raw.T.copy(), device='cuda')
            x = base.T
        elif layout=='offset':
            base=torch.tensor(np.concatenate([raw[:1],raw],axis=0),device='cuda')
            x=base[1:]
        else:
            x=torch.tensor(raw,device='cuda')
        w=torch.tensor(weight,device='cuda')
        b=torch.tensor(bias,device='cuda')
        layer=torch.nn.LayerNorm(normalized).to('cuda').eval()
        layer.weight.copy_(w)
        layer.bias.copy_(b)
        for actual in (layer(x), torch.nn.functional.layer_norm(x,normalized,w,b)):
            assert_torch_rocm_tensor(actual)
            assert actual.dtype==torch.float32 and tuple(actual.shape)==raw.shape
            np.testing.assert_allclose(actual.float().cpu().numpy(),expected(raw,weight,bias),rtol=3.e-5,atol=4.e-6,equal_nan=True)
        np.testing.assert_array_equal(x.cpu().numpy(),raw)
        np.testing.assert_array_equal(layer.weight.cpu().numpy(),weight)
        np.testing.assert_array_equal(layer.bias.cpu().numpy(),bias)


@pytest.mark.parametrize('affine', [(None,None),('weight',None),(None,'bias')])
@torch.no_grad()
def test_short_rows_optional_affine(affine):
    raw, weight, bias=fixture(4097,(64,))
    w=torch.tensor(weight,device='cuda') if affine[0] else None
    b=torch.tensor(bias,device='cuda') if affine[1] else None
    with forbid_backend_fallbacks():
        got=torch.nn.functional.layer_norm(torch.tensor(raw,device='cuda'),(64,),w,b)
        assert_torch_rocm_tensor(got)
        np.testing.assert_allclose(got.cpu().numpy(),expected(raw,weight if w is not None else None,bias if b is not None else None),rtol=3.e-5,atol=4.e-6,equal_nan=True)


def test_short_row_replay_reads_dynamic_inputs_and_affine():
    rng=np.random.default_rng(8128)
    rows,width=4097,64
    shape=(rows,width)
    with torch.no_grad(), forbid_backend_fallbacks(), jt.flag_scope(auto_graph_replay=0):
        w=torch.ones(width,device='cuda')
        b=torch.zeros(width,device='cuda')
        fn=jt.capture_step(lambda x: torch.nn.functional.layer_norm(x,(width,),w,b))
        try:
            for index in range(7):
                raw=rng.normal(size=shape).astype(np.float32)
                x=torch.tensor(raw,device='cuda')
                scale=np.full((width,),1.25 if index>=5 else 1.,np.float32)
                shift=np.full((width,),-.125 if index>=5 else 0.,np.float32)
                if index==5:
                    assert fn.refused is None and fn.stats['replayed']>0
                    w.copy_(torch.tensor(scale,device='cuda'))
                    b.copy_(torch.tensor(shift,device='cuda'))
                y=fn(x)
                assert_torch_rocm_tensor(y)
                np.testing.assert_allclose(y.cpu().numpy(),expected(raw,scale,shift),rtol=3.e-5,atol=4.e-6)
            assert fn.refused is None and fn.stats['replayed']>0
        finally:
            fn.invalidate()


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('frozen', [False, True])
def test_rocm_single_round_rms_training_vjp(dtype, frozen):
    rng = np.random.default_rng(1733)
    raw = rng.normal(size=(65, 129)).astype('float32')
    weight = rng.normal(size=65).astype('float32')
    seed = rng.normal(size=(129, 65)).astype('float32')
    op = 'nn.rms_norm.single_round.training'
    with jt.runtime.scope(use_rocm=1, use_parallel_op_compiler=0), forbid_backend_fallbacks():
        def run(fused):
            x = torch.tensor(raw, device='cuda', dtype=dtype).transpose(0, 1).requires_grad_()
            w = torch.tensor(weight, device='cuda', dtype=dtype, requires_grad=not frozen)
            dy = torch.tensor(seed, device='cuda', dtype=dtype)
            assert (select_kernel(op, x, w, 1e-6) is not None) == fused
            y = torch.nn.functional.rms_norm(x, (65,), w, eps=1e-6)
            grads = torch.autograd.grad(y, (x,) if frozen else (x, w), dy)
            assert y.dtype == dtype and y.requires_grad and w.requires_grad == (not frozen)
            assert all(v.sync().location() == 'device' for v in (y, *grads))
            return [v.float().cpu().numpy() for v in (y, *grads)]

        provider = registered_kernel(op, 'rocm')
        calls = []
        def tracked(*args):
            calls.append(True)
            return provider(*args)
        with override_kernel(op, 'rocm', tracked):
            actual = run(True)
        assert calls == [True]
        with override_kernel(op, 'rocm', None):
            expected = run(False)
        tol = {torch.float32: 4e-5, torch.float16: .002, torch.bfloat16: .012}[dtype]
        for a, e in zip(actual, expected):
            np.testing.assert_allclose(a, e, rtol=tol, atol=tol)


@pytest.mark.parametrize('mixed', [False, True])
@pytest.mark.parametrize('one_plus', [False, True])
def test_rocm_modulated_layer_norm_broadcast_and_pitched_views(mixed, one_plus):
    from jittor._runtime.dispatch import try_dispatch
    rng = np.random.default_rng(1734)
    with jt.runtime.scope(use_rocm=1, use_parallel_op_compiler=0), forbid_backend_fallbacks(), torch.no_grad():
        x = torch.tensor(rng.normal(size=(3, 5, 256)), device='cuda', dtype=torch.bfloat16)
        mods = torch.tensor(rng.normal(size=(3, 4, 256)), device='cuda',
                            dtype=torch.float32 if mixed else x.dtype)
        scale, shift = mods[:, 1:2], mods[:, 3:4]
        assert not scale._storage_is_contiguous()
        op = 'nn.layer_norm.modulated' + ('.mixed' if mixed else '')
        kwargs = {'output_dtype': 'bfloat16'} if mixed else {}
        assert select_kernel(op, x, scale, shift, 1e-5, one_plus=one_plus, **kwargs) is not None
        if mixed or not one_plus:
            y = try_dispatch(op, x, scale, shift, 1e-5, one_plus=one_plus, **kwargs)
        else:
            # Exercise the add/mul frontend matcher, not just the registry.
            provider = registered_kernel(op, 'rocm')
            calls = []
            def tracked(*args, **kw):
                calls.append(True)
                return provider(*args, **kw)
            with override_kernel(op, 'rocm', tracked):
                y = torch.nn.functional.layer_norm(x, (256,)) * (1 + scale if one_plus else scale) + shift
            assert calls == [True]
        wide = x.float()
        center = wide - wide.mean(-1, keepdim=True)
        norm = center * (center.square().mean(-1, keepdim=True) + 1e-5).rsqrt()
        if not mixed:
            norm = norm.bfloat16()
        ref = (norm * (1 + scale if one_plus else scale) + shift).bfloat16()
        assert y.sync().location() == 'device' and y.dtype == x.dtype and not y.requires_grad
        np.testing.assert_allclose(y.float().cpu().numpy(), ref.float().cpu().numpy(), rtol=.008, atol=.001)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
def test_rocm_group_norm_training_module_and_function(dtype):
    rng = np.random.default_rng(2893)
    shape = (2, 12, 9, 11)
    raw = rng.normal(size=shape).astype('float32')
    seed = torch.tensor(rng.normal(size=shape).astype('float32'), device='cuda', dtype=dtype)
    layer = torch.nn.GroupNorm(3, 12, device='cuda', dtype=dtype)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor(rng.normal(size=12).astype('float32'), device='cuda', dtype=dtype))
        layer.bias.copy_(torch.tensor(rng.normal(size=12).astype('float32'), device='cuda', dtype=dtype))

    def run(module):
        x = torch.tensor(raw, device='cuda', dtype=dtype, requires_grad=True)
        assert select_kernel('nn.group_norm.training', x, 3, layer.weight, layer.bias, layer.eps) is not None
        y = layer(x) if module else torch.nn.functional.group_norm(x, 3, layer.weight, layer.bias, layer.eps)
        grads = torch.autograd.grad(y, (x, layer.weight, layer.bias), seed)
        for v in (y, *grads):
            assert_torch_rocm_tensor(v)
        return [v.float().detach().cpu().numpy() for v in (y, *grads)]

    actual = run(True)
    functional = run(False)
    for a, e in zip(actual, functional):
        np.testing.assert_array_equal(a, e)
    x = torch.tensor(raw, device='cuda', dtype=dtype).float().cpu().numpy().astype('float64')
    d = seed.float().cpu().numpy().astype('float64')
    w, b = [v.detach().float().cpu().numpy().reshape(1, -1, 1, 1) for v in (layer.weight, layer.bias)]
    z = x.reshape(2, 3, -1)
    z = z - z.mean(-1, keepdims=True)
    r = 1 / np.sqrt((z*z).mean(-1, keepdims=True) + layer.eps)
    h = (z*r).reshape(shape)
    g, hg = (d*w).reshape(2, 3, -1), h.reshape(2, 3, -1)
    dx = (r * (g - g.mean(-1, keepdims=True) - hg*(g*hg).mean(-1, keepdims=True))).reshape(shape)
    tol = {torch.float32: 5e-5, torch.float16: .003, torch.bfloat16: .02}[dtype]
    for a, e in zip(actual, (h*w+b, dx, (d*h).sum((0,2,3)), d.sum((0,2,3)))):
        np.testing.assert_allclose(a, e, rtol=tol, atol=tol)
