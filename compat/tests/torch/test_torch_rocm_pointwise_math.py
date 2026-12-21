"""Torch-compat ROCm GELU, hard activations, where, clamp, reductions, scan, norms, cdist, linalg, and FFT tests."""

import pytest
import jittor as jt

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


# ========================================================================
# test_torch_rocm_gelu.py
# ========================================================================

import math
import numpy as np
import pytest
import torch
import jittor as jt
from _helpers.rocm import native_rocm
from jittor._runtime.dispatch import select_kernel, override_kernel



@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
def test_rocm_gelu_narrow_public_values(dtype):
    approximate='tanh'
    rng = np.random.default_rng(712)
    raw = rng.normal(size=(3,341)).astype('float32')*4
    raw[0,:6] = [float('nan'),float('inf'),float('-inf'),1000,-1000,0]
    with torch.no_grad():
        x=torch.tensor(raw,dtype=dtype,device='cuda')
        v=x.float().cpu().numpy()
        with np.errstate(over='ignore',invalid='ignore'):
            cdf=np.tanh(np.float32(.7978845608028654)*(v+np.float32(.044715)*v*v*v))
            ref=np.float32(.5)*v*(np.float32(1)+cdf)
        provider=select_kernel('nn.gelu.inference',x,approximate=approximate)
        assert provider is not None
        calls=[]
        def tracked(*args,**kwargs):
            calls.append(True);return provider(*args,**kwargs)
        with override_kernel('nn.gelu.inference','rocm',tracked):
            y=torch.nn.functional.gelu(x,approximate=approximate)
        y.sync();assert y.location()=='device' and y.dtype==dtype and not y.requires_grad
        assert calls==[True]
        np.testing.assert_allclose(y.float().cpu().numpy(),ref,rtol=.005 if dtype==torch.bfloat16 else .001,atol=2e-6,equal_nan=True)


@pytest.mark.parametrize('name,op,dtype', [
    ('gelu', 'nn.gelu.inference', torch.bfloat16),
    ('layer_norm', 'nn.layer_norm.inference', torch.float32),
    ('softmax', 'nn.softmax', torch.bfloat16),
])
def test_rocm_functional_eager_registry_and_code_guards(name, op, dtype, monkeypatch):
    import sys
    from jittor.backends.rocm.kernels import gelu, normalization, fused_softmax_rocm

    f = getattr(torch.nn.functional, name)
    provider = {'gelu': gelu.gelu, 'layer_norm': normalization.layer_norm,
                'softmax': fused_softmax_rocm.softmax}[name]
    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0, backend_fallback='error'):
        x = torch.randn(8, 128, device='cuda', dtype=dtype).sync(True)
        w = torch.ones(128, device='cuda', dtype=dtype).sync(True)
        b = torch.zeros(128, device='cuda', dtype=dtype).sync(True)
        kwargs = {'gelu': {'approximate': 'tanh'},
                  'layer_norm': {'normalized_shape': (128,), 'weight': w, 'bias': b},
                  'softmax': {'dim': -1}}[name]
        # Detect the provider hop without replacing it (which itself must
        # disable the shortcut). Warm the native launcher before profiling.
        f(x, **kwargs).sync()
        calls = []
        def profile(frame, event, arg):
            if event == 'call' and frame.f_code is provider.__code__:
                calls.append(True)
        previous = sys.getprofile()
        try:
            sys.setprofile(profile)
            actual = f(x, **kwargs)
            assert actual.is_finished
            assert not calls
            sentinel = torch.zeros_like(x)
            with override_kernel(op, 'rocm', lambda *a, **kw: sentinel):
                assert f(x, **kwargs) is sentinel
            with override_kernel(op, '*', lambda *a, **kw: sentinel, priority=1000):
                assert f(x, **kwargs) is sentinel
            if name == 'gelu':
                with override_kernel('nn.gelu.training', 'rocm', lambda *a, **kw: sentinel):
                    assert f(x, **kwargs) is sentinel
            restored = f(x, **kwargs)
            assert restored.is_finished and not calls
            with monkeypatch.context() as patch:
                patch.setattr(jt, 'code', lambda *a, **kw: jt._native_code(*a, **kw))
                fallback = f(x, **kwargs)
                assert calls == [True]
            with jt.flag_scope(keep_graph=1):
                f(x, **kwargs).sync()
                assert calls == [True, True]
            from jittor._runtime import step_capture
            with monkeypatch.context() as patch:
                patch.setattr(step_capture, 'tracing', lambda: True)
                f(x, **kwargs).sync()
                assert calls == [True, True, True]
            module, attribute = {'gelu': (gelu, 'gelu'),
                                 'layer_norm': (normalization, 'layer_norm'),
                                 'softmax': (fused_softmax_rocm, 'softmax')}[name]
            with monkeypatch.context() as patch:
                patch.setattr(module, attribute, lambda *a, **kw: sentinel)
                assert f(x, **kwargs) is sentinel
            if name == 'layer_norm':
                f(x, **kwargs, elementwise_affine=False).sync()
                assert calls == [True, True, True, True]
        finally:
            sys.setprofile(previous)
        for result in (restored, fallback):
            assert result.sync().location() == 'device' and result.dtype == dtype
            np.testing.assert_allclose(result.float().cpu().numpy(),
                                       actual.float().cpu().numpy(), rtol=.01, atol=.002)


def test_rocm_gelu_cached_source_hooks_and_replay():
    raw = np.linspace(-2, 2, 35, dtype=np.float32).reshape(5, 7)
    module = torch.nn.GELU(approximate='tanh').cuda()
    with torch.no_grad():
        x = torch.tensor(raw, dtype=torch.bfloat16, device='cuda')
        calls = []
        hook = module.register_forward_hook(lambda m, args, out: calls.append(out))
        try:
            result = module(x)
            assert calls == [result]
        finally:
            hook.remove()
        result.sync()
        from jittor.backends.rocm.kernels.gelu import _inference_kernel
        with jt.flag_scope(keep_graph=1):
            graph_out = module(x)
            graph_out.sync()
            before = _inference_kernel.cache_info()
            module(x).sync()
            after = _inference_kernel.cache_info()
        assert after.hits > before.hits and after.misses == before.misses
        np.testing.assert_array_equal(result.float().cpu().numpy(), graph_out.float().cpu().numpy())
        step = torch.compile(lambda t: torch.nn.functional.gelu(t, approximate='tanh'),
                             mode='reduce-overhead')
        saved = []
        try:
            for i in range(5):
                value = torch.tensor(raw + i / 2, dtype=torch.bfloat16, device='cuda')
                expected = module(value)
                actual = step(value)
                actual.sync()
                assert actual.location() == 'device' and not actual.requires_grad
                saved.append((actual, expected.float().cpu().numpy()))
            assert step.stats['replayed'] > 0
            for actual, expected in saved:
                np.testing.assert_array_equal(actual.float().cpu().numpy(), expected)
        finally:
            step.invalidate()


def test_rocm_gelu_preserves_unsupported_and_training_paths():
    from jittor.backends.rocm.kernels.gelu import supported
    x=torch.ones((3,5),dtype=torch.bfloat16,device='cuda')
    assert not supported(x.T,'tanh')
    assert not supported(x.float(),'tanh')
    with jt.flag_scope(amp_reg=18):assert not supported(x,'tanh')
    x.requires_grad_(True)
    assert not supported(x,'tanh')
    y=torch.nn.functional.gelu(x,approximate='none')
    y.sum().backward()
    x.grad.sync();assert x.grad.location()=='device'
    expected=.5*(1+math.erf(1/math.sqrt(2)))+math.exp(-.5)/math.sqrt(2*math.pi)
    np.testing.assert_allclose(x.grad.float().cpu().numpy(),expected,rtol=.02,atol=.01)

@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('tail', [0, 1, 7])
def test_rocm_gelu_vector_matches_unaligned_scalar_with_tail(dtype, tail):
    # A single-element slice changes the effective address while retaining
    # the contiguous layout. Tail lanes can need a separate final block.
    rng = np.random.default_rng(18)
    raw = rng.normal(size=(1 << 20) + tail).astype(np.float32)
    raw[:8] = [np.nan, np.inf, -np.inf, -0.0, 0.0, -80.0, 80.0, -1e-8]
    padded = np.concatenate((np.zeros(1, dtype=np.float32), raw))
    with jt.flag_scope(auto_graph_replay=0, backend_fallback='error'), torch.no_grad():
        aligned = torch.tensor(raw, device='cuda', dtype=dtype)
        storage = torch.tensor(padded, device='cuda', dtype=dtype)
        unaligned = storage[1:]
        assert aligned.data_ptr() % 16 == 0
        assert unaligned.data_ptr() % 16 == 2
        assert unaligned._storage_is_contiguous()
        expected = torch.nn.functional.gelu(unaligned, approximate='tanh')
        actual = torch.nn.functional.gelu(aligned, approximate='tanh')
        assert expected.sync().location() == actual.sync().location() == 'device'
        assert actual.shape == aligned.shape and actual.dtype == dtype
        np.testing.assert_array_equal(actual.float().cpu().numpy().view(np.uint32),
                                      expected.float().cpu().numpy().view(np.uint32))


@pytest.mark.parametrize('device,ambient', [('cpu', 'cuda'), ('cuda', 'cpu')])
@pytest.mark.parametrize('dtype', [torch.float16, torch.float32])
def test_scalar_binary_follows_operand_device(device, ambient, dtype):
    from jittor.compat.torch.frontend import tensor_frontend
    x = torch.tensor([2., 4.], device=device, dtype=dtype)
    # An ambient device may differ from the explicit operand placement,
    # e.g. when a GPU module constructs CPU positional indices.
    with tensor_frontend(type(x), device=ambient), torch.no_grad():
        results = [(1. / x, [0.5, 0.25]), (x / 2., [1., 2.]),
                   (2. ** x, [4., 16.]), (x ** 2., [4., 16.]),
                   (x / np.array([2., 4.], dtype=np.float32), [1., 1.])]
        if dtype == torch.float32:
            results.append((x / 2j, [-1j, -2j]))
    for out, expected in results:
        assert out.device == x.device
        assert out.sync().location() == ('cpu' if device == 'cpu' else 'device')
        np.testing.assert_array_equal(out.cpu().numpy(), expected)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32])
def test_rocm_eager_binary_views_and_mutation(dtype):
    with jt.flag_scope(auto_graph_replay=0, backend_fallback='error'), torch.no_grad():
        raw = np.arange(24, dtype=np.float32).reshape(4, 6) - 10
        x = torch.tensor(raw, device='cuda', dtype=dtype)
        y = torch.tensor([2., 3., 4., 5.], device='cuda', dtype=dtype)
        view = x.transpose(0, 1)
        products = (view + y, view - y, view * y, y - view)
        view.add_(1)
        for actual, expected in zip(products, (raw.T + [2, 3, 4, 5],
                raw.T - [2, 3, 4, 5], raw.T * [2, 3, 4, 5], [2, 3, 4, 5] - raw.T)):
            assert actual.dtype == dtype and not actual.requires_grad
            assert actual.sync().location() == 'device'
            np.testing.assert_array_equal(actual.float().cpu().numpy(), expected)
        np.testing.assert_array_equal(x.float().cpu().numpy(), raw + 1)


def test_rocm_eager_binary_respects_grad_and_operator_patch(monkeypatch):
    a = torch.tensor([2., 4.], device='cuda', requires_grad=True)
    b = torch.tensor([3., 5.], device='cuda', requires_grad=True)
    (a * b + a).sum().backward()
    np.testing.assert_array_equal(a.grad.cpu().numpy(), [4., 6.])
    np.testing.assert_array_equal(b.grad.cpu().numpy(), [2., 4.])
    with torch.no_grad():
        original = torch.Tensor.__add__
        calls = []
        def add(self, other):
            calls.append(True)
            return original(self, other)
        monkeypatch.setattr(torch.Tensor, '__add__', add)
        out = a + b
        assert calls == [True]
        np.testing.assert_array_equal(out.cpu().numpy(), [5., 9.])


def test_rocm_eager_binary_subclass_and_module_hooks():
    class CustomTensor(torch.Tensor):
        def __add__(self, other):
            return other * 2

    class CustomLinear(torch.nn.Linear):
        def forward(self, x):
            return x + x

    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0, backend_fallback='error'):
        a = torch.tensor([[2., 4.]], device='cuda')
        b = torch.tensor([[3., 5.]], device='cuda')
        sub = torch.Tensor._make_subclass(CustomTensor, a, False)
        np.testing.assert_array_equal((sub + b).cpu().numpy(), [[6., 10.]])
        module = torch.nn.Linear(2, 2, bias=False, device='cuda')
        module.weight.copy_(torch.tensor([[1., 0.], [0., 1.]], device='cuda'))
        np.testing.assert_array_equal(module(a).cpu().numpy(), [[2., 4.]])
        hook = module.register_forward_hook(lambda mod, args, out: out + b)
        try:
            out = module(a)
            assert out.sync().location() == 'device'
            np.testing.assert_array_equal(out.cpu().numpy(), [[5., 9.]])
        finally:
            hook.remove()
        module.forward = lambda x: x * b
        np.testing.assert_array_equal(module(a).cpu().numpy(), [[6., 20.]])
        custom = CustomLinear(2, 2, device='cuda')
        np.testing.assert_array_equal(custom(a).cpu().numpy(), [[4., 8.]])


# ========================================================================
# test_torch_rocm_hard_activation.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
import torch
from _helpers.rocm import native_rocm
from jittor._runtime.dispatch import registered_kernel, override_kernel



@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16,torch.float32])
@pytest.mark.parametrize('name,clsname',[('hardswish','Hardswish'),('hardsigmoid','Hardsigmoid')])
def test_hard_activation_module_and_function_default(dtype,name,clsname):
    raw=np.array([-65504.,-4.,-2.,-1.,0.,1.,2.,4.,65504.], 'float32')
    # Count eager provider calls independently of graph capture/replay.
    with jt.flag_scope(auto_graph_replay=0), torch.no_grad():
        x=torch.tensor(raw,device='cuda',dtype=dtype)
        m=getattr(torch.nn,clsname)()
        provider=registered_kernel('nn.'+name,'rocm'); assert provider is not None
        expected_input=x.float().cpu().numpy();c=np.clip(expected_input+3,0,6)
        expected=(torch.tensor((expected_input*c if name=='hardswish' else c)*np.float32(1/6),device='cuda',dtype=dtype).float().cpu().numpy())
        for f in (lambda:m(x),lambda:getattr(torch.nn.functional,name)(x)):
            y=f();y.sync();assert y.location()=='device' and y.dtype==dtype and not y.requires_grad
            np.testing.assert_allclose(y.float().cpu().numpy(),expected,atol=0,rtol=1e-6)
        calls=[]
        def trace(*args,**kwargs):
            calls.append(True);return provider(*args,**kwargs)
        with override_kernel('nn.'+name,'rocm',trace):
            m(x).sync();getattr(torch.nn.functional,name)(x).sync()
        assert len(calls)==2


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16,torch.float32])
def test_silu_default_inference_and_explicit_provider_override(dtype):
    with jt.flag_scope(auto_graph_replay=0),torch.no_grad():
        x=torch.tensor([-3.,-1.,0.,1.,3.],device='cuda',dtype=dtype)
        provider=registered_kernel('nn.silu.inference','rocm');assert provider is not None
        wanted=(x.float()/(1+x.float().neg().exp())).to(dtype=dtype).float().cpu().numpy()
        layer=torch.nn.SiLU(); calls=[]
        def trace(*a,**kw):
            calls.append(True);return provider(*a,**kw)
        with override_kernel('nn.silu.inference','rocm',trace):
            for out in (layer(x),torch.nn.functional.silu(x)):
                out.sync();assert out.location()=='device' and out.dtype==dtype
                np.testing.assert_allclose(out.float().cpu().numpy(),wanted,atol=1e-6,rtol=1e-6)
        assert len(calls)==2
        # The existing custom SiLU dispatch contract takes precedence over
        # the new ordinary inference provider.
        with override_kernel('nn.silu','rocm',lambda a,inplace=False:a+2):
            np.testing.assert_array_equal(layer(x).float().cpu().numpy(),(x+2).float().cpu().numpy())


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16,torch.float32])
def test_silu_dense_gate_keeps_rounded_intermediate(dtype, monkeypatch):
    from jittor.backends.rocm.kernels import hard_activation as owner
    from _helpers.rocm import assert_torch_rocm_tensor
    # An odd tail also exercises the ordinary fuser's scalar remainder.
    shape=(1025,2049)
    rng=np.random.default_rng(4191)
    gate=rng.normal(0,1.8,shape).astype(np.float32)
    value=rng.normal(0,1.8,shape).astype(np.float32)
    gate.flat[:11]=[-100.,-10.,-1.,-0.,0.,1.,10.,100.,np.nan,np.inf,-np.inf]
    value.flat[:11]=[1.,-1.,0.,1.,-1.,0.,2.,2.,1.,0.,1.]
    with jt.flag_scope(auto_graph_replay=0),torch.no_grad():
        x=torch.tensor(gate,device='cuda',dtype=dtype)
        y=torch.tensor(value,device='cuda',dtype=dtype)
        original=owner.hard_activation
        expected=(original(x,'silu')*y).float().cpu().numpy().copy()
        expected_activation=original(x,'silu').float().cpu().numpy().copy()
        calls=[]
        def tracked(*args,**kwargs):
            calls.append(True)
            return original(*args,**kwargs)
        monkeypatch.setattr(owner,'hard_activation',tracked)
        standalone=torch.nn.functional.silu(x)
        assert_torch_rocm_tensor(standalone)
        np.testing.assert_array_equal(standalone.float().cpu().numpy(),expected_activation)
        result=torch.nn.functional.silu(x)*y
        assert_torch_rocm_tensor(result)
        observed=result.float().cpu().numpy()
        np.testing.assert_array_equal(observed,expected)
        zeros=(observed==0)&(expected==0)
        np.testing.assert_array_equal(np.signbit(observed[zeros]),np.signbit(expected[zeros]))
        assert not calls and result.dtype==dtype and not result.requires_grad
        assert standalone.stride()==x.stride()
        # Keep the first output lazy while writing its input. The existing
        # dependency/version machinery must expose the same pre-write values.
        pending=torch.nn.functional.silu(x)*y
        x.add_(1)
        np.testing.assert_array_equal(pending.float().cpu().numpy(),expected)


@pytest.mark.parametrize('layout',['small','transpose','offset'])
def test_silu_declines_small_or_noncanonical_layout(layout,monkeypatch):
    from jittor.backends.rocm.kernels import hard_activation as owner
    from _helpers.rocm import assert_torch_rocm_tensor
    with jt.flag_scope(auto_graph_replay=0),torch.no_grad():
        shape=(5,13) if layout=='small' else (1026,2049)
        x=torch.full(shape,.75,device='cuda',dtype=torch.bfloat16)
        if layout=='transpose':
            x=x.T
            assert not x._storage_is_contiguous()
        elif layout=='offset':
            x=x[1:]
            assert x._storage_offset() and x._storage_is_contiguous()
        original=owner.hard_activation
        reference=original(x,'silu')
        expected=reference.float().cpu().numpy().copy()
        calls=[]
        def tracked(*args,**kwargs):
            calls.append(True)
            return original(*args,**kwargs)
        monkeypatch.setattr(owner,'hard_activation',tracked)
        actual=torch.nn.functional.silu(x)
        assert_torch_rocm_tensor(actual)
        assert calls==[True] and actual.stride()==reference.stride()
        np.testing.assert_array_equal(actual.float().cpu().numpy(),expected)


# ========================================================================
# test_torch_rocm_where.py
# ========================================================================

import numpy as np
import pytest
import torch
import jittor as jt
from _helpers.rocm import native_rocm, assert_torch_rocm_tensor



@pytest.mark.parametrize('dtype', ['bool', 'int32', 'int64', 'float16', 'bfloat16', 'float32'])
@pytest.mark.parametrize('shape', [(512,), (3, 257)])
def test_where_nonzero_coordinate_contract(dtype, shape):
    values = np.arange(np.prod(shape), dtype=np.int32).reshape(shape) % 7
    mask = torch.tensor(values, dtype=getattr(torch, dtype), device='cuda')
    expected = np.where(values != 0)
    coords = torch.where(mask)
    for value, reference in zip(coords, expected):
        assert value.dtype == torch.int64
        assert_torch_rocm_tensor(value)
        np.testing.assert_array_equal(value.cpu().numpy(), reference)
    matrix = torch.nonzero(mask)
    assert matrix.dtype == torch.int64
    assert_torch_rocm_tensor(matrix)
    np.testing.assert_array_equal(matrix.cpu().numpy(), np.stack(expected, axis=-1))


@pytest.mark.parametrize('length,experts', [(512,8), (1536,64)])
def test_moe_histogram_and_offsets(length, experts):
    raw = np.arange(length, dtype=np.int32) % experts
    raw[::3] = -1
    raw[1::5] = experts - 1
    raw[2::11] = experts
    ids = torch.tensor(raw, device='cuda', dtype=torch.int32)
    hist = torch.histc(ids, bins=experts, min=0, max=experts-1)
    assert hist.dtype == ids.dtype
    offsets = torch.cumsum(hist, dim=0, dtype=torch.int32)
    reference = np.bincount(raw[(raw >= 0)&(raw < experts)], minlength=experts).cumsum()
    assert_torch_rocm_tensor(offsets)
    np.testing.assert_array_equal(offsets.cpu().numpy(), reference)


@pytest.mark.parametrize('dtype', ['int8', 'int32', 'int64', 'float32'])
def test_histc_dtype_and_input_placement(dtype):
    raw = np.array([-1,0,1,2,3,3,4], dtype=np.int32)
    x = torch.tensor(raw, dtype=getattr(torch,dtype), device='cuda')
    y = torch.histc(x, bins=4, min=0, max=3)
    assert y.dtype == x.dtype
    assert_torch_rocm_tensor(y)
    np.testing.assert_array_equal(y.cpu().numpy(), [1,1,1,2])


@pytest.mark.parametrize('present', [True, False])
def test_large_mask_stable_and_empty_results(present):
    raw = np.full((65537, 17), present, dtype=bool)
    if present:
        raw[1::19, 1::5] = False
    x = torch.tensor(raw, device='cuda')
    got = torch.nonzero(x)
    assert_torch_rocm_tensor(got)
    np.testing.assert_array_equal(got.cpu().numpy(), np.argwhere(raw))


# ========================================================================
# test_torch_rocm_scalar_clamp.py
# ========================================================================

from contextlib import contextmanager
from unittest import mock

import jittor as jt
import numpy as np
import pytest
import torch
from _helpers.rocm import assert_torch_rocm_tensor
from jittor._runtime import dispatch


@pytest.fixture(autouse=True)
def rocm_scope():
    if not jt.compiler.has_rocm or not torch.cuda.is_available():
        pytest.skip('requires a real ROCm device')
    with jt.flag_scope(use_cuda=1, auto_graph_replay=0, backend_fallback='error', amp_reg=0):
        yield


@contextmanager
def python_clamp():
    owner = dispatch.try_dispatch
    saved = owner._native_clamp
    owner._native_clamp = None
    try:
        yield
    finally:
        owner._native_clamp = saved


def equal(actual, expected):
    assert_torch_rocm_tensor(actual)
    a = actual.detach().float().cpu().numpy()
    b = expected.detach().float().cpu().numpy()
    np.testing.assert_array_equal(a, b)
    zeros = b == 0
    np.testing.assert_array_equal(np.signbit(a[zeros]), np.signbit(b[zeros]))
    assert actual.dtype == expected.dtype


@pytest.mark.parametrize('bounds', [(-2, 3), (-.25, 1.5), (None, 3), (-1.5, None),
                                    (2., -1.), (float('nan'), 3.), (-1., float('nan')),
                                    (float('-inf'), float('inf')), (-0., 0.)])
def test_scalar_values_and_ieee_semantics(bounds):
    values = np.array([np.nan, np.inf, -np.inf, -3.5, -1., -.25, -0., 0., 1.5,
                       3., 3.5, 0.25], dtype=np.float32).reshape(3, 4)
    with torch.no_grad():
        x = torch.tensor(values, device='cuda').transpose(0, 1)
        direct = jt.core._fast_clamp(x, *bounds)
        assert direct is not NotImplemented
        with python_clamp():
            expected = torch.clamp(x, *bounds)
        actual = torch.clamp(x, *bounds)
        equal(direct, expected)
        equal(actual, expected)
        assert actual.dtype == torch.float32


@pytest.mark.parametrize('bounds', [(-.5, .5), (None, .75), (-.25, None), (.5, -.5)])
def test_vjp_higher_order_and_strided_storage(bounds):
    raw = np.linspace(-1., 1., 64, dtype=np.float32).reshape(4, 16)
    def work():
        root = torch.tensor(raw, device='cuda', requires_grad=True)
        x = root[:, 1::2]
        y = torch.clamp(x, *bounds)
        grad, = torch.autograd.grad((y * y).sum(), root, create_graph=True)
        higher, = torch.autograd.grad(grad.sum(), root)
        return (y, grad, higher)
    with torch.enable_grad():
        with python_clamp():
            expected = work()
        for a, b in zip(work(), expected):
            equal(a, b)


def test_alias_snapshot_and_mutable_input_replays():
    with torch.no_grad():
        raw = np.arange(42, dtype=np.float32).reshape(6, 7) - 21.
        root = torch.tensor(raw, device='cuda')
        x = root[:, 1::2]
        old = x.detach().clone()
        out = x.clamp(-5., 5.)
        root.add_(30.)
        with python_clamp():
            expected = old.clamp(-5., 5.)
        equal(out, expected)
        step = torch.compile(lambda t: t.clamp(-4., 3.), mode='reduce-overhead')
        saved = []
        try:
            for i in range(6):
                value = torch.tensor(raw + i, device='cuda')
                result = step(value)
                assert_torch_rocm_tensor(result)
                want = np.clip(raw + i, -4., 3.)
                np.testing.assert_array_equal(result.cpu().numpy(), want)
                saved.append((result, want))
            assert step.stats['replayed'] > 0
            for item, want in saved:
                np.testing.assert_array_equal(item.cpu().numpy(), want)
        finally:
            step.invalidate()


def test_declines_other_semantic_owners():
    x = torch.tensor([-1., 0., 2.], device='cuda')
    assert jt.core._fast_clamp(x, 0, 1) is not NotImplemented
    for other in (x.half(), x.bfloat16(), x.int(), x.cpu(), torch.nn.Parameter(x),
                  torch.tensor(1., device='cuda'), torch.empty((0,), device='cuda')):
        assert jt.core._fast_clamp(other, 0, 1) is NotImplemented, (type(other), other.shape, other.dtype, other.device)
    for bounds in ((x, 1), (0, x), (True, 1), (0, 2 ** 40), (None, None)):
        assert jt.core._fast_clamp(x, *bounds) is NotImplemented
    with mock.patch.object(torch.Tensor, '__ge__', lambda value, other: torch.zeros_like(value, dtype=torch.bool)):
        assert jt.core._fast_clamp(x, 0, 1) is NotImplemented
        np.testing.assert_array_equal(x.clamp(0, 1).cpu().numpy(), [0., 0., 0.])
    with dispatch.override_kernel('misc.classify', 'rocm', lambda value, *args: torch.zeros_like(value, dtype=torch.bool)):
        assert jt.core._fast_clamp(x, 0, 1) is NotImplemented
    with mock.patch.object(jt, 'isnan', lambda value: torch.zeros_like(value, dtype=torch.bool)):
        assert jt.core._fast_clamp(x, 0, 1) is NotImplemented
    with dispatch.override_kernel('clamp', 'rocm', lambda value, *args: value + 8):
        np.testing.assert_array_equal(x.clamp(0, 1).cpu().numpy(), [7., 8., 10.])
    with jt.flag_scope(amp_reg=jt.amp_flags.prefer16):
        assert jt.core._fast_clamp(x, 0, 1) is NotImplemented
    assert jt.core._fast_clamp(x, 0, 1) is not NotImplemented


# ========================================================================
# test_torch_rocm_dense_reduction.py
# ========================================================================

from unittest import mock
import numpy as np
import pytest
import jittor as jt
import torch
from _helpers.rocm import assert_torch_rocm_tensor, native_rocm
from jittor.backends.rocm.kernels import reduction



def test_torch_dense_reductions_use_shared_provider_and_aliases():
    raw=np.random.default_rng(411).normal(size=(8,1024,1024)).astype('float32')
    with torch.no_grad():
        x=torch.tensor(raw,device='cuda');x.sync()
        with mock.patch.object(reduction,'axis_reduce',wraps=reduction.axis_reduce) as route:
            y=x.sum(dim=-1)
            z=torch.mean(x,dim=1,keepdim=True)
            t=torch.sum(x,dim=(0,1),keepdim=True)
            s=x.mean()
            assert route.call_count==4
        for output in (y,z,t,s):
            assert_torch_rocm_tensor(output)
            assert output.dtype==torch.float32 and not output.requires_grad
        wide=raw.astype('float64')
        np.testing.assert_allclose(y.cpu().numpy(),wide.sum(-1),rtol=2e-5,atol=8e-3)
        np.testing.assert_allclose(z.cpu().numpy(),wide.mean(1,keepdims=True),rtol=2e-5,atol=2e-7)
        np.testing.assert_allclose(t.cpu().numpy(),wide.sum((0,1),keepdims=True),rtol=2e-5,atol=8e-3)
        np.testing.assert_allclose(s.cpu().numpy(),wide.mean(),rtol=2e-5,atol=2e-7)


def test_torch_dense_axis_mean_backward():
    x=torch.ones((4,1024,1024),device='cuda',requires_grad=True);x.sync()
    with mock.patch.object(reduction,'axis_reduce',wraps=reduction.axis_reduce) as route:
        y=x.mean(dim=1)
        assert route.call_count==1
    y.backward(torch.full(y.shape,3.,device='cuda'))
    assert x.grad is not None
    assert_torch_rocm_tensor(x.grad)
    np.testing.assert_allclose(x.grad.cpu().numpy(),3.0/1024,rtol=2e-6,atol=1e-7)


def test_torch_reduce_replay_live_inputs_and_output_snapshots():
    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0):
        def run(x):return x.sum(-1)+x.mean(1)
        compiled=torch.compile(run,mode='reduce-overhead')
        pool=[torch.full((4,1024,1024),float(i),device='cuda') for i in (1,2,3)]
        for x in pool:x.sync()
        saved=[]
        for i in range(7):
            y=compiled(pool[i%3])
            assert_torch_rocm_tensor(y)
            expected=(i%3+1)*1025.0
            np.testing.assert_allclose(y.cpu().numpy(),expected,rtol=1e-6)
            saved.append((y,expected))
        pool[0].add_(1.)
        y=compiled(pool[0]); assert_torch_rocm_tensor(y)
        np.testing.assert_allclose(y.cpu().numpy(),2050.,rtol=1e-6)
        for old,expected in saved:np.testing.assert_allclose(old.cpu().numpy(),expected,rtol=1e-6)
        assert compiled.stats['replayed']>0


# ========================================================================
# test_torch_rocm_prefix_scan.py
# ========================================================================

import numpy as np
import pytest
import torch
import jittor as jt
from _helpers.rocm import native_rocm, assert_torch_rocm_tensor



@pytest.mark.parametrize('dtype',[torch.int8,torch.int16,torch.int32,torch.int64,torch.uint8,torch.bool])
def test_cumprod_integer_promotion_exact(dtype):
    raw=np.array([[19,17,13,11,7,5,3,1],[0,5,6,7,8,9,10,11]],dtype='int64')
    if dtype==torch.bool:raw=raw.astype(bool)
    with torch.no_grad():
        x=torch.tensor(raw,device='cuda',dtype=dtype)
        y=torch.cumprod(x,dim=1);assert_torch_rocm_tensor(y)
        assert y.dtype==torch.int64
        np.testing.assert_array_equal(y.cpu().numpy(),np.cumprod(raw.astype('int64'),axis=1))
        out=torch.empty(x.shape,device='cuda',dtype=torch.int32)
        assert torch.cumprod(x,dim=1,out=out) is out
        assert_torch_rocm_tensor(out)
        np.testing.assert_array_equal(out.cpu().numpy(),np.cumprod(raw.astype('int32'),axis=1,dtype='int32'))


def test_explicit_dtype_is_applied_before_product_and_return_type():
    with torch.no_grad():
        x=torch.tensor([[300.,2.],[-3.,0.]],device='cuda',dtype=torch.float32)
        a=torch.cumprod(x,1,dtype=torch.uint8)
        assert_torch_rocm_tensor(a); assert a.dtype==torch.uint8
        np.testing.assert_array_equal(a.cpu().numpy(),np.array([[44,88],[253,0]],dtype='uint8'))
        out=torch.empty((2,2),device='cuda',dtype=torch.int64)
        with pytest.raises(RuntimeError):torch.cumprod(x,1,dtype=torch.float32,out=out)


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
def test_narrow_product_accumulates_float32(dtype):
    raw=np.full((2,2048),0.998,dtype='float32')
    with torch.no_grad():
        x=torch.tensor(raw,dtype=dtype,device='cuda'); ref=x.float().cpu().numpy()
        y=x.cumprod(-1); assert_torch_rocm_tensor(y); assert y.dtype==dtype
        expected=np.cumprod(ref,axis=-1,dtype='float64').astype('float32')
        if dtype==torch.float16:expected=expected.astype('float16').astype('float32')
        np.testing.assert_allclose(y.float().cpu().numpy(),expected,rtol=0.0041 if dtype==torch.bfloat16 else 0.001,atol=1e-6)


def test_torch_product_stable_zero_gradient_and_special_values():
    raw=np.array([[np.inf,2.,3.],[2.,np.inf,3.],[2.,0.,np.inf],[2.,np.inf,0.],
                  [np.nan,0.,2.],[0.,np.nan,2.],[0.,0.,3.],[0.,np.inf,0.],[2.,np.nan,3.],
                  [0.,0.,np.inf],[0.,0.,-np.inf],[0.,0.,np.nan]],dtype='float32')
    expected=np.array([[np.nan,np.inf,np.inf],[np.inf,np.nan,np.inf],[1.,np.inf,0.],
                       [np.inf,np.nan,np.inf],[np.nan,np.nan,0.],[np.nan,0.,0.],
                       [1.,0.,0.],[np.nan,0.,0.],[np.nan,np.nan,np.nan],
                       [1.,0.,0.],[1.,0.,0.],[1.,0.,0.]],dtype='float32')
    with np.errstate(invalid='ignore'):
        x=torch.tensor(raw,device='cuda',requires_grad=True)
        y=torch.cumprod(x,-1);assert_torch_rocm_tensor(y)
        np.testing.assert_allclose(y.detach().cpu().numpy(),np.cumprod(raw,axis=-1),equal_nan=True)
        y.sum().backward();assert_torch_rocm_tensor(x.grad)
        np.testing.assert_allclose(x.grad.cpu().numpy(),expected,equal_nan=True)


@pytest.mark.parametrize('width', [16, 33, 127, 129])
def test_last_axis_scan_tile_autograd(width):
    rng = np.random.default_rng(721)
    raw = rng.uniform(.9, 1.01, (259, width)).astype('float32')
    seed = rng.normal(size=raw.shape).astype('float32')
    x = torch.tensor(raw.T.copy(), device='cuda').transpose(0, 1).requires_grad_(True)
    g = torch.tensor(seed, device='cuda')
    prod, total = x.cumprod(-1), x.cumsum(-1)
    for out, expected in [(prod, np.cumprod(raw, axis=-1)), (total, np.cumsum(raw, axis=-1))]:
        assert_torch_rocm_tensor(out)
        np.testing.assert_array_equal(out.detach().cpu().numpy(), expected)
    dprod, = torch.autograd.grad((prod * g).sum(), x)
    dsum, = torch.autograd.grad((total * g).sum(), x)
    expected_prod = np.cumsum((np.cumprod(raw, axis=-1) * seed)[:, ::-1], axis=-1)[:, ::-1] / raw
    for out, expected in [(dprod, expected_prod), (dsum, np.cumsum(seed[:, ::-1], axis=-1)[:, ::-1])]:
        assert_torch_rocm_tensor(out)
        np.testing.assert_allclose(out.cpu().numpy(), expected, rtol=2e-5, atol=2e-6)


def test_last_axis_scan_tile_graph_replay():
    with torch.no_grad():
        run = torch.compile(lambda x: (x.cumprod(-1), x.cumsum(-1)), mode='reduce-overhead')
        history = []
        for i in range(7):
            raw = np.full((263, 35), 0.75 + i / 32, dtype='float32')
            a, b = run(torch.tensor(raw, device='cuda'))
            assert_torch_rocm_tensor(a)
            assert_torch_rocm_tensor(b)
            history.append((a, b, raw))
        assert run.stats['graph'] > 0
        for a, b, raw in history:
            np.testing.assert_array_equal(a.cpu().numpy(), np.cumprod(raw, axis=-1))
            np.testing.assert_array_equal(b.cpu().numpy(), np.cumsum(raw, axis=-1))


def test_cumprod_replay_and_view_snapshot():
    with torch.no_grad():
        def forward(x):
            return torch.cumprod(x,1), x.cumsum(-1)
        run=torch.compile(forward,mode='reduce-overhead')
        raw=[(np.arange(3*9*17,dtype='float32').reshape(3,9,17)+i)%5/4 for i in range(4)]
        inputs=[torch.tensor(v,device='cuda').transpose(1,2) for v in raw]
        history=[]
        for i in range(8):
            j=i%4;x=inputs[j]; a,b=run(x)
            for out in (a,b):assert_torch_rocm_tensor(out)
            expected_a=np.cumprod(raw[j].transpose(0,2,1),axis=1)
            expected_b=np.cumsum(raw[j].transpose(0,2,1),axis=2)
            history.append((a,b,expected_a,expected_b))
            np.testing.assert_allclose(a.cpu().numpy(),expected_a,rtol=1e-5,atol=1e-6)
            np.testing.assert_allclose(b.cpu().numpy(),expected_b,rtol=1e-5,atol=1e-6)
        assert run.stats['replayed']>0
        for a,b,ea,eb in history:
            np.testing.assert_allclose(a.cpu().numpy(),ea,rtol=1e-5,atol=1e-6)
            np.testing.assert_allclose(b.cpu().numpy(),eb,rtol=1e-5,atol=1e-6)


# ========================================================================
# test_torch_rocm_column_vector_norm.py
# ========================================================================

import numpy as np
import pytest
import torch
import jittor as jt
from jittor._runtime.dispatch import select_kernel
from jittor._runtime.fallback import forbid_backend_fallbacks
from _helpers.rocm import assert_torch_rocm_tensor




def _oracle(tensor, axes, keepdim, dtype):
    array=tensor.float().cpu().numpy().astype('float64')
    with np.errstate(invalid='ignore', over='ignore'):
        values=np.sqrt(np.square(array).sum(axis=axes,keepdims=keepdim))
    return torch.tensor(values.astype('float32'),dtype=dtype,device='cpu').float().numpy()


@pytest.mark.parametrize('dtype,shape,axes,offset',[
    (torch.float16,(2,37,41,129),(-3,-2),0),
    (torch.float16,(2,37,41,132),(1,2),1),
    (torch.bfloat16,(2,31,35,132),(1,2),0),
    (torch.bfloat16,(3,43,33,127),(1,-2),0),
    (torch.float32,(3,63,1024),(1,),0),
    (torch.float32,(2,43,7,257),(2,1),1),
])
@pytest.mark.parametrize('keepdim',[False,True])
def test_column_norm_dense_rows(dtype,shape,axes,offset,keepdim):
    count=int(np.prod(shape))
    if count < (1<<17):
        # Exercise the large column provider with varied batch and row counts.
        shape=(shape[0]*2,)+shape[1:]
        count=int(np.prod(shape))
    raw=np.random.default_rng(6).normal(0.,.5,count+offset).astype('float32')
    # Narrow input must not overflow at the individual square or axis sum.
    raw[offset:offset+shape[-1]]=300.
    raw[offset]=np.nan
    raw[offset+1]=np.inf
    raw[offset+2]=-np.inf
    with torch.no_grad(),jt.flag_scope(auto_graph_replay=0),forbid_backend_fallbacks():
        base=torch.tensor(raw,dtype=dtype,device='cuda')
        x=base[offset:].reshape(shape)
        expected=_oracle(x,axes,keepdim,dtype)
        assert select_kernel('linalg.vector_norm',x,2,axes,keepdim) is not None
        for value in (x.norm(p=2,dim=axes,keepdim=keepdim),jt.linalg.vector_norm(x,2,axes,keepdim)):
            assert value.dtype==dtype and tuple(value.shape)==expected.shape
            assert_torch_rocm_tensor(value)
            actual=value.float().cpu().numpy()
            np.testing.assert_array_equal(np.isfinite(actual),np.isfinite(expected))
            np.testing.assert_array_equal(np.isnan(actual),np.isnan(expected))
            np.testing.assert_array_equal(np.isposinf(actual),np.isposinf(expected))
            np.testing.assert_allclose(actual,expected,rtol=1e-3 if dtype==torch.float16 else (8e-3 if dtype==torch.bfloat16 else 2e-6),atol=0)


def test_column_norm_keeps_nonadmitted_routes_and_gradients():
    shape=(2,33,37,128)
    with torch.enable_grad(),jt.flag_scope(auto_graph_replay=0),forbid_backend_fallbacks():
        x=torch.ones(shape,device='cuda',requires_grad=True)
        assert select_kernel('linalg.vector_norm',x,2,(1,2),True) is None
        y=x.norm(p=2,dim=(1,2),keepdim=True)
        assert y.requires_grad
        (grad,)=torch.autograd.grad(y.sum(),(x,))
        np.testing.assert_allclose(grad.cpu().numpy(),np.full(shape,1./np.sqrt(33*37),np.float32),rtol=2e-5,atol=1e-6)
    with torch.no_grad(),forbid_backend_fallbacks():
        x=torch.ones(shape,device='cuda')
        for order,axes in ((2,(1,1)),(2,(1,3)),(2,(1,4)),(1,(1,2)),(2,())):
            assert select_kernel('linalg.vector_norm',x,order,axes,True) is None
        assert select_kernel('linalg.vector_norm',x.transpose(1,2),2,(1,2),True) is None
    with torch.no_grad(),jt.flag_scope(use_cuda=0):
        x=torch.ones(shape,device='cpu')
        assert select_kernel('linalg.vector_norm',x,2,(1,2),True) is None


def test_column_norm_pending_input_and_capture():
    shape=(2,37,37,96)
    with torch.no_grad(),forbid_backend_fallbacks():
        x=torch.ones(shape,device='cuda',dtype=torch.float32)
        with jt.flag_scope(auto_graph_replay=0):
            y=(x*2).norm(p=2,dim=(1,2),keepdim=True)
            x.add_(1)
            np.testing.assert_allclose(y.cpu().numpy(),2*np.sqrt(37*37),rtol=1e-6)
        step=jt.capture_step(lambda v: (v*2).norm(p=2,dim=(1,2),keepdim=True),record=False)
        try:
            for i in range(6):
                x=torch.full(shape,i+1.,device='cuda',dtype=torch.float32)
                out=step(x)
                assert_torch_rocm_tensor(out)
                np.testing.assert_allclose(out.cpu().numpy(),(i+1)*2*np.sqrt(37*37),rtol=1e-6)
            assert step.refused is None and step.stats['replayed']>=2
        finally:
            step.invalidate()


# ========================================================================
# test_torch_rocm_cdist.py
# ========================================================================

import numpy as np
import pytest
import torch
import jittor as jt
from _helpers.rocm import assert_torch_rocm_tensor, native_rocm
from jittor._runtime.dispatch import override_kernel, select_kernel


_KERNEL = 'linalg.cdist_l2.inference'


@pytest.mark.parametrize('batch,points,keys,dim', [
    ((), 65, 129, 1), ((2,), 71, 139, 3), ((2, 3), 11, 131, 7), ((1,), 33, 257, 16)])
def test_direct_cdist_values_and_nonfinite_rows(batch, points, keys, dim):
    rng = np.random.default_rng(419 + dim)
    x = rng.normal(size=(*batch, points, dim)).astype('float32')
    y = rng.normal(size=(*batch, keys, dim)).astype('float32')
    x[..., 0, :] = y[..., 0, :]
    x[..., 1, 0] = np.inf
    y[..., -2, 0] = np.inf
    y[..., -1, 0] = np.nan
    with np.errstate(invalid='ignore'):
        want = np.sqrt(np.square(x[..., :, None, :].astype('float64') - y[..., None, :, :]).sum(-1))
    with torch.no_grad():
        a = torch.tensor(x, device='cuda')
        b = torch.tensor(y, device='cuda')
        provider = select_kernel(_KERNEL, a, b)
        assert provider is not None
        calls = []
        def observed(u, v):
            calls.append(True)
            return provider(u, v)
        with override_kernel(_KERNEL, 'rocm', observed):
            z = torch.cdist(a, b, p=2, compute_mode='donot_use_mm_for_euclid_dist')
        assert calls == [True]
        assert_torch_rocm_tensor(z)
        assert z.dtype == torch.float32 and not z.requires_grad
        got = z.cpu().numpy()
        assert np.all(got[..., 0, 0] == 0) and not np.any(np.signbit(got[..., 0, 0]))
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-7, equal_nan=True)


def test_direct_cdist_fallbacks_and_gradient():
    from jittor.backends.rocm.kernels.distance import supported
    rng = np.random.default_rng(209)
    x = rng.normal(size=(2, 71, 3)).astype('float32')
    y = rng.normal(size=(2, 129, 3)).astype('float32')
    y[:, 1] = x[:, 2]
    a = torch.tensor(x, device='cuda', requires_grad=True)
    b = torch.tensor(y, device='cuda')
    assert not supported(a, b)
    with torch.no_grad():
        assert not supported(a[:, ::2, :], b)
        assert not supported(a.half(), b.half())
        assert not supported(a[:, :1, :], b)
        assert supported(a, b[:1])
        def should_not_run(*_args):
            raise AssertionError('non-direct mode reached the direct cdist provider')
        with override_kernel(_KERNEL, 'rocm', should_not_run):
            for order, mode in [(1, None), (2, 'use_mm_for_euclid_dist')]:
                z = torch.cdist(a, b, p=order, compute_mode=mode)
                assert_torch_rocm_tensor(z)
    z = torch.cdist(a, b)
    z.sum().backward()
    assert_torch_rocm_tensor(a.grad)
    delta = x[:, :, None, :].astype('float64') - y[:, None, :, :]
    norm = np.sqrt(np.square(delta).sum(-1, keepdims=True))
    want = np.divide(delta, norm, out=np.zeros_like(delta), where=norm != 0).sum(-2)
    np.testing.assert_allclose(a.grad.cpu().numpy(), want, rtol=2e-5, atol=5e-5)


def test_cdist_preserves_equal_distance_groups_and_live_inputs():
    # Equal distances remain exactly equal; the following stable sort owns
    # tie indices. The public implementation must not cache a previous point
    # buffer across replay, or overwrite an output retained by the caller.
    from jittor._runtime.dispatch import select_kernel
    xs = np.zeros((2, 64, 3), dtype='float32')
    ys = np.resize(np.arange(7, dtype='float32'), (2, 129, 1))
    ys = np.broadcast_to(ys, (2, 129, 3)).copy()
    with torch.no_grad():
        a = torch.tensor(xs, device='cuda')
        b = torch.tensor(ys, device='cuda')
        assert select_kernel(_KERNEL, a, b) is not None
        def pairwise(u, v):
            return torch.cdist(u, v)
        runner = torch.compile(pairwise, mode='reduce-overhead')
        first = runner(a, b)
        reference = np.linalg.norm(xs[..., :, None, :] - ys[..., None, :, :], axis=-1)
        first_expected = reference.copy()
        for delta in (1., -3., 2., 4.):
            a.add_(delta)
            xs += delta
            now = runner(a, b)
            assert_torch_rocm_tensor(now)
            reference = np.linalg.norm(xs[..., :, None, :] - ys[..., None, :, :], axis=-1)
            np.testing.assert_allclose(now.cpu().numpy(), reference, rtol=1e-6, atol=1e-7)
            ids = torch.argsort(now, dim=-1, stable=True)
            np.testing.assert_array_equal(ids.cpu().numpy(), np.argsort(reference, axis=-1, kind='stable'))
        np.testing.assert_allclose(first.cpu().numpy(), first_expected, rtol=1e-6, atol=1e-7)
        assert runner.stats['replayed'] > 0


@pytest.mark.parametrize('xshape,yshape,dt', [
    ((2, 1, 31, 17), (3, 37, 17), 'float32'),
    ((1, 4, 19, 31), (2, 1, 23, 31), 'float64'),
    ((31, 65), (2, 37, 65), 'float32'),
    ((2, 35, 129), (1, 1, 47, 129), 'float64'),
    ((2, 35, 129), (1, 1, 47, 129), 'float32'),
    ((2, 1, 13, 7), (3, 129, 7), 'float32'),
    ((2, 13, 513), (2, 19, 513), 'float64')])
def test_cdist_runtime_feature_width_and_broadcast_batches(xshape, yshape, dt):
    rng = np.random.default_rng(318)
    x = rng.normal(size=xshape).astype(dt)
    y = rng.normal(size=yshape).astype(dt)
    x[..., 0, :] = 0
    y[..., 0, :] = 0
    x[..., 1, 0] = np.inf
    y[..., 2, 0] = np.inf
    x[..., -1, 0] = np.nan
    # Put an FP64 residual below one single-precision ULP into a live pair.
    if dt == 'float64':
        x[..., 3, :] = 1 + 2.0**-36
        y[..., 4, :] = 1
    with np.errstate(invalid='ignore'):
        expected = np.sqrt(np.square(x[..., :, None, :].astype('float64') - y[..., None, :, :]).sum(-1))
    with torch.no_grad():
        a, b = (torch.tensor(v, dtype=getattr(torch,dt), device='cuda') for v in (x, y))
        from jittor.backends.rocm.kernels.distance import _native_double
        if dt == 'float64' and not _native_double(jt.current_device()):
            assert select_kernel(_KERNEL, a, b) is None
            return
        assert select_kernel(_KERNEL, a, b) is not None
        z = torch.cdist(a, b, p=2, compute_mode='donot_use_mm_for_euclid_dist')
        assert_torch_rocm_tensor(z)
        assert z.dtype == getattr(torch, dt)
        got = z.cpu().numpy()
        np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))
        np.testing.assert_array_equal(np.isinf(got), np.isinf(expected))
        assert np.all(got[..., 0, 0] == 0) and not np.any(np.signbit(got[...,0,0]))
        np.testing.assert_allclose(got, expected, rtol=2e-6 if dt=='float32' else 2e-14,
                                   atol=0, equal_nan=True)


def test_wide_broadcast_requires_grad_uses_differentiable_formula():
    x = np.linspace(-.5,.5,2*1*3*65).reshape(2,1,3,65).astype('float32')
    y = np.linspace(.2,1.3,4*4*65).reshape(4,4,65).astype('float32')
    a = torch.tensor(x, device='cuda', requires_grad=True)
    b = torch.tensor(y, device='cuda', requires_grad=True)
    assert select_kernel(_KERNEL, a, b) is None
    torch.cdist(a,b,p=2,compute_mode='donot_use_mm_for_euclid_dist').sum().backward()
    diff=x[:,:,:,None,:]-y[:,None,:,:]
    projected=diff/np.linalg.norm(diff,axis=-1,keepdims=True)
    gx=projected.sum(axis=(1,3),keepdims=False)[:,None,:,:]
    gy=-projected.sum(axis=(0,2))
    np.testing.assert_allclose(a.grad.cpu().numpy(),gx,rtol=1e-5,atol=2e-6)
    np.testing.assert_allclose(b.grad.cpu().numpy(),gy,rtol=1e-5,atol=2e-6)


# ========================================================================
# test_torch_rocm_solver.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
import torch
from _helpers.rocm import native_rocm, assert_torch_rocm_tensor
from jittor._runtime.dispatch import select_kernel, override_kernel



def test_torch_batched_solver_public_hip_dispatch():
    rng=np.random.default_rng(682)
    raw=rng.normal(size=(4,12,12)).astype('float32')+5*np.eye(12,dtype='float32')
    b=rng.normal(size=(4,12,5)).astype('float32')
    with torch.no_grad():
        a=torch.tensor(raw, device='cuda'); y=torch.tensor(b,device='cuda')
        solve=select_kernel('linalg_solve',a,y); svd=select_kernel('linalg.svd_reduced',a)
        assert solve is not None and svd is not None
        calls=[]
        def solve_checked(*args):
            calls.append('solve'); return solve(*args)
        def svd_checked(*args):
            calls.append('svd'); return svd(*args)
        with override_kernel('linalg_solve','rocm',solve_checked), override_kernel('linalg.svd_reduced','rocm',svd_checked):
            x=torch.linalg.solve(a,y)
            u,s,vh=torch.linalg.svd(a,full_matrices=False)
        assert calls==['solve','svd']
        for t in (x,u,s,vh): assert_torch_rocm_tensor(t)
        np.testing.assert_allclose(raw@x.cpu().numpy(),b,atol=2e-5,rtol=2e-5)
        np.testing.assert_allclose((u.cpu().numpy()*s.cpu().numpy()[...,None,:])@vh.cpu().numpy(),raw,atol=2e-5,rtol=2e-5)
        np.testing.assert_array_equal(a.cpu().numpy(),raw)


def test_compiled_solver_call_uses_live_inputs_and_rechecks_singularity():
    with torch.no_grad():
        def fn(a,b):
            u,s,vh=torch.linalg.svd(a,full_matrices=False)
            return torch.linalg.solve(a,b),s
        run=torch.compile(fn,mode='reduce-overhead')
        a=torch.eye(5,device='cuda'); b=torch.ones((5,2),device='cuda')
        saved=[]
        for i in range(1,5):
            aa=a*float(i); xx,ss=run(aa,b)
            assert_torch_rocm_tensor(xx); assert_torch_rocm_tensor(ss)
            np.testing.assert_allclose(xx.cpu().numpy(),1./i,rtol=2e-5)
            np.testing.assert_allclose(ss.cpu().numpy(),float(i),rtol=2e-5)
            saved.append((xx,ss))
        for i,(xx,ss) in enumerate(saved,1):
            np.testing.assert_allclose(xx.cpu().numpy(),1./i,rtol=2e-5)
            np.testing.assert_allclose(ss.cpu().numpy(),float(i),rtol=2e-5)
        # Host-visible device info is a dynamic result, not a property of the
        # shape. A compile wrapper may decline replay but cannot skip this check.
        with pytest.raises(np.linalg.LinAlgError, match='Singular'):
            run(a * 0., b)[0].sync()


# ========================================================================
# test_rocm_solve_triangular.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
import torch
from _helpers.rocm import native_rocm
from jittor._runtime.dispatch import select_kernel



def _problem(n, k, upper, unit, left, batch_a, batch_b):
    rng = np.random.default_rng(42)
    matrix = (rng.normal(size=(*batch_a, n, n)) * 0.03).astype(np.float32)
    reference = (np.triu(matrix, 1) if upper else np.tril(matrix, -1))
    diag = np.arange(n)
    reference[..., diag, diag] = 1 if unit else 2 + rng.random((*batch_a, n))
    # The opposite triangle and unit diagonal must be ignored, even if NaN.
    matrix = reference.copy()
    opposite = np.tril_indices(n, -1) if upper else np.triu_indices(n, 1)
    matrix[..., opposite[0], opposite[1]] = np.nan
    if unit:
        matrix[..., diag, diag] = np.nan
    b = rng.normal(size=(*batch_b, n, k) if left else (*batch_b, k, n)).astype(np.float32)
    if left:
        expected = np.linalg.solve(reference.astype(np.float64), b.astype(np.float64))
    else:
        expected = np.linalg.solve(reference.swapaxes(-1, -2).astype(np.float64),
                                   b.swapaxes(-1, -2).astype(np.float64)).swapaxes(-1, -2)
    return matrix, b, expected


@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("unit", [False, True])
@pytest.mark.parametrize("left", [False, True])
def test_ignored_triangle_and_diagonal_broadcast_and_views(upper, unit, left):
    a, b, expected = _problem(17, 11, upper, unit, left, (2, 1), (1, 3))
    with torch.no_grad():
        # Non-contiguous input views validate the dense kernel boundary.
        A = torch.tensor(a.swapaxes(-1, -2).copy(), device="cuda").transpose(-1, -2)
        B = torch.tensor(b.swapaxes(-1, -2).copy(), device="cuda").transpose(-1, -2)
        result = torch.linalg.solve_triangular(A, B, upper=upper, left=left, unitriangular=unit)
        result.sync()
        assert isinstance(result, torch.Tensor) and result.location() == "device"
        assert result.dtype == torch.float32 and not result.requires_grad
        np.testing.assert_allclose(result.cpu().numpy(), expected, rtol=2e-5, atol=2e-6)
        np.testing.assert_equal(A.cpu().numpy(), a)
        np.testing.assert_equal(B.cpu().numpy(), b)


def test_model_scale_native_batched_solve():
    # The target Qwen3.5/3.8 prefill geometry: heads, chunks and matrix RHS.
    a, b, expected = _problem(64, 128, False, True, True, (1, 16, 2), (1, 16, 2))
    with torch.no_grad():
        A = torch.tensor(a, device="cuda")
        B = torch.tensor(b, device="cuda")
        assert select_kernel("linalg.solve_triangular", A, B, False, True) is not None
        X = jt.linalg.solve_triangular(A, B, upper=False, unitriangular=True)
        X.sync()
        assert X.location() == "device"
        np.testing.assert_allclose(X.cpu().numpy(), expected, rtol=3e-5, atol=4e-6)



def test_reject_unimplemented_contracts():
    A = torch.eye(5, device="cuda", requires_grad=True)
    B = torch.ones(5, 2, device="cuda")
    # Native ROCm triangular kernel is inference-only and bounded by order<=128,
    # while upstream torch.linalg.solve_triangular supports autograd & out=.
    assert select_kernel("linalg.solve_triangular", A, B, False, False) is None
    X = torch.linalg.solve_triangular(A, B, upper=False)
    (gA,) = torch.autograd.grad(X.sum(), (A,))
    np.testing.assert_allclose(X.detach().cpu().numpy(), np.ones((5, 2)), rtol=1e-5, atol=1e-5)
    assert gA.shape == A.shape
    with torch.no_grad():
        out = torch.empty_like(B)
        ret = torch.linalg.solve_triangular(A.detach(), B, upper=False, out=out)
        assert ret is out
        np.testing.assert_allclose(out.cpu().numpy(), np.ones((5, 2)), rtol=1e-5, atol=1e-5)
        assert select_kernel("linalg.solve_triangular", A.half(), B.half(), False, False) is None
        with pytest.raises(RuntimeError, match="float16"):
            torch.linalg.solve_triangular(A.half(), B.half(), upper=False)
        big_a = torch.eye(129, device="cuda")
        big_b = torch.ones(129, 2, device="cuda")
        assert select_kernel("linalg.solve_triangular", big_a, big_b, False, False) is None
        with pytest.raises(RuntimeError, match="incompatible"):
            torch.linalg.solve_triangular(A, B.transpose(-2, -1), upper=False)


# ========================================================================
# test_rocm_real_fft.py
# ========================================================================

import jittor as jt
import numpy as np
import pytest
import torch

from jittor._runtime.backend_libraries import get_library_ops
from jittor._runtime.dispatch import dispatch_context, select_kernel
from jittor._runtime.fallback import forbid_backend_fallbacks


def require_hipfft():
    if not (jt.compiler.has_rocm and torch.cuda.is_available() and get_library_ops('hipfft')):
        pytest.skip('native hipFFT SDK provider required')


@pytest.mark.parametrize('length', [1, 2, 7, 16, 127, 256])
@pytest.mark.parametrize('norm', [None, 'forward', 'ortho'])
@pytest.mark.parametrize('dim', [-1, 1])
def test_rocm_real_fft_matches_numpy(length, norm, dim):
    require_hipfft()
    rng = np.random.default_rng(0)
    # A sliced source exercises materialization. Layout also changes for dim 1.
    logical = (3, 4, length) if dim == -1 else (3, length, 4)
    values = rng.standard_normal((*logical, 2), dtype=np.float32)
    expected_signal = values[..., 0]
    with torch.no_grad(), forbid_backend_fallbacks():
        x = torch.tensor(values, device='cuda')[..., 0]
        assert select_kernel('fft.rfft', x, None, dim, norm) is not None
        z = torch.fft.rfft(x, dim=dim, norm=norm)
        reference = np.fft.rfft(expected_signal, axis=dim, norm=norm)
        np.testing.assert_allclose(z.cpu().numpy(), reference, atol=3e-5, rtol=3e-5)
        assert dispatch_context(z).backend == 'rocm' and z.device == x.device
        assert select_kernel('fft.irfft', z, length, dim, norm) is not None
        original = z.cpu().numpy().copy()
        y = torch.fft.irfft(z, n=length, dim=dim, norm=norm)
        assert dispatch_context(y).backend == 'rocm' and y.device == x.device
        np.testing.assert_allclose(y.cpu().numpy(), expected_signal, atol=3e-5, rtol=3e-5)
        np.testing.assert_array_equal(z.cpu().numpy(), original)
        np.testing.assert_array_equal(x.cpu().numpy(), expected_signal)


def test_rocm_real_fft_preserves_gradients():
    require_hipfft()
    values = np.random.default_rng(7).standard_normal((2, 9), dtype=np.float32)
    x = torch.tensor(values, device='cuda', requires_grad=True)
    weights = torch.tensor(values[::-1].copy(), device='cuda')
    with forbid_backend_fallbacks():
        assert select_kernel('fft.rfft', x, None, -1, None) is None
        z = torch.fft.rfft(x)
        assert select_kernel('fft.irfft', z, 9, -1, None) is None
        y = torch.fft.irfft(z, n=9)
        gx, = torch.autograd.grad(y.square().sum(), x, create_graph=True)
        hx, = torch.autograd.grad((gx * weights).sum(), x)
        np.testing.assert_allclose(gx.detach().cpu().numpy(), 2 * values, atol=3e-5, rtol=3e-5)
        np.testing.assert_allclose(hx.cpu().numpy(), 2 * values[::-1], atol=3e-5, rtol=3e-5)


@pytest.mark.parametrize('name,kw', [('silu', {}), ('softplus', {'beta': 1.5}),
                                      ('gelu', {}), ('gelu', {'approximate': 'tanh'})])
def test_hip_dense_activation_double_backward(name, kw):
    raw = np.random.default_rng(425).uniform(-2, 2, (4, 37)).astype('float32')
    x = torch.tensor(raw, device='cuda', requires_grad=True)
    seed = torch.tensor(np.cos(raw), device='cuda', requires_grad=True)
    op = 'nn.gelu.training' if name == 'gelu' else 'nn.' + name
    fn = getattr(torch.nn.functional, name)
    with jt.flag_scope(auto_graph_replay=0, backend_fallback='error'):
        assert select_kernel(op, x, **kw) is not None
        y = fn(x, **kw)
        (dx,) = torch.autograd.grad(y, (x,), seed, create_graph=True)
        h, mix = torch.autograd.grad(dx.sum(), (x, seed))
        with override_kernel(op, 'rocm', None):
            ref = fn(x, **kw)
            (dref,) = torch.autograd.grad(ref, (x,), seed, create_graph=True)
            href, mixref = torch.autograd.grad(dref.sum(), (x, seed))
        for a, b in [(y, ref), (dx, dref), (h, href), (mix, mixref)]:
            assert_torch_rocm_tensor(a)
            np.testing.assert_allclose(a.detach().cpu().numpy(), b.detach().cpu().numpy(),
                                       rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize('kind', ['silu', 'gelu'])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16])
def test_hip_gated_activation_rounds_before_multiply(kind, dtype):
    from jittor._runtime.dispatch import try_dispatch

    raw = np.random.default_rng(31).normal(size=(7, 32)).astype('float32')
    with torch.no_grad(), jt.flag_scope(backend_fallback='error'):
        x = torch.tensor(raw, dtype=dtype, device='cuda')
        g, v = x[..., :16], x[..., 16:]
        if kind == 'silu':
            out = try_dispatch('nn.silu_and_mul.split', g, v)
            fn = torch.nn.functional.silu
        else:
            out = try_dispatch('nn.gelu_and_mul.inference', g, v, dense_gate=False)
            fn = lambda g: torch.nn.functional.gelu(g, approximate='tanh')
        assert out is not None
        ref = fn(g.contiguous()).float().cpu().numpy() * v.float().cpu().numpy()
        ref = torch.tensor(ref, device='cuda', dtype=dtype).float().cpu().numpy()
        assert_torch_rocm_tensor(out)
        np.testing.assert_array_equal(out.float().cpu().numpy(), ref)


def test_hip_swiglu_split_double_backward():
    from jittor._runtime.dispatch import try_dispatch

    raw = np.linspace(-2, 2, 153, dtype='float32').reshape(3, 51)
    g = torch.tensor(raw, device='cuda', requires_grad=True)
    v = torch.tensor(raw[::-1].copy(), device='cuda', requires_grad=True)
    seed = torch.tensor(np.cos(raw), device='cuda', requires_grad=True)
    y = try_dispatch('nn.silu_and_mul.split', g, v)
    assert y is not None
    ref = g * g.sigmoid() * v
    def derivatives(out):
        dg, dv = torch.autograd.grad(out, (g, v), seed, create_graph=True)
        return (dg, dv, *torch.autograd.grad((dg + dv).sum(), (g, v, seed)))
    for actual, expected in zip(derivatives(y), derivatives(ref)):
        assert_torch_rocm_tensor(actual)
        np.testing.assert_allclose(actual.detach().cpu().numpy(), expected.detach().cpu().numpy(),
                                   rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize('width', [14,32])
@pytest.mark.parametrize('interleaved', [True,False])
def test_hip_rope_view_and_broadcast_factors(width, interleaved):
    from jittor._runtime.dispatch import try_dispatch

    rng = np.random.default_rng(396)
    with torch.no_grad(), jt.flag_scope(backend_fallback='error', keep_graph=2):
        def tensor(shape):
            return torch.tensor(rng.normal(size=shape).astype('float32'), device='cuda')
        x = tensor((2,5,3,width)).transpose(1,2)
        c, s = tensor((5,width)), tensor((5,width))
        if interleaved:
            y = try_dispatch('nn.interleaved_rope.inference', x, c, s)
            ref_rot = torch.stack((-x[...,1::2], x[...,::2]), dim=-1).reshape(x.shape)
        else:
            y = try_dispatch('nn.neox_rope.inference', x, c, s)
            ref_rot = torch.cat((-x[...,width//2:], x[...,:width//2]), dim=-1)
            prefix = tensor((2,3,2,width))
            merged = try_dispatch('nn.neox_rope_concat.inference', prefix, y)
            assert merged is not None
        assert y is not None
        ref = x * c + ref_rot * s
        assert_torch_rocm_tensor(y)
        np.testing.assert_allclose(y.cpu().numpy(), ref.cpu().numpy(), rtol=1e-6, atol=1e-6)
        if not interleaved:
            assert_torch_rocm_tensor(merged)
            np.testing.assert_allclose(merged.cpu().numpy(), torch.cat((prefix, ref), dim=2).cpu().numpy(),
                                       rtol=1e-6, atol=1e-6)
