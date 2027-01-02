"""Lazy Torch activations and device graph recording eligibility."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from jittor._runtime import step_capture
from jittor.nn.functional._layout import channels_last_view


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return request.param


@pytest.mark.parametrize("cls,func", [(nn.ReLU, "relu"), (nn.SiLU, "silu")])
@pytest.mark.parametrize("inplace", [False, True])
def test_published_module_keeps_lazy_nhwc(device, cls, func, inplace, monkeypatch):
    module = nn.Sequential(cls(inplace))
    with torch.no_grad():
        module(torch.ones(2, device=device))  # Publish module parameters and hooks.
        # A warmed native call must bypass _Activation.execute's functional call.
        def unexpected(*args, **kwargs):
            pytest.fail("activation re-entered the Torch functional")

        monkeypatch.setattr(F, func, unexpected)
        x = channels_last_view(torch.ones(2, 4, 5, 3, device=device) + 1)
        assert not x._mem_ptr_now
        y = module(x)
        assert (y is x) == inplace
        assert x._version == int(inplace)
        assert not y._mem_ptr_now
        assert tuple(y._storage_strides()) == (60, 1, 15, 3)
        expected = 2. if cls is nn.ReLU else 2. / (1. + np.exp(-2.))
        np.testing.assert_allclose(y.cpu().numpy(), expected, rtol=1e-6)


def test_functional_relu_private_and_shared_nhwc(device):
    with torch.no_grad():
        x = channels_last_view(torch.ones(2, 4, 5, 3, device=device) - 2)
        assert F.relu(x, inplace=True) is x
        assert not x._mem_ptr_now and x._version == 1
        assert x.sum().item() == 0
        base = torch.ones(2, 4, 5, 3, device=device) - 2
        alias = channels_last_view(base)
        assert F.relu(alias, inplace=True) is alias
        assert base.sum().item() == 0
        assert alias.data_ptr() == base.data_ptr()


@pytest.mark.parametrize("cls", [nn.ReLU, nn.SiLU])
def test_inplace_guards_and_shared_versions(device, cls):
    mod = cls(True)
    x = torch.tensor([-1., 2.], device=device, requires_grad=True)
    for arg in (x, x[:1]):
        with pytest.raises(RuntimeError, match="leaf"):
            mod(arg)
    z = x * 1.
    alias = z.detach()
    ptr = z.data_ptr()
    assert mod(z) is z
    assert z.data_ptr() == ptr == alias.data_ptr()
    assert z._version == alias._version == 1
    assert torch.equal(alias, z)
    z = x * 1.
    saved = z * z
    y = mod(z)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        (saved.sum() + y.sum()).backward()


@pytest.mark.parametrize("inplace", [True, False])
@pytest.mark.parametrize("mutation", ["direct", "alias", "none"])
def test_native_relu_saved_output_and_double_backward(device, inplace, mutation):
    module = nn.Sequential(nn.ReLU(inplace))
    module(torch.ones(2, device=device))
    x = torch.tensor([-1., 2.], device=device, requires_grad=True)
    z = x * 1.
    y = module(z)
    assert (y is z) == inplace and y._producer_op() == "unary.relu"
    if mutation != "none":
        (y if mutation == "direct" else y.detach()).add_(1.)
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            y.sum().backward()
    else:
        grad, = torch.autograd.grad(y.sum(), x, create_graph=True)
        assert grad.tolist() == [0., 1.]
        assert torch.autograd.grad(grad.sum(), x)[0].tolist() == [0., 0.]


def test_private_silu_backward(device):
    x = torch.tensor([-1., 2.], device=device, requires_grad=True)
    z = x * 1.
    assert nn.SiLU(True)(z) is z
    assert z._version == 1 and not z._mem_ptr_now
    grad, = torch.autograd.grad(z.sum(), x)
    np.testing.assert_allclose(grad.tolist(), [.07232949, 1.09078425], atol=1e-6)


@pytest.mark.parametrize("cls,name", [(nn.ReLU, "relu"), (nn.SiLU, "silu")])
@pytest.mark.parametrize("inplace", [True, False])
def test_dispatch_and_dtypes(device, cls, name, inplace):
    events = []

    class Recorder(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            events.append(func)
            return func(*args, **(kwargs or {}))

    mod = cls(inplace)
    x = torch.tensor([-1., 2.], device=device)
    mod(x + 1)
    with Recorder():
        y = mod(x)
    assert events == [getattr(torch.ops.aten, name + ("_" if inplace else "")).default]
    assert (y is x) == inplace
    error = RuntimeError if name == "relu" else NotImplementedError
    with pytest.raises(error, match="[Bb]ool"):
        mod(torch.tensor([True], device=device))
    c = torch.tensor([1 + 2j], dtype=torch.complex64, device=device)
    if name == "relu":
        with pytest.raises(NotImplementedError, match="complex"):
            mod(c)
    else:
        np.testing.assert_allclose(mod(c).cpu().numpy(), (1 + 2j) / (1 + np.exp(-1 - 2j)), atol=2e-6)


@pytest.mark.parametrize("backend", ["cuda", "acl", "rocm", None])
@pytest.mark.parametrize("supported,current", [(False, 0), (True, -1), (True, 0)])
def test_record_only_on_active_device(monkeypatch, backend, supported, current):
    flags = SimpleNamespace(use_cuda=backend == "cuda", use_acl=backend == "acl",
                            use_rocm=backend == "rocm")
    monkeypatch.setattr(step_capture, "jt", SimpleNamespace(flags=flags))
    events = []
    monkeypatch.setattr(step_capture._core, "graph_capture_supported", lambda: supported)
    monkeypatch.setattr(step_capture._core, "current_device", lambda: current)
    monkeypatch.setattr(step_capture._core, "graph_wait", lambda: events.append("wait"))
    step = SimpleNamespace(_cuda_graph=None, _pool=object(), _graph_refused=None,
                           _record_cuda_graph=lambda cap: events.append("record"))
    step_capture.StepCapture._record_before_replay(step, None, (), {})
    if backend and supported and current >= 0:
        assert events == ["wait", "record"]
        assert step._graph_refused is None
    else:
        assert not events and step._pool is None
        assert step._graph_refused == "no active device for graph recording"


@pytest.mark.parametrize("inplace", [False, True])
def test_fused_relu_also_checks_saved_result(device, inplace):
    from jittor.nn.functional.activation import offer_activation

    module = nn.Sequential(nn.ReLU(inplace))
    module(torch.ones(2, device=device))
    x = torch.tensor([1., 2.], device=device, requires_grad=True)
    z = x * 1.
    calls = []

    def build(kind):
        calls.append(kind)
        # Positive inputs. The producer can compute the same value and VJP
        # without reading its output, unlike the native unary ReLU.
        return x + 0.

    offer_activation(z, build)
    y = module(z)
    assert calls == ["relu"] and (y is z) == inplace
    y.detach().add_(1.)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        y.sum().backward()


def test_module_overrides_and_integer_relu(device):
    class Forward(nn.ReLU):
        def forward(self, x):
            return x - 1

    class Execute(nn.SiLU):
        def execute(self, x):
            return x + 1

    x = torch.tensor([-1, 2], device=device)
    modules = (Forward(), Execute(), nn.ReLU())
    for _ in range(2):
        assert modules[0](x).tolist() == [-2, 1]
        assert modules[1](x).tolist() == [0, 3]
        assert modules[2](x).tolist() == [0, 2]


def test_pending_alias_and_storage_handle(device):
    import jittor as jt

    with torch.no_grad():
        x = torch.ones(3, device=device) - 2
        alias = x._alias()
        assert nn.ReLU(True)(x) is x
        assert alias.tolist() == [0., 0., 0.]
        assert x.data_ptr() == alias.data_ptr()
        z = torch.ones(3, device=device) - 2
        handle = z._storage_version_handle()
        assert F.relu(z, inplace=True) is z
        assert not jt.core._storage_version_unchanged(handle)
        assert z._saved_storage_version()[1] == handle[1]


def test_w45_functional_relu_saved_reader_and_non_relu_clone_unaffected():
    # Functional inplace ReLU still invalidates earlier saved reader `saved = z * z`.
    x = torch.tensor([-1.0, 2.0, 0.5], requires_grad=True)
    z = x * 1.0
    saved = z * z
    y = torch.nn.functional.relu(z, inplace=True)
    assert y is z
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        (saved.sum() + y.sum()).backward()

    # Non-ReLU unary and ordinary clone autograd remain unaffected.
    u = torch.tensor([-1.5, 0.25, 2.0], requires_grad=True)
    c = u.clone()
    out = torch.sigmoid(c) + torch.tanh(c)
    g, = torch.autograd.grad(out.sum(), u)
    sig = torch.sigmoid(u.detach())
    th = torch.tanh(u.detach())
    expected = sig * (1.0 - sig) + (1.0 - th * th)
    assert torch.allclose(g, expected, atol=1e-6)


@pytest.mark.parametrize("via_module", [False, True])
def test_w45c_registered_nn_relu_kernel_inplace_and_grad(device, via_module):
    import jittor as jt
    from jittor._runtime.dispatch import dispatch_context, override_kernel

    backend = dispatch_context(torch.ones(1, device=device)).backend
    calls = []

    def custom_relu(x, inplace=False):
        calls.append(inplace)
        return jt.maximum(x, 0)

    module = nn.Sequential(nn.ReLU(inplace=True))
    with torch.no_grad():
        module(torch.ones(2, device=device))

    with override_kernel("nn.relu", backend, custom_relu):
        with torch.no_grad():
            z = torch.tensor([-2.0, 0.5, 3.0], device=device) + 0.0
            y = module(z) if via_module else F.relu(z, inplace=True)
            assert y is z
            assert calls == [False]
            assert y.cpu().tolist() == [0.0, 0.5, 3.0]

        x = torch.tensor([-2.0, 0.5, 3.0], device=device, requires_grad=True)
        z = x * 1.0
        y = module(z) if via_module else F.relu(z, inplace=True)
        assert y is z
        assert len(calls) == 2
        g, = torch.autograd.grad(y.sum(), x)
        assert g.cpu().tolist() == [0.0, 1.0, 1.0]

        # Saved-output version guard remains enforced for custom fused/registered producers.
        x2 = torch.tensor([1.0, 2.0], device=device, requires_grad=True)
        z2 = x2 * 1.0
        y2 = module(z2) if via_module else F.relu(z2, inplace=True)
        assert y2 is z2
        y2.detach().add_(1.0)
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            y2.sum().backward()


@pytest.mark.parametrize("via_module", [False, True])
@pytest.mark.parametrize("impl_kind", ["maximum", "mask_mul"])
def test_registered_nn_relu_inplace_saved_input_and_earlier_reader_guards(device, via_module, impl_kind):
    import jittor as jt
    from jittor._runtime.dispatch import dispatch_context, override_kernel

    backend = dispatch_context(torch.ones(1, device=device)).backend

    def custom_relu(x, inplace=False):
        if impl_kind == "maximum":
            return jt.maximum(x, 0)
        return x * (x > 0).cast(x.dtype)

    module = nn.Sequential(nn.ReLU(inplace=True))
    with torch.no_grad():
        module(torch.ones(2, device=device))

    with override_kernel("nn.relu", backend, custom_relu):
        # Input-saving custom nn.relu kernel must not self-invalidate on inplace commit,
        # and higher-order gradients through the cloned input must stay exact.
        x = torch.tensor([-2.0, 0.5, 3.0], device=device, requires_grad=True)
        z = x * 1.0
        y = module(z) if via_module else F.relu(z, inplace=True)
        assert y is z
        g1, = torch.autograd.grad((y * y).sum(), x, create_graph=True)
        assert g1.detach().cpu().tolist() == [0.0, 1.0, 6.0]
        g2, = torch.autograd.grad(g1.sum(), x)
        assert g2.cpu().tolist() == [0.0, 2.0, 2.0]

        # Direct offer_activation on z must still fire before cloning when nn.relu is registered.
        from jittor.nn.functional.activation import offer_activation

        x_fuse = torch.tensor([1.0, 2.0], device=device, requires_grad=True)
        z_fuse = x_fuse * 1.0
        fuse_calls = []

        def build_fused(kind):
            fuse_calls.append(kind)
            return x_fuse + 0.0

        offer_activation(z_fuse, build_fused)
        y_fuse = module(z_fuse) if via_module else F.relu(z_fuse, inplace=True)
        assert y_fuse is z_fuse and fuse_calls == ["relu"]
        y_fuse.detach().add_(1.0)
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            y_fuse.sum().backward()

        # Earlier consumers that saved z must still catch the inplace version bump.
        x_prev = torch.tensor([-1.0, 2.0], device=device, requires_grad=True)
        z_prev = x_prev * 1.0
        saved = z_prev * z_prev
        y_prev = module(z_prev) if via_module else F.relu(z_prev, inplace=True)
        assert y_prev is z_prev
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            (saved.sum() + y_prev.sum()).backward()

        # Mutating the inplace ReLU output afterwards must still fail backward.
        x_out = torch.tensor([1.0, 2.0], device=device, requires_grad=True)
        z_out = x_out * 1.0
        y_out = module(z_out) if via_module else F.relu(z_out, inplace=True)
        assert y_out is z_out
        y_out.detach().add_(1.0)
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            y_out.sum().backward()


def test_w45c_monkeypatched_jt_nn_relu_graceful_fallback(device, monkeypatch):
    import jittor as jt

    orig_relu = jt.nn.relu
    calls = []

    def patched_relu(x, inplace=False):
        calls.append(inplace)
        return orig_relu(x, inplace=inplace)

    module = nn.Sequential(nn.ReLU(inplace=True))
    with torch.no_grad():
        module(torch.ones(2, device=device))

    monkeypatch.setattr(jt.nn, "relu", patched_relu)
    with torch.no_grad():
        z1 = torch.tensor([-1.0, 2.0], device=device) + 0.0
        y1 = F.relu(z1, inplace=True)
        assert y1 is z1 and y1.cpu().tolist() == [0.0, 2.0]

        z2 = torch.tensor([-3.0, 4.0], device=device) + 0.0
        y2 = module(z2)
        assert y2 is z2 and y2.cpu().tolist() == [0.0, 4.0]
    assert len(calls) >= 2


def test_w45c_registered_nn_relu_exception_propagates(device):
    import jittor as jt
    from jittor._runtime.dispatch import dispatch_context, override_kernel

    backend = dispatch_context(torch.ones(1, device=device)).backend

    def failing_relu(x, inplace=False):
        raise ValueError("sentinel nn.relu failure")

    with override_kernel("nn.relu", backend, failing_relu):
        with torch.no_grad():
            z = torch.tensor([-1.0, 2.0], device=device) + 0.0
            with pytest.raises(ValueError, match="sentinel nn.relu failure"):
                F.relu(z, inplace=True)


@pytest.mark.parametrize("inplace", [False, True])
def test_w45c_relu_double_backward_zero_grad(device, inplace):
    module = nn.Sequential(nn.ReLU(inplace=inplace))
    module(torch.ones(2, device=device))
    x = torch.tensor([-2.0, 0.5, 3.0], device=device, requires_grad=True)
    z = x * 1.0
    y = module(z)
    assert (y is z) == inplace
    g1, = torch.autograd.grad(y.sum(), x, create_graph=True)
    assert g1.requires_grad
    assert g1.detach().cpu().tolist() == [0.0, 1.0, 1.0]
    g2, = torch.autograd.grad(g1.sum(), x)
    assert g2.cpu().tolist() == [0.0, 0.0, 0.0]
