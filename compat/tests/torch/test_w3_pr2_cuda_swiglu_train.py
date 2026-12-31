"""CUDA regression tests for differentiable rounded SwiGLU."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks


pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and jt.compiler.is_cuda), reason="requires CUDA"
)


@pytest.fixture(autouse=True)
def _strict_cuda():
    with forbid_backend_fallbacks(), jt.flag_scope(cuda_kernel_math="strict"):
        yield


def _pending(gate):
    """A private, non-leaf gate with an identity derivative."""
    return gate + torch.zeros_like(gate, requires_grad=False)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("gate_grad,up_grad", [(True, True), (True, False), (False, True)])
@pytest.mark.parametrize("n", [257, 65536])
def test_rounded_swiglu(dtype, gate_grad, up_grad, n):
    rng = np.random.default_rng(47)
    data = [torch.tensor(rng.standard_normal(n).astype(np.float32), device="cuda", dtype=dtype)
            for _ in range(3)]
    for t in data:
        t.sync()

    def run(separate):
        gate = data[0].detach().requires_grad_(gate_grad)
        up = data[1].detach().requires_grad_(up_grad)
        if separate:
            s = F.silu(gate)
            s.sync()
            out = s * up if n % 2 == 0 else up * s
        else:
            out = F.silu(_pending(gate)) * up if n % 2 == 0 else up * F.silu(_pending(gate))
        if not separate and gate_grad:
            assert out._producer_name() == "fast_silu"
        out.backward(data[2])
        return [v.detach().float().cpu().numpy() for v in (out, gate.grad, up.grad)
                if v is not None]

    actual, expected = run(False), run(True)
    assert len(actual) == len(expected) == 1 + gate_grad + up_grad
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))


@pytest.mark.parametrize("hook", [False, True])
@pytest.mark.parametrize("late", [False, True])
def test_swiglu_observed_activation(hook, late):
    gate = torch.randn(1024, device="cuda", requires_grad=True)
    up = torch.randn_like(gate)
    s = F.silu(_pending(gate))
    if late:
        out = s * up
    if hook:
        seen = []
        s.register_hook(lambda g: seen.append(g))
    else:
        s.retain_grad()
    if not late:
        out = s * up
    out.sum().backward()
    grad = seen[0] if hook else s.grad
    np.testing.assert_array_equal(grad.detach().cpu().numpy(), up.detach().cpu().numpy())


def test_swiglu_create_graph():
    x = torch.linspace(-3, 3, 129, device="cuda", requires_grad=True)
    y = torch.ones_like(x, requires_grad=True)
    z = (F.silu(_pending(x)) * y).sum()
    dx, dy = torch.autograd.grad(z, (x, y), create_graph=True)
    dxx, dxy = torch.autograd.grad((dx + dy).sum(), (x, y))
    v = x.detach().cpu().numpy()
    s = 1 / (1 + np.exp(-v))
    first = s * (1 + v * (1 - s))
    second = s * (1 - s) * (2 + v * (1 - 2 * s))
    np.testing.assert_allclose(dxx.cpu().numpy(), second + first, atol=2e-6)
    np.testing.assert_allclose(dxy.cpu().numpy(), first, atol=2e-6)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("zero_slot", [0, 1])
def test_late_mul_node_hook(reverse, zero_slot):
    gate = torch.ones(128, device="cuda", requires_grad=True)
    up = torch.full_like(gate, 3.0, requires_grad=True)
    out = up * F.silu(_pending(gate)) if reverse else F.silu(_pending(gate)) * up
    assert out._producer_name() == "fast_silu"
    out.sync()
    node = out.grad_fn
    assert node.name() == "MulBackward0"
    activation, leaf = (node.next_functions[int(reverse)][0],
                        node.next_functions[int(not reverse)][0])
    assert activation.name() == F.silu(gate).grad_fn.name()
    assert leaf.variable is up
    assert activation.next_functions[0][0].next_functions[0][0].variable is gate
    seen = []

    def hook(inputs, outputs):
        seen.append(inputs)
        return tuple(torch.zeros_like(v) if i == zero_slot else v for i, v in enumerate(inputs))

    handle = node.register_hook(hook)
    try:
        out.sum().backward()
    finally:
        handle.remove()
    assert len(seen) == 1
    sig = 1 / (1 + np.exp(-1.0))
    np.testing.assert_allclose(seen[0][int(reverse)].detach().cpu().numpy(), 3.0)
    np.testing.assert_allclose(seen[0][int(not reverse)].detach().cpu().numpy(), sig, rtol=1e-6)
    gate_zero = zero_slot == int(reverse)
    np.testing.assert_allclose(gate.grad.cpu().numpy(), 0 if gate_zero else 3 * sig * (2 - sig), rtol=1e-6)
    np.testing.assert_allclose(up.grad.cpu().numpy(), sig if gate_zero else 0, rtol=1e-6)


@pytest.mark.parametrize("use_hook", [False, True])
def test_mixed_upstream_rounds_after_multiplication(use_hook):
    gate = torch.zeros(128, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    up = torch.full_like(gate, 1.5, requires_grad=True)
    out = F.silu(_pending(gate)) * up
    assert out._producer_name() == "fast_silu"
    g = torch.full((128,), 1.003, device="cuda", dtype=torch.float32)
    # Public grad_outputs is converted to the output dtype before traversal.
    # Supply real FP32 upstream data at the Mul boundary, both with and
    # without hooks (the latter also checks dual-kernel eligibility).
    if use_hook:
        handle = out.grad_fn.register_prehook(lambda _: (g,))
        try:
            dx, dy = torch.autograd.grad(out.sum(), (gate, up))
        finally:
            handle.remove()
    else:
        class WideGradient(jt.Function):
            def execute(self, value):
                return value.float().sum()

            def grad(self, dout):
                return g * dout

        dx, dy = torch.autograd.grad(WideGradient()(out), (gate, up))
    np.testing.assert_array_equal(dx.float().cpu().numpy(), 0.75390625)
    np.testing.assert_array_equal(dy.float().cpu().numpy(), 0)


def test_inference_operand_checked_in_forward():
    with torch.inference_mode():
        up = torch.ones(128, device="cuda")
    gate = torch.ones(128, device="cuda", requires_grad=True)
    with pytest.raises(RuntimeError, match="Inference tensors cannot be saved for backward"):
        F.silu(_pending(gate)) * up
    with torch.no_grad():
        assert not (F.silu(_pending(gate)) * up).requires_grad


@pytest.mark.parametrize("reverse", [False, True])
def test_selective_grad_does_not_read_mutated_up(reverse):
    gate = torch.ones(128, device="cuda", requires_grad=True)
    up = torch.ones_like(gate, requires_grad=True)
    out = up * F.silu(_pending(gate)) if reverse else F.silu(_pending(gate)) * up
    assert out._producer_name() == "fast_silu"
    out.sync()
    with torch.no_grad():
        up.add_(1)
    dy, = torch.autograd.grad(out.sum(), (up,))
    np.testing.assert_allclose(dy.cpu().numpy(), 1 / (1 + np.exp(-1.0)), rtol=1e-6)


def test_pending_frozen_gate_up_only():
    x = torch.ones(65536, device="cuda", dtype=torch.bfloat16)
    gate = x + x
    assert not gate.is_finished and not gate.requires_grad
    up = torch.ones_like(gate, requires_grad=True)
    out = F.silu(x + x) * up
    assert out._producer_name() == "fast_silu"
    out.sum().backward()
    np.testing.assert_array_equal(up.grad.float().cpu().numpy(), F.silu(gate).float().cpu().numpy())


def test_late_silu_node_hook_sees_mul_replacement():
    gate = torch.zeros(128, device="cuda", requires_grad=True)
    up = torch.ones_like(gate, requires_grad=True)
    out = up * F.silu(_pending(gate))
    assert out._producer_name() == "fast_silu"
    node = out.grad_fn
    seen = []

    def observe(inputs, outputs):
        seen.append((inputs[0], outputs[0]))

    mul_hook = node.register_hook(lambda gi, go: (gi[0], gi[1] * 3))
    silu_hook = node.next_functions[1][0].register_hook(observe)
    try:
        out.sum().backward()
    finally:
        silu_hook.remove()
        mul_hook.remove()
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0][1].detach().cpu().numpy(), 3)
    np.testing.assert_array_equal(seen[0][0].detach().cpu().numpy(), 1.5)


def test_requested_gate_grad_checks_up_version():
    gate = torch.ones(128, device="cuda", requires_grad=True)
    up = torch.ones_like(gate, requires_grad=True)
    out = F.silu(_pending(gate)) * up
    out.sync()
    with torch.no_grad():
        up.add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        torch.autograd.grad(out.sum(), (gate,))


def test_first_order_uses_paired_backward_with_grad_enabled():
    gate = torch.ones(65536, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    up = torch.full_like(gate, 2, requires_grad=True)
    dout = torch.ones_like(gate)
    with jt.flag_scope(auto_flush_ops=0):
        out = F.silu(_pending(gate)) * up
        dx, dy = torch.autograd.grad(out, (gate, up), grad_outputs=dout)
        # The single VJP consumes gate storage, up and dout. A decomposed
        # backward would instead have a two-input SiLU grad and a binary Mul.
        # Torch may wrap each returned gradient in a private detach clone.
        if dx._producer_name() == "clone":
            dx = dx._input(0)
        if dy._producer_name() == "clone":
            dy = dy._input(0)
        assert dx._producer_name() == dy._producer_name() == "fast_silu"
        assert len(dx._inputs()) == len(dy._inputs()) == 3
        assert [v.id for v in dx._inputs()] == [v.id for v in dy._inputs()]
        dx.sync()
        assert dy.is_finished


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("temporary", [False, True])
def test_late_tensor_hooks_materialize_paired_gradient(reverse, temporary):
    gate = torch.zeros(128, device="cuda", requires_grad=True)
    up = torch.full_like(gate, 2.0, requires_grad=True)
    if temporary:
        zero = torch.zeros_like(gate)
        out = up * F.silu(gate + zero) if reverse else F.silu(gate + zero) * up
        assert out._producer_name() == "fast_silu"
    else:
        out = up * F.silu(gate) if reverse else F.silu(gate) * up

    seen = {}

    def materialize(name):
        def hook(g):
            g.sync(device_sync=True)
            seen[name] = g.detach().cpu().numpy()
        return hook

    h_up = up.register_hook(materialize("up"))
    h_gate = gate.register_hook(materialize("gate"))
    try:
        out.sum().backward()
    finally:
        h_gate.remove()
        h_up.remove()
    np.testing.assert_array_equal(seen["up"], 0)
    np.testing.assert_array_equal(seen["gate"], 1)
    np.testing.assert_array_equal(gate.grad.detach().cpu().numpy(), 1)


@pytest.mark.parametrize("via_data", [False, True])
@pytest.mark.parametrize("leaf", [False, True])
def test_held_gate_mutation_preserves_activation(via_data, leaf):
    x = torch.zeros(128, device="cuda", requires_grad=True)
    gate = x if leaf else x + x
    up = torch.ones_like(x, requires_grad=True)
    out = F.silu(gate) * up
    assert out._producer_name() != "fast_silu"
    out.sync()
    with torch.no_grad():
        if via_data:
            gate.data.add_(1)
        else:
            gate.add_(1)
    np.testing.assert_array_equal(gate.detach().cpu().numpy(), 1)
    dy, = torch.autograd.grad(out.sum(), (up,))
    np.testing.assert_array_equal(dy.detach().cpu().numpy(), 0)


@pytest.mark.parametrize("temporary", [False, True])
def test_mixed_derivative_visits_original_silu_hook(temporary):
    gate = torch.zeros(128, device="cuda", requires_grad=True)
    up = torch.ones_like(gate, requires_grad=True)
    if temporary:
        out = F.silu(gate + gate) * up
        assert out._producer_name() == "fast_silu"
    else:
        out = F.silu(gate) * up
    activation = out.grad_fn.next_functions[0][0]
    seen = []

    def hook(inputs, outputs):
        seen.append(inputs[0])
        return (inputs[0] * 3,)

    handle = activation.register_hook(hook)
    try:
        dy, = torch.autograd.grad(out.sum(), (up,), create_graph=True)
        mixed, = torch.autograd.grad(dy.sum(), (gate,))
    finally:
        handle.remove()
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0].detach().cpu().numpy(), 0.5)
    np.testing.assert_array_equal(mixed.detach().cpu().numpy(), 3 if temporary else 1.5)


def test_native_activation_alias_keeps_its_gradient_edge():
    gate = torch.ones(128, device="cuda", requires_grad=True)
    up = torch.full_like(gate, 2, requires_grad=True)
    saved = []

    def keep_alias(s):
        saved.append(s._alias())
        return s

    out = keep_alias(F.silu(gate + gate)) * up
    assert out._producer_name() != "fast_silu"
    ds, = torch.autograd.grad(out.sum(), (saved[0],))
    np.testing.assert_array_equal(ds.detach().cpu().numpy(), 2)


def test_silu_backward_uses_unpacked_gate():
    gate = torch.ones(128, device="cuda", requires_grad=True)
    seen = []

    def unpack(t):
        seen.append(t)
        return torch.zeros_like(t)

    with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), unpack):
        out = F.silu(gate)
        assert out._producer_name() == "fast_silu"
    out.sum().backward()
    assert len(seen) == 1
    np.testing.assert_array_equal(gate.grad.detach().cpu().numpy(), 0.5)


def test_shared_activation_accumulates_before_silu_derivative():
    x = torch.zeros(128, device="cuda", requires_grad=True)
    up = torch.full_like(x, 2.0, requires_grad=True)
    out = F.silu(x + torch.zeros_like(x)) * up
    assert out._producer_name() == "fast_silu"
    dy, = torch.autograd.grad(out.sum(), (up,), create_graph=True)
    dx, du = torch.autograd.grad(out + dy, (x, up), grad_outputs=torch.ones_like(out))
    np.testing.assert_array_equal(dx.detach().cpu().numpy(), 1.5)
    np.testing.assert_array_equal(du.detach().cpu().numpy(), 0)


def test_packed_silu_survives_hook_scope_before_mul():
    def activation(x):
        with torch.autograd.graph.saved_tensors_hooks(
            lambda t: tuple(t.shape),
            lambda shape: torch.zeros(shape, device="cuda"),
        ):
            return F.silu(x + x)

    x = torch.full((128,), 0.5, device="cuda", requires_grad=True)
    up = torch.full_like(x, 2.0, requires_grad=True)
    out = activation(x) * up
    dx, du = torch.autograd.grad(out.sum(), (x, up))
    # The gate derivative uses the unpacked zero. Mul saved the real SiLU.
    np.testing.assert_array_equal(dx.detach().cpu().numpy(), 2)
    np.testing.assert_allclose(du.detach().cpu().numpy(), 1 / (1 + np.exp(-1.0)), rtol=1e-6)


@pytest.mark.parametrize("modify", [False, True])
def test_silu_unpacked_value_keeps_original_history(modify):
    x = torch.zeros(128, device="cuda", requires_grad=True)
    if modify:
        with torch.no_grad():
            x.fill_(1)
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: t.detach(), lambda t: torch.zeros_like(t) if modify else t,
    ):
        out = F.silu(x)
    dx, = torch.autograd.grad(out.sum(), (x,), create_graph=True)
    dxx, = torch.autograd.grad(dx.sum(), (x,))
    np.testing.assert_array_equal(dx.detach().cpu().numpy(), 0.5)
    np.testing.assert_array_equal(dxx.detach().cpu().numpy(), 0.5)
