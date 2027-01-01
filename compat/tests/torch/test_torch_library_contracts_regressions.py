"""Regression tests for torch.library dispatch priority (#19311), custom_op contract (#19312), and registration validation (#19313)."""

from uuid import uuid4
import pytest
import torch
from jittor.compat.transaction import release_runtime_hooks, runtime_hook


def _ns(prefix="jt_lib_reg"):
    return f"{prefix}_{uuid4().hex[:10]}"


def _devices():
    return ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)


class _TripleFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x * 3.0

    @staticmethod
    def backward(ctx, g):
        return g * 7.0


@pytest.mark.parametrize("device", _devices())
def test_dispatch_key_autograd_precedence_over_backend_and_cea(device):
    dev_key = device.upper()
    auto_dev_key = "Autograd" + dev_key

    # A: Backend + Autograd + Autograd<Dev> -> Autograd<Dev>/Autograd wins in all grad modes
    ns_a = _ns("disp_a")
    lib_a = torch.library.Library(ns_a, "DEF")
    lib_a.define("op(Tensor x) -> Tensor")
    lib_a.impl("op", lambda x: x * 2.0, dev_key)
    lib_a.impl("op", lambda x: _TripleFn.apply(x), "Autograd")
    lib_a.impl("op", lambda x: _TripleFn.apply(x), auto_dev_key)

    op_a = getattr(torch.ops, ns_a).op
    plain = torch.tensor([1.0], device=device)
    assert op_a(plain).tolist() == [3.0]
    with torch.no_grad():
        assert op_a(plain).tolist() == [3.0]

    grad_in = torch.tensor([1.0], device=device, requires_grad=True)
    out = op_a(grad_in)
    assert out.tolist() == [3.0]
    out.sum().backward()
    assert grad_in.grad.tolist() == [7.0]

    # B: CompositeExplicitAutograd vs Autograd -> Autograd wins
    ns_b = _ns("disp_b")
    lib_b = torch.library.Library(ns_b, "DEF")
    lib_b.define("mixed(Tensor x) -> Tensor")
    lib_b.impl("mixed", lambda x: x + 2.0, "CompositeExplicitAutograd")
    lib_b.impl("mixed", lambda x: x + 200.0, "Autograd")
    assert getattr(torch.ops, ns_b).mixed(grad_in).tolist() == [201.0]

    # C: Backend vs Autograd<Dev> -> Autograd<Dev> wins
    ns_c = _ns("disp_c")
    lib_c = torch.library.Library(ns_c, "DEF")
    lib_c.define("adev(Tensor x) -> Tensor")
    lib_c.impl("adev", lambda x: x + 3.0, dev_key)
    lib_c.impl("adev", lambda x: x + 30.0, auto_dev_key)
    assert getattr(torch.ops, ns_c).adev(grad_in).tolist() == [31.0]

    # D: CompositeImplicitAutograd interactions with Autograd and Backend/CEA
    ns_d1 = _ns("disp_cim_only")
    ld1 = torch.library.Library(ns_d1, "DEF")
    ld1.define("f(Tensor x) -> Tensor")
    ld1.impl("f", lambda x: x + 20.0, "CompositeImplicitAutograd")
    ld1.impl("f", lambda x: x + 100.0, "Autograd")
    assert getattr(torch.ops, ns_d1).f(plain).tolist() == [21.0]

    ns_d2 = _ns("disp_cim_backend")
    ld2 = torch.library.Library(ns_d2, "DEF")
    ld2.define("f(Tensor x) -> Tensor")
    ld2.impl("f", lambda x: x + 1.0, dev_key)
    ld2.impl("f", lambda x: x + 20.0, "CompositeImplicitAutograd")
    ld2.impl("f", lambda x: x + 100.0, "Autograd")
    assert getattr(torch.ops, ns_d2).f(plain).tolist() == [101.0]


@pytest.mark.parametrize("device", _devices())
def test_custom_op_full_contract_validation_schema_aliasing_autograd_and_register_kernel(device):
    def _inc(x: torch.Tensor) -> torch.Tensor:
        return x + 1.0

    def _no_annot(x):
        return x + 1.0

    # 1. Registration-time argument & schema validation
    ns = _ns("co")
    with pytest.raises(TypeError, match="mutates_args"):
        torch.library.custom_op(f"{ns}::missing_mut", _inc)
    with pytest.raises(ValueError, match="Parameter x must have a type annotation"):
        torch.library.custom_op(f"{ns}::no_annot", _no_annot, mutates_args=())
    with pytest.raises(ValueError, match="in mutates_args were not found"):
        torch.library.custom_op(f"{ns}::bad_mut", _inc, mutates_args=("y",))
    with pytest.raises(ValueError, match="mutates_args must either be a sequence"):
        torch.library.custom_op(f"{ns}::str_mut", _inc, mutates_args="x")
    assert not hasattr(getattr(torch.ops, ns), "no_annot")

    # 2. Inferred schema & default pt2_compliant_tag
    def _add(x: torch.Tensor, y: torch.Tensor, alpha: float = 2.0) -> torch.Tensor:
        return x + y * alpha

    torch.library.custom_op(f"{ns}::add", _add, mutates_args=())
    add_op = getattr(torch.ops, ns).add.default
    assert str(add_op._schema) == f"{ns}::add(Tensor x, Tensor y, float alpha=2.) -> Tensor"
    assert tuple(t.name for t in add_op.tags) == ("pt2_compliant_tag",)

    def _mut_none(x: torch.Tensor) -> None:
        x.add_(1.0)

    c_mut_none = torch.library.custom_op(f"{ns}::mut_none", _mut_none, mutates_args=("x",))
    assert str(getattr(torch.ops, ns).mut_none.default._schema) == f"{ns}::mut_none(Tensor(a0!) x) -> ()"
    buf = torch.tensor([1.0], device=device)
    assert c_mut_none(buf) is None
    assert buf.tolist() == [2.0]

    # 3. Runtime output-input identity, view alias, and mutated-input return rejection
    c_alias = torch.library.custom_op(
        f"{ns}::alias", lambda x: x, mutates_args=(), schema="(Tensor x) -> Tensor"
    )
    with pytest.raises(RuntimeError, match="must not also be an input"):
        c_alias(torch.tensor([1.0], device=device))

    def _view_alias(x: torch.Tensor) -> torch.Tensor:
        return x.view(-1)

    c_view = torch.library.custom_op(f"{ns}::view_alias", _view_alias, mutates_args=())
    with pytest.raises(RuntimeError, match="may not alias any inputs"):
        c_view(torch.ones((2, 2), device=device))

    def _mut_ret(x: torch.Tensor) -> torch.Tensor:
        x.add_(1.0)
        return x

    c_mut_ret = torch.library.custom_op(f"{ns}::mut_ret", _mut_ret, mutates_args=("x",))
    with pytest.raises(RuntimeError, match="must not also be an input"):
        c_mut_ret(torch.tensor([1.0], device=device))

    # 4. Autograd contract when register_autograd is omitted vs registered
    def _sq_np(x: torch.Tensor) -> torch.Tensor:
        arr = x.detach().cpu().numpy()
        return torch.from_numpy(arr * arr).to(x.device)

    c_sq_np = torch.library.custom_op(f"{ns}::sq_np", _sq_np, mutates_args=())
    xa = torch.tensor([3.0], device=device, requires_grad=True)
    ya = c_sq_np(xa)
    assert ya.requires_grad is True

    def _sq_torch(x: torch.Tensor) -> torch.Tensor:
        return x * x

    c_sq_torch = torch.library.custom_op(f"{ns}::sq_torch", _sq_torch, mutates_args=())
    xb = torch.tensor([3.0], device=device, requires_grad=True)
    yb = c_sq_torch(xb)
    assert yb.requires_grad is True
    with pytest.raises(
        RuntimeError,
        match=rf"Trying to backward through {ns}\.sq_torch\.default but no autograd formula was registered",
    ):
        yb.sum().backward()

    c_reg = torch.library.custom_op(f"{ns}::reg", _sq_torch, mutates_args=())
    c_reg.register_autograd(lambda ctx, g: (g * 2.0,))
    xr = torch.tensor([3.0], device=device, requires_grad=True)
    c_reg(xr).sum().backward()
    assert xr.grad.tolist() == [2.0]

    # 5. device_types restriction and register_kernel override
    c_cpu = torch.library.custom_op(f"{ns}::cpu_only", _inc, mutates_args=(), device_types="cpu")
    cpu_op = getattr(torch.ops, ns).cpu_only.default
    assert cpu_op.has_kernel_for_dispatch_key("CPU") is True
    assert cpu_op.has_kernel_for_dispatch_key("CompositeExplicitAutograd") is False
    if device == "cpu":
        assert c_cpu(torch.tensor([1.0], device="cpu")).tolist() == [2.0]
    else:
        with pytest.raises(NotImplementedError):
            c_cpu(torch.tensor([1.0], device="cuda"))

    c_rk = torch.library.custom_op(f"{ns}::rk", _inc, mutates_args=())
    k1 = lambda x: x + 10.0
    k2 = lambda x: x + 20.0
    assert torch.library.register_kernel(c_rk, "cpu", k1) is k1
    assert torch.library.register_kernel(c_rk, "cpu", k2) is k2
    expected_rk = [21.0] if device == "cpu" else [2.0]
    assert c_rk(torch.tensor([1.0], device=device)).tolist() == expected_rk


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("create_graph", [False, True])
def test_registered_backward_uses_requested_grad_mode(device, create_graph):
    name = f"{_ns()}::gram"
    modes = []

    @torch.library.custom_op(name, mutates_args=())
    def gram(x: torch.Tensor) -> torch.Tensor:
        return torch.mm(x, x.t())

    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(inputs[0])

    def backward(ctx, grad):
        modes.append(torch.is_grad_enabled())
        (x,) = ctx.saved_tensors
        scale = grad + grad.t()
        if create_graph:
            return torch.mm(scale, x)
        # First-order formulas may reuse a destination with a saved input.
        return torch.mm(scale, x, out=torch.empty_like(x))

    torch.library.register_autograd(name, backward, setup_context=setup_context)
    x = torch.tensor([[1., 2.], [3., 4.]], device=device, requires_grad=True)
    loss = gram(x).sum()
    if create_graph:
        with torch.no_grad():
            (dx,) = torch.autograd.grad(loss, x, create_graph=True)
            assert not torch.is_grad_enabled()
        (ddx,) = torch.autograd.grad(dx.sum(), x)
        assert ddx.tolist() == [[4., 4.], [4., 4.]]
    else:
        loss.backward()
        dx = x.grad
    assert modes == [create_graph]
    assert torch.is_grad_enabled()
    assert dx.tolist() == [[8., 12.], [8., 12.]]


def test_library_registration_validation_and_deferred_impl_without_ghost_ops():
    # 1. Library kind and raw dispatch_key validation
    for bad_kind in ("BOGUS", "PLAIN"):
        with pytest.raises(ValueError, match="Unsupported kind"):
            torch.library.Library(_ns("kind"), bad_kind)

    for bad_key in ("bogus", "cpu", "CPUKEY"):
        with pytest.raises(RuntimeError, match=f"could not parse dispatch key: {bad_key}"):
            torch.library.Library(_ns("badk"), "IMPL", bad_key)

    for disallow_kind in ("DEF", "FRAGMENT"):
        with pytest.raises(RuntimeError, match=r"!dispatch_key_\.has_value\(\)"):
            torch.library.Library(_ns("defk"), disallow_kind, "CPU")

    ns_d = _ns("impl_badk")
    lib_d = torch.library.Library(ns_d, "DEF")
    lib_d.define("op(Tensor x) -> Tensor")
    with pytest.raises(RuntimeError, match="could not parse dispatch key: CPUKEY"):
        lib_d.impl("op", lambda x: x + 1.0, "CPUKEY")
    with pytest.raises(RuntimeError, match="could not parse dispatch key: cpu"):
        lib_d.impl("op", lambda x: x + 1.0, "cpu")

    # 2. define schema & tags validation leaves no ghost operators
    ns_e = _ns("badret")
    with pytest.raises(RuntimeError, match="expected ident"):
        torch.library.define(f"{ns_e}::badret", "(Tensor x) -> ")
    assert not hasattr(getattr(torch.ops, ns_e), "badret")

    ns_f = _ns("badtag")
    with pytest.raises(TypeError):
        torch.library.define(f"{ns_f}::badtag", "(Tensor x) -> Tensor", tags=(123,))
    assert not hasattr(getattr(torch.ops, ns_f), "badtag")

    # 3. Undefined operator registrations: register_fake -> RuntimeError, register_autograd -> AttributeError
    ns_g = _ns("fake_undef")
    with pytest.raises(RuntimeError, match=f"operator {ns_g}::ghost does not exist"):
        torch.library.register_fake(f"{ns_g}::ghost", lambda x: x)
    assert not hasattr(getattr(torch.ops, ns_g), "ghost")

    ns_h = _ns("auto_undef")
    with pytest.raises(AttributeError, match="has no attribute 'ghost'"):
        torch.library.register_autograd(f"{ns_h}::ghost", lambda ctx, g: (g,))
    assert not hasattr(getattr(torch.ops, ns_h), "ghost")

    # 4. Deferred torch.library.impl returns None, hides op until define, then activates (and respects transactions)
    ns_i = _ns("defer_impl")
    ret = torch.library.impl(f"{ns_i}::ghost", "CPU", lambda x: x + 7.0)
    assert ret is None
    assert not hasattr(getattr(torch.ops, ns_i), "ghost")
    assert torch.library.has_registered_op(f"{ns_i}::ghost") is False
    with pytest.raises(AttributeError, match="has no attribute 'ghost'"):
        getattr(torch.ops, ns_i).ghost(torch.tensor([1.0]))

    torch.library.define(f"{ns_i}::ghost", "(Tensor x) -> Tensor")
    assert hasattr(getattr(torch.ops, ns_i), "ghost")
    assert getattr(torch.ops, ns_i).ghost(torch.tensor([1.0], device="cpu")).tolist() == [8.0]

    # Transactional rollback of deferred impl leaves no pending state
    ns_tx = _ns("defer_tx")
    owner = f"owner_{ns_tx}"
    with runtime_hook(owner):
        assert torch.library.impl(f"{ns_tx}::op", "CPU", lambda x: x + 99.0) is None
    release_runtime_hooks(owner)
    torch.library.define(f"{ns_tx}::op", "(Tensor x) -> Tensor")
    with pytest.raises(NotImplementedError):
        getattr(torch.ops, ns_tx).op(torch.tensor([1.0], device="cpu"))
