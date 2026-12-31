"""Regression suite for Batch A Autograd contracts (#19339, #19372, #19373, #19374, #19375)."""

from collections import namedtuple
import gc

import pytest
import torch
from torch.autograd import GradcheckError, gradcheck, gradgradcheck


_DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


# ---------------------------------------------------------------------------
# #19339: torch.autograd.gradcheck & gradgradcheck contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
def test_gradcheck_complex_mixed_masked_and_error_types(device):
    td = torch.device(device)
    assert issubclass(GradcheckError, RuntimeError)
    assert torch.autograd.GradcheckError is GradcheckError
    assert gradcheck.GradcheckError is GradcheckError
    assert hasattr(torch.autograd, "gradgradcheck")

    # Valid C -> R and C -> C
    z = torch.tensor([1.0 + 1.0j, 2.0 - 0.5j], dtype=torch.complex128, device=td, requires_grad=True)
    assert gradcheck(lambda x: (x * x).real.sum(), (z,))
    assert gradcheck(lambda x: x * x, (z,))

    # Mixed real + complex: valid vs detached complex (must NOT silently pass!)
    r = torch.tensor([1.0, 2.0], dtype=torch.float64, device=td, requires_grad=True)
    z2 = torch.tensor([1.0 + 1.0j, 2.0 + 0.0j], dtype=torch.complex128, device=td, requires_grad=True)
    assert gradcheck(lambda a, b: (a * a).sum() + (b * b).real.sum(), (r, z2))
    assert not gradcheck(
        lambda a, b: (a * a).sum() + (b * b).detach().real.sum(),
        (r, z2),
        raise_exception=False,
    )
    with pytest.raises(GradcheckError):
        gradcheck(lambda a, b: (a * a).sum() + (b * b).detach().real.sum(), (r, z2))

    # Dense masked=None/False/True accepted
    for masked in (None, False, True):
        assert gradcheck(lambda t: (t * t).sum(), (r,), masked=masked)

    # Error contract: ValueError on no requires_grad, AttributeError on non-Tensor output,
    # GradcheckError on numerical mismatch
    with pytest.raises(ValueError, match="requires_grad=True"):
        gradcheck(lambda t: (t * t).sum(), (torch.tensor([1, 2], dtype=torch.int64, device=td),))
    with pytest.raises(ValueError, match="requires_grad=True"):
        gradcheck(
            lambda t: (t * t).sum(),
            (torch.tensor([1.0, 2.0], dtype=torch.float64, device=td),),
            raise_exception=False,
        )
    with pytest.raises(AttributeError):
        gradcheck(lambda t: (t * t).sum().item(), (r,))

    f16 = torch.tensor([1.0, 2.0], dtype=torch.float16, device=td, requires_grad=True)
    with pytest.raises(GradcheckError):
        gradcheck(lambda t: (t * t).sum(), (f16,))

    # gradgradcheck
    x3 = torch.tensor([1.5, -2.0], dtype=torch.float64, device=td, requires_grad=True)
    assert gradgradcheck(lambda t: (t * t * t).sum(), (x3,))

    class BrokenSecondOrder(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            return x * x * x

        @staticmethod
        def backward(ctx, g):
            (xs,) = ctx.saved_tensors
            return 3.0 * xs.detach() * xs.detach() * g

    assert not gradgradcheck(BrokenSecondOrder.apply, (x3,), raise_exception=False)
    with pytest.raises(GradcheckError):
        gradgradcheck(BrokenSecondOrder.apply, (x3,))


# ---------------------------------------------------------------------------
# #19372: saved_tensors_hooks / save_on_cpu / disable_saved_tensors_hooks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
def test_saved_tensors_hooks_builtin_custom_nesting_and_disable(device):
    td = torch.device(device)

    # Parameter validation
    with pytest.raises(TypeError):
        torch.autograd.graph.saved_tensors_hooks(None, None)
    with pytest.raises(TypeError):
        torch.autograd.graph.saved_tensors_hooks(lambda t: t)
    with pytest.raises(TypeError):
        torch.autograd.graph.saved_tensors_hooks(123, lambda t: t)
    with pytest.raises(TypeError):
        torch.autograd.graph.disable_saved_tensors_hooks(123)

    # Builtin op scaling + identity + no_grad inside hooks
    events = []
    x = torch.tensor([2.0, 3.0], device=td, requires_grad=True)

    def pack_scale(t):
        events.append(("pack", t is x, bool(t.requires_grad), torch.is_grad_enabled()))
        return t * 10.0

    def unpack_scale(p):
        events.append(("unpack", bool(p.requires_grad), torch.is_grad_enabled()))
        return p

    with torch.autograd.graph.saved_tensors_hooks(pack_scale, unpack_scale):
        y = x * x
        with torch.no_grad():
            _ = x * x
        z_nosave = (x + 1.0).sum()
    (y.sum() + z_nosave).backward()
    assert events == [
        ("pack", True, True, False),
        ("pack", True, True, False),
        ("unpack", False, False),
        ("unpack", False, False),
    ]
    assert x.grad.tolist() == [41.0, 61.0]

    # Custom autograd.Function + arbitrary dict payload + autograd.grad + second derivative
    class SquareFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, val):
            ctx.save_for_backward(val)
            return val * val

        @staticmethod
        def backward(ctx, grad_out):
            (s,) = ctx.saved_tensors
            return 2.0 * s * grad_out

    x2 = torch.tensor([2.0, 3.0], device=td, requires_grad=True)
    seen = []
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: (seen.append(("p", t is x2)), {"t": t})[1],
        lambda box: (seen.append(("u", bool(box["t"].requires_grad))), box["t"])[1],
    ):
        y2 = SquareFn.apply(x2)
    (g1,) = torch.autograd.grad(y2.sum(), (x2,), create_graph=True)
    (g2,) = torch.autograd.grad(g1.sum(), (x2,))
    assert seen == [("p", True), ("u", True)]
    assert g1.tolist() == [4.0, 6.0]
    assert g2.tolist() == [2.0, 2.0]

    # Exception propagation in pack and unpack
    x3 = torch.tensor([2.0, 3.0], device=td, requires_grad=True)
    with pytest.raises(ValueError, match="boom-pack"):
        with torch.autograd.graph.saved_tensors_hooks(
            lambda t: (_ for _ in ()).throw(ValueError("boom-pack")),
            lambda p: p,
        ):
            _ = x3 * x3

    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: "TOKEN",
        lambda p: (_ for _ in ()).throw(ValueError(f"boom-unpack-{p}")),
    ):
        y3 = x3 * x3
    with pytest.raises(ValueError, match="boom-unpack-TOKEN"):
        y3.sum().backward()
    del y3
    gc.collect()

    # Nesting + disable_saved_tensors_hooks semantics
    log = []
    x4 = torch.tensor([2.0, 3.0], device=td, requires_grad=True)
    with torch.autograd.graph.disable_saved_tensors_hooks("no-outer-ok"):
        y_ok = x4 * x4
    assert y_ok.tolist() == [4.0, 9.0]

    with pytest.raises(RuntimeError, match="blocked"):
        with torch.autograd.graph.disable_saved_tensors_hooks("blocked"):
            with torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
                pass

    x5 = torch.tensor([2.0, 3.0], device=td, requires_grad=True)
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: (log.append("outer_p"), t * 2.0)[1],
        lambda p: (log.append("outer_u"), p)[1],
    ):
        ya = x5 * x5
        with torch.autograd.graph.saved_tensors_hooks(
            lambda t: (log.append("inner_p"), t * 5.0)[1],
            lambda p: (log.append("inner_u"), p)[1],
        ):
            yb = x5 * x5
        with pytest.raises(RuntimeError, match="off-here"):
            with torch.autograd.graph.disable_saved_tensors_hooks("off-here"):
                _ = x5 * x5
        yc = x5 * x5
    with torch.autograd.graph.disable_saved_tensors_hooks("unpack-still-ok"):
        (ya.sum() + yb.sum() + yc.sum()).backward()
    assert log == [
        "outer_p", "outer_p",
        "inner_p", "inner_p",
        "outer_p", "outer_p",
        "outer_u", "outer_u",
        "inner_u", "inner_u",
        "outer_u", "outer_u",
    ]
    assert x5.grad.tolist() == [36.0, 54.0]

    # save_on_cpu (including real CPU offload when device == cuda)
    x6 = torch.tensor([2.0, 3.0], device=td, requires_grad=True)
    cm = torch.autograd.graph.save_on_cpu()
    orig_pack = cm.pack_hook
    packed_devices = []

    def spy_pack(t):
        res = orig_pack(t)
        packed_devices.append(res[1].device.type)
        return res

    cm.pack_hook = spy_pack
    with cm:
        y6 = torch.relu(x6 * x6)
    y6.sum().backward()
    assert all(d == "cpu" for d in packed_devices) and len(packed_devices) >= 2
    assert x6.grad.tolist() == [4.0, 6.0]


# ---------------------------------------------------------------------------
# #19373: autograd.Function static vjp / jvp & setup_context wiring
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
def test_function_static_vjp_jvp_and_setup_context(device):
    td = torch.device(device)
    assert torch.autograd.Function.vjp is torch.autograd.Function.backward
    assert callable(torch.autograd.Function.jvp)

    class VjpSetupWithDefault(torch.autograd.Function):
        @staticmethod
        def forward(x, scale=3.0):
            return x * x * scale

        @staticmethod
        def setup_context(ctx, inputs, output):
            x, scale = inputs
            ctx.save_for_backward(x)
            ctx.scale = scale

        @staticmethod
        def vjp(ctx, grad_output):
            (x,) = ctx.saved_tensors
            return 2.0 * ctx.scale * x * grad_output, None

    x = torch.tensor([2.0, 3.0], device=td, requires_grad=True)
    y = VjpSetupWithDefault.apply(x)
    assert y.requires_grad and y.grad_fn is not None
    (gx,) = torch.autograd.grad(y.sum(), (x,))
    assert gx.tolist() == [12.0, 18.0]

    class VjpLegacy(torch.autograd.Function):
        @staticmethod
        def forward(ctx, val):
            ctx.save_for_backward(val)
            return val * val

        @staticmethod
        def vjp(ctx, grad_output):
            (val,) = ctx.saved_tensors
            return 2.0 * val * grad_output

    y_leg = VjpLegacy.apply(x)
    (gx_leg,) = torch.autograd.grad(y_leg.sum(), (x,))
    assert gx_leg.tolist() == [4.0, 6.0]

    class JvpOnly(torch.autograd.Function):
        @staticmethod
        def forward(val):
            return val * val

        @staticmethod
        def setup_context(ctx, inputs, output):
            pass

        @staticmethod
        def jvp(ctx, grad_input):
            return 2.0 * grad_input

    y_jvp = JvpOnly.apply(x)
    assert y_jvp.requires_grad and y_jvp.grad_fn is not None
    with pytest.raises(
        NotImplementedError,
        match="You must implement either the backward or vjp method",
    ):
        torch.autograd.grad(y_jvp.sum(), (x,))

    class ConflictSetup(torch.autograd.Function):
        @staticmethod
        def forward(ctx, val):
            return val

        @staticmethod
        def setup_context(ctx, inputs, output):
            pass

        @staticmethod
        def vjp(ctx, g):
            return g

    with pytest.raises(TypeError):
        ConflictSetup.apply(x)


# ---------------------------------------------------------------------------
# #19374: Tensor.grad_fn & torch.autograd.graph.Node contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
def test_grad_fn_node_contract_and_hooks(device):
    td = torch.device(device)
    Node = torch.autograd.graph.Node

    with pytest.raises(TypeError):
        Node()

    x = torch.tensor([2.0, 3.0], device=td, requires_grad=True)
    node = (x * x).grad_fn
    gc.collect()
    assert type(node).__name__ == "MulBackward0"
    assert isinstance(node, Node)
    assert callable(node.name) and node.name() == "MulBackward0"
    assert tuple((type(n).__name__, idx) for n, idx in node.next_functions) == (
        ("AccumulateGrad", 0),
        ("AccumulateGrad", 0),
    )
    assert node.next_functions[0][0].variable is x

    # Cached identity & metadata persistence
    z = x * 3.0
    n1 = z.grad_fn
    n1.metadata["k"] = "v"
    assert z.grad_fn is n1
    assert z.grad_fn.metadata == {"k": "v"}
    assert isinstance(n1._sequence_nr(), int)
    assert n1.requires_grad is True

    # Canonical node names across ops
    m = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=td, requires_grad=True)
    e = torch.tensor([2.0, 3.0], device=td, requires_grad=True)
    assert torch.sin(x).grad_fn.name() == "SinBackward0"
    assert (m @ m).grad_fn.name() == "MmBackward0"
    assert x.sum().grad_fn.name() == "SumBackward0"
    assert torch.relu(x).grad_fn.name() == "ReluBackward0"
    assert (x ** 2).grad_fn.name() == "PowBackward0"
    assert len((x ** 2).grad_fn.next_functions) == 1
    assert (x ** e).grad_fn.name() == "PowBackward1"
    assert x.expand(2, 2).grad_fn.name() == "ExpandBackward0"
    assert x.expand(2).grad_fn.name() == "ExpandBackward0"

    # Leaf AccumulateGrad
    acc = torch.autograd.graph._get_grad_fn_or_grad_acc(x)
    assert type(acc).__name__ == "AccumulateGrad"
    assert isinstance(acc, Node)
    assert acc.next_functions == ()
    assert acc.variable is x

    # Node register_hook & register_prehook + RemovableHandle.remove()
    a = torch.tensor([2.0, 3.0], device=td, requires_grad=True)
    b = torch.tensor([3.0, 4.0], device=td, requires_grad=True)
    prod = a * b
    seen_post = []
    seen_pre = []

    h_pre = prod.grad_fn.register_prehook(
        lambda gos: (seen_pre.append([t.tolist() for t in gos]), tuple(t * 2.0 for t in gos))[1]
    )
    h_post = prod.grad_fn.register_hook(
        lambda gis, gos: (
            seen_post.append(([t.tolist() for t in gis], [t.tolist() for t in gos])),
            tuple(t * 5.0 for t in gis),
        )[1]
    )
    assert type(h_post).__name__ == "RemovableHandle"
    prod.sum().backward(retain_graph=True)
    assert seen_pre == [[[1.0, 1.0]]]
    assert seen_post == [([[6.0, 8.0], [4.0, 6.0]], [[2.0, 2.0]])]
    assert a.grad.tolist() == [30.0, 40.0]
    assert b.grad.tolist() == [20.0, 30.0]

    h_pre.remove()
    h_post.remove()
    a.grad = None
    b.grad = None
    prod.sum().backward()
    assert len(seen_pre) == 1 and len(seen_post) == 1
    assert a.grad.tolist() == [3.0, 4.0]
    assert b.grad.tolist() == [2.0, 3.0]


# ---------------------------------------------------------------------------
# #19375: autograd.Function forward containers & backward return validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
def test_function_forward_containers_and_backward_validation(device):
    td = torch.device(device)
    Pair = namedtuple("Pair", ["a", "b"])

    class TupleOut(torch.autograd.Function):
        @staticmethod
        def forward(ctx, val):
            return (val * val, val * 3.0)

        @staticmethod
        def backward(ctx, g0, g1):
            return 2.0 * g0 + 3.0 * g1

    class NamedTupleOut(torch.autograd.Function):
        @staticmethod
        def forward(ctx, val):
            return Pair(val * val, val * 3.0)

        @staticmethod
        def backward(ctx, g0, g1):
            return 2.0 * g0 + 3.0 * g1

    class ListOut(torch.autograd.Function):
        @staticmethod
        def forward(ctx, val):
            return [val * val, val * 3.0]

        @staticmethod
        def backward(ctx, *gs):
            return gs[0]

    x = torch.tensor([2.0, 3.0], device=td, requires_grad=True)
    yt = TupleOut.apply(x)
    assert type(yt) is tuple
    assert len(yt + (yt[0],)) == 3
    with torch.no_grad():
        assert type(TupleOut.apply(x)) is tuple
    assert type(TupleOut.apply(x.detach())) is tuple
    yt[0].sum().backward()
    assert x.grad.tolist() == [2.0, 2.0]

    yn = NamedTupleOut.apply(x)
    assert type(yn) is tuple and not isinstance(yn, Pair)

    yl = ListOut.apply(x)
    assert type(yl) is list
    assert (yl[0].requires_grad, yl[1].requires_grad) == (False, False)
    with pytest.raises(RuntimeError, match="does not require grad"):
        yl[0].sum().backward()

    # Namedtuple backward return is accepted
    class NamedTupleBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, a, b):
            return a * b

        @staticmethod
        def backward(ctx, g):
            return Pair(g * 2.0, g * 3.0)

    xa = torch.tensor([2.0, 3.0], device=td, requires_grad=True)
    xb = torch.tensor([4.0, 5.0], device=td, requires_grad=True)
    NamedTupleBackward.apply(xa, xb).sum().backward()
    assert (xa.grad.tolist(), xb.grad.tolist()) == ([2.0, 2.0], [3.0, 3.0])

    # List backward return is rejected (2-input arity first, 1-input type check)
    class ListBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, a, b):
            return a * b

        @staticmethod
        def backward(ctx, g):
            return [g * 2.0, g * 3.0]

    class SingleListBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, a):
            return a * 2.0

        @staticmethod
        def backward(ctx, g):
            return [g * 2.0, None]

    with pytest.raises(
        RuntimeError,
        match=r"function ListBackwardBackward returned an incorrect number of gradients \(expected 2, got 1\)",
    ):
        ListBackward.apply(xa, xb).sum().backward()

    with pytest.raises(RuntimeError, match=r"expected Variable or None \(got list\)"):
        SingleListBackward.apply(xa).sum().backward()

    # Complex gradient for real input rejected across backward() and autograd.grad()
    class ComplexBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, a):
            return a * a

        @staticmethod
        def backward(ctx, g):
            return torch.complex(2.0 * g, g)

    xc = torch.tensor([2.0, 3.0], device=td, requires_grad=True)
    with pytest.raises(RuntimeError, match="input_is_complex == grad_is_complex"):
        ComplexBackward.apply(xc).sum().backward()
    with pytest.raises(RuntimeError, match="input_is_complex == grad_is_complex"):
        torch.autograd.grad(ComplexBackward.apply(xc).sum(), (xc,))
