"""Saved input identity and tape boundaries for custom backwards."""
import pytest
import jittor as jt

from _helpers import capability
from _helpers.child_process import run_child_script


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("CUDA unavailable")
    with jt.flag_scope(use_cuda=int(request.param == "cuda")):
        yield request.param


@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize("save", ["direct", "tuple", "list", "cycle"])
def test_saved_alias_and_second_derivative(device, save, sync):
    class Cube(jt.Function):
        def execute(self, x):
            self.old = x.id
            alias = x._alias()
            assert alias is not x and alias.id == x.id
            if save == "direct":
                self.saved = alias
            elif save == "cycle":
                chain = alias
                for _ in range(1200):
                    chain = (chain,)
                items = [chain]
                items.append(items)
                self.saved = {"a": items, "b": items}
                self.saved["self"] = self.saved
            else:
                values = [None, alias, x, alias, 3, x + 1]
                self.saved = tuple(values) if save == "tuple" else values
            if sync:
                jt.sync([x], device_sync=True)
                assert x.is_finished
            return x * x * x

        def grad(self, g):
            x = self.saved
            if save == "cycle":
                assert x["self"] is x and x["a"] is x["b"] is x["a"][1]
                x = x["a"][0]
                for _ in range(1200):
                    x = x[0]
            elif save != "direct":
                assert x[1] is x[3] and x[1].id == x[2].id != x[5].id
                x = x[1]
            assert self._taped_input_rebinds == {self.old: source_id}
            assert x.id == source_id
            return 3 * x * x * g

    source = jt.array([3.0])
    source_id = source.id
    with jt.flag_scope(missing_grad_error=1):
        first = jt.grad(Cube.apply(source).sum(), source)
        second = jt.grad(first.sum(), source)
    assert first.item() == 27 and second.item() == 18


def test_repeated_inputs_mixed_slots_and_stopped_output(device):
    class Product(jt.Function):
        def execute(self, x, scale, bias, y):
            self.saved = (x, y)
            self.ids = (x.id, y.id)
            return x * y * scale + bias, None, x + y

        def grad(self, g, missing, stopped):
            assert missing is stopped is None
            assert tuple(self.input_mask) == (0, -1, -2, 1)
            assert tuple(self.output_mask) == (0, -1, 1)
            x, y = self.saved
            assert x is not y and x.id == y.id
            assert len(set(self.ids)) == 2
            assert self._taped_input_rebinds == dict.fromkeys(self.ids, x.id)
            return 2 * y * g, None, None, 2 * x * g

    x = jt.array([3.0])
    out, missing, extra = Product.apply(x, 2, jt.array([1.0]).stop_grad(), x)
    assert missing is None
    extra.stop_grad()
    first = jt.grad((out + extra).sum(), x)
    second = jt.grad(first.sum(), x)
    assert out.item() == 19 and first.item() == 12 and second.item() == 4


def test_output_tape_with_no_differentiable_inputs(device):
    class Constant(jt.Function):
        def execute(self, x, scale):
            self.raw = x * scale
            self.raw.start_grad()
            return self.raw

    ctx = Constant()
    result = ctx._run_call(jt.array([2.0]).stop_grad(), 3)
    assert tuple(ctx.input_mask) == (-2, -1)
    assert tuple(ctx.output_mask) == (0,)
    assert not ctx.raw.requires_grad
    assert result.id != ctx.raw.id and result.item() == 6


@pytest.mark.parametrize("save", ["scalar", "output", "input"])
def test_inputs_are_released(device, save):
    class Scale(jt.Function):
        def execute(self, x):
            self.scale = 2
            out = self.scale * x
            if save == "input":
                self.saved = (x, x._alias())
            elif save == "output":
                self.saved = out
            return out

        def grad(self, g):
            assert ("_taped_input_rebinds" in self.__dict__) == (save == "input")
            return self.scale * g

    def step():
        x = jt.array([2.0])
        assert jt.grad(Scale.apply(x).sum(), x).item() == 2

    step()
    jt.clean()
    counters = jt.introspection.counters
    before = counters.live_vars, counters.held_vars
    for _ in range(10):
        step()
    jt.clean()
    assert (counters.live_vars, counters.held_vars) == before


# Torch installation changes global Var semantics. Exercise the real shim in
# a child so that the rest of tests/core remains a native session.
_TORCH = """
import os
import jittor as jt
import torch

assert issubclass(torch.autograd.Function, jt.Function)
device = os.environ["FUNCTION_DEVICE"]
jt.flags.use_cuda = int(device == "cuda")

class Cube(torch.autograd.Function):
    def _new_call_context(self):
        ctx = super()._new_call_context()
        ctx.custom = True
        return ctx

    @staticmethod
    def forward(ctx, x):
        assert ctx.custom and ctx.needs_input_grad == (True,)
        ctx.old = x.id
        ctx.save_for_backward(x, x._alias())
        return (x * x * x).detach()

    @staticmethod
    def backward(ctx, g):
        x, alias = ctx.saved_tensors
        assert ctx._taped_input_rebinds == {ctx.old: x.id}
        assert alias.id == x.id
        return g * 3 * alias * x

x = torch.tensor([3.], device=device, requires_grad=True)
y = Cube.apply(x)
assert y.requires_grad and y.device.type == device
first, = torch.autograd.grad(y.sum(), x, create_graph=True)
second, = torch.autograd.grad(first.sum(), x)
assert first.item() == 27 and second.item() == 18
y = Cube.apply(x)
with torch.no_grad():
    x.add_(1)
try:
    y.sum().backward()
except RuntimeError as exc:
    assert "modified by an inplace operation" in str(exc), str(exc)
else:
    raise AssertionError("saved input mutation went undetected")

class Pair(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.set_materialize_grads(False)
        aux = x + 1
        ctx.mark_non_differentiable(aux)
        return x.detach(), aux

    @staticmethod
    def backward(ctx, g, unused):
        assert unused is None
        return 5 * g

main, aux = Pair.apply(x)
assert main.requires_grad and not aux.requires_grad
assert torch.autograd.grad(main.sum(), x)[0].item() == 5
"""


def test_two_and_three_arg_fastpath_masks_second_derivative_and_lazy_views(device):
    class PairMix(jt.Function):
        def execute(self, a, b):
            self.saved = (a, b)
            return a * b + a * a

        def grad(self, g):
            a, b = self.saved
            da = g * (b + 2 * a) if isinstance(a, jt.Var) and a.requires_grad else None
            db = g * a if isinstance(b, jt.Var) and b.requires_grad else None
            return da, db

    class TripleAddMul(jt.Function):
        def execute(self, a, b, c):
            self.a = a
            self.b = b
            self.c = c
            return a * b + c * c

        def grad(self, g):
            return g * self.b, g * self.a, 2 * g * self.c

    # Zero-arg Function skips eager Module registration views, while descriptors remain accessible.
    fn = PairMix()
    assert "_modules" not in fn.__dict__
    assert "_parameters" not in fn.__dict__
    assert "_buffers" not in fn.__dict__
    assert len(fn._modules) == 0 and len(fn._parameters) == 0 and len(fn._buffers) == 0

    # 2-arg: both differentiable, including repeated input f(x, x) + 2nd derivative.
    x = jt.array([3.0])
    y = jt.array([4.0])
    dx, dy = jt.grad(PairMix.apply(x, y).sum(), [x, y])
    assert dx.item() == 10 and dy.item() == 3
    first = jt.grad(PairMix.apply(x, x).sum(), x)
    second = jt.grad(first.sum(), x)
    assert first.item() == 12 and second.item() == 4

    # 2-arg mixed masks: (diff, stopped), (stopped, diff), (diff, scalar), (stopped, scalar).
    s = jt.array([5.0]).stop_grad()
    assert jt.grad(PairMix.apply(x, s).sum(), x).item() == 11
    assert jt.grad(PairMix.apply(s, y).sum(), y).item() == 5
    assert jt.grad(PairMix.apply(x, 2.0).sum(), x).item() == 8
    out_none = PairMix.apply(s, 2.0)
    assert out_none.item() == 35

    # 3-arg: all differentiable + 2nd derivative.
    z = jt.array([2.0])
    g3 = jt.grad(TripleAddMul.apply(x, y, z).sum(), [x, y, z])
    assert [g.item() for g in g3] == [4.0, 3.0, 4.0]
    first_z = jt.grad(TripleAddMul.apply(x, y, z).sum(), z)
    second_z = jt.grad(first_z.sum(), z)
    assert first_z.item() == 4.0 and second_z.item() == 2.0

    # Custom metaclass __call__ must not be bypassed by Function.apply().
    class Configure(type):
        def __call__(cls, *args, **kwargs):
            obj = super().__call__(*args, **kwargs)
            obj.scale = 3.0
            return obj

    class MetaScale(jt.Function, metaclass=Configure):
        scale = 1.0

        def execute(self, a):
            return self.scale * a

        def grad(self, g):
            return self.scale * g

    assert MetaScale.apply(x).item() == 9.0
    assert jt.grad(MetaScale.apply(x).sum(), x).item() == 3.0

    # Custom Sequence subclass overriding __iter__ must preserve iteration order in _grad().
    class ReversedGrads(list):
        def __iter__(self):
            return list.__reversed__(self)

    class SwapIterGrad(jt.Function):
        def execute(self, a, b):
            return a + b

        def grad(self, g):
            return ReversedGrads([2.0 * g, 5.0 * g])

    ga, gb = jt.grad(SwapIterGrad.apply(x, y).sum(), [x, y])
    assert ga.item() == 5.0 and gb.item() == 2.0


def test_torch_saved_version_and_detached_output(device):
    result = run_child_script(
        _TORCH, env={"JITTOR_TORCH_SHIM": "1", "REAL_TORCH_SITE": "",
                     "FUNCTION_DEVICE": device}, text=True, merge_stderr=True)
    assert result.returncode == 0, result.stdout
