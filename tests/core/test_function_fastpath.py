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


def test_torch_saved_version_and_detached_output(device):
    result = run_child_script(
        _TORCH, env={"JITTOR_TORCH_SHIM": "1", "REAL_TORCH_SITE": "",
                     "FUNCTION_DEVICE": device}, text=True, merge_stderr=True)
    assert result.returncode == 0, result.stdout
