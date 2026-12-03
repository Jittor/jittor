"""Native-derived eager mutation lowering contracts, not AOT success tests."""
import uuid
import pytest
import torch
from torch._higher_order_ops.auto_functionalize import auto_functionalized, can_auto_functionalize


@pytest.fixture
def register():
    libraries = []
    def make(schema, kernel):
        lib = torch.library.Library("mutation_lowering_" + uuid.uuid4().hex, "DEF")
        libraries.append(lib)
        lib.define("f" + schema)
        lib.impl("f", kernel, "CPU")
        return getattr(getattr(torch.ops, lib.ns), "f").default
    return make


def sample(layout, dtype):
    x = torch.arange(30, dtype=dtype, device="cpu").reshape(5, 6)
    if layout == "padded": return x[:3, :4]
    if layout == "transpose": return x.transpose(0, 1)
    if layout == "offset": return x[1:4, :4]
    if layout == "scalar": return torch.tensor(2., dtype=dtype, device="cpu")
    return x


@pytest.mark.parametrize("layout", ["dense", "padded", "transpose", "offset", "scalar"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_void_mutation_preserves_inputs_and_geometry(register, layout, dtype):
    calls = []
    def kernel(x, increment=2):
        calls.append(x)
        x.add_(increment)
    op = register("(Tensor(a!) x, int increment=2) -> ()", kernel)
    assert can_auto_functionalize(op)
    x = sample(layout, dtype)
    before = x.clone()
    out, updated = auto_functionalized(op, x=x, increment=2)
    assert out is None and len(calls) == 1 and calls[0] is updated
    assert updated is not x and updated.data_ptr() != x.data_ptr()
    assert (tuple(updated.shape), tuple(updated.stride()), updated.storage_offset()) == (
        tuple(x.shape), tuple(x.stride()), x.storage_offset())
    torch.testing.assert_close(x, before, rtol=0, atol=0)
    torch.testing.assert_close(updated, before + 2, rtol=0, atol=0)


def test_fused_add_mutable_order_and_readonly_identity(register):
    calls = []
    x = torch.tensor([1., 2.], device="cpu")
    residual = torch.tensor([3., 4.], device="cpu")
    weight = torch.tensor([2., 3.], device="cpu")
    def kernel(x, weight, residual):
        calls.append(weight)
        residual.add_(x)
        x.copy_(residual * weight)
    op = register("(Tensor(a!) x, Tensor weight, Tensor(b!) residual) -> ()", kernel)
    none, new_x, new_residual = auto_functionalized(op, residual=residual, weight=weight, x=x)
    assert none is None and calls == [weight]
    torch.testing.assert_close(new_residual, torch.tensor([4., 6.]), rtol=0, atol=0)
    torch.testing.assert_close(new_x, torch.tensor([8., 18.]), rtol=0, atol=0)
    torch.testing.assert_close(x, torch.tensor([1., 2.]), rtol=0, atol=0)
    torch.testing.assert_close(residual, torch.tensor([3., 4.]), rtol=0, atol=0)


@pytest.mark.parametrize("outputs", [1, 2])
def test_normal_outputs_precede_updated_arguments(register, outputs):
    calls = []
    def kernel(x):
        calls.append(1)
        x.add_(1)
        return x + 3 if outputs == 1 else (x + 3, x + 5)
    schema = "Tensor" if outputs == 1 else "(Tensor, Tensor)"
    op = register("(Tensor(a!) x) -> " + schema, kernel)
    x = torch.tensor([2.], device="cpu")
    result = auto_functionalized(op, x=x)
    assert len(result) == outputs + 1 and calls == [1]
    assert result[0].tolist() == [6.]
    assert result[-1].tolist() == [3.] and x.tolist() == [2.]
    if outputs == 2: assert result[1].tolist() == [8.]


def test_optional_mutable_none_and_defaults(register):
    calls = []
    def kernel(y, x=None, scale=2.):
        calls.append((x, scale))
        if x is not None: x.mul_(scale)
    op = register("(Tensor y, Tensor(a!)? x=None, float scale=2.) -> ()", kernel)
    assert auto_functionalized(op, y=torch.ones(1, device="cpu"), x=None, scale=2.) == (None, None)
    assert calls == [(None, 2.)]


def test_kernel_exception_does_not_commit_mutated_copy(register):
    calls = []
    def kernel(x):
        x.add_(10)
        calls.append(1)
        raise ValueError("kernel failure")
    op = register("(Tensor(a!) x) -> ()", kernel)
    x = torch.tensor([2.], device="cpu")
    with pytest.raises(ValueError, match="kernel failure"):
        auto_functionalized(op, x=x)
    assert x.tolist() == [2.] and calls == [1]
