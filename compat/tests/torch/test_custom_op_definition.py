"""The exported definition is the executable object returned by custom_op."""
import inspect
import uuid
import pytest
import torch
from torch._library.custom_ops import CustomOpDef


@pytest.fixture
def definition():
    name = "r77_" + uuid.uuid4().hex + "::increment"
    @torch.library.custom_op(name, mutates_args=())
    def increment(value: torch.Tensor) -> torch.Tensor:
        return value + 1
    return increment


def test_definition_is_a_real_type_and_union_member(definition):
    assert inspect.isclass(CustomOpDef)
    assert isinstance(definition, CustomOpDef)
    union = torch._ops.OpOverload | torch._ops.OpOverloadPacket | CustomOpDef
    assert isinstance(definition, union)


def test_definition_executes_real_registered_kernel(definition):
    assert definition(torch.tensor([2.0], device="cpu")).tolist() == [3.0]
    assert definition._qualname.endswith("::increment")


def test_registered_cpu_kernel_is_used_by_definition_and_dispatcher(definition):
    @definition.register_kernel("cpu")
    def cpu(value):
        return value + 5
    value = torch.tensor([2.0], device="cpu")
    assert definition(value).tolist() == [7.0]
    namespace, name = definition._qualname.split("::")
    assert getattr(getattr(torch.ops, namespace), name)(value).tolist() == [7.0]


def test_fake_registration_does_not_replace_real_computation(definition):
    @definition.register_fake
    def fake(value):
        return torch.empty_like(value)
    assert definition(torch.tensor([2.0], device="cpu")).tolist() == [3.0]


def test_registered_kernel_exceptions_are_not_swallowed(definition):
    @definition.register_kernel("cpu")
    def broken(value):
        raise ValueError("real-kernel-error")
    with pytest.raises(ValueError, match="real-kernel-error"):
        definition(torch.tensor([2.0], device="cpu"))


def test_unknown_capability_is_not_fabricated(definition):
    with pytest.raises(AttributeError):
        definition.this_is_not_a_custom_operator_capability()
