"""Overload decorators register validated declarations, never a fake script."""
from typing import List
import pytest
import torch
from torch import _jit_internal as internal


class Declared(torch.nn.Module):
    @torch.jit._overload_method
    def forward(self, value: torch.Tensor) -> torch.Tensor:
        pass
    @torch.jit._overload_method
    def forward(self, value: List[torch.Tensor]) -> torch.Tensor:
        ...
    def forward(self, value):
        return value[0] + 1 if isinstance(value, list) else value * 2


@pytest.fixture(scope="module")
def free_overload():
    @torch.jit._overload
    def free_overload(value: int) -> int:
        pass


    @torch.jit._overload
    def free_overload(value: float) -> float:
        ...


    def free_overload(value):
        return value + 1
    return free_overload


def invalid_declaration(value: int) -> int:
    return value + 1


def test_method_declarations_keep_order_annotations_and_real_eager_execution():
    overloads = internal._get_overloaded_methods(Declared.forward, Declared)
    assert len(overloads) == 2
    assert overloads[0].__annotations__['value'] is torch.Tensor
    assert overloads[1].__annotations__['value'] == List[torch.Tensor]
    value = torch.tensor([1.0, 2.0], device='cpu')
    assert Declared()(value).tolist() == [2.0, 4.0]
    assert Declared()([value]).tolist() == [2.0, 3.0]


def test_function_declarations_are_registered_without_replacing_eager_implementation(free_overload):
    declarations = internal._get_fn_overloads(internal._qualified_name(free_overload))
    assert len(declarations) == 2
    assert [fn.__annotations__['value'] for fn in declarations] == [int, float]
    assert free_overload(2) == 3
    assert free_overload(2.5) == 3.5


@pytest.mark.parametrize('decorator', [torch.jit._overload, torch.jit._overload_method])
def test_invalid_executable_body_is_rejected(decorator):
    with pytest.raises(RuntimeError, match='Only `pass` statement or `...`'):
        decorator(invalid_declaration)


def test_unknown_declarations_are_not_fabricated():
    assert internal._get_fn_overloads(internal._qualified_name(invalid_declaration)) is None
    assert internal._get_overloaded_methods(invalid_declaration, Declared) is None
    assert internal._get_overloaded_methods(object(), Declared) is None


def test_non_function_declaration_rejected():
    with pytest.raises(TypeError):
        torch.jit._overload(5)


def test_clear_function_declarations():
    def temporary(value: int) -> int:
        pass
    assert torch.jit._overload(temporary) is temporary
    name = internal._qualified_name(temporary)
    assert internal._get_fn_overloads(name) == [temporary]
    internal._clear_fn_overloads(name)
    assert internal._get_fn_overloads(name) is None
    with pytest.raises(KeyError):
        internal._clear_fn_overloads(name)


def test_compilation_does_not_claim_eager_identity_as_a_script_artifact(free_overload):
    if hasattr(torch, '_torch_compat_install_context'):
        with pytest.raises(NotImplementedError, match='overload declarations'):
            torch.jit.script(Declared())
        with pytest.raises(NotImplementedError, match='overload declarations'):
            torch.jit.script(free_overload)
        with pytest.raises(NotImplementedError, match='overload declarations'):
            torch.jit.trace(Declared(), torch.tensor([1.0]))
    else:
        compiled = torch.jit.script(Declared())
        assert compiled.forward__0(torch.tensor([1.0, 2.0])).tolist() == [2.0, 4.0]
        assert compiled.forward__1([torch.tensor([1.0, 2.0])]).tolist() == [2.0, 3.0]


def test_inherited_overloads_keep_eager_behavior_and_cannot_fake_a_script():
    class Inherited(Declared):
        pass
    assert Inherited()(torch.tensor([2.0])).tolist() == [4.0]
    if hasattr(torch, '_torch_compat_install_context'):
        with pytest.raises(NotImplementedError, match='overload declarations'):
            torch.jit.script(Inherited())
