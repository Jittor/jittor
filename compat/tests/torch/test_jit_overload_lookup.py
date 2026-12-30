"""Eager method overloads retain the Python declarations on the active frontend."""

import torch


class _EagerContract:
    @torch.jit._overload_method
    def forward(self, value: int) -> int:
        pass

    @torch.jit._overload_method
    def forward(self, value: str) -> str:
        ...

    def forward(self, value):
        return value + value


def test_installed_jit_registers_declarations_and_keeps_the_implementation():
    method = _EagerContract.forward
    lookup = torch.jit._get_overloaded_methods
    declarations = lookup(method, _EagerContract)
    assert declarations is lookup(method, _EagerContract)
    assert [item.__annotations__["value"] for item in declarations] == [int, str]
    assert all(item is not method for item in declarations)
    assert _EagerContract().forward(3) == 6
    assert _EagerContract().forward("ab") == "abab"
