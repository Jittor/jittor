"""Gradient mode decorators retain method metadata for outer tracing wrappers."""
import functools
import inspect

import pytest
import torch


def _trace(function):
    @functools.wraps(function)
    def traced(*args, **kwargs):
        return function.__qualname__, function(*args, **kwargs)
    return traced


@pytest.mark.parametrize("factory, expected", [
    (torch.no_grad, False),
    (torch.enable_grad, True),
    (torch.inference_mode, False),
])
def test_bare_method_keeps_metadata_and_gradient_mode(factory, expected):
    class Model:
        @_trace
        @factory
        def fetch(self, value: int = 4):
            """Return the active mode and an input."""
            return self, torch.is_grad_enabled(), value

    model = Model()
    original = inspect.unwrap(Model.fetch)
    assert original.__qualname__.endswith("Model.fetch")
    assert str(inspect.signature(model.fetch)) == "(value: int = 4)"
    assert model.fetch.__doc__ == original.__doc__
    with (torch.no_grad() if expected else torch.enable_grad()):
        name, result = model.fetch(7)
        assert name == original.__qualname__
        assert result == (model, expected, 7)
        assert torch.is_grad_enabled() is (not expected)


def test_bare_generator_has_metadata_without_overwriting_context_fields():
    def generate():
        yield torch.is_grad_enabled()
        yield torch.is_grad_enabled()

    generate._scope_factory = None
    generate._func = None
    wrapped = torch.no_grad(generate)
    assert wrapped.__wrapped__ is generate
    assert wrapped.__qualname__ == generate.__qualname__
    with torch.enable_grad():
        it = wrapped()
        assert next(it) is False and torch.is_grad_enabled()
        assert next(it) is False and torch.is_grad_enabled()
        it.close()
