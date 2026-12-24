"""Gradient mode decorators retain method metadata and multi-device clipping works."""
import functools
import inspect

import numpy as np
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


def test_multi_device_grad_norm_and_clip_with_cpu_and_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for CPU+CUDA multi-device grad norm test")
    p_cpu = torch.nn.Parameter(torch.ones(2, device="cpu"))
    p_gpu = torch.nn.Parameter(torch.ones(2, device="cuda"))
    p_cpu.grad = torch.tensor([3.0, 0.0], device="cpu")
    p_gpu.grad = torch.tensor([0.0, 4.0], device="cuda")
    total = torch.nn.utils.clip_grad_norm_([p_cpu, p_gpu], max_norm=2.5)
    np.testing.assert_allclose(float(total.item()), 5.0, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(p_cpu.grad.cpu().numpy(), [1.5, 0.0], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(p_gpu.grad.cpu().numpy(), [0.0, 2.0], rtol=1e-5, atol=1e-5)
