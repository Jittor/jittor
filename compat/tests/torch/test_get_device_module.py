"""The active accelerator and the default tensor factory have different scopes."""
import pytest
import torch


@pytest.mark.parametrize("factory", ["cpu", "meta"])
def test_implicit_module_does_not_follow_factory_context(factory):
    accelerator = torch.accelerator.current_accelerator(check_available=True)
    expected = torch.cpu if accelerator is None else getattr(torch, accelerator.type)
    with torch.device(factory):
        assert torch.get_device_module() is expected
        assert torch.get_device_module(None) is expected
        assert torch.get_device_module(torch.device("cpu")) is torch.cpu
        assert torch.get_device_module("cuda:0") is torch.cuda
    assert torch.get_device_module() is expected


def test_current_cuda_stream_context_uses_the_cuda_module():
    if not torch.cuda.is_available() or torch.accelerator.current_accelerator().type != "cuda":
        pytest.skip("CUDA stream required")
    stream = torch.cuda.current_stream()
    with torch.device("cpu"):
        module = torch.get_device_module()
        assert module is torch.cuda
        with module.stream(stream):
            assert module.current_stream() == stream


def test_explicit_device_never_queries_the_default_accelerator(monkeypatch):
    def fail():
        raise AssertionError("queried unrelated accelerator")
    monkeypatch.setattr(torch.accelerator, "current_accelerator", fail)
    assert torch.get_device_module("cpu") is torch.cpu
    assert torch.get_device_module(torch.device("cuda", 1)) is torch.cuda
