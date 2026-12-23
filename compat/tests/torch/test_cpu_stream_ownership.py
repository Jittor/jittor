"""CPU device state belongs to its registry and the calling thread."""
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType

import pytest
import torch

from jittor.compat.torch.context import InstallContext, ModuleRegistry
from jittor.compat.torch.installers import cpu


def test_install_cpu_in_detached_registry_without_accelerator_bindings():
    root = ModuleType("torch")
    ambient = ModuleType("torch.cpu")
    ambient.marker = object()
    modules = {"torch": root, "torch.cpu": ambient}
    registry = ModuleRegistry(root, modules)
    context = InstallContext(root, registry)
    amp = ModuleType("torch.cpu.amp")
    registry.publish("torch.cpu.amp", amp, bind_parent=False)
    cpu.install(context)
    published = root.cpu
    assert published is modules["torch.cpu"] and published is not ambient
    assert published.amp is amp and not hasattr(published, "marker")
    assert not hasattr(ambient, "Stream")
    assert not hasattr(root, "cuda") and "torch.cuda" not in modules
    cpu.install(context)
    assert root.cpu is published and torch.cpu is not published
    assert published.is_available() and published.is_initialized()
    assert published.current_device() == "cpu" and published.device_count() == 1
    assert published.synchronize() is None


def test_nested_selection_exception_and_thread_isolation():
    default = torch.cpu.current_stream()
    selected = torch.cpu.Stream()
    nested = torch.cpu.Stream()
    context = torch.cpu.stream(selected)
    with ThreadPoolExecutor(max_workers=1) as worker:
        with context:
            assert torch.cpu.current_stream() is selected
            assert worker.submit(torch.cpu.current_stream).result(timeout=5) is default
            with torch.cpu.stream(None), context:
                assert torch.cpu.current_stream() is selected
            with pytest.raises(RuntimeError, match="scope"):
                with torch.cpu.stream(nested):
                    assert torch.cpu.current_stream() is nested
                    raise RuntimeError("scope")
            assert torch.cpu.current_stream() is selected
        assert torch.cpu.current_stream() is default


def test_cpu_events_are_synchronous():
    stream = torch.cpu.Stream(priority=0)
    event = torch.cpu.Event()
    event.record(stream)
    event.wait()
    stream.wait_stream(torch.cpu.current_stream())
    stream.wait_event(event)
    assert stream.record_event() is None
    assert event.query()
    assert event.synchronize() is None
