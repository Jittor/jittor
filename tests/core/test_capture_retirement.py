"""All capture owners must stop using the runtime before device teardown."""
from contextvars import ContextVar
from types import SimpleNamespace

import pytest

from jittor._runtime import graph_replay, graphed_module, step_capture


@pytest.fixture(params=[
    graph_replay.GraphReplay, step_capture.StepCapture, graphed_module.GraphedModule,
])
def finalize(request):
    # GraphedModule normally binds these imports in its constructor. Use the
    # real finalizer with an observable invalidate method and no device handles.
    if request.param is graphed_module.GraphedModule:
        graphed_module._bind_runtime()
    return request.param.__del__


def test_gc_isolates_reentrant_context_changes(finalize):
    frontend = ContextVar("frontend", default="outer")
    calls = []

    def invalidate():
        calls.append(frontend.get())
        frontend.set("inner")
        raise RuntimeError("partly constructed capture")

    finalize(SimpleNamespace(invalidate=invalidate))
    assert calls == ["outer"]
    assert frontend.get() == "outer"


@pytest.mark.parametrize("phase", ["runtime_exit", "interpreter_shutdown"])
def test_gc_skips_device_work_during_shutdown(finalize, monkeypatch, phase):
    calls = []
    owner = SimpleNamespace(invalidate=lambda: calls.append("invalidate"))
    with monkeypatch.context() as patch:
        if phase == "runtime_exit":
            patch.setattr(graph_replay, "_runtime_exiting", True)
        else:
            patch.setattr(graph_replay, "sys", SimpleNamespace(is_finalizing=lambda: True))
        finalize(owner)
    assert calls == []
