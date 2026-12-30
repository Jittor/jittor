"""Host-only queue semantics. The fixture is not a device/provider qualification."""
import ast
import os
from pathlib import Path
import types

import pytest


def owner():
    path = Path(__file__).resolve().parents[2] / "compat/torch/installers/npu_lifecycle.py"
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if not (
        isinstance(node, ast.Import) and any(a.name == "jittor" for a in node.names))]
    native = types.SimpleNamespace(pid=0, ready=False, calls=[], observer=None)
    def snapshot(_name):
        native.calls.append("snapshot")
        return [native.pid, int(native.ready)]
    def initialize(_name):
        native.calls.append("native_init")
        native.pid, native.ready = os.getpid(), True
    def call(callback):
        native.calls.append("executor_entry")
        callback()
    def register(callback):
        native.observer = callback
    core = types.SimpleNamespace(_backend_initialization_state=snapshot,
                                 _backend_initialize=initialize,
                                 _backend_frontend_init=call,
                                 _backend_register_frontend_init=register)
    compiler = types.SimpleNamespace(has_acl=True, build_config=types.SimpleNamespace(backend="acl"))
    scope = {"jt": types.SimpleNamespace(core=core, compiler=compiler)}
    exec(compile(tree, str(path), "exec"), scope)
    # The test never imports or fabricates Generator/device values. A distinct
    # marker merely verifies publish-before-callback ordering in this queue test.
    scope["_publish_generators"] = lambda: native.calls.append("publish_generators")
    return scope, native


@pytest.mark.parametrize("available,backend", [(False, "cpu"), (True, "cpu"), (False, "acl")])
def test_non_acl_build_rejects_initialization_before_executor_entry(available, backend):
    scope, native = owner()
    scope["jt"].compiler.has_acl = available
    scope["jt"].compiler.build_config.backend = backend
    scope["_lazy_call"](lambda: native.calls.append("callback"))
    with pytest.raises(RuntimeError, match="ACL support"):
        scope["_lazy_init"]()
    assert set(native.calls) == {"snapshot"}
    assert len(scope["_queued_calls"]) == 1


def test_passive_query_cannot_initialize_or_drain():
    scope, native = owner()
    scope["_lazy_call"](lambda: native.calls.append("callback"))
    assert scope["is_initialized"]() is False
    assert native.calls == ["snapshot"]
    assert len(scope["_queued_calls"]) == 1


def test_fifo_reentrant_append_and_false_during_callbacks():
    scope, native = owner()
    seen = []
    def first():
        seen.append(("first", scope["is_initialized"]()))
        scope["_lazy_init"]()
        scope["_lazy_call"](lambda: seen.append(("appended", scope["is_initialized"]())))
    scope["_lazy_call"](first)
    scope["_lazy_call"](lambda: seen.append(("second", scope["is_initialized"]())))
    scope["_lazy_init"]()
    assert seen == [("first", False), ("second", False), ("appended", False)]
    assert native.calls.index("native_init") < native.calls.index("publish_generators")
    assert scope["is_initialized"]() is True
    scope["_lazy_init"]()
    assert seen == [("first", False), ("second", False), ("appended", False)]
    scope["_lazy_call"](lambda: seen.append(("immediate", scope["is_initialized"]())))
    assert seen[-1] == ("immediate", True)


def test_failed_attempt_retains_full_queue_and_replays_successes():
    scope, native = owner()
    seen = []
    fail = [True]
    def second():
        seen.append("second")
        if fail[0]:
            raise ValueError("original callback failure")
    scope["_lazy_call"](lambda: seen.append("first"))
    scope["_lazy_call"](second)
    scope["_lazy_call"](lambda: seen.append("third"))
    with pytest.raises(scope["DeferredNpuCallError"]) as caught:
        scope["_lazy_init"]()
    assert isinstance(caught.value.__cause__, ValueError)
    assert "original callback failure" in str(caught.value)
    assert seen == ["first", "second"]
    assert scope["is_initialized"]() is False
    assert len(scope["_queued_calls"]) == 3
    assert not hasattr(scope["_tls"], "is_initializing")
    fail[0] = False
    scope["_lazy_init"]()
    assert seen == ["first", "second", "first", "second", "third"]
    assert scope["is_initialized"]() is True
    assert len(scope["_queued_calls"]) == 3


def test_native_ready_does_not_claim_python_complete_and_shutdown_withdraws():
    scope, native = owner()
    native.pid, native.ready = os.getpid(), True
    assert scope["is_initialized"]() is False
    scope["_lazy_init"]()
    assert scope["is_initialized"]() is True
    native.ready = False
    assert scope["is_initialized"]() is False


def test_inherited_native_pid_rejected_without_lock_or_callback():
    scope, native = owner()
    native.pid, native.ready = os.getpid() + 1, True
    with pytest.raises(RuntimeError, match="forked subprocess"):
        scope["_lazy_init"]()
    assert "executor_entry" not in native.calls
    assert "native_init" not in native.calls


def test_installer_publishes_canonical_names_and_never_refuses_is_initialized():
    path = Path(__file__).resolve().parents[2] / "compat/torch/installers/npu.py"
    tree = ast.parse(path.read_text())
    refused = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "_REFUSED" for t in n.targets))
    assert "is_initialized" not in ast.literal_eval(refused)
    text = path.read_text()
    assert "npu_lifecycle._bind_namespace(npu)" in text
    assert "setattr(npu, name, getattr(npu_types, name))" in text


def _placement_lookup(scope, monkeypatch):
    """Use the real placement cache with the passive host lifecycle above."""
    import sys

    path = Path(__file__).resolve().parents[2] / "compat/torch/tensor_state.py"
    tree = ast.parse(path.read_text())
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name == "_backend_accel_info"]
    package = "_test_placement"
    installers = types.ModuleType(package + ".installers")
    installers.npu_lifecycle = types.SimpleNamespace(**scope)
    monkeypatch.setitem(sys.modules, installers.__name__, installers)
    namespace = {"__package__": package, "_PLACEMENT_CACHE": {}}
    exec(compile(tree, str(path), "exec"), namespace)
    core = scope["jt"].core
    core.registered_backends = lambda: ["cpu", "acl"]
    core.backend_device_count = lambda name: 2
    return lambda: namespace["_backend_accel_info"](core)


def test_warm_placement_rejects_an_inherited_runtime(monkeypatch):
    scope, native = owner()
    lookup = _placement_lookup(scope, monkeypatch)
    assert lookup()[2] == {"acl": 2}
    assert lookup()[2] == {"acl": 2}
    child = native.pid + 1
    scope["os"] = types.SimpleNamespace(getpid=lambda: child)
    with pytest.raises(RuntimeError, match="forked subprocess"):
        lookup()
    assert native.calls.count("native_init") == 1


def test_reentrant_placement_is_not_published_before_callback_success(monkeypatch):
    scope, native = owner()
    lookup = _placement_lookup(scope, monkeypatch)
    seen = []

    def first():
        seen.append(lookup()[2])

    def second():
        if len(seen) == 1:
            raise ValueError("retry placement")

    scope["_lazy_call"](first)
    scope["_lazy_call"](second)
    with pytest.raises(scope["DeferredNpuCallError"], match="retry placement"):
        lookup()
    assert not scope["is_initialized"]()
    assert lookup()[2] == {"acl": 2}
    assert scope["is_initialized"]()
    assert seen == [{"acl": 2}, {"acl": 2}]
    assert native.calls.count("publish_generators") == 2


def test_registration_crossing_completion_calls_exactly_once():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    scope, _ = owner()
    entered, resume = Event(), Event()
    seen = []

    def capture_trace():
        entered.set()
        assert resume.wait(timeout=5)
        return ["trace"]

    scope["traceback"] = types.SimpleNamespace(format_stack=capture_trace)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(scope["_lazy_call"], lambda: seen.append(scope["is_initialized"]()))
        try:
            assert entered.wait(timeout=5)
            scope["_lazy_init"]()
        finally:
            resume.set()
        future.result(timeout=5)
    assert seen == [True]
    assert not scope["_queued_calls"]
