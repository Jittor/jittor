"""Exercise bridge cache notifications using Triton's real host-side protocol."""
import ast
import inspect
import json
from pathlib import Path
import threading
import types
from types import SimpleNamespace
from unittest import mock

import pytest


@pytest.fixture
def bridge(monkeypatch):
    triton = pytest.importorskip("triton")
    runtime = getattr(getattr(triton, "knobs", None), "runtime", None)
    if not hasattr(runtime, "jit_post_compile_hook"):
        pytest.skip("Triton has no runtime post-compile hook")
    import triton.language as tl

    def copy_kernel(x, y, BLOCK: tl.constexpr):
        i = tl.arange(0, BLOCK)
        tl.store(y + i, tl.load(x + i))

    kernel = triton.jit(copy_kernel, do_not_specialize_on_alignment=["y"])
    path = Path(__file__).resolve().parents[2] / "triton/backend.py"
    nodes = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef)
             and n.name in {"_compile", "_make_ast_source", "_launch_alignment",
                            "_drv_is_rocm", "_drv_warp_size", "_drv_target_backend"}]
    lock = threading.Lock()
    ns = dict(real_triton=lambda: triton, _compile_lock=lock, _COMPILE_CACHE={},
              _Driver=SimpleNamespace(get=lambda device: SimpleNamespace(arch=89)),
              EXPECTED=(ImportError,), swallowed=lambda *args: None,
              _ptx_param_count=lambda *args: 0, JittorTritonError=RuntimeError)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    compiler = mock.Mock(return_value=SimpleNamespace(
        metadata=SimpleNamespace(name="copy_kernel", num_warps=8), asm={"cubin": b"code"}))
    monkeypatch.setattr(triton, "compile", compiler)
    hook = mock.Mock()
    monkeypatch.setattr(runtime, "jit_post_compile_hook", hook)

    def launch(offset=0, block=32, **kwargs):
        args = [("x", "*fp32", None), ("y", "*fp32", None)]
        aligned = ns["_launch_alignment"](kernel, args, {"x": 256 + offset * 4, "y": 512})
        return ns["_compile"](kernel, dict(x="*fp32", y="*fp32", BLOCK="constexpr"),
                              {"BLOCK": block}, {"num_warps": 8}, device=2,
                              aligned=aligned, **kwargs)

    return SimpleNamespace(launch=launch, hook=hook, compiler=compiler, kernel=kernel, lock=lock)


def test_post_compile_specializations(bridge):
    for offset in (0, 0, 1, 1):
        bridge.launch(offset)
    assert bridge.hook.call_count == bridge.compiler.call_count == 2
    bridge.launch(block=64, warmup=True)
    bridge.launch(block=64)
    assert bridge.hook.call_count == bridge.compiler.call_count == 3
    events = [call.kwargs for call in bridge.hook.call_args_list]
    assert len({event["key"] for event in events}) == 3
    for i, event in enumerate(events):
        source = bridge.compiler.call_args_list[i].args[0]
        assert event["fn"].jit_function is bridge.kernel
        assert event["is_manual_warmup"] == (i == 2)
        data = event["compile"]
        assert data["signature"] == source.signature
        assert data["device"] == 2 and data["num_warps"] == 8
        assert data["constants"] == {(2,): 64 if i == 2 else 32}
        assert data["configs"] == [{} if i == 1 else {(0,): [("tt.divisibility", 16)]}]
        serialized = json.loads(data["specialization_data"])
        if "target" in inspect.signature(bridge.kernel._call_hook).parameters:
            assert serialized["target"]["arch"] == 89
        assert serialized["key"] == data["key"] == event["key"]


def test_post_compile_failure_and_reentry(bridge):
    bridge.compiler.side_effect = ValueError("compiler failure")
    with pytest.raises(RuntimeError, match="compiler failure"):
        bridge.launch()
    bridge.hook.assert_not_called()
    bridge.compiler.side_effect = None

    def callback(**kwargs):
        assert not bridge.lock.locked()
        bridge.launch()
        raise ValueError("hook failure")

    bridge.hook.side_effect = callback
    with pytest.raises(ValueError, match="hook failure"):
        bridge.launch()
    bridge.launch()
    bridge.hook.assert_called_once()
    assert bridge.compiler.call_count == 2


def test_hook_installed_after_warmup(bridge, monkeypatch):
    import triton

    with monkeypatch.context() as patch:
        patch.setattr(triton.knobs.runtime, "jit_post_compile_hook", None)
        bridge.launch(warmup=True)
    bridge.launch()
    bridge.hook.assert_not_called()
    bridge.launch(offset=1)
    bridge.launch(offset=1)
    bridge.hook.assert_called_once()
    assert bridge.compiler.call_count == 2


def test_post_compile_hook_supports_triton_36_signature_and_propagates_type_error(bridge, monkeypatch):
    recorded = []

    class LegacyCallHookKernel:
        def _call_hook(self, hook, key, signature, device, constants, options, configs, is_warmup):
            recorded.append((key, signature, device, constants, configs, is_warmup))
            return hook(key=key, signature=signature, device=device,
                        constants=constants, configs=configs, is_warmup=is_warmup)

    legacy_bound = types.MethodType(LegacyCallHookKernel._call_hook, bridge.kernel)
    with monkeypatch.context() as patched:
        patched.setattr(bridge.kernel, "_call_hook", legacy_bound)
        bridge.launch(offset=0, block=32)
        assert len(recorded) == 1
        key, sig, device, constants, configs, is_warmup = recorded[0]
        assert key and device == 2 and not is_warmup
        assert sig == {"x": "*fp32", "y": "*fp32", "BLOCK": "constexpr"}
        assert constants == {(2,): 32}
        assert configs == [{(0,): [("tt.divisibility", 16)]}]
        bridge.hook.assert_called_once()

        # A user hook raising TypeError must propagate untouched on both 3.6 and 3.7 signatures.
        bridge.hook.side_effect = TypeError("user hook type error")
        with pytest.raises(TypeError, match="user hook type error"):
            bridge.launch(offset=1, block=32)

    bridge.hook.side_effect = TypeError("user hook type error 37")
    with pytest.raises(TypeError, match="user hook type error 37"):
        bridge.launch(offset=0, block=128)


def test_reentrant_post_compile_hook_in_batch_flush_suspends_active_batch(monkeypatch):
    triton = pytest.importorskip("triton")
    runtime = getattr(getattr(triton, "knobs", None), "runtime", None)
    if not hasattr(runtime, "jit_post_compile_hook"):
        pytest.skip("Triton has no runtime post-compile hook")
    import importlib.util
    import triton.language as tl

    def kernel_a_fn(x, BLOCK: tl.constexpr):
        i = tl.arange(0, BLOCK)
        tl.store(x + i, tl.load(x + i))

    def kernel_b_fn(x, BLOCK: tl.constexpr):
        i = tl.arange(0, BLOCK)
        tl.store(x + i, tl.load(x + i))

    kernel_a = triton.jit(kernel_a_fn)
    kernel_b = triton.jit(kernel_b_fn)

    triton_dir = Path(__file__).resolve().parents[2] / "triton"
    arg_spec = importlib.util.spec_from_file_location(
        "triton_arg_binding_host", triton_dir / "argument_binding.py")
    arg_mod = importlib.util.module_from_spec(arg_spec)
    arg_spec.loader.exec_module(arg_mod)

    class FakeVar:
        placement_backend = 1
        device_id = 0
        dtype = "float32"

        def __init__(self, ptr):
            self.device_ptr_ready = ptr

    submitted = []

    class FakeLauncher:
        def launch(self, function, gx, gy, gz, threads, by, bz, shared, stream, words):
            submitted.append(("batch", function, tuple(words)))
            return 0

    fake_jt = SimpleNamespace(
        Var=FakeVar,
        flags=SimpleNamespace(no_grad=1),
        current_device=lambda: 0,
        sync=lambda operands, *a: None,
        core=SimpleNamespace(_preserve_step_readers=lambda operands: None),
    )

    # Load batch.py definitions cleanly into an isolated host namespace (no jittor import).
    batch_tree = ast.parse((triton_dir / "batch.py").read_text())
    batch_body = [n for n in batch_tree.body
                  if not (isinstance(n, ast.Import) and any(a.name == "jittor" for a in n.names))
                  and not (isinstance(n, ast.ImportFrom) and n.module == "argument_binding")]
    batch_ns = {
        "jt": fake_jt,
        "bind_arguments": arg_mod.bind_arguments,
    }

    # Build a matching host backend namespace sharing _without_active_batch & current_batch.
    backend_tree = ast.parse((triton_dir / "backend.py").read_text())
    backend_nodes = [n for n in backend_tree.body if isinstance(n, ast.FunctionDef)
                     and n.name in {"_compile", "_make_ast_source", "_launch_alignment",
                                    "_drv_is_rocm", "_drv_warp_size", "_drv_target_backend",
                                    "_reject_tensor_in_constexpr", "_tuple_signature", "_scalar_sig"}]
    class FakeDriver:
        ordinal = 0
        arch = 89

        def ensure_ctx(self):
            return None

        def check_shared_memory(self, shared):
            return None

        def get_function(self, cubin, name):
            return SimpleNamespace(value=101 if name == "kernel_a_fn" else 202)

        def ensure_dynamic_shared(self, fn, shared):
            return None

    driver = FakeDriver()
    launcher = FakeLauncher()
    backend_ns = {
        "real_triton": lambda: triton,
        "_compile_lock": threading.Lock(),
        "_COMPILE_CACHE": {},
        "_Driver": SimpleNamespace(get=lambda device: driver),
        "EXPECTED": (ImportError,),
        "swallowed": lambda *args: None,
        "_ptx_param_count": lambda ptx, name: 1,
        "JittorTritonError": RuntimeError,
        "_is_tensor": lambda v: isinstance(v, FakeVar),
        "_ptr_sig": lambda v: "*fp32",
        "_tensor_is_cuda": lambda v: True,
        "_tensor_is_contiguous": lambda v: True,
        "_fast_launcher": lambda: launcher,
        "_guard_enabled": lambda: False,
        "_fast_sync_enabled": lambda: True,
        "_launch_stream": lambda: 0x2,
        "_scalar_bits": lambda kind, value: int(value),
    }

    exec(compile(ast.Module(body=batch_body, type_ignores=[]), str(triton_dir / "batch.py"), "exec"), batch_ns)
    backend_ns["_without_active_batch"] = batch_ns["_without_active_batch"]
    backend_ns["current_batch"] = batch_ns["current_batch"]
    exec(compile(ast.Module(body=backend_nodes, type_ignores=[]), str(triton_dir / "backend.py"), "exec"), backend_ns)
    backend_stub = SimpleNamespace(**backend_ns)

    def run_stub(kernel, args, kwargs, grid):
        active = batch_ns["current_batch"]()
        if active is not None and active.enqueue(kernel, args, kwargs, grid):
            return None
        submitted.append(("immediate", kernel.__name__, args[0].device_ptr_ready))
        return None

    backend_stub.run = run_stub
    # Patch the relative `from . import backend` inside batch_ns functions via package shim.
    pkg = types.ModuleType("_host_triton_pkg")
    pkg.__path__ = []
    pkg.backend = backend_stub
    monkeypatch.setitem(types.sys.modules if hasattr(types, "sys") else __import__("sys").modules,
                        "_host_triton_pkg", pkg)
    batch_ns["__package__"] = "_host_triton_pkg"

    monkeypatch.setattr(
        triton, "compile",
        lambda src, **kw: SimpleNamespace(
            metadata=SimpleNamespace(name=src.fn.__name__, num_warps=4),
            asm={"cubin": src.fn.__name__.encode(), "ptx": ""},
        ),
    )

    x = FakeVar(0x1000)
    y = FakeVar(0x2000)
    hook_saw_batch = []
    hook_saw_force_eager = []

    def hook(**kwargs):
        hook_saw_batch.append(batch_ns["current_batch"]())
        hook_saw_force_eager.append(batch_ns["_force_eager_dispatch"]())
        run_stub(kernel_b, (y,), {"BLOCK": 32}, (1,))

    monkeypatch.setattr(runtime, "jit_post_compile_hook", hook)
    batch_ns["_launch_fields"].cache_clear()

    assert batch_ns["_force_eager_dispatch"]() is False
    with batch_ns["batch_launches"]([kernel_a, kernel_b]) as active:
        run_stub(kernel_a, (x,), {"BLOCK": 32}, (1,))
        assert len(active._commands) == 1
        assert submitted == []

    assert hook_saw_batch == [None]
    assert hook_saw_force_eager == [True]
    assert batch_ns["_force_eager_dispatch"]() is False
    assert active._commands == []
    assert batch_ns["current_batch"]() is None
    assert submitted == [
        ("immediate", "kernel_b_fn", 0x2000),
        ("batch", 101, (0x1000,)),
    ]

    # Verify nested _without_active_batch restores depth cleanly even on exception.
    with pytest.raises(RuntimeError, match="boom"):
        with batch_ns["_without_active_batch"]():
            assert batch_ns["_force_eager_dispatch"]() is True
            with batch_ns["_without_active_batch"]():
                assert batch_ns["_force_eager_dispatch"]() is True
                raise RuntimeError("boom")
    assert batch_ns["_force_eager_dispatch"]() is False
