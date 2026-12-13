"""Exercise bridge cache notifications using Triton's real host-side protocol."""
import ast
import json
from pathlib import Path
import threading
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
             and n.name in {"_compile", "_make_ast_source", "_launch_alignment"}]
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
