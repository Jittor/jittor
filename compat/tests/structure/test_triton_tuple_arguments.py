"""Exercise the structured compiler signature and the flat CUDA launch ABI."""
import ctypes
import gc
import inspect
import sys
from types import SimpleNamespace
from unittest.mock import Mock
import weakref

import pytest


class Tensor:
    dtype, shape, device_id, is_cuda = "float32", (4,), 0, True

    def __init__(self, ptr):
        self.ptr = ptr

    def data_ptr(self):
        return self.ptr


@pytest.fixture
def bridge(monkeypatch):
    import jittor as jt
    from jittor.compat.triton import backend, language

    def kernel(pair, tail=None, BLOCK=32):
        pass

    kernel.signature = inspect.signature(kernel)
    kernel.params = [SimpleNamespace(name=name, is_constexpr=name == "BLOCK")
                     for name in kernel.signature.parameters]
    kernel._pack_args = True
    driver = Mock(arch=89)
    driver.get_function.return_value = SimpleNamespace(value=21)
    monkeypatch.setattr(backend._Driver, "get", lambda device: driver)
    monkeypatch.setattr(backend, "_COMPILE_CACHE", {})
    monkeypatch.setattr(backend, "_guard_enabled", lambda: False)
    monkeypatch.setattr(backend, "_fast_sync_enabled", lambda: True)
    monkeypatch.setattr(backend, "_fast_launcher", lambda: None)
    monkeypatch.setattr(jt, "sync_all", lambda *args: None)
    monkeypatch.setitem(sys.modules, "triton.language", language)
    monkeypatch.setitem(sys.modules, "triton.compiler", SimpleNamespace(
        ASTSource=lambda fn, sig, constants, attrs: (sig, constants, attrs)))
    monkeypatch.setitem(sys.modules, "triton.backends.compiler", SimpleNamespace(
        GPUTarget=lambda *args: args))
    compiled = []

    def compile_kernel(source, **kwargs):
        compiled.append(source)
        params = ", ".join(".param .u64 test_param_%d" % i for i in range(7))
        return SimpleNamespace(
            metadata=SimpleNamespace(name="test", num_warps=1,
                                     global_scratch_size=0, profile_scratch_size=0),
            asm={"ptx": ".visible .entry test(" + params + ") {}", "cubin": b"code"})

    monkeypatch.setattr(backend, "real_triton", lambda: SimpleNamespace(compile=compile_kernel))
    return SimpleNamespace(backend=backend, driver=driver, kernel=kernel, compiled=compiled,
                           ce=language.constexpr)


def test_nested_signature_and_launch_slots(bridge):
    from jittor.compat.triton import _args_have_jittor_var

    b, kernel = bridge.backend, bridge.kernel
    x, y = Tensor(0x1004), Tensor(0x2000)
    assert _args_have_jittor_var((), {"pair": ((x,),)})
    assert not _args_have_jittor_var(((None, (1, 3)),), {})
    packed = []

    def record(function, grid, block, shared, params):
        assert len(params) == 7
        types = [ctypes.c_uint64, ctypes.c_int32, ctypes.c_uint64, ctypes.c_float,
                 ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64]
        packed.append([ctypes.cast(ptr, ctypes.POINTER(t)).contents.value
                       for ptr, t in zip(params, types)])

    bridge.driver.launch = record
    for pointer, n in [(0x1004, 3), (0x3004, 4)]:
        x.ptr = pointer
        args = ((x, (None, n, y), 0.5, (True, bridge.ce(8), 1)),)
        b._run(kernel, args, {}, (1,))
        assert packed[-1] == [pointer, n, 0x2000, 0.5, 1, 0, 0]
    assert bridge.compiled == [(
        {"pair": ("*fp32", ("constexpr", "i32", "*fp32"), "fp32",
                  ("u1", "constexpr", "constexpr")), "tail": "constexpr", "BLOCK": "constexpr"},
        {(0, 1, 0): None, (0, 3, 1): 8, (0, 3, 2): 1, "tail": None, "BLOCK": 32},
        {(0, 1, 2): [("tt.divisibility", 16)]})]
    # Same leaf count but different nesting, constexpr value and alignment.
    for pair in [(x, None, (4, y), 0.5, (True, bridge.ce(8), 1)),
                 (x, (None, 4, y), 0.5, (True, bridge.ce(9), 1)),
                 (x, (None, 16, y), 0.5, (True, bridge.ce(8), 1))]:
        b._run(kernel, (pair,), {}, (1,))
    assert len(bridge.compiled) == 4
    ref = weakref.ref(x)
    del x, args, pair
    gc.collect()
    assert ref() is None


def test_tuple_rejects_bad_launch_before_driver_submission(bridge):
    b, kernel = bridge.backend, bridge.kernel
    x, y = Tensor(0x1000), Tensor(0x2000)
    y.device_id = 1
    with pytest.raises(b.JittorTritonError, match="operands on devices 0 and 1"):
        b._run(kernel, ((x, (y,)),), {}, (1,))
    with pytest.raises(b.JittorTritonError, match="unsupported scalar"):
        b._run(kernel, ((x, [y]),), {}, (1,))
    with pytest.raises(b.JittorTritonError, match="compile-time constant"):
        b._run(kernel, ((x, bridge.ce(y)),), {}, (1,))
    with pytest.raises(OverflowError):
        b._run(kernel, ((x, (2 ** 64,)),), {}, (1,))
    with pytest.raises(b.JittorTritonError, match="constexpr signature slots"):
        b._compile(kernel, {"pair": ("*fp32", ("constexpr",))}, {(0, 1): None})
    assert not bridge.compiled
    with pytest.raises(b.JittorTritonError, match="arg-count mismatch"):
        b._run(kernel, ((x,),), {}, (1,))
    bridge.driver.launch.assert_not_called()
    assert not b._COMPILE_CACHE


def test_folded_tuple_cannot_retain_tensor_in_compile_cache(bridge):
    x, y = Tensor(0x1000), Tensor(0x2000)
    ref = weakref.ref(y)
    with pytest.raises(bridge.backend.JittorTritonError, match="compile-time constant"):
        bridge.backend._run(bridge.kernel, ((x, bridge.ce(((y,),))),), {}, (1,))
    del y
    gc.collect()
    assert ref() is None
    assert not bridge.compiled
    assert not bridge.backend._COMPILE_CACHE
    bridge.driver.launch.assert_not_called()
