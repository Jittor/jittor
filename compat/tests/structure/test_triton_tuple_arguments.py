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


def test_annotated_constexpr_tuple_rejects_tensor_across_all_paths(bridge, monkeypatch):
    import jittor as jt
    from jittor.compat.triton import batch

    def meta_kernel(out, META):
        pass

    meta_kernel.signature = inspect.signature(meta_kernel)
    meta_kernel.params = [
        SimpleNamespace(name="out", is_constexpr=False),
        SimpleNamespace(name="META", is_constexpr=True),
    ]
    meta_kernel._pack_args = True

    class FakeVar(Tensor):
        placement_backend = 1

        def __init__(self, ptr):
            super().__init__(ptr)
            self._mem_ptr_now = ptr

        def numel(self):
            return 4

    x = FakeVar(0x1000)
    y = FakeVar(0x2000)
    ref = weakref.ref(y)

    # 1) Eager _run path
    for bad_meta in (y, ((y,),), bridge.ce(((y,),)), [y], {"k": y}):
        with pytest.raises(bridge.backend.JittorTritonError, match="compile-time constant"):
            bridge.backend._run(meta_kernel, (x, bad_meta), {}, (1,))

    # 2) Graph-node launch path (_try_graph_node_launch)
    monkeypatch.delenv("JITTOR_TRITON_GRAPH_NODE", raising=False)
    monkeypatch.setattr(bridge.backend, "_is_var", lambda v: isinstance(v, FakeVar))
    monkeypatch.setattr(jt.flags, "no_grad", 1)
    monkeypatch.setattr(bridge.backend, "_guard_enabled", lambda: False)
    with pytest.raises(bridge.backend.JittorTritonError, match="compile-time constant"):
        bridge.backend._try_graph_node_launch(meta_kernel, (x, ((y,),)), {}, (1,))

    # 3) Batched launch enqueue path (_LaunchBatch.enqueue)
    monkeypatch.setattr(batch.jt, "Var", FakeVar)
    monkeypatch.setattr(batch.jt, "current_device", lambda: 0)
    monkeypatch.setattr(bridge.backend, "_fast_launcher", lambda: SimpleNamespace(launch=Mock(return_value=0)))
    monkeypatch.setattr(bridge.backend, "_launch_stream", lambda: 0x2)
    active_batch = batch._LaunchBatch([meta_kernel])
    with pytest.raises(bridge.backend.JittorTritonError, match="compile-time constant"):
        active_batch.enqueue(meta_kernel, (x, ((y,),)), {}, (1,))
    assert active_batch._commands == []

    del y, bad_meta
    gc.collect()
    assert ref() is None
    assert not bridge.compiled
    assert not bridge.backend._COMPILE_CACHE
    bridge.driver.launch.assert_not_called()


def test_reentrant_post_compile_hook_during_batch_flush_submits_all_launches(bridge, monkeypatch):
    import types
    import jittor as jt
    from jittor.compat.triton import batch

    class FakeVar(Tensor):
        placement_backend = 1

        def __init__(self, ptr):
            super().__init__(ptr)
            self.device_ptr_ready = ptr

        def numel(self):
            return 4

    def kernel_a(x, BLOCK=32):
        pass

    def kernel_b(x, BLOCK=32):
        pass

    for fn in (kernel_a, kernel_b):
        fn.signature = inspect.signature(fn)
        fn.params = [
            SimpleNamespace(name="x", is_constexpr=False),
            SimpleNamespace(name="BLOCK", is_constexpr=True),
        ]
        fn._pack_args = True
        fn._call_hook = lambda hook, key, sig, target, dev, consts, opts, cfgs, warmup, _fn=fn: hook(
            fn=_fn, key=key, device=dev, is_manual_warmup=warmup)

    submitted = []

    class FakeLauncher:
        def launch(self, function, gx, gy, gz, threads, by, bz, shared, stream, words):
            submitted.append((batch.current_batch() is not None, function, tuple(words)))
            return 0

    class _FakeASTSource:
        def __init__(self, fn, sig, constants, attrs):
            self.fn_name = fn.__name__
            self.signature = sig
            names = list(sig)
            self.constants = {
                ((names.index(k),) if isinstance(k, str) else k): v
                for k, v in constants.items()
            }
            self.attrs = attrs or {}

        def parse_options(self):
            return {}

    def compile_kernel(source, **kwargs):
        bridge.compiled.append(source)
        fn_name = source.fn_name
        return SimpleNamespace(
            metadata=SimpleNamespace(name=fn_name, num_warps=1),
            asm={"ptx": f".visible .entry {fn_name}(.param .u64 {fn_name}_param_0) {{}}", "cubin": fn_name.encode()},
        )

    hook_calls = []

    def post_hook(**kwargs):
        hook_calls.append((kwargs["fn"].__name__, batch.current_batch()))
        if kwargs["fn"] is kernel_a:
            # Launch another batch-eligible kernel while the outer batch is flushing.
            bridge.backend.run(kernel_b, (y,), {"BLOCK": 32}, (1,))

    fake_triton = SimpleNamespace(
        compile=compile_kernel,
        knobs=SimpleNamespace(runtime=SimpleNamespace(jit_post_compile_hook=post_hook)),
    )
    compiler_mod = types.ModuleType("triton.compiler")
    compiler_mod.ASTSource = _FakeASTSource
    compiler_sub = types.ModuleType("triton.compiler.compiler")
    compiler_sub.make_backend = lambda target: SimpleNamespace(parse_options=lambda opts: opts)
    runtime_jit = types.ModuleType("triton.runtime.jit")
    runtime_jit.compute_cache_key = lambda *args: repr(args)
    monkeypatch.setitem(sys.modules, "triton.compiler", compiler_mod)
    monkeypatch.setitem(sys.modules, "triton.compiler.compiler", compiler_sub)
    monkeypatch.setitem(sys.modules, "triton.runtime.jit", runtime_jit)
    monkeypatch.setattr(bridge.backend, "real_triton", lambda: fake_triton)
    monkeypatch.setattr(bridge.backend, "_try_graph_node_launch", lambda *a, **k: False)
    monkeypatch.setattr(bridge.backend, "_fast_launcher", lambda: FakeLauncher())
    monkeypatch.setattr(bridge.backend, "_launch_stream", lambda: 0x2)
    monkeypatch.setattr(bridge.backend, "_tensor_is_contiguous", lambda v: True)
    monkeypatch.setattr(bridge.driver, "ordinal", 0, raising=False)
    monkeypatch.setattr(
        bridge.driver, "get_function",
        lambda cubin, name: SimpleNamespace(value=101 if name == "kernel_a" else 202),
    )
    monkeypatch.setattr(
        bridge.driver, "launch",
        lambda fn, grid, block, shared, params: submitted.append(("eager", fn.value)),
    )
    monkeypatch.setattr(batch.jt, "Var", FakeVar)
    monkeypatch.setattr(batch.jt, "current_device", lambda: 0)
    monkeypatch.setattr(batch.jt, "sync", lambda operands, *a: None)
    monkeypatch.setattr(batch.jt.core, "_preserve_step_readers", lambda operands: None)
    monkeypatch.setattr(jt.flags, "no_grad", 1)
    batch._launch_fields.cache_clear()

    x, y = FakeVar(0x1000), FakeVar(0x2000)
    with batch.batch_launches([kernel_a, kernel_b]) as active:
        bridge.backend.run(kernel_a, (x,), {"BLOCK": 32}, (1,))
        assert len(active._commands) == 1
        assert submitted == []

    assert hook_calls == [("kernel_a", None), ("kernel_b", None)]
    assert active._commands == []
    assert batch.current_batch() is None
    assert active.submitted_launches == 1
    assert submitted == [
        (False, 202, (0x2000,)),
        (True, 101, (0x1000,)),
    ]


def _setup_graph_launch_env(bridge, monkeypatch):
    import jittor as jt

    class GraphVar(Tensor):
        placement_backend = 1
        _mem_ptr_now = 0x1000
        nbytes = 16

        def numel(self):
            return 4

        def _has_view_provenance(self):
            return False

        def _saved_storage_version(self):
            return (0, id(self))

    def kernel(out, extra):
        pass

    kernel.signature = inspect.signature(kernel)
    kernel.params = [
        SimpleNamespace(name="out", is_constexpr=False),
        SimpleNamespace(name="extra", is_constexpr=False),
    ]
    kernel._pack_args = True

    launched = []
    func_handles = {}

    def compile_kernel(source, **kwargs):
        bridge.compiled.append(source)
        sig, constants, _ = source
        idx = len(bridge.compiled)
        name = f"graph_k_{idx}"
        # Count runtime leaves in sig: out (1) + runtime leaves in extra
        def count_leaves(kind):
            if isinstance(kind, tuple):
                return sum(count_leaves(c) for c in kind)
            return 0 if kind == "constexpr" else 1

        n_rt = sum(count_leaves(k) for k in sig.values())
        params = ", ".join(f".param .u64 {name}_param_{i}" for i in range(n_rt))
        cubin = name.encode()
        func_handles[cubin] = 1000 + idx
        return SimpleNamespace(
            metadata=SimpleNamespace(name=name, num_warps=1),
            asm={"ptx": f".visible .entry {name}({params}) {{}}", "cubin": cubin},
        )

    bridge.driver.ctx = SimpleNamespace(value=77)
    bridge.driver.lib = SimpleNamespace(cuLaunchKernel=ctypes.c_void_p(0x9999))
    bridge.driver.get_function = lambda cubin, name: SimpleNamespace(value=func_handles[cubin])
    monkeypatch.setattr(bridge.backend, "real_triton", lambda: SimpleNamespace(compile=compile_kernel))
    monkeypatch.delenv("JITTOR_TRITON_GRAPH_NODE", raising=False)
    monkeypatch.delenv("JITTOR_TRITON_GUARD_ENABLE", raising=False)
    monkeypatch.setattr(bridge.backend, "GUARD_ENABLE", False)
    monkeypatch.setattr(bridge.backend, "_guard_enabled", bridge.backend._DEFAULT_GUARD_ENABLED)
    monkeypatch.setattr(bridge.backend._Driver, "_insts", {0: bridge.driver})
    monkeypatch.setattr(bridge.backend, "_is_var", lambda v: isinstance(v, GraphVar))
    monkeypatch.setattr(bridge.backend, "_var_is_aligned_16", lambda v: True)
    monkeypatch.setattr(bridge.backend, "_written_param_indices", lambda info, n: frozenset({0}))
    monkeypatch.setattr(bridge.backend, "_ambient_runtime", lambda: None)
    monkeypatch.setattr(bridge.backend, "_current_device", lambda rt: None)
    monkeypatch.setattr(jt, "Var", GraphVar)
    monkeypatch.setattr(jt.flags, "no_grad", 1)
    monkeypatch.setattr(
        jt.ops, "cuda_launch",
        lambda read_bufs, write_bufs, cfg, pkinds, pvals, meta: launched.append(
            (cfg[0], tuple(pkinds), tuple(pvals))),
    )
    return kernel, GraphVar, launched


def test_zero_runtime_leaf_tuples_never_alias_hot_graph_plan(bridge, monkeypatch):
    kernel, GraphVar, launched = _setup_graph_launch_env(bridge, monkeypatch)
    out = GraphVar(0x1000)

    for extra in ((), (1,), (None,)):
        assert bridge.backend._try_graph_node_launch(kernel, (out, extra), {}, (1,)) is True

    assert len(bridge.compiled) == 3
    first_handles = [entry[0] for entry in launched]
    assert len(set(first_handles)) == 3
    assert not getattr(kernel, "_jt_hot_graph_cache", None)

    # Repeating in reverse order hits the exact compiled function for each tuple.
    launched.clear()
    for extra in ((None,), (1,), ()):
        assert bridge.backend._try_graph_node_launch(kernel, (out, extra), {}, (1,)) is True
    assert len(bridge.compiled) == 3
    assert [entry[0] for entry in launched] == list(reversed(first_handles))
    assert not getattr(kernel, "_jt_hot_graph_cache", None)


def test_flat_hot_plan_then_tuple_launch_same_arity(bridge, monkeypatch):
    kernel, GraphVar, launched = _setup_graph_launch_env(bridge, monkeypatch)
    out = GraphVar(0x1000)

    # First flat launch records hot plan; second flat launch hits the hot plan.
    assert bridge.backend._try_graph_node_launch(kernel, (out, 4), {}, (1,)) is True
    assert len(bridge.compiled) == 1
    flat_handle = launched[-1][0]
    hot_cache = getattr(kernel, "_jt_hot_graph_cache", {})
    assert len(hot_cache.get((2, ()), ())) == 1

    assert bridge.backend._try_graph_node_launch(kernel, (out, 4), {}, (1,)) is True
    assert launched[-1][0] == flat_handle
    assert len(bridge.compiled) == 1

    # Same Python arity (2, ()) with a tuple must bypass the flat hot plan and compile separately.
    assert bridge.backend._try_graph_node_launch(kernel, (out, (4,)), {}, (1,)) is True
    assert len(bridge.compiled) == 2
    tuple_handle = launched[-1][0]
    assert tuple_handle != flat_handle
    assert len(hot_cache.get((2, ()), ())) == 1

    # Flat launch continues to work cleanly on its hot plan.
    assert bridge.backend._try_graph_node_launch(kernel, (out, 8), {}, (1,)) is True
    assert launched[-1][0] == flat_handle
    assert len(bridge.compiled) == 2


def test_batched_nested_tuples_alignment_scalars_constexprs_and_scratch(bridge, monkeypatch):
    import struct
    import jittor as jt
    from jittor.compat.triton import batch

    class FakeVar(Tensor):
        placement_backend = 1

        def __init__(self, ptr):
            super().__init__(ptr)
            self.device_ptr_ready = ptr

    launched_batch = []
    launched_fallback = []

    class FakeLauncher:
        def launch(self, function, gx, gy, gz, threads, by, bz, shared, stream, words):
            launched_batch.append((function, (gx, gy, gz), threads, shared, list(words)))
            return 0

    scratch_size = [0]

    def compile_kernel(source, **kwargs):
        bridge.compiled.append(source)
        params = ", ".join(".param .u64 tuple_batch_param_%d" % i for i in range(7))
        return SimpleNamespace(
            metadata=SimpleNamespace(
                name="tuple_batch", num_warps=2,
                global_scratch_size=scratch_size[0],
                profile_scratch_size=0,
            ),
            asm={"ptx": ".visible .entry tuple_batch(" + params + ") {}", "cubin": b"tb"},
        )

    monkeypatch.setattr(bridge.backend, "real_triton", lambda: SimpleNamespace(compile=compile_kernel))
    monkeypatch.setattr(bridge.backend, "_fast_launcher", lambda: FakeLauncher())
    monkeypatch.setattr(bridge.backend, "_launch_stream", lambda: 0x2)
    monkeypatch.setattr(bridge.backend, "_tensor_is_contiguous", lambda v: True)
    monkeypatch.setattr(bridge.backend, "run", lambda k, a, kw, g: launched_fallback.append((k, a, g)))
    monkeypatch.setattr(bridge.driver, "ordinal", 0, raising=False)
    monkeypatch.setattr(batch.jt, "Var", FakeVar)
    monkeypatch.setattr(batch.jt, "current_device", lambda: 0)
    monkeypatch.setattr(batch.jt, "sync", lambda operands, *a: None)
    monkeypatch.setattr(batch.jt.core, "_preserve_step_readers", lambda operands: None)
    monkeypatch.setattr(jt.flags, "no_grad", 1)
    batch._launch_fields.cache_clear()

    # Case 1: zero-size scratch slots stay in batch and append 2 zero pointer words.
    x_aligned = FakeVar(0x1000)
    y_unaligned = FakeVar(0x2004)
    nested = (x_aligned, (None, 16, y_unaligned), 0.5, (True, bridge.ce(8), 1))
    with batch.batch_launches([bridge.kernel]) as active:
        assert active.enqueue(bridge.kernel, (nested,), {}, (3,)) is True
    assert not launched_fallback
    assert len(launched_batch) == 1
    f32_bits = struct.unpack("<I", struct.pack("<f", 0.5))[0]
    assert launched_batch[0] == (21, (3, 1, 1), 64, 0, [0x1000, 16, 0x2004, f32_bits, 1, 0, 0])
    assert bridge.compiled == [(
        {"pair": ("*fp32", ("constexpr", "i32", "*fp32"), "fp32",
                  ("u1", "constexpr", "constexpr")), "tail": "constexpr", "BLOCK": "constexpr"},
        {(0, 1, 0): None, (0, 3, 1): 8, (0, 3, 2): 1, "tail": None, "BLOCK": 32},
        {(0, 0): [("tt.divisibility", 16)], (0, 1, 1): [("tt.divisibility", 16)]},
    )]

    # Case 2: nonzero scratch triggers clean fallback via backend.run without losing the launch.
    batch._launch_fields.cache_clear()
    bridge.backend._COMPILE_CACHE.clear()
    scratch_size[0] = 64
    with batch.batch_launches([bridge.kernel]) as active:
        assert active.enqueue(bridge.kernel, (nested,), {}, (2,)) is True
    assert len(launched_fallback) == 1
    assert launched_fallback[0][0] is bridge.kernel
    assert launched_fallback[0][2] == (2,)
    assert active._commands == []


def test_force_eager_dispatch_bypasses_hot_and_ordinary_graph_node(bridge, monkeypatch):
    from jittor.compat.triton.batch import _force_eager_dispatch, _without_active_batch

    hot_called = []
    monkeypatch.setattr(
        bridge.backend,
        "_try_hot_graph_node_launch",
        lambda *a, **kw: hot_called.append(True) or True,
    )
    assert _force_eager_dispatch() is False
    assert bridge.backend._try_graph_node_launch(bridge.kernel, (), {}, (1,)) is True
    assert len(hot_called) == 1

    with _without_active_batch():
        assert _force_eager_dispatch() is True
        assert bridge.backend._try_graph_node_launch(bridge.kernel, (), {}, (1,)) is False
    assert len(hot_called) == 1
    assert _force_eager_dispatch() is False
