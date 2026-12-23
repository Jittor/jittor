"""Compile-cache ownership must last exactly as long as the cached entry."""
import ast
import gc
from pathlib import Path
import sys
import threading
import types
import weakref
from unittest import mock


def _compile_nodes(path):
    names = {"_compile", "_drv_is_rocm", "_drv_warp_size", "_drv_target_backend"}
    nodes = [node for node in ast.parse(path.read_text()).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    assert sorted(node.name for node in nodes) == sorted(names)
    return nodes


def test_cache_retains_callable_identity_and_releases_it_when_cleared():
    path = Path(__file__).resolve().parents[2] / "triton/backend.py"
    nodes = _compile_nodes(path)
    compiler = types.ModuleType("triton.compiler")
    compiler.ASTSource = object
    backends = types.ModuleType("triton.backends.compiler")
    backends.GPUTarget = lambda *args: args

    class Kernel:
        def __init__(self, name):
            self.__name__ = name

    def compile_kernel(source, **kwargs):
        kernel, _ = source
        return types.SimpleNamespace(
            metadata=types.SimpleNamespace(name=kernel.__name__, num_warps=4),
            asm={"cubin": kernel.__name__.encode(), "ptx": ""})

    namespace = {
        "real_triton": lambda: types.SimpleNamespace(compile=compile_kernel),
        "_Driver": types.SimpleNamespace(get=lambda device: types.SimpleNamespace(arch=89)),
        "_COMPILE_CACHE": {}, "_compile_lock": threading.Lock(),
        "_make_ast_source": lambda cls, kernel, signature, constants, aligned: (kernel, aligned),
        "_ptx_param_count": lambda *args: 0, "JittorTritonError": RuntimeError,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    with mock.patch.dict(sys.modules, {"triton.compiler": compiler,
                                       "triton.backends.compiler": backends}):
        kernel = Kernel("first")
        reference = weakref.ref(kernel)
        namespace["_compile"](kernel, {"x": "*fp32"}, {})
        del kernel
        gc.collect()
        assert reference() is not None, "the cache has lost the object behind its ID key"
        second = Kernel("second")
        assert namespace["_compile"](second, {"x": "*fp32"}, {})["name"] == "second"
        assert namespace["_compile"](second, {"x": "*fp32"}, {}, aligned=(0,))["name"] == "second"
        assert len(namespace["_COMPILE_CACHE"]) == 3
        namespace["_COMPILE_CACHE"].clear()
        gc.collect()
        assert reference() is None, "clearing the cache must release its callable owners"


def test_cache_distinguishes_constexpr_types_and_float_bit_patterns():
    path = Path(__file__).resolve().parents[2] / "triton/backend.py"
    nodes = _compile_nodes(path)
    compiler = types.ModuleType("triton.compiler")
    compiler.ASTSource = object
    backends = types.ModuleType("triton.backends.compiler")
    backends.GPUTarget = lambda *args: args

    class Kernel:
        __name__ = "const_kernel"

    compiled_constants = []

    def compile_kernel(source, **kwargs):
        _, constants = source
        compiled_constants.append(dict(constants))
        return types.SimpleNamespace(
            metadata=types.SimpleNamespace(name=f"k_{len(compiled_constants)}", num_warps=4),
            asm={"cubin": b"cubin", "ptx": ""})

    namespace = {
        "real_triton": lambda: types.SimpleNamespace(compile=compile_kernel),
        "_Driver": types.SimpleNamespace(get=lambda device: types.SimpleNamespace(arch=89)),
        "_COMPILE_CACHE": {}, "_compile_lock": threading.Lock(),
        "_make_ast_source": lambda cls, kernel, signature, constants, aligned: (kernel, constants),
        "_ptx_param_count": lambda *args: 0, "JittorTritonError": RuntimeError,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    with mock.patch.dict(sys.modules, {"triton.compiler": compiler,
                                       "triton.backends.compiler": backends}):
        kernel = Kernel()
        sig = {"x": "*fp32", "C": "constexpr"}
        # 1, 1.0, True compare equal in Python but must compile separately.
        c_int = namespace["_compile"](kernel, sig, {"C": 1})
        c_flt = namespace["_compile"](kernel, sig, {"C": 1.0})
        c_bool = namespace["_compile"](kernel, sig, {"C": True})
        assert len({c_int["name"], c_flt["name"], c_bool["name"]}) == 3
        # Signed zeros +0.0 and -0.0 have distinct IEEE-754 bit patterns.
        c_pzero = namespace["_compile"](kernel, sig, {"C": 0.0})
        c_nzero = namespace["_compile"](kernel, sig, {"C": -0.0})
        assert c_pzero["name"] != c_nzero["name"]
        # NaN hits the same cache entry when its bit pattern matches.
        c_nan1 = namespace["_compile"](kernel, sig, {"C": float("nan")})
        c_nan2 = namespace["_compile"](kernel, sig, {"C": float("nan")})
        assert c_nan1["name"] == c_nan2["name"]
        # Tuples containing differently typed elements stay distinct.
        c_t1 = namespace["_compile"](kernel, sig, {"C": (1, 0.0)})
        c_t2 = namespace["_compile"](kernel, sig, {"C": (1.0, -0.0)})
        assert c_t1["name"] != c_t2["name"]
        # Reusing the same int constant hits cache.
        assert namespace["_compile"](kernel, sig, {"C": 1})["name"] == c_int["name"]
