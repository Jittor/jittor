"""Check HCCL build arguments without importing a framework or claiming device coverage."""
import ast
import builtins
from contextlib import contextmanager
import os
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[4]
EXTERN = ROOT / "python/jittor/build/compile_extern.py"
COMPILATION = ROOT / "python/jittor/build/compilation.py"

def _function(path, name, namespace):
    tree = ast.parse(path.read_text(encoding="utf8"))
    node = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]

@contextmanager
def _observed_setup(no_mpi):
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        comm = root / "comm"
        source = comm / "hccl"
        source.mkdir(parents=True)
        for name in ("hccl_all_reduce_op.cc", "hccl_all_reduce_op.h", "hccl_mpi_bootstrap.cc"):
            (source / name).write_text("// source fixture")
        cann = root / "cann"
        include = cann / "aarch64-linux/include/hccl"
        include.mkdir(parents=True)
        (include / "hccl.h").write_text("// header fixture")
        library = cann / "aarch64-linux/lib64/libhccl.so"
        library.parent.mkdir(parents=True)
        library.write_bytes(b"not a real library")
        cache = root / "compiler-cache"
        state = SimpleNamespace(os=os, re=re,
                                cc_flags=f' -I"{cache}" -DCORE_FLAG -DIS_ACL ',
                                opt_flags=" -O2 ")
        calls = []
        def observe(sources, **kwargs):
            calls.append((list(sources), kwargs))
            return SimpleNamespace(ops=object())
        namespace = dict(os=os, backend_root=lambda *args: str(comm),
                         jittor_path=str(root / "jittor"),
                         ctypes=SimpleNamespace(CDLL=lambda *args: object()),
                         dlopen_flags=0, LOG=SimpleNamespace(i=lambda *args: None, vv=lambda *args: None),
                         compile_custom_ops=observe, register_library=lambda *args: None,
                         mpi_compile_flags=" -DMPI_ENABLED ")
        setup = _function(EXTERN, "setup_hccl", namespace)
        with patch.dict(os.environ, {"ASCEND_TOOLKIT_HOME": str(cann)}, clear=True):
            setup(no_mpi=no_mpi)
        assert len(calls) == 1
        yield calls[0], include, cache, state

def test_nompi_extra_flags_do_not_include_core_cache():
    with _observed_setup(True) as ((sources, kwargs), include, cache, state):
        flags = kwargs["extra_flags"]
        assert kwargs["gen_name_"] == "jittor_hccl_core_nompi"
        assert kwargs["backend"] == "accelerator" and kwargs["return_module"] is True
        assert "-DJT_HCCL_NO_MPI" in flags and f'-I"{include}"' in flags
        assert str(cache) not in flags and "-DCORE_FLAG" not in flags
        assert not any(p.endswith("hccl_mpi_bootstrap.cc") for p in sources)

def test_mpi_flags_and_bootstrap_remain_inputs():
    with _observed_setup(False) as ((sources, kwargs), include, cache, state):
        flags = kwargs["extra_flags"]
        assert kwargs["gen_name_"] == "jittor_hccl_core"
        assert "-DMPI_ENABLED" in flags and "-DJT_HCCL_NO_MPI" not in flags
        assert f'-I"{include}"' in flags and str(cache) not in flags
        assert any(p.endswith("hccl_mpi_bootstrap.cc") for p in sources)

def test_actual_compile_keeps_core_flags_once_without_scanning_outputs():
    with _observed_setup(True) as ((sources, kwargs), include, cache, state):
        tree = ast.parse(COMPILATION.read_text(encoding="utf8"))
        function = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == "compile_custom_ops")
        call = next(x for x in ast.walk(function) if isinstance(x, ast.Call)
                    and isinstance(x.func, ast.Attribute) and x.func.attr == "compile")
        flags = eval(compile(ast.Expression(body=call.args[1]), str(COMPILATION), "eval"),
                     dict(extra_flags=kwargs["extra_flags"], _compiler_state=state, include_flags=""))
        assert flags.count("-DCORE_FLAG") == flags.count("-DIS_ACL") == 1
        assert flags.count(f'-I"{cache}"') == 1 and f'-I"{include}"' in flags
        def isolated_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "" and level == 1 and "compiler" in fromlist:
                return SimpleNamespace(compiler=state)
            return builtins.__import__(name, globals, locals, fromlist, level)
        namespace = {"__builtins__": dict(vars(builtins), __import__=isolated_import)}
        include_dirs = _function(COMPILATION, "_custom_op_include_dirs", namespace)
        actual = include_dirs(sources, [], kwargs["extra_flags"])
        assert str(include) in actual and str(cache) not in actual
