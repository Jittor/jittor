"""Install the optional standalone ROCm kernel library before executing graphs."""
import ctypes
from pathlib import Path
from threading import Lock

_lock = Lock()
_module = None


def install():
    """Compile once and bind the host launcher; call outside graph capture."""
    global _module
    from jittor import compiler, core
    if not compiler.has_rocm:
        raise RuntimeError("precompiled ops require ROCm")
    with _lock:
        if _module is None:
            if core.graph_capture_active():
                raise RuntimeError("install precompiled ops before graph capture")
            root = Path(__file__).resolve().parent / "runtime" / "precompiled_ops"
            module = compiler.compile_custom_ops(
                [str(root / "precompiled.cu")],
                extra_flags=compiler.build_config.backend_link_flags,
                gen_name_="rocm_precompiled_ops", return_module=True,
                cuda_flags="-std=c++17 -fno-fast-math -ffp-contract=off")
            library = ctypes.CDLL(module.__file__)
            getter = library.jittor_rocm_precompiled_launcher
            getter.restype = ctypes.c_uint64
            getter.argtypes = []
            core._bind_rocm_precompiled_ops(1, getter())
            _module = module
    return _module
