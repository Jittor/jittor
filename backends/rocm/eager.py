"""Load the shape-independent HIP launchers on first eager use."""
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _load_compiled():
    from jittor import compiler, core

    root = Path(__file__).resolve().parent / 'runtime' / 'fast_ops'
    config = compiler.build_config
    module = compiler.compile_custom_ops(
        [str(root / file) for file in ("eager.h", "eager_registration.h", "eager.cu")],
        extra_flags=config.backend_link_flags,
        cuda_flags=config.kernel_compile_flags,
        gen_name_="rocm_eager_launchers",
        return_module=True,
    )
    core._bind_rocm_eager_launchers(module.launch_table())
    return module


def load():
    from jittor import compiler

    if not compiler.build_is_allowed():
        return None
    return _load_compiled()


load.cache_clear = _load_compiled.cache_clear
load.cache_info = _load_compiled.cache_info
