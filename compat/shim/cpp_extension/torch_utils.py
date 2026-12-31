"""torch.utils.cpp_extension facade backed by Jittor's extension builder.

This module is shared by both entry points:

* deployed ``import torch`` via ``jittor/compat/shim/resources/torch/__init__.py``
* explicit ``jittor.compat.shim.activate()`` followed by ``import torch``

Keeping the facade here avoids two subtly different BuildExtension/load
implementations for PyTorch-style CUDA extensions such as 3DGS' rasterizer.
"""
from __future__ import annotations
import importlib.util
import os
import subprocess
import sys
import sysconfig
import types
import hashlib
from ...diagnostics import EXPECTED, swallowed
from ...transaction import runtime_hook, TransactionConflict


def _jt_cpp_build_cfg():
    from jittor.compat.shim import cpp_extension as _b
    return _b.cfg()


def _default_build_root(*parts):
    root = os.environ.get("JITTOR_TORCH_EXTENSIONS_DIR")
    if root is None:
        try:
            import jittor as _jt
            root = os.path.join(_jt.flags.cache_path, "torch_extensions")
        except EXPECTED as exc:
            swallowed("shim/cpp_extension/torch_utils.py _default_build_root: import jittor as _jt", exc)
            root = os.path.join(os.path.expanduser("~"), ".cache", "jittor_torch_extensions")
    return os.path.join(root, *parts)


def _external_build_dir(kind, ext_name, output_path=None):
    key = os.path.abspath(output_path or ext_name)
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    return _default_build_root(kind, ext_name.replace(".", "_"), digest)


def _write_if_changed(path, data):
    old = None
    try:
        with open(path, "r", encoding="utf-8") as f:
            old = f.read()
    except OSError as exc:
        swallowed("shim/cpp_extension/torch_utils.py _write_if_changed: with open(path, 'r', encoding='utf-8') as f:", exc)
    if old == data:
        return
    with open(path, "w", encoding="utf-8") as f:
        f.write(data)


_SYNTHETIC_TORCH_LIBS = frozenset({
    "c10",
    "torch",
    "torch_cpu",
    "torch_python",
    "c10_cuda",
    "torch_cuda",
    "c10_hip",
    "torch_hip",
})


def _validate_extension_sources(sources):
    if isinstance(sources, (str, bytes)) or not hasattr(sources, "__iter__"):
        raise TypeError(
            "'sources' must be an iterable of strings or PathLike objects, not a string"
        )
    return [os.fspath(s) if isinstance(s, os.PathLike) else s for s in sources]


def CppExtension(name, sources, *args, **kwargs):
    from setuptools import Extension

    sources = _validate_extension_sources(sources)
    include_dirs = list(kwargs.get("include_dirs", []) or [])
    include_dirs += include_paths()
    kwargs["include_dirs"] = include_dirs

    library_dirs = list(kwargs.get("library_dirs", []) or [])
    library_dirs += library_paths()
    kwargs["library_dirs"] = library_dirs

    libraries = list(kwargs.get("libraries", []) or [])
    libraries.extend(["c10", "torch", "torch_cpu"])
    if not kwargs.get("py_limited_api", False):
        libraries.append("torch_python")
    if sys.platform == "win32":
        libraries.append("sleef")
    kwargs["libraries"] = libraries
    kwargs["language"] = "c++"

    ext = Extension(name, sources, *args, **kwargs)
    ext._jt_is_cuda = False
    return ext


def CUDAExtension(name, sources, *args, **kwargs):
    from setuptools import Extension

    sources = _validate_extension_sources(sources)
    library_dirs = list(kwargs.get("library_dirs", []) or [])
    library_dirs += library_paths(device_type="cuda")
    kwargs["library_dirs"] = library_dirs

    libraries = list(kwargs.get("libraries", []) or [])
    libraries.extend(["c10", "torch", "torch_cpu"])
    if not kwargs.get("py_limited_api", False):
        libraries.append("torch_python")
    libraries.extend(["cudart", "c10_cuda", "torch_cuda"])
    kwargs["libraries"] = libraries

    include_dirs = list(kwargs.get("include_dirs", []) or [])
    include_dirs += include_paths(device_type="cuda")
    kwargs["include_dirs"] = include_dirs
    kwargs["language"] = "c++"

    ext = Extension(name, sources, *args, **kwargs)
    ext._jt_is_cuda = True
    return ext


def _with_host_release_cflags(extra_cflags, *, debug=False):
    # We invoke the host compiler directly, bypassing setuptools' Python
    # build flags. Preserve its release assertion mode before caller flags
    # so that an explicit -UNDEBUG still wins.
    if not debug and "-DNDEBUG" in (sysconfig.get_config_var("CFLAGS") or "").split():
        return ["-DNDEBUG", *(extra_cflags or [])]
    return None if extra_cflags is None else list(extra_cflags)


def _make_build_extension():
    from setuptools.command.build_ext import build_ext as _setuptools_build_ext

    class BuildExtension(_setuptools_build_ext):
        """Route torch-style extensions through Jittor's libtorch ABI shim."""

        @classmethod
        def with_options(cls, **options):
            class cls_with_options(cls):
                def __init__(self, *args, **kwargs):
                    kwargs.update(options)
                    super().__init__(*args, **kwargs)

            return cls_with_options

        def __init__(self, *args, **kwargs):
            no_abi = kwargs.pop("no_python_abi_suffix", False)
            use_ninja = kwargs.pop("use_ninja", True)
            extra_opts = {}
            for k in list(kwargs.keys()):
                if not hasattr(_setuptools_build_ext, k) and k not in ("dist",):
                    extra_opts[k] = kwargs.pop(k)
            super().__init__(*args, **kwargs)
            self.no_python_abi_suffix = no_abi
            self.use_ninja = bool(use_ninja) and is_ninja_available()
            for k, v in extra_opts.items():
                setattr(self, k, v)

        def build_extension(self, ext):
            from jittor.compat.shim import cpp_extension as _b
            eca = getattr(ext, "extra_compile_args", None) or []
            if isinstance(eca, dict):
                extra_cflags = eca.get("cxx")
                extra_cuda_cflags = eca.get("nvcc")
            else:
                extra_cflags = list(eca)
                extra_cuda_cflags = list(eca)

            extra_cflags = _with_host_release_cflags(extra_cflags, debug=bool(self.debug))

            define_macros = []
            for m in (ext.define_macros or []):
                if isinstance(m, (tuple, list)):
                    nm = m[0]
                    val = m[1] if len(m) > 1 else None
                    define_macros.append((nm, val) if val is not None else nm)
                else:
                    define_macros.append(m)

            ldflags = []
            lib_dirs = list(getattr(ext, "library_dirs", []) or [])
            for d in lib_dirs:
                ldflags.append(f"-L{d}")
            for obj in (getattr(ext, "extra_objects", []) or []):
                ldflags.append(os.fspath(obj))
            for lib in (getattr(ext, "libraries", []) or []):
                if lib in _SYNTHETIC_TORCH_LIBS:
                    has_physical = any(
                        os.path.exists(os.path.join(d, f"lib{lib}.so"))
                        or os.path.exists(os.path.join(d, f"lib{lib}.a"))
                        for d in lib_dirs
                    )
                    if not has_physical:
                        continue
                ldflags.append(f"-l{lib}")
            for rdir in (getattr(ext, "runtime_library_dirs", []) or []):
                ldflags.extend(["-Xcompiler", f"-Wl,-rpath,{rdir}"])
            ldflags.extend(list(getattr(ext, "extra_link_args", []) or []))

            out_path = self.get_ext_fullpath(ext.name)
            os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
            build_dir = _external_build_dir("build_ext", ext.name, out_path)
            _b.build(
                name=ext.name.split(".")[-1],
                sources=[os.path.abspath(s) for s in ext.sources],
                build_dir=build_dir,
                output_path=out_path,
                include_dirs=list(ext.include_dirs or []),
                define_macros=define_macros,
                extra_cflags=extra_cflags,
                extra_cuda_cflags=extra_cuda_cflags,
                extra_ldflags=ldflags,
                verbose=bool(getattr(self, "verbose", True)),
            )

        def get_ext_filename(self, ext_name):
            suffix = _jt_cpp_build_cfg()["ext_suffix"]
            return os.path.join(*ext_name.split(".")) + suffix

    return BuildExtension


try:
    BuildExtension = _make_build_extension()
except EXPECTED as exc:
    swallowed("shim/cpp_extension/torch_utils.py <module>: BuildExtension = _make_build_extension()", exc)
    class BuildExtension:
        def __init__(self, *a, **k):
            raise RuntimeError(
                "torch.utils.cpp_extension.BuildExtension requires setuptools, "
                "which could not be imported")

        @classmethod
        def with_options(cls, **options):
            return cls


def _extension_import_name(name, import_identity=None):
    """Return a cache-isolated import name without changing ``PyInit_*``.

    CPython resolves an extension's initialization symbol from the last
    component of a dotted module name.  A synthetic parent namespace therefore
    gives each build a distinct import identity while preserving the compiled
    extension name and its exported ``PyInit_<name>`` symbol.
    """
    if import_identity is None:
        return name
    import_name = str(import_identity).strip().strip(".")
    if not import_name:
        raise ValueError("import_identity must be a non-empty value")
    parts = import_name.split(".")
    if len(parts) < 2 or any(not part.isidentifier() for part in parts):
        raise ValueError(
            "import_identity must be a dotted Python module name")
    if parts[-1] != name:
        raise ValueError(
            "import_identity must end with the compiled extension name %r" % name)
    return import_name


def load(name, sources, extra_cflags=None, extra_cuda_cflags=None,
         extra_sycl_cflags=None, extra_ldflags=None, extra_include_paths=None,
         build_directory=None, verbose=False, with_cuda=None, with_sycl=None,
         is_python_module=True, is_standalone=False, keep_intermediates=True,
         define_macros=None, force=False, import_identity=None,
         object_cache_dir=None, cache_path_aliases=None):
    """Compile sources against Jittor's libtorch ABI shim and import the module.

    ``import_identity`` isolates Python's extension-module cache.  It does not
    alter the build name, output filename, or compiled initialization symbol.
    """
    import_name = _extension_import_name(name, import_identity)
    from jittor.compat.shim import cpp_extension as _b
    if isinstance(sources, str):
        sources = [sources]
    build_directory = build_directory or _default_build_root("load", name)
    os.makedirs(build_directory, exist_ok=True)
    suffix = _b.cfg()["ext_suffix"]
    out_path = os.path.join(build_directory, name + suffix)
    build_kwargs = dict(
        name=name,
        sources=[os.path.abspath(s) for s in sources],
        build_dir=build_directory,
        output_path=out_path,
        include_dirs=list(extra_include_paths or []),
        define_macros=list(define_macros or []),
        extra_cflags=list(_with_host_release_cflags(extra_cflags) or []),
        extra_cuda_cflags=list(extra_cuda_cflags or []),
        extra_ldflags=list(extra_ldflags or []),
        verbose=verbose,
        force=force,
    )
    if object_cache_dir is not None:
        build_kwargs["object_cache_dir"] = object_cache_dir
    if cache_path_aliases is not None:
        build_kwargs["cache_path_aliases"] = cache_path_aliases
    _b.build(**build_kwargs)
    loaded = sys.modules.get(import_name)
    if (not force) and loaded is not None and \
       os.path.abspath(getattr(loaded, "__file__", "") or "") == os.path.abspath(out_path):
        return loaded
    if loaded is not None and os.path.abspath(getattr(loaded, "__file__", "") or "") != os.path.abspath(out_path):
        raise TransactionConflict("extension module name is owned by another source: " + import_name)
    with runtime_hook(("cpp_extension", import_name)) as transaction:
        spec = importlib.util.spec_from_file_location(import_name, out_path)
        mod = importlib.util.module_from_spec(spec)
        transaction.replace_module(sys.modules, import_name, mod, expected=loaded)
        spec.loader.exec_module(mod)
    return mod


def load_inline(name, cpp_sources, cuda_sources=None, sycl_sources=None,
                functions=None, extra_cflags=None, extra_cuda_cflags=None,
                extra_sycl_cflags=None, extra_ldflags=None,
                extra_include_paths=None, build_directory=None, verbose=False,
                with_cuda=None, with_sycl=None, is_python_module=True,
                with_pytorch_error_handling=True, keep_intermediates=True,
                use_pch=False, no_implicit_headers=False,
                import_identity=None):
    """Write inline sources to files and defer to :func:`load`."""
    if cpp_sources is None:
        raise TypeError("load_inline() requires 'cpp_sources' (str or sequence of str), got None")
    if isinstance(cpp_sources, str):
        cpp_sources = [cpp_sources]
    else:
        cpp_sources = list(cpp_sources)
    if isinstance(cuda_sources, str):
        cuda_sources = [cuda_sources]
    elif cuda_sources is not None:
        cuda_sources = list(cuda_sources)

    names = None
    if functions is not None:
        if isinstance(functions, str):
            names = {functions: functions}
        elif isinstance(functions, list):
            names = {fn: fn for fn in functions}
        elif isinstance(functions, dict):
            names = dict(functions)
        else:
            raise ValueError(
                f"Expected 'functions' to be a list or dict, but was {type(functions)}"
            )

    build_directory = build_directory or _default_build_root("inline", name)
    os.makedirs(build_directory, exist_ok=True)
    srcs = []
    cpp_body = "\n".join(cpp_sources)
    if names:
        binds = "\n".join(
            f'  m.def("{fn}", &{fn}, "{doc}");' for fn, doc in names.items()
        )
        header = "" if no_implicit_headers else "\n#include <torch/extension.h>\n"
        cpp_body += (
            header
            + "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n"
            + binds
            + "\n}\n"
        )
    if cpp_body.strip():
        p = os.path.join(build_directory, name + "_inline.cpp")
        _write_if_changed(p, cpp_body)
        srcs.append(p)
    for i, cu in enumerate(cuda_sources or []):
        p = os.path.join(build_directory, f"{name}_inline_{i}.cu")
        _write_if_changed(p, cu)
        srcs.append(p)
    return load(
        name,
        srcs,
        extra_cflags=extra_cflags,
        extra_cuda_cflags=extra_cuda_cflags,
        extra_sycl_cflags=extra_sycl_cflags,
        extra_ldflags=extra_ldflags,
        extra_include_paths=extra_include_paths,
        build_directory=build_directory,
        verbose=verbose,
        with_cuda=with_cuda,
        with_sycl=with_sycl,
        is_python_module=is_python_module,
        keep_intermediates=keep_intermediates,
        import_identity=import_identity,
    )


def include_paths(device_type: str = "cpu", torch_include_dirs=True) -> list[str]:
    from jittor.compat.shim import cpp_extension as _b
    c = _b.cfg()
    inc: list[str] = []
    if torch_include_dirs:
        inc.extend([
            _b.SHIM_INCLUDE, c["src_inc"], c["extern_inc"], c["extern_cuda_inc"],
            c["py_inc"],
        ])
        if c["pybind_inc"]:
            inc.append(c["pybind_inc"])
        inc.extend(list(c["core_dirs"]))
    if device_type == "cuda":
        env_cuda = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
        if env_cuda:
            cuda_inc = os.path.join(env_cuda, "include")
            if cuda_inc != "/usr/include":
                inc.append(cuda_inc)
        else:
            inc.extend(list(c.get("cuda_includes", (c["cuda_inc"],))))
        cuda_inc_path = os.environ.get("CUDA_INC_PATH")
        if cuda_inc_path and cuda_inc_path != "/usr/include":
            inc.append(cuda_inc_path)
    return [p for p in inc if p]


def library_paths(
    device_type: str = "cpu",
    torch_include_dirs: bool = True,
    cross_target_platform: str | None = None,
) -> list[str]:
    from jittor.compat.shim import cpp_extension as _b
    c = _b.cfg()
    libs: list[str] = []
    if torch_include_dirs:
        libs.extend(list(c["core_dirs"]))
    if device_type == "cuda":
        if cross_target_platform == "windows":
            win_cuda = os.environ.get("WINDOWS_CUDA_HOME")
            if win_cuda is None:
                raise RuntimeError("Need to set WINDOWS_CUDA_HOME for windows cross-compilation")
            libs.append(os.path.join(win_cuda, "lib", "x64"))
        else:
            env_cuda = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
            if env_cuda:
                lib_dir = "lib64"
                if (
                    not os.path.exists(os.path.join(env_cuda, lib_dir))
                    and os.path.exists(os.path.join(env_cuda, "lib"))
                ):
                    lib_dir = "lib"
                libs.append(os.path.join(env_cuda, lib_dir))
            else:
                libs.extend(list(c.get("cuda_libs", (c["cuda_lib"],))))
    return [p for p in libs if p]


def _jt_cuda_home():
    try:
        return _jt_cpp_build_cfg()["cuda_home"]
    except EXPECTED as exc:
        swallowed("shim/cpp_extension/torch_utils.py _jt_cuda_home: return _jt_cpp_build_cfg()['cuda_home']", exc)
        return os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")


def is_ninja_available():
    """Whether a ``ninja`` executable answers, as torch defines the query.

    DeepSpeed's op builders import this pair before a JIT load; without them
    the optional CPU ``deepspeed_shm_comm`` op cannot reach the builder at all.
    The shim's ``load`` drives its own build, so this is the capability probe
    torch code expects, not a build implementation.
    """
    try:
        subprocess.check_output(["ninja", "--version"])
    except (OSError, subprocess.SubprocessError):
        return False
    return True


def verify_ninja_availability():
    """Raise the same ``RuntimeError`` torch raises when ninja is missing."""
    if not is_ninja_available():
        raise RuntimeError(
            "Ninja is required to load C++ extensions (pip install ninja to get it)")


def make_cpp_extension_module():
    mod = types.ModuleType("torch.utils.cpp_extension")
    mod.LIB_EXT = ".pyd" if sys.platform == "win32" else ".so"
    mod.BuildExtension = BuildExtension
    mod.CUDAExtension = CUDAExtension
    mod.CppExtension = CppExtension
    mod.load = load
    mod.load_inline = load_inline
    mod.include_paths = include_paths
    mod.library_paths = library_paths
    mod.is_ninja_available = is_ninja_available
    mod.verify_ninja_availability = verify_ninja_availability
    mod.IS_HIP_EXTENSION = False
    mod.ROCM_HOME = None
    torch = sys.modules.get("torch")
    cuda_version = getattr(getattr(torch, "version", None), "cuda", None)
    cuda_module = getattr(torch, "cuda", None)
    is_compiled = getattr(cuda_module, "_is_compiled", None)
    if cuda_version is not None and callable(is_compiled) and is_compiled():
        try:
            mod.CUDA_HOME = _jt_cuda_home()
        except EXPECTED as exc:
            swallowed("shim/cpp_extension/torch_utils.py make_cpp_extension_module: mod.CUDA_HOME = _jt_cuda_home()", exc)
            mod.CUDA_HOME = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    else:
        # Native Torch sets CUDA_HOME=None for a CPU-only build, even if a CUDA
        # toolkit happens to be installed on the host.
        mod.CUDA_HOME = None
    mod._jittor_cpp_extension = True
    return mod


def install_cpp_extension(utils_module=None, registry=None):
    from jittor.compat.torch.context import registry_for

    root_module = getattr(registry, "root_module", None) or (
        sys.modules.get("torch") or sys.modules.get("jittor")
    )
    if root_module is None:
        raise RuntimeError("torch root module is not installed")
    registry = registry_for(root_module, registry)
    mod = registry.get("torch.utils.cpp_extension")
    if mod is None:
        mod = make_cpp_extension_module()
        registry.publish("torch.utils.cpp_extension", mod)
    elif not getattr(mod, "_jittor_cpp_extension", False):
        replacement = make_cpp_extension_module()
        registry.publish("torch.utils.cpp_extension", replacement)
    else:
        registry.publish("torch.utils.cpp_extension", mod)
    if utils_module is not None:
        utils_module.cpp_extension = mod
    return mod
