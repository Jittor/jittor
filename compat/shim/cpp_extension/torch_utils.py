"""torch.utils.cpp_extension facade backed by Jittor's extension builder.

This module is shared by both entry points:

* deployed ``import torch`` via ``jittor/compat/shim/resources/torch/__init__.py``
* explicit ``jittor.compat.shim.activate()`` followed by ``import torch``

Keeping the facade here avoids two subtly different BuildExtension/load
implementations for PyTorch-style CUDA extensions such as 3DGS' rasterizer.
"""
import importlib.util
import os
import subprocess
import sys
import sysconfig
import types
import hashlib
import re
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


class _JtTorchExtension:
    """setuptools.Extension subclass carrying metadata BuildExtension needs."""

    def __new__(cls, name, sources, include_dirs=None, define_macros=None,
                extra_compile_args=None, extra_link_args=None, **kw):
        from setuptools import Extension
        ext = Extension(
            name, list(sources),
            include_dirs=list(include_dirs or []),
            define_macros=list(define_macros or []),
            language="c++",
        )
        ext.extra_compile_args = extra_compile_args if extra_compile_args is not None else {}
        ext.extra_link_args = list(extra_link_args or [])
        ext._jt_is_cuda = (cls is not _CppExtensionCPU)
        return ext


class _CppExtensionCPU(_JtTorchExtension):
    pass


def CUDAExtension(name, sources, include_dirs=None, define_macros=None,
                  extra_compile_args=None, extra_link_args=None, **kw):
    return _JtTorchExtension(name, sources, include_dirs=include_dirs,
                             define_macros=define_macros,
                             extra_compile_args=extra_compile_args,
                             extra_link_args=extra_link_args, **kw)


def CppExtension(name, sources, include_dirs=None, define_macros=None,
                 extra_compile_args=None, extra_link_args=None, **kw):
    return _CppExtensionCPU(name, sources, include_dirs=include_dirs,
                            define_macros=define_macros,
                            extra_compile_args=extra_compile_args,
                            extra_link_args=extra_link_args, **kw)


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
            return cls

        def build_extension(self, ext):
            from jittor.compat.shim import cpp_extension as _b
            eca = getattr(ext, "extra_compile_args", {}) or {}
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
                extra_ldflags=list(getattr(ext, "extra_link_args", []) or []),
                verbose=True,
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


def load(name, sources, extra_include_paths=None, extra_cflags=None,
         extra_cuda_cflags=None, extra_ldflags=None, build_directory=None,
         verbose=False, define_macros=None, force=False,
         import_identity=None, object_cache_dir=None,
         cache_path_aliases=None, **kw):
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


def load_inline(name, cpp_sources=None, cuda_sources=None, functions=None,
                extra_include_paths=None, extra_cflags=None,
                extra_cuda_cflags=None, extra_ldflags=None, build_directory=None,
                verbose=False, with_cuda=None, import_identity=None, **kw):
    """Write inline sources to files and defer to :func:`load`."""
    if isinstance(cpp_sources, str):
        cpp_sources = [cpp_sources]
    if isinstance(cuda_sources, str):
        cuda_sources = [cuda_sources]
    build_directory = build_directory or _default_build_root("inline", name)
    os.makedirs(build_directory, exist_ok=True)
    srcs = []
    cpp_body = "\n".join(cpp_sources or [])
    if functions:
        if isinstance(functions, dict):
            names = list(functions.keys())
        elif isinstance(functions, str):
            names = [functions]
        else:
            names = list(functions)
        binds = "\n".join(f'  m.def("{fn}", &{fn});' for fn in names)
        cpp_body += (
            '\n#include <torch/extension.h>\n'
            'PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n' + binds + '\n}\n'
        )
    if cpp_body.strip():
        p = os.path.join(build_directory, name + "_inline.cpp")
        _write_if_changed(p, cpp_body)
        srcs.append(p)
    for i, cu in enumerate(cuda_sources or []):
        p = os.path.join(build_directory, f"{name}_inline_{i}.cu")
        _write_if_changed(p, cu)
        srcs.append(p)
    return load(name, srcs, extra_include_paths=extra_include_paths,
                extra_cflags=extra_cflags, extra_cuda_cflags=extra_cuda_cflags,
                extra_ldflags=extra_ldflags, build_directory=build_directory,
                verbose=verbose, import_identity=import_identity)


def include_paths(cuda=False):
    from jittor.compat.shim import cpp_extension as _b
    c = _b.cfg()
    inc = [_b.SHIM_INCLUDE, c["src_inc"], c["extern_inc"], c["extern_cuda_inc"],
           c["py_inc"]]
    if c["pybind_inc"]:
        inc.append(c["pybind_inc"])
    inc += list(c["core_dirs"])
    if cuda:
        inc += list(c.get("cuda_includes", (c["cuda_inc"],)))
    return [p for p in inc if p]


def library_paths(cuda=False):
    from jittor.compat.shim import cpp_extension as _b
    c = _b.cfg()
    libs = list(c["core_dirs"])
    if cuda:
        libs += list(c.get("cuda_libs", (c["cuda_lib"],)))
    return libs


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



def get_default_build_root():
    """Return the Native Torch user-cache root for the current Linux host."""
    cache_root = os.environ.get("XDG_CACHE_HOME", os.path.join(
        os.path.expanduser("~"), ".cache"))
    return os.path.realpath(os.path.join(cache_root, "torch_extensions"))


def _get_build_directory(name, verbose):
    """Mirror torch.utils.cpp_extension's versioned per-extension directory."""
    root = os.environ.get("TORCH_EXTENSIONS_DIR")
    if root is None:
        root = get_default_build_root()
        torch = sys.modules.get("torch")
        if torch is None:
            raise RuntimeError("torch namespace is not installed")
        version = getattr(torch, "version", None)
        cuda_version = getattr(version, "cuda", None)
        cu = "cpu" if cuda_version is None else "cu" + str(cuda_version).replace(".", "")
        py = "py{}{}{}".format(sys.version_info.major, sys.version_info.minor, getattr(sys, "abiflags", ""))
        root = os.path.join(root, py + "_" + cu)
    if verbose:
        import logging
        logging.getLogger(__name__).info("Using %s as Torch extensions root...", root)
    directory = os.path.join(root, name)
    os.makedirs(directory, exist_ok=True)
    return directory


def _get_cuda_arch_flags(cflags=None):
    """Match Native Torch arch selection, including its no-visible-device error."""
    if cflags is not None:
        for flag in cflags:
            if "TORCH_EXTENSION_NAME" in flag:
                continue
            if "arch" in flag:
                return []
    named = {
        "Kepler+Tesla":"3.7", "Kepler":"3.5+PTX", "Maxwell+Tegra":"5.3",
        "Maxwell":"5.0;5.2+PTX", "Pascal":"6.0;6.1+PTX", "Volta+Tegra":"7.2",
        "Volta":"7.0+PTX", "Turing":"7.5+PTX", "Ampere+Tegra":"8.7",
        "Ampere":"8.0;8.6+PTX", "Ada":"8.9+PTX", "Hopper":"9.0+PTX",
        "Blackwell+Tegra":"11.0", "Blackwell":"10.0;10.3;12.0;12.1+PTX",
    }
    supported = ['3.5','3.7','5.0','5.2','5.3','6.0','6.1','6.2','7.0','7.2','7.5','8.0','8.6','8.7','8.9','9.0','9.0a','10.0','10.0a','11.0','11.0a','10.3','10.3a','12.0','12.0a','12.1','12.1a']
    valid = supported + [x + "+PTX" for x in supported]
    arch_text = os.environ.get("TORCH_CUDA_ARCH_LIST")
    if not arch_text or arch_text == "native":
        torch = sys.modules.get("torch")
        if torch is None or not hasattr(torch, "cuda"):
            raise RuntimeError("torch CUDA namespace is unavailable")
        device_count = torch.cuda.device_count()
        if device_count and not hasattr(torch.cuda, "get_arch_list"):
            raise RuntimeError(
                "automatic CUDA architecture inventory is unsupported by the "
                "Jittor Torch facade; set TORCH_CUDA_ARCH_LIST explicitly"
            )
        arches = []
        for index in range(device_count):
            capability = torch.cuda.get_device_capability(index)
            supported_sms = [int("".join(re.findall(r"\d+", item.split("_")[1])))
                             for item in torch.cuda.get_arch_list() if "sm_" in item]
            max_sm = max((sm // 10, sm % 10) for sm in supported_sms)
            capability = min(max_sm, capability)
            arch = "{}.{}".format(*capability)
            if arch not in arches:
                arches.append(arch)
        arches.sort()
        arches[-1] += "+PTX"
        if not arch_text and (not torch.distributed.is_available() or not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0):
            import logging
            logging.getLogger(__name__).debug("TORCH_CUDA_ARCH_LIST is not set; using %s", ";".join(arches))
    else:
        arch_text = arch_text.replace(" ", ";")
        for key, value in named.items():
            arch_text = arch_text.replace(key, value)
        arches = arch_text.split(";")
    flags=[]
    for arch in arches:
        if arch not in valid:
            raise ValueError("Unknown CUDA arch ({}) or GPU not supported".format(arch))
        version=arch.split("+")[0]
        major,minor=version.split(".")
        num=major+minor
        flags.append("-gencode=arch=compute_{},code=sm_{}".format(num,num))
        if arch.endswith("+PTX"):
            flags.append("-gencode=arch=compute_{},code=compute_{}".format(num,num))
    return sorted(set(flags))

def make_cpp_extension_module():
    mod = types.ModuleType("torch.utils.cpp_extension")
    mod.LIB_EXT = ".pyd" if sys.platform == "win32" else ".so"
    mod.BuildExtension = BuildExtension
    mod.CUDAExtension = CUDAExtension
    mod.CppExtension = CppExtension
    mod.load = load
    mod.load_inline = load_inline
    mod.get_default_build_root = get_default_build_root
    mod._get_build_directory = _get_build_directory
    mod._get_cuda_arch_flags = _get_cuda_arch_flags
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
