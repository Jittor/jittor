"""
jittor.compat.shim.cpp_extension — compile a PyTorch C++/CUDA extension against the
Jittor-backed libtorch ABI shim, with ZERO dependency on real libtorch.

This is the in-core relocation of the standalone ``jtorch/build.py`` driver: the
shim headers (``include/torch/extension.h`` etc.) and the single jittor/CUDA impl
TU (``src/jtorch_aten.cu``) now live INSIDE jittor (next to this file), so a torch
extension's own ``.cu``/``.cpp`` kernels compile unchanged and operate on Jittor
Vars at the Python boundary — no external adapter needed.

A torch extension is normally built by ``torch.utils.cpp_extension`` which pulls
libtorch's include dirs + links ``libtorch.so``.  Here we instead point the build
at our shim headers (providing ``torch/extension.h`` etc.) and link Jittor's core
shared libraries.

The toolchain config (compiler, nvcc, CUDA arch, include/lib dirs, the jittor core
.so names) is harvested at runtime from ``jittor.compiler`` so this is portable
across machines.  Discovered the hard way: jittor's core libs are named
``jittor_core.cpython-*.so`` with NO ``lib`` prefix, so GNU ld needs the exact-name
``-l:jittor_core.cpython-*.so`` (colon) syntax, not ``-ljittor_core.cpython-*``.

The public entry point ``build(name, sources, build_dir, ...)`` is what the real
``torch.utils.cpp_extension`` shim (in ``torch__init__.py``) delegates to.
"""
import os
import sys
import glob
import importlib.machinery
import subprocess
import sysconfig
import hashlib
import json
import re
import shlex
import threading

from jittor.compat.diagnostics import swallowed
from concurrent.futures import ThreadPoolExecutor, as_completed
from ..build import _file_state as _binary_state
from ...diagnostics import EXPECTED, swallowed

# --- in-jittor shim locations (was jtorch/include + jtorch/src in the adapter) ---
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SHIM_INCLUDE = os.path.join(_THIS_DIR, "include")
SHIM_SOURCES = [os.path.join(_THIS_DIR, "src", "jtorch_aten.cu")]
CXX11_ABI = True

_TORCH_NAMED_CUDA_ARCHES = {
    "kepler+tesla": "3.7",
    "kepler": "3.5+PTX",
    "maxwell+tegra": "5.3",
    "maxwell": "5.0;5.2+PTX",
    "pascal": "6.0;6.1+PTX",
    "volta+tegra": "7.2",
    "volta": "7.0+PTX",
    "turing": "7.5+PTX",
    "ampere+tegra": "8.7",
    "ampere": "8.0;8.6+PTX",
    "ada": "8.9+PTX",
    "hopper": "9.0+PTX",
}


def _cuda_arch_number(value):
    text = str(value).strip().lower()
    for prefix in ("sm_", "compute_"):
        if text.startswith(prefix):
            text = text[len(prefix):]
    if text.endswith("+ptx"):
        text = text[:-4]
    text = text.replace(".", "")
    return text if text.isdigit() else None


def _torch_cuda_arch_flags(value):
    flags = []
    items = []
    for item in re.split(r"[;,\s]+", str(value or "").strip()):
        expanded = _TORCH_NAMED_CUDA_ARCHES.get(item.lower(), item)
        items.extend(re.split(r"[;,\s]+", expanded))
    for item in items:
        if not item:
            continue
        ptx = item.lower().endswith("+ptx")
        arch = _cuda_arch_number(item)
        if arch is None:
            raise RuntimeError(
                f"unsupported TORCH_CUDA_ARCH_LIST entry: {item!r}"
            )
        flag = f"-gencode=arch=compute_{arch},code=sm_{arch}"
        if flag not in flags:
            flags.append(flag)
        if ptx:
            ptx_flag = f"-gencode=arch=compute_{arch},code=compute_{arch}"
            if ptx_flag not in flags:
                flags.append(ptx_flag)
    return flags


def _jittor_cuda_arch_flags(jittor):
    archs = []
    for value in getattr(jittor.flags, "cuda_archs", ()):
        arch = _cuda_arch_number(value)
        if arch is not None and arch not in archs:
            archs.append(arch)
    archs.sort(key=int)
    if not archs:
        return []
    return [f"-arch=compute_{archs[0]}"] + [
        f"-code=sm_{arch}" for arch in archs
    ]


def _compiler_cuda_arch_flags(value):
    tokens = shlex.split(str(value or ""))
    flags = []
    index = 0
    options = {
        "-arch", "--gpu-architecture", "-code", "--gpu-code",
        "-gencode", "--generate-code",
    }
    while index < len(tokens):
        token = tokens[index]
        if token in options and index + 1 < len(tokens):
            flags.extend((token, tokens[index + 1]))
            index += 2
            continue
        if token.startswith((
                "-arch=", "--gpu-architecture=", "-code=", "--gpu-code=",
                "-gencode=", "--generate-code=",
        )):
            flags.append(token)
        index += 1
    return flags


def _cuda_arch_flags(jittor, compiler, *, required=True):
    explicit = os.environ.get("TORCH_CUDA_ARCH_LIST")
    if explicit:
        flags = _torch_cuda_arch_flags(explicit)
        if flags:
            return flags
    flags = _jittor_cuda_arch_flags(jittor)
    if flags:
        return flags
    flags = _compiler_cuda_arch_flags(getattr(compiler, "nvcc_flags", ""))
    if flags or not required:
        return flags
    raise RuntimeError(
        "cannot determine CUDA architecture; make a GPU visible or set "
        "TORCH_CUDA_ARCH_LIST (for example, 8.9)"
    )


def _find_pybind_include():
    """Return a pybind11 include dir without requiring pybind11 to be importable.

    Some environments have pybind11 headers in the base interpreter/conda env or
    vendored under a real torch install, while the active venv cannot import the
    ``pybind11`` Python package.  A C++ extension only needs the headers.
    """
    try:
        import pybind11
        inc = pybind11.get_include()
        if os.path.isfile(os.path.join(inc, "pybind11", "pybind11.h")):
            return inc
    except EXPECTED as exc:
        swallowed("shim/cpp_extension/__init__.py _find_pybind_include: import pybind11", exc)

    candidates = []
    for prefix in dict.fromkeys([
        sys.prefix,
        getattr(sys, "base_prefix", None),
        os.environ.get("CONDA_PREFIX"),
    ]):
        if prefix:
            candidates += glob.glob(os.path.join(
                prefix, "lib", "python*", "site-packages", "pybind11", "include"))
            candidates.append(os.path.join(prefix, "include"))

    for p in list(sys.path):
        candidates.append(os.path.join(p, "pybind11", "include"))
        candidates.append(os.path.join(p, "torch", "include"))

    for inc in candidates:
        if inc and os.path.isfile(os.path.join(inc, "pybind11", "pybind11.h")):
            return inc
    return None


def _jittor_config():
    """Harvest the exact toolchain config from jittor.compiler (cached)."""
    # Importing the root package ensures its native core is compiled and loaded.
    import jittor  # noqa: F401
    from jittor import compiler as c
    from jittor_utils.backend_resources import backend_root, core_root

    cache_path = c.cache_path
    jittor_path = c.jittor_path  # .../python/jittor

    # locate the two core shared libs (no 'lib' prefix). jittor_core lives in the
    # cu<ver> subdir, jit_utils_core in its parent -> search from the parent.
    search_root = os.path.dirname(cache_path)
    cores = {}
    for base in ("jittor_core", "jit_utils_core"):
        hits = glob.glob(os.path.join(search_root, "**", base + ".*.so"), recursive=True)
        # Only this interpreter's ABI. A core built for another Python links
        # and loads, then runs a second copy of the runtime's static state.
        suffixes = tuple(importlib.machinery.EXTENSION_SUFFIXES)
        hits = [h for h in hits if os.path.basename(h)[len(base):] in suffixes]
        if not hits:
            raise RuntimeError(f"cannot find {base}.*.so under {search_root}")
        # prefer the shallowest path
        hits.sort(key=lambda p: len(p))
        cores[base] = hits[0]

    py_inc = sysconfig.get_path("include")
    pybind_inc = _find_pybind_include()

    # CUDA toolkit dir that jittor uses (parent of nvcc)
    nvcc = c.nvcc_path
    cuda_home = os.path.dirname(os.path.dirname(nvcc))
    cuda_includes = list(getattr(c, "cuda_include_dirs", ()))
    cuda_libs = list(getattr(c, "cuda_lib_dirs", ()))
    if not cuda_includes:
        cuda_includes = [os.path.join(cuda_home, "include")]
    if not cuda_libs:
        cuda_libs = [os.path.join(cuda_home, "lib64")]
    cudart_lib = c.find_cuda_library("cudart")
    cuda_wheel_stack = getattr(c, "cuda_wheel_stack", None)

    # Match torch cpp_extension's explicit arch override, otherwise compile for
    # the GPUs Jittor detected in this process. Do not inherit Jittor JIT math
    # flags: project extensions keep nvcc's default math policy unless their
    # setup.py supplies extra_cuda_cflags. Resolved when a build needs it
    # (`_arch_flags`), not here: asking for the include paths in a session with
    # no GPU raised "cannot determine CUDA architecture".

    return {
        "cc_path": c.cc_path,
        "nvcc_path": nvcc,
        "cache_path": cache_path,
        "jittor_path": jittor_path,
        # `core_root`, not `jittor_path/src`: 4.15 moved the core sources out
        # of the Python package to the repo top level, so that join is the
        # installed-wheel layout only. In a checkout it names a directory that
        # does not exist, every extension misses `core/common.h`, and the
        # failure surfaces as "No module named 'flash_attn_jittor_cuda'" --
        # which is why no extension had ever built from a checkout here.
        # `extern_cuda_inc` below already went through the sibling helper.
        "src_inc": core_root(jittor_path),
        "extern_inc": os.path.join(jittor_path, "extern"),
        "extern_cuda_inc": os.path.join(backend_root(jittor_path, "cuda"), "include"),
        "cuda_inc": cuda_includes[0],
        "cuda_lib": cuda_libs[0],
        "cuda_includes": cuda_includes,
        "cuda_libs": cuda_libs,
        "cudart_lib": cudart_lib,
        "cuda_wheel_fingerprint": (
            cuda_wheel_stack.fingerprint if cuda_wheel_stack else None
        ),
        "cuda_home": cuda_home,
        "py_inc": py_inc,
        "pybind_inc": pybind_inc,
        "ext_suffix": c.extension_suffix,
        "cores": cores,
        "core_dirs": sorted({os.path.dirname(p) for p in cores.values()}),
        "arch_flags": None,
        "_arch_inputs": (jittor, c),
        # jittor's own generated-header dir (cu<ver>) — include all dirs that hold a core lib
    }


_CFG = None


def _arch_flags(c, *, required=True):
    """The CUDA arch flags of config ``c``, resolved on first use."""
    flags = c.get("arch_flags")
    if flags is None:
        flags = _cuda_arch_flags(*c["_arch_inputs"], required=required)
        # A CPU stamp can have no target. A later nvcc invocation still needs one.
        if flags:
            c["arch_flags"] = flags
    return flags


def cfg():
    global _CFG
    if _CFG is None:
        _CFG = _jittor_config()
    return _CFG


def _common_includes(c, extra):
    if not c["pybind_inc"]:
        # `include/torch/extension.h` includes <pybind11/pybind11.h> and
        # <pybind11/stl.h> unconditionally and aliases `namespace py =
        # pybind11`, so every extension built through this path needs the
        # headers. Dropping the -I and letting g++ report the missing include
        # buries the cause: the flash-attention bridge surfaced it as
        # "import flash_attn_jittor_cuda failed: No module named
        # 'flash_attn_jittor_cuda'", which names the symptom and sends the
        # reader looking for the wrong thing.
        raise RuntimeError(
            "pybind11 headers were not found, and the torch shim's "
            "torch/extension.h includes them unconditionally, so this "
            "extension cannot build. Install pybind11 (pip install pybind11), "
            "or put a directory containing pybind11/include on PYTHONPATH. "
            "Searched: the importable pybind11 package, sys.prefix, "
            "sys.base_prefix, CONDA_PREFIX and every sys.path entry.")
    incs = [
        SHIM_INCLUDE,          # our torch/extension.h shim FIRST
        c["src_inc"],          # jittor core headers
        c["extern_inc"],
        c["extern_cuda_inc"],
        c["py_inc"],
    ]
    incs += list(c["cuda_includes"])
    if c["pybind_inc"]:
        incs.append(c["pybind_inc"])
    incs += list(c["core_dirs"])   # jittor generated headers (cu12.2.140 etc.)
    incs += list(extra or [])
    return [f'-I{p}' for p in incs if p]


def _link_flags(c):
    flags = []
    for d in c["core_dirs"]:
        flags.append(f'-L{d}')
        flags += ["-Xlinker", f"-rpath={d}"]
    for d in c["cuda_libs"]:
        flags.append(f'-L{d}')
        flags += ["-Xlinker", f"-rpath={d}"]
    # exact-name link (no 'lib' prefix on jittor cores) -> -l:name.so
    for base, path in c["cores"].items():
        flags.append("-l:" + os.path.basename(path))
    if c["cudart_lib"] and os.name != "nt":
        flags.append("-l:" + os.path.basename(c["cudart_lib"]))
    else:
        flags.append("-lcudart")
    flags += ["-lstdc++", "-ldl"]
    return flags


def _shim_files():
    files = list(SHIM_SOURCES)
    for base in (SHIM_INCLUDE,):
        for root, _dirs, names in os.walk(base):
            for name in names:
                if name.endswith((".h", ".hpp", ".cuh")):
                    files.append(os.path.join(root, name))
    files = sorted(dict.fromkeys(os.path.abspath(p) for p in files))
    return files


def _is_shim_source(path):
    path = os.path.abspath(path)
    return path in {os.path.abspath(p) for p in SHIM_SOURCES}


def toolchain_signature():
    """Small stable signature used to detect stale in-place extension builds."""
    c = cfg()
    shim = {}
    for path in _shim_files():
        try:
            with open(path, "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()
            shim[os.path.relpath(path, _THIS_DIR)] = digest
        except OSError:
            shim[os.path.relpath(path, _THIS_DIR)] = None
    return {
        "version": 4,
        "cc_path": c["cc_path"],
        "nvcc_path": c["nvcc_path"],
        "ext_suffix": c["ext_suffix"],
        "arch_flags": list(_arch_flags(c, required=False)),
        "cuda_libs": [os.path.realpath(path) for path in c["cuda_libs"]],
        "cudart_lib": os.path.realpath(c["cudart_lib"]) if c["cudart_lib"] else None,
        "cuda_wheel_fingerprint": c["cuda_wheel_fingerprint"],
        "extension_math_policy": "torch_cpp_extension_default",
        "shim_files": shim,
    }


def _metadata_root():
    root = os.environ.get("JITTOR_TORCH_EXTENSIONS_DIR")
    if root is None:
        try:
            import jittor as _jt
            root = os.path.join(_jt.flags.cache_path, "torch_extensions")
        except EXPECTED as exc:
            swallowed("shim/cpp_extension/__init__.py _metadata_root: import jittor as _jt", exc)
            root = os.path.join(os.path.expanduser("~"), ".cache", "jittor_torch_extensions")
    root = os.path.join(os.path.abspath(root), "metadata")
    os.makedirs(root, exist_ok=True)
    return root


def _shared_object_root():
    root = os.environ.get("JITTOR_TORCH_EXTENSIONS_DIR")
    if root is None:
        try:
            import jittor as _jt
            root = os.path.join(_jt.flags.cache_path, "torch_extensions")
        except EXPECTED as exc:
            swallowed("shim/cpp_extension/__init__.py _shared_object_root: import jittor as _jt", exc)
            root = os.path.join(os.path.expanduser("~"), ".cache", "jittor_torch_extensions")
    root = os.path.join(os.path.abspath(root), "shared_objects")
    os.makedirs(root, exist_ok=True)
    return root


def _metadata_stamp_path(kind, path, extensions_dir=None):
    abspath = os.path.abspath(path)
    digest = hashlib.sha256(abspath.encode("utf-8")).hexdigest()[:24]
    name = os.path.basename(path).replace(os.sep, "_")
    root = _metadata_root() if extensions_dir is None else os.path.join(extensions_dir, "metadata")
    return os.path.join(root, f"{name}.{kind}.{digest}.jittor_torch_build.json")


def stamp_path(output_path):
    return _metadata_stamp_path("so", output_path)


class _ToolchainCheck:
    """Share one lazy signature across the outputs of a single freshness check."""

    def __init__(self, extensions_dir=None):
        self._extensions_dir = extensions_dir
        self._signature = None

    def signature(self):
        if self._signature is None:
            self._signature = toolchain_signature()
        return self._signature

    def _path(self, output_path):
        return _metadata_stamp_path("so", output_path, self._extensions_dir)

    def read_stamp(self, output_path):
        try:
            with open(self._path(output_path), "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError, RecursionError):
            return None
        if isinstance(data, dict) and isinstance(data.get("toolchain"), dict):
            return data
        return None

    def matches(self, output_path):
        data = self.read_stamp(output_path)
        return data is not None and data["toolchain"] == self.signature()

    def write_stamp(self, output_path, payload):
        data = dict(payload)
        data["toolchain"] = self.signature()
        # A plain setuptools build can replace a BuildExtension output at
        # the same path without touching its out-of-tree stamp.
        if "root" not in data and os.path.isfile(output_path):
            data["binary"] = _binary_state(output_path)
        _atomic_write_json(self._path(output_path), data)


def output_matches_toolchain(output_path):
    return _ToolchainCheck().matches(output_path)


def write_toolchain_stamp(output_path, payload=None):
    _ToolchainCheck().write_stamp(output_path, payload or {})


def _atomic_write_json(path, data):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, sort_keys=True)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError as exc:
                swallowed("shim/cpp_extension/__init__.py _atomic_write_json: os.unlink(tmp)", exc)


def _file_state(path):
    try:
        st = os.stat(path)
    except OSError:
        return None
    return {
        "path": os.path.abspath(path),
        "mtime_ns": int(st.st_mtime_ns),
        "size": int(st.st_size),
    }


def _output_matches_build(output_path, payload):
    data = _ToolchainCheck().read_stamp(output_path)
    if data is None:
        return False
    expected = dict(payload)
    try:
        expected["binary"] = _binary_state(output_path)
    except OSError:
        return False
    expected["toolchain"] = toolchain_signature()
    return data == expected


def _object_stamp_path(obj):
    return _metadata_stamp_path("obj", obj)


def _normalize_cache_aliases(cache_path_aliases):
    if not cache_path_aliases:
        return ()
    items = (
        cache_path_aliases.items()
        if isinstance(cache_path_aliases, dict)
        else cache_path_aliases
    )
    normalized = []
    for raw_prefix, token in items:
        if not raw_prefix or not token:
            continue
        prefix = os.path.abspath(os.fspath(raw_prefix)).rstrip(os.sep)
        if prefix:
            normalized.append((prefix, str(token)))
    normalized.sort(key=lambda pair: len(pair[0]), reverse=True)
    return tuple(normalized)


def _normalize_cache_text(text, aliases):
    value = str(text)
    for prefix, token in aliases:
        if prefix in value:
            value = value.replace(prefix, token)
    return value


def _normalize_cache_list(values, aliases):
    if not aliases:
        return [str(v) for v in values]
    return [_normalize_cache_text(v, aliases) for v in values]


def _available_memory_gib():
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return kb / (1024.0 * 1024.0)
    except (OSError, ValueError, IndexError):
        return None
    return None


def _compile_jobs(pending_count):
    if pending_count <= 1:
        return 1
    for env_name in ("JITTOR_CPP_EXTENSION_JOBS", "MAX_JOBS"):
        raw = os.environ.get(env_name)
        if raw is not None and str(raw).strip():
            try:
                requested = int(str(raw).strip())
                return max(1, min(pending_count, requested))
            except ValueError as exc:
                swallowed("shim/cpp_extension/__init__.py _compile_jobs: int(env)", exc)
    cpu = os.cpu_count() or 1
    jobs = min(cpu, 8)
    mem_gib = _available_memory_gib()
    if mem_gib is not None:
        # CUTLASS/CUDA translation units can take ~2-2.5 GiB RSS each under nvcc.
        mem_cap = max(1, int(mem_gib // 2.5))
        jobs = min(jobs, mem_cap)
    return max(1, min(pending_count, jobs))


def _object_matches_command(src, obj, cmd, *, use_content_hash=False, aliases=()):
    try:
        if not os.path.exists(obj):
            return False
        if (not use_content_hash) and os.path.getmtime(obj) < os.path.getmtime(src):
            return False
        with open(_object_stamp_path(obj), "r", encoding="utf-8") as f:
            data = json.load(f)
        if use_content_hash:
            expected = {
                "source": _normalize_cache_text(os.path.abspath(src), aliases),
                "source_sha256": _file_sha256(src),
                "cmd": _normalize_cache_list(cmd, aliases),
            }
        else:
            st = os.stat(src)
            expected = {
                "source": os.path.abspath(src),
                "source_mtime_ns": int(st.st_mtime_ns),
                "cmd": list(cmd),
            }
    except OSError:
        return False
    return data == expected


def _write_object_stamp(src, obj, cmd, *, use_content_hash=False, aliases=()):
    try:
        if use_content_hash:
            data = {
                "source": _normalize_cache_text(os.path.abspath(src), aliases),
                "source_sha256": _file_sha256(src),
                "cmd": _normalize_cache_list(cmd, aliases),
            }
        else:
            st = os.stat(src)
            data = {
                "source": os.path.abspath(src),
                "source_mtime_ns": int(st.st_mtime_ns),
                "cmd": list(cmd),
            }
        _atomic_write_json(_object_stamp_path(obj), data)
    except OSError as exc:
        swallowed("shim/cpp_extension/__init__.py _write_object_stamp: st = os.stat(src)", exc)


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _shared_object_path(src, cmd_without_output, *, cache_dir=None, aliases=()):
    key = {
        "source": _normalize_cache_text(os.path.abspath(src), aliases),
        "source_sha256": _file_sha256(src),
        "cmd": _normalize_cache_list(cmd_without_output, aliases),
    }
    digest = hashlib.sha256(
        json.dumps(key, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    base = os.path.splitext(os.path.basename(src))[0]
    root = os.path.abspath(cache_dir) if cache_dir is not None else _shared_object_root()
    os.makedirs(root, exist_ok=True)
    return os.path.join(root, f"{base}_{digest}.o")


def _shim_abi_digest():
    """Content digest of the shim's ABI headers.

    The up-to-date checks below compare an object's source mtime and its compile
    command. Neither one looks at headers, so editing ``torch/extension.h`` or
    ``c10/cuda/CUDAGuard.h`` silently reused objects compiled against the old
    text: an extension kept a call to a symbol the new header no longer defined
    and died at *import* with ``undefined symbol`` -- with the build reporting
    every object "up-to-date" while it happened. Carry the headers' content in
    the command as a define the compiler has no use for, so a header edit
    recompiles what depends on it.
    """
    digest = hashlib.sha256()
    for root, dirs, files in os.walk(SHIM_INCLUDE):
        dirs.sort()
        for name in sorted(files):
            path = os.path.join(root, name)
            digest.update(os.path.relpath(path, SHIM_INCLUDE).encode("utf-8"))
            try:
                with open(path, "rb") as handle:
                    digest.update(handle.read())
            except OSError as exc:
                swallowed("cpp_extension _shim_abi_digest: open(path, 'rb')", exc)
                digest.update(b"<unreadable>")
    return digest.hexdigest()[:16]


def build(name, sources, build_dir, output_path=None,
          include_dirs=None, define_macros=None,
          extra_cflags=None, extra_cuda_cflags=None,
          extra_ldflags=None,
          std="c++17", abi=None, verbose=True, force=False,
          object_cache_dir=None, cache_path_aliases=None):
    """Compile `sources` into a python extension `.so`.

    name          : final module name passed as -DTORCH_EXTENSION_NAME (e.g. "_C").
    sources       : list of .cu/.cpp/.cc absolute paths.
    build_dir     : where .o objects go (unless `object_cache_dir` is supplied).
    output_path   : final .so path (default: build_dir/<name><ext_suffix>).
    """
    c = cfg()
    if abi is None:
        abi = "1" if CXX11_ABI else "0"
    shim_abi = _shim_abi_digest()
    aliases = _normalize_cache_aliases(cache_path_aliases)
    os.makedirs(build_dir, exist_ok=True)
    if object_cache_dir is not None:
        os.makedirs(object_cache_dir, exist_ok=True)
    if output_path is None:
        output_path = os.path.join(build_dir, name + c["ext_suffix"])
    sources = list(sources) + [s for s in SHIM_SOURCES if s not in sources]

    project_macros = [f'-D{m}' if "=" not in str(m) and not isinstance(m, tuple) else
                      (f'-D{m[0]}={m[1]}' if isinstance(m, tuple) else f'-D{m}')
                      for m in (define_macros or [])]
    shim_macros = [
        '-DHAS_CUDA', '-DIS_CUDA',
        f'-D_GLIBCXX_USE_CXX11_ABI={abi}',
        '-DJTORCH_SHIM=1',
        f'-DJTORCH_EXTENSION_MODULE_NAME={name}',
        f'-DJTORCH_SHIM_ABI={shim_abi}',
    ]
    extension_macros = project_macros + [f'-DTORCH_EXTENSION_NAME={name}'] + shim_macros

    objs = []
    cmds = []
    for src in sources:
        src = os.path.abspath(src)
        is_cu = src.endswith(".cu")
        is_shim = _is_shim_source(src)
        use_shared_cache = is_shim or (object_cache_dir is not None)
        incs = _common_includes(c, None if is_shim else include_dirs)
        macros = shim_macros if is_shim else extension_macros
        if is_cu:
            cmd_without_output = [c["nvcc_path"], "-c", src,
                                  f"-std={std}", "-Xcompiler", "-fPIC", "-Xcompiler", "-fopenmp",
                                  "--expt-relaxed-constexpr", "--extended-lambda",
                                  "-O3", "-w", "--compiler-bindir", c["cc_path"]]
            cmd_without_output += _arch_flags(c)
            if not is_shim:
                cmd_without_output += (extra_cuda_cflags or [])
            cmd_without_output += incs + macros
            if is_shim:
                obj = _shared_object_path(src, cmd_without_output)
            elif object_cache_dir is not None:
                obj = _shared_object_path(
                    src, cmd_without_output,
                    cache_dir=object_cache_dir, aliases=aliases,
                )
            else:
                oh = hashlib.md5(src.encode()).hexdigest()[:8]
                obj = os.path.join(build_dir, os.path.splitext(os.path.basename(src))[0] + "_" + oh + ".o")
            cmd = [c["nvcc_path"], "-c", src, "-o", obj] + cmd_without_output[3:]
        else:
            cmd_without_output = [c["cc_path"], "-c", src,
                                  f"-std={std}", "-fPIC", "-fopenmp", "-O3", "-w"]
            if not is_shim:
                cmd_without_output += (extra_cflags or [])
            cmd_without_output += incs + macros
            if is_shim:
                obj = _shared_object_path(src, cmd_without_output)
            elif object_cache_dir is not None:
                obj = _shared_object_path(
                    src, cmd_without_output,
                    cache_dir=object_cache_dir, aliases=aliases,
                )
            else:
                oh = hashlib.md5(src.encode()).hexdigest()[:8]
                obj = os.path.join(build_dir, os.path.splitext(os.path.basename(src))[0] + "_" + oh + ".o")
            cmd = [c["cc_path"], "-c", src, "-o", obj] + cmd_without_output[3:]
        objs.append(obj)
        cmds.append((src, obj, cmd, use_shared_cache, () if is_shim else aliases))

    # compile (skip if up-to-date unless force; compile stale units in parallel)
    pending = []
    for item in cmds:
        src, obj, cmd, use_shared_cache, item_aliases = item
        if (not force) and _object_matches_command(
            src, obj, cmd, use_content_hash=use_shared_cache, aliases=item_aliases
        ):
            if verbose:
                print(f"[cpp_extension.build] up-to-date {os.path.basename(obj)}")
            continue
        pending.append(item)

    def _compile_one(item):
        src, obj, cmd, use_shared_cache, item_aliases = item
        if verbose:
            print(f"[cpp_extension.build] CC {os.path.basename(src)}")
        tmp_obj = f"{obj}.tmp.{os.getpid()}.{threading.get_ident()}.o"
        run_cmd = list(cmd)
        run_cmd[4] = tmp_obj
        try:
            r = subprocess.run(run_cmd, capture_output=True, text=True)
            if r.returncode != 0:
                print("CMD:", " ".join(cmd))
                print(r.stdout[-4000:])
                print(r.stderr[-8000:])
                raise RuntimeError(f"compile failed: {src}")
            if verbose and r.stderr.strip():
                print(r.stderr[-2000:])
            os.replace(tmp_obj, obj)
            _write_object_stamp(
                src, obj, cmd, use_content_hash=use_shared_cache, aliases=item_aliases
            )
        finally:
            if os.path.exists(tmp_obj):
                try:
                    os.unlink(tmp_obj)
                except OSError as exc:
                    swallowed("shim/cpp_extension/__init__.py _compile_one: os.unlink(tmp_obj)", exc)

    jobs = _compile_jobs(len(pending))
    if jobs <= 1:
        for item in pending:
            _compile_one(item)
    else:
        if verbose:
            print(f"[cpp_extension.build] compiling {len(pending)} units with {jobs} parallel jobs")
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = [pool.submit(_compile_one, item) for item in pending]
            first_error = None
            for future in as_completed(futures):
                if future.cancelled():
                    continue
                exc = future.exception()
                if exc is not None and first_error is None:
                    first_error = exc
                    for remaining in futures:
                        remaining.cancel()
            if first_error is not None:
                raise first_error

    # link with nvcc (handles cuda device link + -l: cores)
    link = [c["nvcc_path"], "-shared", "-o", output_path] + objs
    link += ["-Xcompiler", "-fPIC", "--compiler-bindir", c["cc_path"]]
    link += _arch_flags(c)
    link += _link_flags(c)
    link += list(extra_ldflags or [])
    stamp_payload = {
        "name": name,
        "sources": _normalize_cache_list([os.path.abspath(s) for s in sources], aliases),
        "objects": [_file_state(o) for o in objs],
        "shim_abi": shim_abi,
        "include_dirs": _normalize_cache_list(list(include_dirs or []), aliases),
        "define_macros": [str(m) for m in (define_macros or [])],
        "extra_cflags": list(extra_cflags or []),
        "extra_cuda_cflags": list(extra_cuda_cflags or []),
        "extra_ldflags": list(extra_ldflags or []),
        "link": _normalize_cache_list(list(link), aliases),
    }
    if not force and _output_matches_build(output_path, stamp_payload):
        if verbose:
            print(f"[cpp_extension.build] up-to-date {os.path.basename(output_path)}")
        return output_path
    if verbose:
        print(f"[cpp_extension.build] LINK {os.path.basename(output_path)}")
    tmp_out = f"{output_path}.tmp.{os.getpid()}.{threading.get_ident()}.so"
    run_link = list(link)
    run_link[3] = tmp_out
    try:
        r = subprocess.run(run_link, capture_output=True, text=True)
        if r.returncode != 0:
            print("LINK CMD:", " ".join(link))
            print(r.stdout[-4000:])
            print(r.stderr[-8000:])
            raise RuntimeError("link failed")
        os.replace(tmp_out, output_path)
    finally:
        if os.path.exists(tmp_out):
            try:
                os.unlink(tmp_out)
            except OSError as exc:
                swallowed("shim/cpp_extension/__init__.py build: os.unlink(tmp_out)", exc)
    if verbose:
        print(f"[cpp_extension.build] OK -> {output_path}")
    write_toolchain_stamp(output_path, stamp_payload)
    return output_path


if __name__ == "__main__":
    import json
    print(json.dumps({k: v for k, v in cfg().items() if k != "cores"}, indent=2, default=str))
    print("cores:", cfg()["cores"])
