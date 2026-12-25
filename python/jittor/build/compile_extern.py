# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# Maintainers: Dun Liang <randonlang@gmail.com>.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
import os, sys, shutil, re, subprocess
import platform
from .compiler import *
from .compiler import build_is_allowed
from jittor_utils import run_cmd, get_version, get_int_version
from jittor_utils.misc import download_url_to_local, safe_tar_extractall
from jittor_utils import manifest
from jittor_utils.env_config import build_env, build_flag
import jittor_utils as jit_utils
from jittor_utils.backend_resources import backend_root
from .._runtime.backend_libraries import (
    get_library, get_library_ops, library_resource, register_library,
    register_library_loader, register_library_resources, library_attribute,
    protect_library_attributes, ROOT_LIBRARY_NAMES,
)

__getattr__ = library_attribute
register_library_resources("cub", home="")


# Optional runtimes are initialized by an explicit setup_* call, or by the
# first operation that needs them.  Keep their public state queryable without
# doing downloads, compilation, or dynamic loading during a plain import.
# ``os.environ`` is passed explicitly rather than left to ``env_config``'s own
# import of ``os``. Several structure tests lift one of the functions below out
# of this file with ``ast`` and run it against an injected ``os`` whose
# ``environ`` they control; a lookup that reached around that injection would
# read the real environment instead, and the test would then pass or fail on
# whatever the session before it happened to export.
use_mkl = build_flag("use_mkl", True, os.environ)
use_cutt = build_flag("use_cutt", False, os.environ)
use_nccl = build_flag("use_nccl", True, os.environ)
use_blas = build_flag("use_blas", True, os.environ)

def search_file(dirs, name, prefer_version=()):
    if os.name == 'nt':
        if name.startswith("lib"):
            name = name[3:].replace(".so", "64*.dll")
    prefer_version = tuple(str(p) for p in prefer_version)
    for d in dirs:
        fname = os.path.join(d, name)
        if os.name == 'nt':
            lname = os.path.join(d, name)
            names = glob.glob(lname)
            if len(names):
                return names[0]
            continue
        for i in range(len(prefer_version),-1,-1):
            vname = ".".join((fname,)+prefer_version[:i])
            if os.path.isfile(vname):
                LOG.v(f"found {vname}")
                return vname
        versioned = glob.glob(fname + ".*") if ".so" in name else []
        versioned = [path for path in versioned if os.path.isfile(path)]
        if versioned:
            versioned.sort(key=lambda path: (
                os.path.basename(path).count("."),
                len(os.path.basename(path)),
                os.path.basename(path),
            ))
            LOG.v(f"found {versioned[0]}")
            return versioned[0]
    raise RuntimeError(
        f"{name} not found. Searched: " + ", ".join(dirs) +
        ". Install the package that provides it, or point Jittor at it with "
        "cuda_home/CUDA_HOME.")


#: The versioned split libraries a cuDNN installation is made of, by major
#: version. cuDNN ships the public ``libcudnn.so`` as a thin dispatcher and
#: puts the kernels in these; the wheels contain no unversioned symlinks and
#: are not on the loader path, so jittor loads them itself, in dependency
#: order, before the dispatcher.
#:
#: cuDNN 9 renamed every one of them: the six ``<domain>_<infer|train>``
#: libraries became a graph/ops/cnn/adv split plus the engine and heuristic
#: libraries. Asking for the 8 names on a 9 install fails at
#: "libcudnn_ops_infer.so not found", which names something that no longer
#: exists rather than the version mismatch that caused it.
CUDNN_SPLIT_LIBRARIES = {
    8: (
        "libcudnn_ops_infer.so", "libcudnn_ops_train.so",
        "libcudnn_cnn_infer.so", "libcudnn_cnn_train.so",
        "libcudnn_adv_infer.so", "libcudnn_adv_train.so",
    ),
    9: (
        "libcudnn_graph.so",
        "libcudnn_ops.so",
        "libcudnn_cnn.so",
        "libcudnn_adv.so",
        "libcudnn_heuristic.so",
        "libcudnn_engines_precompiled.so",
        "libcudnn_engines_runtime_compiled.so",
    ),
}


def cudnn_major_version(culib_path, cudnn_header_path=None):
    """The major version of the cuDNN that `culib_path` is, or None.

    The SONAME carries it (``libcudnn.so.9``); a path that does not, such as a
    plain ``libcudnn.so``, falls back to ``cudnn_version.h`` (including
    versioned/symlinked headers such as ``cudnn_v9.h`` / ``cudnn_version_v9.h``)
    next to the header or its resolved target. Returning None means "could not
    tell", which is a different thing from "old": callers treat it as the
    current layout rather than guessing a legacy one.
    """
    for candidate in (os.path.realpath(culib_path), culib_path):
        match = re.search(r"\.so\.(\d+)", os.path.basename(candidate))
        if match:
            return int(match.group(1))
    if not cudnn_header_path:
        return None
    real_header = os.path.realpath(cudnn_header_path)
    header_suffix = re.search(r"_v(\d+)\.h$", os.path.basename(real_header))
    candidate_names = ["cudnn_version.h"]
    if header_suffix:
        candidate_names.insert(0, f"cudnn_version_v{header_suffix.group(1)}.h")
    for extra_name in ("cudnn_version_v9.h", "cudnn_version_v8.h"):
        if extra_name not in candidate_names:
            candidate_names.append(extra_name)
    search_dirs = []
    for header_dir in (os.path.dirname(cudnn_header_path), os.path.dirname(real_header)):
        if header_dir and header_dir not in search_dirs:
            search_dirs.append(header_dir)
    candidate_paths = [
        os.path.join(header_dir, name)
        for header_dir in search_dirs
        for name in candidate_names
    ]
    candidate_paths.append(real_header)
    for version_header in candidate_paths:
        try:
            with open(version_header, "r", encoding="utf-8") as f:
                version_text = f.read()
        except OSError:
            continue
        match = re.search(
            r"^\s*#\s*define\s+CUDNN_MAJOR\s+(\d+)", version_text, re.MULTILINE)
        if match:
            return int(match.group(1))
    if header_suffix:
        return int(header_suffix.group(1))
    return None


def cudnn_split_libraries(cudnn_major):
    """The split libraries to preload for this cuDNN, newest layout by default."""
    if cudnn_major is None:
        cudnn_major = max(CUDNN_SPLIT_LIBRARIES)
    return CUDNN_SPLIT_LIBRARIES.get(
        cudnn_major, CUDNN_SPLIT_LIBRARIES[max(CUDNN_SPLIT_LIBRARIES)])

# Keep the legacy inspection spelling as a same-object alias to the provider.
from .onednn import (  # noqa: F401 - compatibility aliases are public here
    LIBRARY_NAMES as MKL_LIBRARY_NAMES,
    library_layout as mkl_library_layout,
)
from . import onednn as _onednn_provider


def _mkl_root():
    return os.path.join(jit_utils.home(), ".cache", "jittor", "mkl")


def install_mkl(root_folder):
    return _onednn_provider.install_source(
        root_folder, manifest.mkl_asset(), manifest.ONEDNN_VERSION, cc_path,
        download_url_to_local, safe_tar_extractall, allow_build=build_is_allowed())


# Settled once per process: the policy is consulted on every library lookup
# that misses the registry's memo, and a disabled library is never memoized.
_mkl_obtainable_answer = None


def _mkl_obtainable():
    """Whether oneDNN can be had at all: given explicitly, built, or opted-in.

    ``use_mkl`` is on by default so an installed or previously built oneDNN v3
    is picked up automatically. Without an existing installation, starting a
    ~1200-file GitHub download + cmake build during the first CPU matmul/conv
    hangs interactive runs and fails offline machines; source builds therefore
    require explicit opt-in via ``JT_AUTO_BUILD_ONEDNN=1`` or
    ``python -m jittor.build.onednn``. Otherwise CPU products use OpenBLAS and
    Jittor's built-in kernels cleanly.
    """
    global _mkl_obtainable_answer
    if _mkl_obtainable_answer is None:
        _mkl_obtainable_answer = (
            bool(build_env("mkl_include_path", environ=os.environ))
            or bool(build_env("mkl_lib_path", environ=os.environ))
            or (not build_is_allowed() and build_flag("use_mkl", False, os.environ))
            or _onednn_provider.source_build_available(
                _mkl_root(), manifest.mkl_asset(), manifest.ONEDNN_VERSION, cc_path))
        if not _mkl_obtainable_answer:
            # Only emit a prominent warning when the user explicitly requested
            # oneDNN; otherwise log verbosely so ordinary CPU runs without cmake
            # do not force users to set JT_BUILD_USE_MKL=0 to stay quiet.
            explicit_mkl = build_env("use_mkl", None, os.environ) is not None
            log_fn = LOG.w if explicit_mkl else LOG.v
            log_fn("oneDNN v3 is not installed (CPU matmul/conv uses OpenBLAS and "
                   "built-in kernels). Run `python -m jittor.build.onednn`, set "
                   "JT_AUTO_BUILD_ONEDNN=1 (requires cmake), or set "
                   "JT_BUILD_MKL_INCLUDE_PATH/JT_BUILD_MKL_LIB_PATH to enable oneDNN.")
    return _mkl_obtainable_answer


def check_mkl_usable(dirname):
    layout = mkl_library_layout(dirname)
    if layout is None:
        raise RuntimeError("oneDNN shared library not found under " + str(dirname))
    return _onednn_provider.check_usable(layout[0], os.path.join(dirname, "include"))


def _mkl_library_enabled():
    return bool(use_mkl) and _mkl_obtainable() and build_flag("use_mkl", True, os.environ)


def setup_mkl():
    if not _mkl_library_enabled():
        return
    include = build_env("mkl_include_path", environ=os.environ)
    library = build_env("mkl_lib_path", environ=os.environ)
    if bool(include) != bool(library):
        raise RuntimeError("set both JT_BUILD_MKL_INCLUDE_PATH and JT_BUILD_MKL_LIB_PATH")
    if include:
        include = os.path.abspath(include)
        library_file, linker = _onednn_provider.explicit_library(library)
    else:
        prefix = install_mkl(_mkl_root())
        include = os.path.join(prefix, "include")
        library_file, linker = mkl_library_layout(prefix)
    _onednn_provider.check_usable(library_file, include)
    library_dir = os.path.dirname(library_file)
    if os.name == "nt":
        # The import library accompanies the install's include/lib pair.
        lib_dir = library if library and os.path.isdir(library) else os.path.join(os.path.dirname(include), "lib")
        extra_flags = f' -I"{include}" -L"{lib_dir}" -l{linker} '
    else:
        extra_flags = f' -I"{include}" -L"{library_dir}" -Wl,-rpath,"{library_dir}" -l{linker} '
    mkl_op_dir = os.path.join(backend_root(jittor_path, "cpu"), "libraries", "mkl")
    mkl_op_files = [os.path.join(mkl_op_dir, name) for name in sorted(os.listdir(mkl_op_dir))
                    if name.endswith((".cc", ".h"))]
    mkl = compile_custom_ops(mkl_op_files, extra_flags=extra_flags,
                             backend="cpu", return_module=True)
    register_library("mkl", mkl)


#: Symbol spellings a CBLAS exports ``cgemm`` under, and whether that spelling
#: means 64-bit integers. numpy's wheels bundle an ILP64 OpenBLAS with a
#: ``64_`` suffix (numpy 1.x) or a ``scipy_`` prefix as well (numpy 2.x); a
#: plain OpenBLAS or MKL's ``mkl_rt`` exports the unsuffixed LP64 name.
_CBLAS_SPELLINGS = (("", "64_", True), ("scipy_", "64_", True), ("scipy_", "", False),
                    ("", "", False))


def _blas_candidates():
    """CBLAS libraries to try, most specific first.

    ``JT_BUILD_BLAS_LIB_PATH`` if set -- and then only it -- otherwise the
    OpenBLAS numpy ships inside its wheel, which every jittor install already
    has and which measured on par with torch's MKL for complex GEMM, then the
    BLAS of the active environment.
    """
    import glob
    explicit = build_env("blas_lib_path", environ=os.environ)
    if explicit:
        return [os.path.abspath(explicit)]
    import numpy
    numpy_dir = os.path.dirname(numpy.__file__)
    site = os.path.dirname(numpy_dir)
    found = []
    for pattern in (os.path.join(site, "numpy.libs", "*openblas*.so*"),
                    os.path.join(numpy_dir, ".libs", "*openblas*.so*"),
                    os.path.join(numpy_dir, ".dylibs", "*openblas*.dylib"),
                    os.path.join(site, "scipy_openblas*", "lib", "*openblas*.so*"),
                    os.path.join(sys.prefix, "lib", "libopenblas*.so*"),
                    os.path.join(sys.prefix, "lib", "libmkl_rt.so*"),
                    os.path.join(sys.prefix, "lib", "libcblas.so*")):
        found.extend(sorted(glob.glob(pattern)))
    return found


def find_blas():
    """``(found, reasons)``: ``found`` is ``(path, gemms, ilp64, threads)`` of
    the CBLAS to link -- ``gemms`` the ``sgemm, dgemm, cgemm, zgemm`` symbol
    names -- or ``None``; ``reasons`` says why each
    candidate before it was declined. ``threads`` is the library's
    ``(set_num_threads, get_num_threads)`` pair when it is an OpenBLAS, which
    lets the relays run it on Jittor's own OpenMP team (``blas_runtime.cc``),
    else ``None``.

    The symbols are looked up in the library itself rather than assumed, so a
    numpy that renames its OpenBLAS is declined, not linked against a name that
    is not there. An explicit library that exports unsuffixed names is LP64
    unless ``JT_BUILD_BLAS_ILP64`` says otherwise -- the names alone cannot
    tell the two apart.
    """
    import ctypes
    reasons = []
    for path in _blas_candidates():
        try:
            library = ctypes.CDLL(path)
        except OSError as error:
            reasons.append(f"{path}: {error}")
            continue
        for prefix, suffix, ilp64 in _CBLAS_SPELLINGS:
            gemms = tuple(f"{prefix}cblas_{t}gemm{suffix}" for t in "sdcz")
            if all(hasattr(library, gemm) for gemm in gemms):
                if not suffix:
                    ilp64 = build_flag("blas_ilp64", False, os.environ)
                threads = None
                stem = "scipy_openblas" if prefix else "openblas"
                setter = f"{stem}_set_num_threads{suffix}"
                getter = f"{stem}_get_num_threads{suffix}"
                if hasattr(library, setter) and hasattr(library, getter):
                    threads = (setter, getter)
                return (path, gemms, ilp64, threads), reasons
        reasons.append(f"{path}: exports no cblas_sgemm/dgemm/cgemm/zgemm")
    return None, reasons


def _blas_library_enabled():
    return bool(use_blas) and build_flag("use_blas", True, os.environ)


def setup_blas():
    """Compile the CPU GEMM relays against a CBLAS and register them.

    Without one the complex and float64 products -- and float32 ones when
    oneDNN is absent too -- keep the generic broadcast-multiply-reduce path,
    which is correct but two orders of magnitude slower; say so once.
    """
    if not _blas_library_enabled():
        return
    found, reasons = find_blas()
    if found is None:
        detail = "; ".join(reasons) or "no candidate library"
        LOG.w("use_blas is on, but no CBLAS with s/d/c/z GEMM was found (" + detail + "). "
              "CPU matmul uses Jittor's generic kernels. Set "
              "JT_BUILD_BLAS_LIB_PATH to an OpenBLAS or MKL library, or use_blas=0 "
              "to silence this warning.")
        return
    path, gemms, ilp64, threads = found
    library_dir = os.path.dirname(path)
    extra_flags = (' -fopenmp ' + "".join(f'-DJT_BLAS_{t}GEMM={gemm} ' for t, gemm in zip("SDCZ", gemms))
                   + f'-DJT_BLAS_INT={"int64_t" if ilp64 else "int"} '
                   f'"{path}" -Wl,-rpath,"{library_dir}" ')
    if threads is not None:
        extra_flags += f' -DJT_BLAS_SET_THREADS={threads[0]} -DJT_BLAS_GET_THREADS={threads[1]} '

    blas_op_dir = os.path.join(backend_root(jittor_path, "cpu"), "libraries", "blas")
    blas_op_files = [os.path.join(blas_op_dir, name) for name in sorted(os.listdir(blas_op_dir))
                     if name.endswith((".cc", ".h"))]
    blas = compile_custom_ops(blas_op_files, extra_flags=extra_flags,
                              backend="cpu", return_module=True)
    register_library_resources("blas", path=path, cgemm=gemms[2], ilp64=ilp64,
                               shares_jittor_threads=threads is not None)
    register_library("blas", blas)


def install_cub(root_folder):
    asset = manifest.CUB
    url, filename = asset.url, asset.filename
    md5 = manifest.digest_of(asset)[1]
    fullname = os.path.join(root_folder, filename)
    dirname = os.path.join(root_folder, filename.replace(".tgz",""))

    if not os.path.isfile(os.path.join(dirname, "examples", "device/example_device_radix_sort.cu")):
        LOG.i("Downloading cub...")
        download_url_to_local(url, filename, root_folder, md5)
        import tarfile

        with tarfile.open(fullname, "r") as tar:
            safe_tar_extractall(tar, root_folder)
        # assert 0 == os.system(f"cd {dirname}/examples && "
        #             f"{nvcc_path} --cudart=shared -ccbin=\"{cc_path}\"  device/example_device_radix_sort.cu -O2 -I.. -std=c++14 -o test")
        # if core.get_device_count():
        #     assert 0 == os.system(f"cd {dirname}/examples && ./test")
    return dirname

def setup_cub():
    if not has_cuda or not (is_cuda or has_corex):
        return
    cub_home = ""
    cub_path = os.path.join(jit_utils.home(), ".cache", "jittor", "cub")
    cuda_version = int(get_version(nvcc_path)[1:-1].split('.')[0])
    extra_flags = ""
    if cuda_version < 11:
        cub_home = install_cub(cub_path)
        extra_flags = f"-I{cub_home}"
        cub_home += "/"
    setup_cuda_lib("cub", link=False, extra_flags=extra_flags)
    register_library_resources("cub", home=cub_home)

def setup_cuda_extern():
    if not has_cuda or not (is_cuda or has_corex):
        return
    def split(a): return a.replace(";",":").split(":")
    check_ld_path = split(os.environ.get("LD_LIBRARY_PATH", "")) + \
        split(os.environ.get("PATH", ""))
    for cp in check_ld_path:
        if cuda_wheel_stack and cuda_wheel_stack.owns_path(cp):
            continue
        cp = cp.lower()
        if "cuda" in cp and \
            "lib" in cp and \
            "jtcuda" not in cp:
            LOG.v("CUDA related path found in LD_LIBRARY_PATH or PATH: " + cp)
            break
    LOG.vv("setup cuda extern...")
    cache_path_cuda = os.path.join(cache_path, "cuda")
    cuda_include = os.path.join(backend_root(jittor_path, "cuda"), "include")
    make_cache_dir(cache_path_cuda)
    cuda_extern_src = os.path.join(backend_root(jittor_path, "cuda"), "src")
    cuda_extern_files = [os.path.join(cuda_extern_src, name)
        for name in os.listdir(cuda_extern_src)]
    so_name = os.path.join(cache_path_cuda, "libcuda_extern"+so)
    # These two sources are host-compiled but include CUDA SDK headers, so
    # they need the SDK include set that moved out of the global cc_flags
    # when the backend flags became per-source.
    compile_if_stale("libcuda_extern", cc_path,
                     cc_flags+cuda_sdk_flags+f" -I\"{cuda_include}\" ",
                     cuda_extern_files, so_name)
    link_cuda_extern = f" -L\"{cache_path_cuda}\" -llibcuda_extern "
    ctypes.CDLL(so_name, dlopen_flags)
    register_library_resources("cuda_extern", link_flags=link_cuda_extern)

    try:
        setup_cub()
    except compiler.BuildNotAllowed:
        # A refusal to build is a policy stop, not a missing cub. Downgrading
        # it to a warning would let `JITTOR_NO_BUILD=1` import "successfully"
        # with cub silently absent, which is the one outcome the switch exists
        # to prevent.
        raise
    except Exception:
        import traceback
        line = traceback.format_exc()
        LOG.w(f"CUDA found but cub is not loaded:\n{line}")

    # Core CUDA math/RNG libraries loaded at startup; cufft and cusparse are
    # loaded lazily on first use (via register_library_loader below) so jobs
    # that do not call FFT or sparse ops neither compile nor fail on them.
    eager_libs = ["cublas", "curand"]
    for lib_name in eager_libs:
        try:
            setup_cuda_lib(lib_name, extra_flags=link_cuda_extern)
        except Exception as e:
            msg = (f"CUDA found but {lib_name} could not be loaded: {e}\n"
                   f"{lib_name} ships with the CUDA toolkit; check that "
                   "the toolkit that nvcc belongs to is complete (or install "
                   "`pip install jittor[cuda12]` / `jittor[cu13]`).")
            raise RuntimeError(msg) from e

    # cuDNN accelerates convolutions, RNNs, and fused attention when present.
    # If its headers/libraries are simply not installed, degrade gracefully to
    # Jittor's built-in kernels instead of aborting `import jittor` (no need to
    # set JT_BUILD_CONV_OPT=1). Build/load failures when cuDNN *is* installed
    # and BuildNotAllowed policy stops still raise.
    if not build_flag("conv_opt", False, os.environ):
        try:
            setup_cuda_lib("cudnn", extra_flags=link_cuda_extern)
        except compiler.BuildNotAllowed:
            raise
        except RuntimeError as e:
            if "not found. Searched:" in str(e):
                LOG.i("CUDA found without cuDNN; convolutions and attention "
                      "use Jittor's built-in kernels. Install "
                      "`nvidia-cudnn-cu12` / `nvidia-cudnn-cu13` to enable cuDNN.")
            else:
                msg = (f"CUDA found but cudnn could not be loaded: {e}\n"
                       "Install matching cuDNN wheels (`pip install nvidia-cudnn-cu12` "
                       "or `nvidia-cudnn-cu13`), or set JT_BUILD_CONV_OPT=1 to "
                       "disable cuDNN.")
                raise RuntimeError(msg) from e

def _cuda_library_sources(lib_name):
    root = backend_root(jittor_path, "cuda")
    sources = []
    for directory in (os.path.join(root, "kernels", lib_name),
                      os.path.join(root, "libraries", lib_name)):
        for parent, _, names in os.walk(directory):
            sources.extend(os.path.join(parent, name) for name in names
                           if name.endswith((".h", ".cc", ".cu", ".cuh")))
    return sorted(sources)


def cuda_include_search_dirs(component_dirs, cuda_include, extra_include_path):
    """Where a CUDA component's header may live, most specific first."""
    return list(component_dirs) + [cuda_include, extra_include_path, "/usr/include"]


def cuda_library_search_dirs(component_dirs, cuda_bin, cuda_lib,
                             extra_lib_path, arch_key):
    """Where a CUDA component's shared library may live, most specific first.

    `/usr/lib64` is the one that is easy to forget: it is where RHEL-family
    distros (and the tlinux kernels this project runs on) put 64-bit system
    libraries. Without it a cudnn installed as a distro package is invisible,
    and `setup_cuda_extern` aborts the whole import claiming cudnn is not
    installed -- on a machine where `/usr/lib64/libcudnn.so` is sitting right
    there. The NCCL lookup in this module has always searched it.
    """
    return list(component_dirs) + [
        cuda_bin, cuda_lib, extra_lib_path,
        f"/usr/lib/{arch_key}-linux-gnu", "/usr/lib", "/usr/lib64",
    ]


#: The header a CUDA library is found by, where it is not ``<name>.h``.
_CUDA_LIBRARY_HEADERS = {"cusolver": "cusolverDn.h"}


def setup_cuda_lib(lib_name, link=True, extra_flags=""):
    arch_key = "x86_64"
    if platform.machine() not in ["x86_64", "AMD64"]:
        arch_key = "aarch64"
    if not has_cuda or not (is_cuda or has_corex):
        return
    LOG.v(f"setup {lib_name}...")

    culib_path = os.path.join(cuda_lib, f"lib{lib_name}.so")
    cuda_root = backend_root(jittor_path, "cuda")
    jt_cuda_include = os.path.join(cuda_root, "include")
    jt_culib_include = os.path.join(cuda_root, "libraries", lib_name, "include")

    link_flags = ""
    if link:
        extra_include_path = os.path.abspath(os.path.join(cuda_include, "..", f"targets/{arch_key}-linux/include"))
        extra_lib_path = os.path.abspath(os.path.join(cuda_lib, "..", f"targets/{arch_key}-linux/lib"))
        component_include_dirs = []
        component_lib_dirs = []
        component_wheel = cuda_wheel_stack and cuda_wheel_stack.component_dir(lib_name)
        if component_wheel:
            component_include_dirs = cuda_wheel_stack.include_dirs(lib_name)
            component_lib_dirs = cuda_wheel_stack.lib_dirs(lib_name)
            include_search_dirs = list(component_include_dirs)
            library_search_dirs = list(component_lib_dirs)
        else:
            include_search_dirs = cuda_include_search_dirs(
                component_include_dirs, cuda_include, extra_include_path)
            library_search_dirs = cuda_library_search_dirs(
                component_lib_dirs, cuda_bin, cuda_lib, extra_lib_path, arch_key)
        cuda_include_name = search_file(include_search_dirs,
                                        _CUDA_LIBRARY_HEADERS.get(lib_name, lib_name + ".h"))
        extra_flags = f' -I"{os.path.dirname(cuda_include_name)}" ' + extra_flags
        # cuda11 prefer cudnn 8
        nvcc_version = get_int_version(nvcc_path)
        if globals().get("has_corex", False):
            nvcc_version = (10,2,89)
        prefer_version = ()
        if nvcc_version[0] == 11:
            prefer_version = ("8",)
        culib_path = search_file(library_search_dirs, f"lib{lib_name}.so", prefer_version)
        if component_wheel:
            preload_cuda_library(lib_name, required=True)

        if lib_name == "cublas" and nvcc_version[0] >= 10:
            # manual link libcublasLt.so
            try:
                cublas_lt_lib_path = search_file(library_search_dirs, "libcublasLt.so", nvcc_version)
                ctypes.CDLL(cublas_lt_lib_path, dlopen_flags)
            except (RuntimeError, OSError):
                # some aarch64 os, such as uos with FT2000 cpu,
                # it's cuda 10 doesn't have libcublasLt.so
                pass



        if lib_name == "cudnn":
            # cuDNN 9 was refused here, because the RNN ops were written on the
            # v6 RNN entry points that cuDNN 9 removed. They are on the v8 API
            # now (8.04), so the only thing the major version still decides is
            # what the split libraries are called.
            cudnn_major = cudnn_major_version(culib_path, cuda_include_name)
            LOG.v(f"found cudnn {cudnn_major} at {culib_path}")
            # cuDNN wheels contain only versioned split libraries. Load them
            # before the public library so RNN and convolution symbols are
            # available without relying on LD_LIBRARY_PATH.
            if nvcc_version >= (11,0,0) and not component_wheel:
                prefer = (str(cudnn_major),) if cudnn_major else ()
                for library in cudnn_split_libraries(cudnn_major):
                    ex_cudnn_path = search_file(library_search_dirs, library, prefer)
                    ctypes.CDLL(ex_cudnn_path, dlopen_flags)

        if not component_wheel:
            ctypes.CDLL(culib_path, dlopen_flags)
        link_flags = cuda_library_link_flags(lib_name, culib_path)
        # print("link_flags", link_flags, culib_path)

        if lib_name == "cusparse" :
            try:
                cusparse_spmv_path = search_file(library_search_dirs, "libcusparse.so")
                ctypes.CDLL(cusparse_spmv_path, dlopen_flags)
            except (RuntimeError, OSError) as error:
                LOG.w(f"Failed to load cusparse-specific shared libraries: {error}")

    # find all source files
    culib_src_files = _cuda_library_sources(lib_name)
    if len(culib_src_files) == 0:
        return

    # compile and get operators
    culib = compile_custom_ops(culib_src_files, return_module=True, backend="accelerator",
        extra_flags=f" -I\"{jt_cuda_include}\" -I\"{jt_culib_include}\" {cuda_sdk_flags} {link_flags} {extra_flags} ")
    culib_ops = culib.ops
    register_library(lib_name, culib)
    LOG.vv(f"Get {lib_name}_ops: "+str(dir(culib_ops)))


def _setup_fake_cuda_lib(lib_name=None, link=True, extra_flags=""):
    if lib_name is None:
        lib_names = ["cudnn", "cublas", "curand", "cufft", "cub", "cutt"]
        for lib_name in lib_names:
            _setup_fake_cuda_lib(lib_name, link, extra_flags)
        return
    LOG.v(f"setup {lib_name}...")

    cuda_root = backend_root(jittor_path, "cuda")
    jt_cuda_include = os.path.join(cuda_root, "include")
    jt_culib_include = os.path.join(cuda_root, "libraries", lib_name, "include")

    # find all source files
    culib_src_dir = os.path.join(cuda_root, "kernels", lib_name)
    culib_src_files = []
    for r, _, f in os.walk(culib_src_dir):
        for fname in f:
            if fname.endswith("op.cc") or fname.endswith("op.h"):
                culib_src_files.append(os.path.join(r, fname))
    if len(culib_src_files) == 0:
        return

    # compile and get operators
    culib = compile_custom_ops(culib_src_files, return_module=True, backend="accelerator",
        extra_flags=f" -I\"{jt_cuda_include}\" -I\"{jt_culib_include}\" {extra_flags} ")
    culib_ops = culib.ops
    register_library(lib_name, culib)
    LOG.vv(f"Get {lib_name}_ops: "+str(dir(culib_ops)))

if setup_fake_cuda_lib:
    _setup_fake_cuda_lib()

def _patch_cutt_for_cuda13(cutt_dir):
    # CUDA 13 removed the clock fields from cudaDeviceProp. Adapt only the
    # bundled cuTT 1.2 source, which install_cutt freshly extracts each time.
    replacements = {
        "cuttplan.cpp": {
            "  double freq_SM = (double)(prop.clockRate*1000)*(double)prop.multiProcessorCount;": (
                "  int device = 0, clock_rate = 0;\n"
                "  cudaCheck(cudaGetDevice(&device));\n"
                "  cudaCheck(cudaDeviceGetAttribute(&clock_rate, cudaDevAttrClockRate, device));\n"
                "  double freq_SM = (double)(clock_rate*1000)*(double)prop.multiProcessorCount;"),
        },
        "cuttGpuModel.cpp": {
            '#include "cuttGpuModel.h"': '#include "cuttGpuModel.h"\n#include "CudaUtils.h"',
            "  double active_SM = prop.multiProcessorCount;": (
                "  int device = 0, memory_clock_rate = 0, clock_rate = 0;\n"
                "  cudaCheck(cudaGetDevice(&device));\n"
                "  cudaCheck(cudaDeviceGetAttribute(&memory_clock_rate, cudaDevAttrMemoryClockRate, device));\n"
                "  cudaCheck(cudaDeviceGetAttribute(&clock_rate, cudaDevAttrClockRate, device));\n"
                "  double active_SM = prop.multiProcessorCount;"),
            "prop.memoryClockRate": "memory_clock_rate",
            "prop.clockRate": "clock_rate",
        },
    }
    for filename, changes in replacements.items():
        path = os.path.join(cutt_dir, "src", filename)
        with open(path, encoding="utf-8") as source:
            contents = source.read()
        for old, new in changes.items():
            if contents.count(old) != 1:
                raise RuntimeError(f"Unexpected cuTT 1.2 source in {filename}: {old}")
            contents = contents.replace(old, new)
        with open(path, "w", encoding="utf-8") as source:
            source.write(contents)

def install_cutt(root_folder):
    # Modified from: https://github.com/ap-hynninen/cutt
    asset = manifest.CUTT
    url, filename = asset.url, asset.filename
    fullname = os.path.join(root_folder, filename)
    dirname = os.path.join(root_folder, filename.replace(".zip",""))
    true_md5 = manifest.digest_of(asset)[1]

    if os.path.exists(fullname):
        from jittor_utils.misc import check_file_exist
        if not check_file_exist(fullname, true_md5):
            os.remove(fullname)
            if os.path.isdir(dirname):
                shutil.rmtree(dirname)
    CUTT_PATH = os.environ.get("CUTT_PATH", "")
    if not os.path.isfile(os.path.join(cache_path, "libcutt"+so)) or CUTT_PATH:
        if CUTT_PATH:
            dirname = CUTT_PATH
        else:
            if not os.path.isfile(fullname) and os.environ.get("JT_AUTO_INSTALL_CUTT", "0") != "1":
                raise RuntimeError(
                    "cuTT source archive is not cached locally and automatic "
                    "download is disabled. Set JT_AUTO_INSTALL_CUTT=1 or "
                    "CUTT_PATH to build cuTT, or keep JT_BUILD_USE_CUTT=0 to "
                    "use Jittor's built-in transpose kernel.")
            LOG.i("Downloading cutt...")
            download_url_to_local(url, filename, root_folder, true_md5)

            import zipfile

            with zipfile.ZipFile(fullname) as zf:
                zf.extractall(path=root_folder)
            if is_cuda and int(get_version(nvcc_path)[1:-1].split(".")[0]) >= 13:
                _patch_cutt_for_cuda13(dirname)

        LOG.i("installing cutt...")
        # -Xptxas -dlcm=ca actually not work
        arch_flag = " -Xptxas -dlcm=ca "
        if len(flags.cuda_archs):
            arch_flag = cuda_arch_flags(flags.cuda_archs)
        cutt_include = f" -I\"{dirname}/include\" -I\"{dirname}/src\" "
        files = glob.glob(dirname+"/src/*.c*", recursive=True)
        files2 = []
        for f in files:
            if f.endswith("cutt_bench.cpp") or \
                f.endswith("cutt_test.cpp"):
                continue
            files2.append(f)
        # cutt's own .cpp sources include <cuda.h>/<cuda_runtime.h> but are built
        # by the host compiler, so they need the SDK headers that nvcc supplies
        # implicitly. Without them the build fails and setup_cutt() reports
        # "cutt is unavailable", i.e. a slower built-in transpose, not an error.
        cutt_flags = cc_flags+opt_flags+cutt_include+cuda_sdk_flags
        compile(cc_path, cutt_flags, files2, cache_path+"/libcutt"+so, cuda_flags=arch_flag)
    return dirname

def setup_cutt():
    global use_cutt
    if not has_cuda or not (is_cuda or has_corex):
        use_cutt = False
        return
    use_cutt = build_flag("use_cutt", False, os.environ)
    if not use_cutt:
        return
    cutt_include_path = build_env("cutt_include_path", environ=os.environ)
    cutt_lib_path = build_env("cutt_lib_path", environ=os.environ)

    if cutt_lib_path is None or cutt_include_path is None:
        LOG.v("setup cutt...")
        # cutt_path decouple with cc_path
        cutt_path = os.path.join(jit_utils.home(), ".cache", "jittor", "cutt")

        make_cache_dir(cutt_path)
        cutt_home = install_cutt(cutt_path)
        cutt_include_path = os.path.join(cutt_home, "src")
        cutt_lib_path = cache_path

    cutt_lib_name = os.path.join(cutt_lib_path, "libcutt"+so)
    assert os.path.isdir(cutt_include_path)
    assert os.path.isdir(cutt_lib_path)
    assert os.path.isfile(cutt_lib_name), cutt_lib_name
    LOG.v(f"cutt_include_path: {cutt_include_path}")
    LOG.v(f"cutt_lib_path: {cutt_lib_path}")
    LOG.v(f"cutt_lib_name: {cutt_lib_name}")
    # We do not link manualy, link in custom ops
    ctypes.CDLL(cutt_lib_name, dlopen_flags)

    cutt_op_files = _cuda_library_sources("cutt")
    cuda_backend_root = backend_root(jittor_path, "cuda")
    cutt_wrapper_include = os.path.join(cuda_backend_root,
                                       "libraries", "cutt", "include")
    # The two include sets setup_cuda_lib passes and this path did not:
    # `backends/cuda/include` holds stream_compat.h, which every library
    # wrapper includes, and cuda_sdk_flags holds the CUDA SDK headers that
    # stream_compat.h itself includes. cuTT is the one library that builds
    # outside setup_cuda_lib, so it kept failing to compile with
    # "stream_compat.h: No such file or directory" and then
    # "cuda_runtime.h: No such file or directory" -- and a wrapper that does
    # not compile registers as "cutt is unavailable", not as a build error, so
    # tests/backends/cuda/test_cutt*.py skipped on a machine that has cuTT.
    cutt_shared_include = os.path.join(cuda_backend_root, "include")
    # Keep the module, not just its .ops: the plan-cache accessors are free
    # functions on the module, and every other backend is exposed this way.
    cutt = compile_custom_ops(cutt_op_files, return_module=True, backend="accelerator",
        extra_flags=f" -I\"{cutt_include_path}\" -I\"{cutt_wrapper_include}\" -I\"{cutt_shared_include}\" {cuda_sdk_flags} -L\"{cutt_lib_path}\" -llibcutt ")
    cutt_ops = cutt.ops
    register_library("cutt", cutt)
    LOG.vv("Get cutt_ops: "+str(dir(cutt_ops)))

def install_nccl(root_folder):
    asset = manifest.NCCL
    url, filename = asset.url, asset.filename
    fullname = os.path.join(root_folder, filename)
    dirname = os.path.join(root_folder, "nccl-" + manifest.NCCL_VERSION)
    true_md5 = manifest.digest_of(asset)[1]

    if os.path.exists(fullname):
        # Was `md5sum` via the shell, which is neither on Windows nor on macOS.
        from jittor_utils.misc import check_file_exist
        if not check_file_exist(fullname, true_md5):
            os.remove(fullname)
            if os.path.isdir(dirname):
                shutil.rmtree(dirname)
    if not os.path.isfile(os.path.join(dirname, "build", "lib", "libnccl.so")):
        # Decide before fetching anything. NCCL is only ever built for a
        # multi-process run on a machine that has GPUs, and these two checks
        # used to come *after* the download, so every CPU-only and every
        # single-process import paid for a trip to the mirror to fetch an
        # archive it then threw away.
        if core.get_device_count() == 0:
            return
        # ... or under the MPI-free rendezvous: ``setup_nccl`` builds NCCL for
        # ``JT_NCCL_WORLD_SIZE`` precisely so multi-card runs need no mpirun,
        # and that path has to be able to fetch NCCL too.
        if not inside_mpi() and os.environ.get("JT_NCCL_WORLD_SIZE") is None:
            return
        if os.environ.get("JT_BUILD_NCCL_FROM_SOURCE", "0") != "1":
            raise RuntimeError(
                "No NCCL pip wheel or system libnccl was found. Install a "
                "wheel (`pip install nvidia-nccl-cu12` or `nvidia-nccl-cu13`) "
                "or system libnccl-dev, or set JT_BUILD_NCCL_FROM_SOURCE=1 "
                "to download and build NCCL from source.")
        if not os.path.isfile(os.path.join(root_folder, filename)):
            LOG.i("Downloading nccl...")
        download_url_to_local(url, filename, root_folder, true_md5)

        import tarfile
        with tarfile.open(fullname, "r") as tar:
            safe_tar_extractall(tar, root_folder)

        LOG.i("installing nccl...")
        # NVCC_GENCODE replaces NCCL's own default list, so handing it one
        # without a single `-gencode` builds the device code for the compiler's
        # default architecture while the host objects expect the real one, and
        # the device link then fails with hundreds of "nvlink error: Undefined
        # reference to ncclFunction_...". Only override it when the
        # architectures are actually known (they are not, for instance, in a
        # cache home whose `cuda_archs` was never filled in).
        gencode = ""
        if len(flags.cuda_archs):
            gencode = f" NVCC_GENCODE='{cuda_arch_flags(flags.cuda_archs)} --cudart=shared '"
        run_cmd(f"CC=\"{cc_path}\" CXX=\"{cc_path}\" make -j8 src.build CUDA_HOME='{cuda_home}'{gencode} ", cwd=dirname)
    return dirname

def _skip_nccl_p2p_without_peer_access():
    """Turn off NCCL's p2p transport on boards that have no peer access at all.

    Consumer GeForce over PCIe cannot do direct GPU-to-GPU transfers --
    `nvidia-smi topo -p2p r` reports CNS for every pair -- and NCCL treats that as
    fatal at ncclCommInitRank ("unhandled cuda error") instead of falling back to
    shared memory. The decision has to be made here, before libnccl is loaded:
    setting it from the ops module's static initialiser is already too late.

    Only when NO pair on the machine can reach each other, so a box with working
    P2P keeps it, and never over an explicit setting from the operator.
    """
    if os.environ.get("NCCL_P2P_DISABLE") is not None:
        return
    try:
        runtime = None
        for name in ("libcudart.so", "libcudart.so.12", "libcudart.so.11.0"):
            try:
                runtime = ctypes.CDLL(name)
                break
            except OSError:
                runtime = None
        if runtime is None:
            return
        count = ctypes.c_int(0)
        if runtime.cudaGetDeviceCount(ctypes.byref(count)) != 0 or count.value < 2:
            return
        for a in range(count.value):
            for b in range(count.value):
                if a == b:
                    continue
                reachable = ctypes.c_int(0)
                if (runtime.cudaDeviceCanAccessPeer(
                        ctypes.byref(reachable), a, b) == 0
                        and reachable.value):
                    return
        os.environ["NCCL_P2P_DISABLE"] = "1"
        LOG.v("no GPU pair supports peer access; setting NCCL_P2P_DISABLE=1")
    except Exception:
        # A probe that cannot run must not stop NCCL from being set up: the
        # init-time diagnostic in nccl_wrapper.cc still names the cure.
        pass


def _nccl_store_timeout():
    raw = os.environ.get("JT_RENDEZVOUS_TIMEOUT_S", "120")
    try:
        timeout = float(raw)
    except ValueError as error:
        raise ValueError(
            "JT_RENDEZVOUS_TIMEOUT_S must be a positive number"
        ) from error
    if timeout <= 0:
        raise ValueError("JT_RENDEZVOUS_TIMEOUT_S must be a positive number")
    return timeout


NCCL_WORLD_UNIQUE_ID_KEY = "jittor/nccl/world/unique_id"


def _init_nccl_from_store(nccl_module, store=None, *, defer_device=False):
    """Exchange NCCL's opaque bootstrap id through a real Store."""
    from jittor.distributed.store import FileStore, Store, TCPStore

    world_size = int(os.environ.get("JT_NCCL_WORLD_SIZE", "1"))
    world_rank = int(os.environ.get("JT_NCCL_RANK", "0"))
    if world_size < 1 or world_rank < 0 or world_rank >= world_size:
        raise RuntimeError(
            "NCCL(store): JT_NCCL_RANK={} is not a rank of a "
            "JT_NCCL_WORLD_SIZE={} job".format(world_rank, world_size)
        )
    timeout = _nccl_store_timeout()
    owned = store is None
    description = "the provided Store"
    try:
        if store is None:
            from jittor.distributed.store import external_launcher_store
            store = external_launcher_store(timeout)
            if store is not None:
                description = 'the external launcher TCPStore'
        if store is None:
            address = os.environ.get("MASTER_ADDR", "").strip()
            port = os.environ.get("MASTER_PORT", "").strip()
            rootinfo = os.environ.get("JT_NCCL_ROOTINFO_FILE", "").strip()
            if address or port:
                if not address or not port:
                    raise RuntimeError(
                        "NCCL store rendezvous requires both MASTER_ADDR and "
                        "MASTER_PORT"
                    )
                description = "TCPStore at {}:{}".format(address, port)
                store = TCPStore(
                    address, int(port), world_size, world_rank == 0,
                    timeout=timeout,
                )
            elif rootinfo:
                description = "FileStore at {}".format(rootinfo)
                store = FileStore(rootinfo, world_size, timeout=timeout)
            elif world_size == 1:
                store = Store(timeout=timeout)
                description = "the local singleton Store"
            else:
                raise RuntimeError(
                    "NCCL store rendezvous needs MASTER_ADDR/MASTER_PORT or "
                    "JT_NCCL_ROOTINFO_FILE"
                )

        unique_id_key = NCCL_WORLD_UNIQUE_ID_KEY
        if world_rank == 0:
            store.set(unique_id_key, bytes(nccl_module.nccl_get_unique_id()))
        unique_id = store.get(unique_id_key)

        # Rendezvous *before* the collective as well as after it, and only on
        # the rank that hosts the store.
        #
        # `nccl_init_with_unique_id` is a collective that parks until every rank
        # arrives, and the pyjt wrapper holds the GIL while it does. Rank 0 runs
        # the store's server threads in that same process, so while it is parked
        # there no peer can be read from or replied to, and a peer still in the
        # store waits out its timeout -- while the collective waits for that
        # peer. Observed on TP2 (2 ranks, TCPStore) as "NCCL store rendezvous
        # timeout: rank 1 waited 120 s", roughly one start in three.
        #
        # So rank 0 must not enter the collective until every peer has finished
        # with the store. A barrier of `set` + `wait` on both sides cannot say
        # that, however many phases it is given: a peer's own `wait` is a
        # request that rank 0's server still owes a reply to, so each phase
        # closes the previous window and opens an identical one. What closes it
        # is `Store.arrive`, whose reply is flushed *before* the marker becomes
        # visible: when rank 0 sees the last marker, every peer has already been
        # answered and has nothing further to ask. The peers do not wait at all
        # -- the collective is their barrier -- which is what leaves them with
        # nothing outstanding.
        arrived = "jittor/nccl/world/arrived/{}"
        announce = getattr(store, "arrive", None)
        if callable(announce):
            announce(arrived.format(world_rank))
        else:
            store.set(arrived.format(world_rank), b"1")
        if world_rank == 0:
            store.wait([
                arrived.format(rank) for rank in range(world_size)
            ])

        if defer_device:
            nccl_module.nccl_init_with_unique_id(list(unique_id), True)
        else:
            nccl_module.nccl_init_with_unique_id(list(unique_id))

        arrived = "jittor/nccl/world/initialized/{}".format(world_rank)
        store.set(arrived, b"1")
        store.wait([
            "jittor/nccl/world/initialized/{}".format(rank)
            for rank in range(world_size)
        ])
    except TimeoutError as error:
        raise RuntimeError(
            "NCCL store rendezvous timeout: rank {} waited {:.6g} s and "
            "timed out using {}: {}".format(
                world_rank, timeout, description, error)
        ) from error
    except (OSError, RuntimeError, ValueError) as error:
        raise RuntimeError(
            "NCCL store rendezvous failed for rank {} using {}: {}".format(
                world_rank, description, error)
        ) from error
    finally:
        if owned and store is not None:
            close = getattr(store, "close", None)
            if callable(close):
                close()


# A NCCL that is already installed is worth finding before building one.
#
# The search used to be: the two build env vars, then the pip CUDA wheels, then
# *download and compile NCCL from source* into ~/.cache/jittor. A machine with
# a distribution NCCL in /usr/include and /lib64 -- which is every machine with
# the CUDA packages installed -- fell all the way through to the download,
# which is slow, needs network, and is why deployments carry
# `JT_BUILD_NCCL_INCLUDE_PATH` / `JT_BUILD_NCCL_LIB_PATH` in their launch
# scripts. Neither variable should be something a user has to know about.
#
# Looked for in this order, and only reached when the env vars and the wheels
# have not already answered, so it cannot override an explicit choice.
def find_system_nccl():
    """Locate an installed NCCL (pip wheel or system), or None.

    Returns ``(include_dir, lib_dir, lib)``.
    """
    # Check active Python environment's nvidia-nccl wheel (e.g. nvidia-nccl-cu13
    # or nvidia-nccl-cu12 installed alongside a system/CUDA_HOME nvcc).
    import site
    wheel_roots = []
    for base in list(dict.fromkeys(
        list(site.getsitepackages() if hasattr(site, "getsitepackages") else [])
        + ([site.getusersitepackages()] if hasattr(site, "getusersitepackages") else [])
        + list(sys.path)
    )):
        if not base or not os.path.isdir(base):
            continue
        candidate_root = os.path.join(base, "nvidia", "nccl")
        if os.path.isdir(candidate_root):
            wheel_roots.append(candidate_root)
    for root in wheel_roots:
        inc = os.path.join(root, "include")
        lib_dir = os.path.join(root, "lib")
        if os.path.isfile(os.path.join(inc, "nccl.h")) and os.path.isdir(lib_dir):
            for name in ("libnccl.so.2", "libnccl.so"):
                candidate = os.path.join(lib_dir, name)
                if os.path.isfile(candidate):
                    return inc, lib_dir, candidate
            matches = sorted(glob.glob(os.path.join(lib_dir, "libnccl.so.*")))
            if matches:
                return inc, lib_dir, matches[0]

    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or ""
    include_dirs = [
        os.path.join(cuda_home, "include") if cuda_home else None,
        "/usr/local/cuda/include",
        "/usr/include",
        "/usr/local/include",
    ]
    header = None
    for directory in include_dirs:
        if directory and os.path.isfile(os.path.join(directory, "nccl.h")):
            header = directory
            break
    if header is None:
        return None

    # ldconfig knows where the loader will actually find it, which beats
    # guessing a directory and beats a bare `libnccl.so` symlink that points at
    # a version the loader would not pick.
    library = None
    try:
        listing = subprocess.run(["ldconfig", "-p"], capture_output=True,
                                 text=True, timeout=10)
        for line in listing.stdout.splitlines():
            if "libnccl.so" not in line or "=>" not in line:
                continue
            candidate = line.split("=>")[-1].strip()
            if os.path.isfile(candidate):
                library = candidate
                break
    except (OSError, subprocess.SubprocessError):
        pass
    if library is None:
        for directory in ("/usr/lib64", "/lib64", "/usr/lib/x86_64-linux-gnu",
                          os.path.join(cuda_home, "lib64") if cuda_home else None):
            if not directory:
                continue
            candidate = os.path.join(directory, "libnccl.so")
            if os.path.isfile(candidate):
                library = candidate
                break
    if library is None:
        return None

    # A header without a readable version is not one this can vouch for.
    try:
        text = open(os.path.join(header, "nccl.h"), "r", errors="replace").read()
        major = re.search(r"define\s+NCCL_MAJOR\s+(\d+)", text)
        if not major or int(major.group(1)) < 2:
            return None
    except OSError:
        return None
    return header, os.path.dirname(library), library


def find_sdk_rccl(sdk, include_override=None, lib_override=None):
    # Accept both an SDK include root and the directory that owns rccl.h.
    include_root = os.path.abspath(include_override or os.path.join(sdk, "include"))
    include_dirs = (include_root, os.path.join(include_root, "rccl"))
    if include_override is None:
        include_dirs += (os.path.join(sdk, "rccl", "include"),
                         os.path.join(sdk, "rccl", "include", "rccl"))
    include_dir = next((path for path in include_dirs
                        if os.path.isfile(os.path.join(path, "rccl.h"))), None)
    lib_dirs = ((os.path.abspath(lib_override),) if lib_override else
                tuple(os.path.join(sdk, path) for path in ("lib", "lib64", "rccl/lib", "rccl/lib64")))
    for directory in lib_dirs:
        lib = os.path.join(directory, "librccl.so")
        if os.path.isfile(lib) and include_dir:
            return include_dir, directory, lib
    return None


def setup_nccl(store=None, *, defer_device=False):
    global use_nccl
    use_nccl = build_flag("use_nccl", True, os.environ)
    # NCCL is normally only built under MPI; also build it for the MPI-free
    # env/file rendezvous (JT_NCCL_WORLD_SIZE set by the torchrun-style launcher),
    # so NVIDIA multi-card DDP works without mpirun (mirrors the Ascend HCCL path).
    _jt_nccl_envfile = os.environ.get("JT_NCCL_WORLD_SIZE") is not None
    if not has_cuda or not (is_cuda or has_rocm) or (not has_mpi and not _jt_nccl_envfile):
        use_nccl = False
        return
    if not use_nccl or (has_rocm and not _jt_nccl_envfile and not inside_mpi()):
        return
    nccl_include_path = build_env("nccl_include_path", environ=os.environ)
    nccl_lib_path = build_env("nccl_lib_path", environ=os.environ)
    nccl_lib_name = None
    nccl_from_wheel = False

    if has_rocm:
        rocm_home = build_config.resources["rocm_home"]
        found = find_sdk_rccl(rocm_home, nccl_include_path, nccl_lib_path)
        if found is None:
            raise RuntimeError(
                "RCCL development files (rccl.h and librccl.so) were not found "
                "under the selected ROCm SDK at {}. Install RCCL for that SDK "
                "or set JT_BUILD_NCCL_INCLUDE_PATH and JT_BUILD_NCCL_LIB_PATH."
                .format(rocm_home))
        nccl_include_path, nccl_lib_path, nccl_lib_name = found
        collective_link_flags = build_config.backend_link_flags
    else:
        collective_link_flags = cuda_sdk_flags + cuda_link_flags
        if nccl_lib_path is None or nccl_include_path is None:
            if cuda_wheel_stack and cuda_wheel_stack.component_dir("nccl"):
                nccl_include_path = cuda_wheel_stack.include_dirs("nccl")[0]
                nccl_lib_path = cuda_wheel_stack.lib_dirs("nccl")[0]
                nccl_lib_name = cuda_wheel_stack.find_library("nccl")
                nccl_from_wheel = True
            else:
                found = find_system_nccl()
                if found:
                    nccl_include_path, nccl_lib_path, nccl_lib_name = found
                    LOG.v(f"using the system NCCL at {nccl_lib_name}")
        if nccl_lib_path is None or nccl_include_path is None:
            if not (cuda_wheel_stack and cuda_wheel_stack.component_dir("nccl")):
                LOG.v("setup nccl...")
                # nccl_path decouple with cc_path
                nccl_path = os.path.join(jit_utils.home(), ".cache", "jittor", "nccl")

                make_cache_dir(nccl_path)
                nccl_home = install_nccl(nccl_path)
                if nccl_home is None:
                    return
                nccl_include_path = os.path.join(nccl_home, "build", "include")
                nccl_lib_path = os.path.join(nccl_home, "build", "lib")

    # MPI-free env/file rendezvous: build NCCL ops even without MPI (compile the
    # MPI bootstrap branch out via -DJT_NCCL_NO_MPI). This is the no-mpirun path.
    _nccl_envfile = os.environ.get("JT_NCCL_WORLD_SIZE") is not None
    if not inside_mpi() and not _nccl_envfile:
        return

    if is_cuda:
        _skip_nccl_p2p_without_peer_access()

    if nccl_lib_name is None:
        nccl_lib_name = search_file([nccl_lib_path], "libnccl.so")
    assert os.path.isdir(nccl_include_path)
    assert os.path.isdir(nccl_lib_path)
    assert os.path.isfile(nccl_lib_name), nccl_lib_name
    LOG.v(f"nccl_include_path: {nccl_include_path}")
    LOG.v(f"nccl_lib_path: {nccl_lib_path}")
    LOG.v(f"nccl_lib_name: {nccl_lib_name}")
    # Load the same NCCL selected for headers and linking. An installed
    # wheel must not override an explicit include/lib pair at runtime.
    if nccl_from_wheel:
        preload_cuda_library("nccl", required=True)
    else:
        ctypes.CDLL(nccl_lib_name, dlopen_flags)

    nccl_src_dir = os.path.join(backend_root(jittor_path, "comm"), "nccl")
    # Launcher metadata (for example SLURM_NTASKS) does not imply MPI was
    # built. A disabled/unavailable MPI backend must use the MPI-free recipe,
    # omitting nccl_mpi_bootstrap.cc so no MPI headers are ever required.
    _nccl_no_mpi = _nccl_envfile and (not has_mpi or not inside_mpi())
    nccl_src_files = []
    for r, _, f in os.walk(nccl_src_dir):
        for fname in f:
            if _nccl_no_mpi and fname == "nccl_mpi_bootstrap.cc":
                continue
            nccl_src_files.append(os.path.join(r, fname))

    if _nccl_no_mpi:
        _mpi_flags = " -DJT_NCCL_NO_MPI "
    else:
        _mpi_flags = mpi_compile_flags
    nccl = compile_custom_ops(nccl_src_files, backend="accelerator",
        extra_flags=(
            f" -I\"{nccl_include_path}\" {_mpi_flags} "
            + collective_link_flags
            + cuda_library_link_flags("rccl" if has_rocm else "nccl", nccl_lib_name)
        ),
        return_module=True, dlopen_flags=os.RTLD_GLOBAL | os.RTLD_NOW,
        gen_name_="jittor_nccl_core")
    nccl_ops = nccl.ops
    # Build the communicator explicitly, here, instead of from a static
    # constructor that ran during the dlopen two lines up. Same reason HCCL
    # does (see hccl_init): a rendezvous that blocks or fails inside a static
    # constructor cannot report itself -- the exception unwinds through the
    # dynamic loader's C frames and aborts the process, so the operator sees
    # `terminate called after throwing` with no Python traceback. Called here
    # rather than at the end of import so nothing can observe nccl_ops before
    # its communicator exists. 8.09.
    #
    # THE LOCK MUST BE DROPPED FIRST. This blocks until every other rank
    # arrives -- MPI_Bcast of the unique id, or the shared-file rendezvous --
    # and the other ranks cannot arrive while this one holds jittor.lock,
    # because they need it to compile. compile_custom_ops releases the lock
    # around its own dlopen for exactly this reason ("unlock scope when
    # initialize"); taking the communicator build out of that dlopen took it
    # out of that release too, and a cold two-rank MPI run then deadlocked:
    # rank 0 spinning in MPI_Bcast holding the lock, rank 1 waiting for the
    # lock to build its core.
    with lock.unlock_scope():
        if _nccl_envfile:
            if defer_device:
                _init_nccl_from_store(nccl, store=store, defer_device=True)
            else:
                _init_nccl_from_store(nccl, store=store)
        else:
            nccl.nccl_init()
    register_library("nccl", nccl)
    LOG.vv("Get nccl_ops: "+str(dir(nccl_ops)))


def cancel_pending_nccl():
    global rank, world_size, in_mpi
    module = get_library("nccl")
    if module is None or not module.nccl_cancel_pending_init():
        return
    rank, world_size, in_mpi = 0, 1, False

def setup_hccl(no_mpi=False):
    ''' Build + load the HCCL collective ops module.

    no_mpi=False (default): the original MPI-based path. The communicator is
        bootstrapped with MPI_Bcast of the HCCL root info. Requires MPI to be
        set up (mpi_compile_flags) and a working MPI launch. This is the normal
        N-card path and is unchanged.
    no_mpi=True: an MPI-free path that bootstraps the communicator via an
        env/file rendezvous (JT_HCCL_* env vars), so libmpi is never loaded.
        Used on Ascend where the available OpenMPI build crashes coexisting
        with CANN. Built as a separate module so it never collides with the
        MPI build's cache/symbols.
    '''

    hccl_src_dir = os.path.join(backend_root(jittor_path, "comm"), "hccl")
    hccl_src_files = []
    for r, _, f in os.walk(hccl_src_dir):
        for fname in f:
            if no_mpi and fname == "hccl_mpi_bootstrap.cc":
                continue
            hccl_src_files.append(os.path.join(r, fname))

    ascend_home = os.environ.get("ASCEND_TOOLKIT_HOME")
    # CANN layouts differ across versions: some expose headers/libs under an
    # <arch>-linux/ subdir, others directly under the toolkit root. Probe both.
    hccl_include_path = None
    hccl_lib_name = None
    for prefix in ("aarch64-linux/", "x86_64-linux/", ""):
        inc = os.path.join(ascend_home, prefix, "include", "hccl")
        lib = os.path.join(ascend_home, prefix, "lib64", "libhccl.so")
        if hccl_include_path is None and os.path.isfile(os.path.join(inc, "hccl.h")):
            hccl_include_path = inc
        if hccl_lib_name is None and os.path.isfile(lib):
            hccl_lib_name = lib
    assert hccl_include_path is not None, f"hccl.h not found under {ascend_home}"
    assert hccl_lib_name is not None, f"libhccl.so not found under {ascend_home}"
    ctypes.CDLL(hccl_lib_name, dlopen_flags)

    # compile_custom_ops adds Core/ACL cc_flags to the actual compile command.
    # Keep extra_flags HCCL-specific: its include-tree signature must not walk
    # the compiler cache and treat generated files as inputs to their own build.
    extra = f" -I\"{hccl_include_path}\" "
    if no_mpi:
        # MPI-free build: env/file rendezvous, hccl_mpi_bootstrap.cc omitted,
        # no MPI headers or libmpi needed at all.
        extra += " -DJT_HCCL_NO_MPI "
        gen_name = "jittor_hccl_core_nompi"
        LOG.i("setup_hccl: compiling hccl ops (MPI-free)...")
    else:
        # Normal MPI path: needs the MPI headers/flags for MPI_Bcast rendezvous.
        extra += f" {mpi_compile_flags} "
        gen_name = "jittor_hccl_core"
        LOG.i("setup_hccl: compiling hccl ops (MPI)...")
    hccl = compile_custom_ops(hccl_src_files, backend="accelerator",
        extra_flags=extra,
        return_module=True, dlopen_flags=os.RTLD_GLOBAL | os.RTLD_NOW,
        gen_name_=gen_name)
    LOG.i("setup_hccl: hccl ops compiled+loaded")
    hccl_ops = hccl.ops
    register_library("hccl", hccl)
    LOG.vv("Get hccl_ops: "+str(dir(hccl_ops)))

def manual_link(flags):
    lib_dirs = []
    libs = []
    for f in flags.split():
        if f.startswith("-l"):
            libs.append(f[2:])
        elif f.startswith("-L"):
            lib_dirs.append(f[2:])
    LOG.v("manual_link:", flags)
    LOG.v("lib_dirs:", lib_dirs)
    LOG.v("libs:", libs)
    for lib in libs:
        for d in lib_dirs:
            libname = os.path.join(d, f"lib{lib}.so")
            if os.path.isfile(libname):
                LOG.v("link:", libname)
                ctypes.CDLL(libname, dlopen_flags)
                break

# Which environment variables mean "this process was started by an MPI
# launcher". Mirrored by detect_inside_mpi() in backends/comm/mpi/src/mpi_wrapper.cc,
# which must answer the same question in C++ before MPI_Init; both lists are
# pinned together by tests/distributed/test_mpi_launcher_env.py.
#
# Only OMPI_COMM_WORLD_SIZE used to be recognized, so MPICH, Intel MPI, MVAPICH
# and srun all fell through to a silent single-card run. 6.B15.
_MPI_LAUNCHER_VARS = (
    "OMPI_COMM_WORLD_SIZE",   # Open MPI (mpirun / orterun / prterun)
    "PMI_SIZE",               # MPICH, Intel MPI (mpiexec.hydra)
    "MV2_COMM_WORLD_SIZE",    # MVAPICH2
    "PMIX_RANK",              # PMIx-based launchers
)

# Slurm is different: srun is routinely used to start ordinary single-task jobs
# that have nothing to do with MPI, so require an actual multi-task allocation.
_MPI_LAUNCHER_SIZE_VARS = ("SLURM_NTASKS", "SLURM_NPROCS")


def inside_mpi():
    """Whether this process is one rank of an MPI job.

    ``JT_MPI`` overrides in either direction: ``0`` to stay single-process under
    a launcher, ``1`` to declare an MPI job started by a launcher we do not
    recognize.
    """
    forced = os.environ.get("JT_MPI")
    if forced:
        return forced != "0"
    if any(v in os.environ for v in _MPI_LAUNCHER_VARS):
        return True
    for var in _MPI_LAUNCHER_SIZE_VARS:
        value = os.environ.get(var, "")
        if value.strip().isdigit() and int(value) > 1:
            return True
    return False

def setup_mpi():
    global use_mpi
    global mpicc_path, has_mpi
    # Avoid probing/compiling/dlopening libmpi on single-process non-MPI runs
    # unless the caller explicitly requested JT_BUILD_USE_MPI=1.
    explicit_mpi = build_env("use_mpi", None, os.environ)
    use_mpi = build_flag("use_mpi", inside_mpi(), os.environ) if explicit_mpi is None else build_flag("use_mpi", True, os.environ)
    has_mpi = False
    if not use_mpi:
        return
    mpicc_path = env_or_try_find('mpicc_path', 'mpicc')
    if mpicc_path == "":
        # LOG.i("mpicc not found, distribution disabled.")
        use_mpi = False
    else:
        use_mpi = True
        has_mpi = True
    if not use_mpi:
        return

    global mpi_compile_flags, mpi_link_flags, mpi_flags
    mpi_compile_flags = jit_utils.probe.cached(
        "mpi_compile_flags:" + mpicc_path, [mpicc_path],
        lambda: run_cmd(mpicc_path+" --showme:compile"))
    mpi_link_flags = jit_utils.probe.cached(
        "mpi_link_flags:" + mpicc_path, [mpicc_path],
        lambda: run_cmd(mpicc_path+" --showme:link"))
    mpi_flags = mpi_compile_flags + " " + mpi_link_flags
    LOG.v("mpi_flags: "+mpi_flags)

    # find all source files
    mpi_src_dir = os.path.join(backend_root(jittor_path, "comm"), "mpi")
    mpi_src_files = []
    for r, _, f in os.walk(mpi_src_dir):
        for fname in f:
            mpi_src_files.append(os.path.join(r, fname))

    # mpi compile flags add for nccl
    mpi_compile_flags += f" -I\"{os.path.join(mpi_src_dir, 'inc')}\" "
    mpi_compile_flags = mpi_compile_flags.replace("-pthread", "")

    mpi_version = get_version(mpicc_path)
    if mpi_version.startswith("(1.") or mpi_version.startswith("(2."):
        # mpi version 1.x need to link like this
        manual_link(mpi_flags)
    # On Ascend, the CANN libraries are dlopened RTLD_GLOBAL before this module.
    # Loading the MPI ops RTLD_GLOBAL too lets the linker interpose libmpi's
    # internal symbols (opal_*/orte_*/pmix_*) with same-named CANN symbols,
    # producing a wild jump (SIGBUS) inside MPI_Init. RTLD_DEEPBIND makes the
    # module prefer its own (libmpi) symbols first, avoiding the collision.
    # On Ascend, MPI must be brought up (mpi4py) BEFORE the CANN libs load to
    # avoid an ABI/symbol clash; see jittor/__init__.py. With MPI already
    # initialized, the normal RTLD_GLOBAL load of our ops module is safe.
    mpi_dlopen_flags = os.RTLD_GLOBAL | os.RTLD_NOW
    mpi = compile_custom_ops(mpi_src_files,
        extra_flags=f" {mpi_flags} ", return_module=True,
        dlopen_flags=mpi_dlopen_flags, gen_name_="jittor_mpi_core")
    mpi_ops = mpi.ops
    register_library("mpi", mpi)
    LOG.vv("Get mpi: "+str(mpi.__dict__.keys()))
    LOG.vv("Get mpi_ops: "+str(mpi_ops.__dict__.keys()))
    def wrapper(func):
        def inner(self, *args, **kw):
            return func(self, *args, **kw)
        inner.__doc__ = func.__doc__
        return inner
    for k in mpi_ops.__dict__:
        if not k.startswith("mpi_"):
            continue
        if k == "mpi_test":
            continue
        setattr(core.Var, k, wrapper(mpi_ops.__dict__[k]))

in_mpi = inside_mpi()
# Importing Jittor must not probe/import Torch as a side effect. Keep the old
# loader workaround as an explicit opt-in for applications that need it.
FIX_TORCH_ERROR = os.environ.get("FIX_TORCH_ERROR", "0") == "1"
if FIX_TORCH_ERROR:
    from jittor_utils import dirty_fix_pytorch_runtime_error
    dirty_fix_pytorch_runtime_error()


# Env/file-based distributed mode (MPI-free) for Ascend. The launcher sets
# JT_HCCL_* and spawns one plain process per rank. We use this because the
# available OpenMPI build crashes coexisting with CANN in one process. In this
# mode we must NOT load jittor's MPI op module / libmpi at all -- so disable
# the MPI setup before it runs. The normal (MPI) N-card path is untouched when
# JT_HCCL_WORLD_SIZE is not set.
_jt_hccl_ws = os.environ.get("JT_HCCL_WORLD_SIZE")
_jt_hccl_no_mpi = _jt_hccl_ws is not None
# Same MPI-free env/file rendezvous for NVIDIA/NCCL (JT_NCCL_*), so DDP works
# without mpirun on BOTH backends (torchrun-style, one plain process per rank).
_jt_nccl_ws = os.environ.get("JT_NCCL_WORLD_SIZE")
_jt_nccl_no_mpi = _jt_nccl_ws is not None
if _jt_hccl_no_mpi or _jt_nccl_no_mpi:
    # The canonical name, not the deprecated unprefixed one: writing `use_mpi`
    # here would make every HCCL/NCCL rank report a deprecated variable that the
    # framework, not the user, had set.
    os.environ["JT_BUILD_USE_MPI"] = "0"   # make setup_mpi() a no-op (no libmpi load)

setup_mpi()


def _resolve_distributed_state():
    """The one place (rank, world_size, in_mpi) is decided. 6.B15.

    There is exactly one authority per bootstrap path, and Python reads it
    rather than deriving its own answer:

    * MPI: the C++ globals, filled by MPI_Comm_rank/MPI_Comm_size in
      mpi_wrapper.cc and read back through mpi.world_rank()/world_size().
    * MPI-free env/file rendezvous (JT_HCCL_* / JT_NCCL_*): the launcher's
      environment, which nccl_wrapper.cc / hccl_wrapper.cc read into the very
      same C++ globals, so the two sides cannot disagree.

    Keeping the three branches in one function is the point: the previous shape
    had them as three separate assignments to module globals, and any branch
    that forgot one left C++ believing rank 0 while Python believed rank 2.
    """
    if _jt_hccl_no_mpi:
        # in_mpi True so the optimizer takes the distributed path.
        return True, int(os.environ.get("JT_HCCL_RANK", "0")), int(_jt_hccl_ws)
    if _jt_nccl_no_mpi:
        return True, int(os.environ.get("JT_NCCL_RANK", "0")), int(_jt_nccl_ws)
    if in_mpi:
        mpi = get_library("mpi")
        return True, mpi.world_rank(), mpi.world_size()
    return False, 0, 1


in_mpi, rank, world_size = _resolve_distributed_state()


_DISTRIBUTED_STATE_NAMES = ("in_mpi", "rank", "world_size")


def distributed_state_getattr(name):
    """Module ``__getattr__`` serving the distributed identity from its owner.

    Bound as ``__getattr__`` in both ``jittor/__init__.py`` and
    ``jittor/_runtime/core_api.py``, so ``jt.rank`` and ``core_api.in_mpi`` are
    read channels rather than copies taken at import time. They used to be
    copies -- ``jt.rank`` from the import list, ``core_api.in_mpi`` via
    ``from jittor import *`` -- and anything that later corrected
    ``compile_extern.rank`` (the torch NCCL installer does exactly that) left
    them stale with no error. ``Module.mpi_param_broadcast()`` read the stale
    one and silently did nothing, so every rank kept its own random init. 6.B15.

    Assigning any of these names on either module would put an entry in that
    module's ``__dict__``, which shadows ``__getattr__`` permanently and brings
    the snapshot straight back. Write to ``compile_extern`` instead.
    """
    if name in _DISTRIBUTED_STATE_NAMES:
        return globals()[name]
    raise AttributeError(name)


def runtime_state_getattr(name):
    if name in ROOT_LIBRARY_NAMES:
        return library_attribute(name)
    return distributed_state_getattr(name)


def distributed_requested():
    """Why this process believes it is one rank of a multi-rank job, or None.

    Only the launcher knows this, and it tells us through the environment
    before any collective backend is brought up. That ordering is the whole
    point: once distributed has been *requested*, a backend that then fails to
    initialize must be a hard error. Falling back to single card turns one
    N-card job into N independent single-card jobs which look like they are
    training correctly and are completely wrong. 6.B04.

    Returns None when nothing asked for distributed, so a plain single-process
    run stays silent exactly as before.
    """
    for var in ("JT_HCCL_WORLD_SIZE", "JT_NCCL_WORLD_SIZE"):
        value = os.environ.get(var)
        if value and value.strip().isdigit() and int(value) > 1:
            return "{}={}".format(var, value)
    if in_mpi and world_size > 1:
        return "MPI world_size={}".format(world_size)
    return None


def check_rank_agrees_with_cxx():
    """C++ and Python must report the same rank/world_size. 6.B15.

    The C++ side is what the collective operators actually use (mpi_world_rank
    and friends); the Python side is what user code and the optimizer read. A
    process where C++ thinks it is rank 0 and Python thinks it is rank 2 does
    not crash -- it exchanges tensors with the wrong peers and trains something
    meaningless. Cheap to check once at import, so check it.

    Only checkable where both sides exist, i.e. the MPI path. On the env/file
    rendezvous the C++ globals are filled from the same launcher variables this
    module reads, inside nccl_wrapper.cc / hccl_wrapper.cc.
    """
    mpi = get_library("mpi")
    if mpi is None or _jt_hccl_no_mpi or _jt_nccl_no_mpi:
        return
    # First: did both sides recognize the launcher? This is where the two
    # detection lists (inside_mpi() here, detect_inside_mpi() in
    # mpi_wrapper.cc) would show up as having drifted apart.
    cxx_enabled = bool(mpi.get_state())
    if cxx_enabled != bool(in_mpi):
        raise RuntimeError(
            "distributed state is inconsistent: the C++ MPI layer is {} while "
            "Python believes in_mpi={}. The launcher-detection lists in "
            "compile_extern.inside_mpi() and detect_inside_mpi() in "
            "backends/comm/mpi/src/mpi_wrapper.cc have drifted apart.".format(
                "enabled" if cxx_enabled else "disabled", in_mpi))
    if not in_mpi:
        return
    cxx = (mpi.world_rank(), mpi.world_size())
    py = (rank, world_size)
    if cxx != py:
        raise RuntimeError(
            "distributed state is inconsistent: C++ reports rank/world_size {} "
            "while Python reports {}. The collectives would use the C++ values "
            "and user code the Python ones.".format(cxx, py))


def check_distributed_backend_ready():
    """Fail loudly if distributed was requested but no collective backend came up.

    Every silent-degradation path funnels here: setup_nccl()'s several early
    returns (no CUDA, no nccl install, no rendezvous), a failed setup_hccl(),
    an MPI module that did not load. Any one of them leaves the process
    reporting world_size>1 with nothing to communicate through.
    """
    check_rank_agrees_with_cxx()
    reason = distributed_requested()
    if reason is None:
        return
    backends = [name for name in ("hccl", "nccl", "mpi")
                if get_library_ops(name) is not None]
    if backends:
        LOG.v("distributed requested ({}), collective backends: {}".format(
            reason, ", ".join(backends)))
        return
    raise RuntimeError(
        "distributed was requested ({}) but no collective backend could be "
        "initialized (hccl/nccl/mpi ops are all unavailable). Every rank would "
        "run as an independent single-card job and silently produce wrong "
        "results, so this is a hard error. Check that the backend's runtime is "
        "installed and visible to this process.".format(reason))

# Enable the device collective backend used for multi-card data parallel.
# HCCL on Ascend, NCCL on CUDA, and the NCCL-compatible RCCL ABI on ROCm.
#
# TODO(multi-card refactor): there are now two HCCL bootstrap paths --
#   (1) MPI: setup_hccl(no_mpi=False) + MPI_Bcast rendezvous (the original
#       N-card path; requires a working, CANN-compatible MPI).
#   (2) MPI-free: setup_hccl(no_mpi=True) + JT_HCCL_* env/file rendezvous
#       (added for Ascend where the available OpenMPI crashes with CANN).
# Long term these should be unified behind a single launcher + a pluggable
# rendezvous (env/file, TCPStore, or HCCL rank-table via HcclCommInitClusterInfo
# -- the device IPs are available via `hccn_tool -i N -ip -g`). For now they are
# kept as distinct, separately-compiled modules so neither can regress the
# other. The MPI path's behavior is unchanged when JT_HCCL_WORLD_SIZE is unset.
from . import compiler
_want_hccl = (getattr(compiler, "has_acl", 0) and
              (_jt_hccl_no_mpi or (in_mpi and has_mpi)))
if _want_hccl:
    try:
        setup_hccl(no_mpi=_jt_hccl_no_mpi)
        # Initialize the communicator now, after import is otherwise complete.
        # (Doing this in a static ctor at dlopen time hung.)
        LOG.i("setup_hccl: initializing HCCL communicator...")
        # Outside the build lock, for the same reason as nccl_init above: this
        # waits for the other ranks, and they need the lock to get here.
        with lock.unlock_scope():
            get_library("hccl").hccl_init()
        LOG.i("setup_hccl: HCCL communicator ready")
    except Exception as e:
        if distributed_requested():
            # Distributed was explicitly requested by a launcher. Continuing
            # here would leave every rank running as an independent single-card
            # job -- they train, they print sensible losses, and nothing is ever
            # exchanged between them. 6.B04.
            raise RuntimeError(
                "HCCL setup failed, but distributed was requested ({}). "
                "Refusing to silently fall back to single card.".format(
                    distributed_requested())) from e
        LOG.w("HCCL setup failed, multi-card on Ascend disabled, msg:", e)

# A launcher is an explicit distributed bootstrap request. Preserve the
# import-time fail-closed contract for that case; ordinary single-process
# imports leave NCCL for setup_nccl() at distributed initialization.
if distributed_requested():
    setup_nccl()

setup_cuda_extern()

# install backend extern library
for mod in compiler.backend_modules:
    if mod.install_extern(compiler.make_backend_context(
            publish_library=register_library,
            mpi_compile_flags=globals().get("mpi_compile_flags", ""))):
        break

# Last gate: distributed was requested -> a collective backend must exist.
check_distributed_backend_ready()


def _load_cuda_library(name):
    if setup_fake_cuda_lib:
        _setup_fake_cuda_lib(name)
        return
    if not has_cuda or not (is_cuda or has_corex):
        return
    link_flags = library_resource("cuda_extern", "link_flags")
    if link_flags is None:
        setup_cuda_extern()
        if get_library(name) is not None:
            return
        link_flags = library_resource("cuda_extern", "link_flags") or ""
    setup_cuda_lib(name, extra_flags=link_flags)


def _discover_wheel_cusolver():
    """Locate optional NVIDIA cusolver wheel headers and shared library."""
    import importlib.util
    for mod_name in ("nvidia.cusolver", "nvidia.cu13"):
        try:
            spec = importlib.util.find_spec(mod_name)
        except (ImportError, ValueError, ModuleNotFoundError):
            spec = None
        locs = getattr(spec, "submodule_search_locations", None) if spec is not None else None
        if not locs:
            continue
        for base in locs:
            inc_dir = os.path.join(base, "include")
            lib_dir = os.path.join(base, "lib")
            if not os.path.isfile(os.path.join(inc_dir, "cusolverDn.h")):
                continue
            for soname in ("libcusolver.so.12", "libcusolver.so.11", "libcusolver.so"):
                cand = os.path.join(lib_dir, soname)
                if os.path.isfile(cand):
                    return inc_dir, cand
    return None, None


def setup_cusolver():
    """The dense cuSOLVER ops behind CUDA ``linalg.solve``/``inv``/``qr``/``cholesky_ex``/``svd``.

    Loaded on first use, not with the libraries ``setup_cuda_extern`` loads:
    only linear algebra needs it. Declined, not failed, where cuSOLVER is not
    installed (or on Corex). When running on an NVIDIA wheel stack, uses the
    optional ``nvidia-cusolver-cu12`` / ``nvidia-cusolver`` wheel if present.
    """
    if not has_cuda or not is_cuda or has_corex:
        return
    if cuda_wheel_stack:
        extra_inc, cusolver_so = _discover_wheel_cusolver()
        if not extra_inc or not cusolver_so:
            LOG.v("cuSOLVER is not installed in the CUDA wheel stack; linalg keeps its fallback path")
            return
        for dep in ("cudart", "nvJitLink", "cublasLt", "cublas", "cusparse"):
            try:
                preload_cuda_library(dep, required=False)
            except (RuntimeError, OSError):
                pass
        ctypes.CDLL(cusolver_so, dlopen_flags)
        link_flags = library_resource("cuda_extern", "link_flags")
        if link_flags is None:
            setup_cuda_extern()
            if get_library("cusolver") is not None:
                return
            link_flags = library_resource("cuda_extern", "link_flags") or ""
        cuda_root = backend_root(jittor_path, "cuda")
        jt_cuda_include = os.path.join(cuda_root, "include")
        jt_culib_include = os.path.join(cuda_root, "libraries", "cusolver", "include")
        culib_src_files = _cuda_library_sources("cusolver")
        if not culib_src_files:
            return
        cs_link = cuda_library_link_flags("cusolver", cusolver_so)
        culib = compile_custom_ops(
            culib_src_files,
            return_module=True,
            backend="accelerator",
            extra_flags=(
                f' -I"{jt_cuda_include}" -I"{jt_culib_include}" -I"{extra_inc}" '
                f'{cuda_sdk_flags} {cs_link} {link_flags} '
            ),
        )
        register_library("cusolver", culib)
        LOG.vv("Get cusolver_ops: " + str(dir(culib.ops)))
        return
    _load_cuda_library("cusolver")


for _library_name in ("cublas", "cudnn", "curand", "cufft", "cusparse"):
    register_library_loader(
        _library_name, lambda name=_library_name: _load_cuda_library(name))
register_library_loader("cusolver", lambda: setup_cusolver())
register_library_loader("cub", lambda: setup_cub() if has_cuda and (is_cuda or has_corex) else None)
register_library_loader("cutt", lambda: setup_cutt())
register_library_loader("mkl", lambda: setup_mkl(), enabled=_mkl_library_enabled)
register_library_loader("blas", lambda: setup_blas(), enabled=_blas_library_enabled)
register_library_loader("mpi", lambda: setup_mpi())
register_library_loader("nccl", lambda: setup_nccl())
register_library_loader(
    "hccl", lambda: setup_hccl(no_mpi=_jt_hccl_no_mpi) if _want_hccl else None)
del _library_name
protect_library_attributes(sys.modules[__name__])
