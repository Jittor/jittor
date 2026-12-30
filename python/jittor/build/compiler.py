# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# Maintainers: Dun Liang <randonlang@gmail.com>.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
import subprocess as sp
import json
import os
import re
import shlex
import sys
import glob
import inspect
import datetime
import threading
import platform
import ctypes
from ctypes import cdll
from ctypes.util import find_library

import jittor_utils as jit_utils
from jittor_utils import (
    LOG,
    run_cmd,
    find_exe,
    try_find_exe,
    # There used to be a byte-identical copy of this in this module, shadowing
    # the one here; fixing one meant missing the other.
    env_or_try_find,
    cc_path,
    cc_type,
    cache_path,
)
from jittor_utils import env_config
from jittor_utils.env_config import build_env, build_flag
from jittor_utils.compiler_flags import remove_flags, shsplit
from . import pyjt_compiler
from .._runtime.flag_policy import flag_category
from jittor_utils import lock
from jittor_utils import install_cuda
__version__ = jit_utils.get_jittor_version()
import hashlib
from functools import partial
from jittor_utils import backend_discovery as _backend_discovery
from jittor_utils import build_config as _build_config_api
from jittor_utils import backend_resources as _backend_resources_api
from jittor_utils.backend_resources import backend_root, core_root
from jittor_utils.build_config import BuildConfig, BuildContext, BuildSource, ModuleBuildServices


def _module_build_services(config):
    return ModuleBuildServices(
        pyjt_compiler.compile_single, fix_cl_flags, config.cc_path,
        jit_utils.cache_path, config.jittor_path,
    )


def make_backend_context(config=None, *, publish_library=None, mpi_compile_flags=""):
    config = build_config if config is None else config
    return BuildContext(
        config=config,
        compile_module=partial(jit_utils.compile_module, services=_module_build_services(config)),
        compile=compile, compile_custom_ops=compile_custom_ops,
        publish_library=publish_library, make_cache_dir=make_cache_dir,
        load_library=ctypes.CDLL, mpi_compile_flags=mpi_compile_flags, so=so,
        native_core=globals().get("core"),
    )


def _has_explicit_cuda_arch_flag(flags):
    """True when ``flags`` already carries an explicit nvcc architecture option.

    Uses shell-consistent tokenization (``shlex.split`` with whitespace/quote
    fallback) so quoted (``"-arch=sm_80"``) and tab/newline-separated flags are
    recognized while host flags like ``-march=native`` are never mistaken for
    nvcc's ``-arch=...``.
    """
    try:
        tokens = shlex.split(flags)
    except ValueError:
        tokens = [tok.strip("\"'") for tok in flags.split()]
    for token in tokens:
        if (token in ("-arch", "--gpu-architecture", "-gencode", "--generate-code")
                or token.startswith(("-arch=", "--gpu-architecture=",
                                     "-gencode=", "--generate-code="))):
            return True
    return False


def _nvcc_max_arch(driver):
    """Highest virtual architecture supported by ``driver``, or None if unknown."""
    supported_archs = query_nvcc_archs(driver)
    if supported_archs:
        return max(supported_archs)
    try:
        ver = list(jit_utils.get_int_version(driver))
    except Exception:
        return None
    if not ver:
        return None
    # nvcc too old for --list-gpu-arch (before CUDA 11.1), so the ceiling
    # has to come from its version. This table only has to stay correct
    # for toolkits that cannot answer for themselves, which is why it is
    # no longer the source of the answer for the ones that can.
    if ver < [11,]:
        return 75
    if ver < [11, 1]:
        return 80
    return 86


def _backend_cuda_arch_flags(driver, detected_archs):
    """Build ``--generate-code=...`` flags for precompiled CUDA backend sources."""
    if not driver or not detected_archs:
        return ""
    raw_archs = [int(a) for a in detected_archs]
    max_arch = _nvcc_max_arch(driver)
    if max_arch is None:
        return ""
    needs_ptx = any(a > max_arch for a in raw_archs)
    selected = select_cuda_archs(raw_archs, max_arch)
    return cuda_arch_flags(
        selected, include_ptx=(not fast_dev_enabled()) or needs_ptx)


def compile_backend_sources(config, common_flags, cuda_archs=None):
    objects, commands = [], []
    directory = os.path.join(config.cache_path, "obj_files", "backends")
    os.makedirs(directory, exist_ok=True)
    target_cuda_archs = _detected_cuda_archs if cuda_archs is None else cuda_archs
    arch_flags_by_driver = {}
    for source in config.backend_sources:
        path = os.path.abspath(source.path)
        identity = json.dumps((path, source.language, source.flags, source.compiler),
                              separators=(",", ":"))
        tag = hashlib.sha256(identity.encode("utf8")).hexdigest()[:12]
        output = os.path.join(directory, os.path.basename(path) + "." + tag + ".o")
        flags = remove_flags(common_flags + " " + source.flags,
                             ['-l', '-L', '-Wl,', '.lib', '-shared'])
        driver = source.compiler or config.cc_path
        if source.language in ("cuda", "hip"):
            driver = source.compiler or config.kernel_compiler or config.nvcc_path
            if not driver:
                raise RuntimeError("backend source requires a compiler: " + path)
            if source.language == "cuda":
                # The user's JT_BUILD_NVCC_FLAGS, as the core's .cu files get
                # them (nvcc_flags below).
                flags += " " + build_env("nvcc_flags", "")
                if not _has_explicit_cuda_arch_flag(flags):
                    if driver not in arch_flags_by_driver:
                        arch_flags_by_driver[driver] = _backend_cuda_arch_flags(
                            driver, target_cuda_archs)
                    arch_flags = arch_flags_by_driver[driver]
                    if arch_flags:
                        flags += " " + arch_flags
            if config.convert_nvcc_flags is not None:
                flags = config.convert_nvcc_flags(flags)
        if "nan_checker" in path:
            # A NaN check compiled under a promise that NaN does not occur
            # cannot work. `--use_fast_math` is still on every CUDA compile
            # line by default (see `nvcc_flags` below), so this exemption is
            # live for `nan_checker.cu`. `-Ofast` is no longer added to kernel
            # flags -- kernels build at `-O3` -- and is stripped
            # here only because a user-supplied `cc_flags`/`nvcc_flags` can
            # still carry it in.
            flags = remove_flags(flags, ["--use_fast_math", "-Ofast"]) + " -O2 "
        elif "tier0_cuda" in path or "fast_ops" in path:
            # Precompiled Tier-0 and eager fast CUDA kernels keep strict IEEE
            # div/sqrt accuracy without --use_fast_math.
            flags = remove_flags(flags, ["--use_fast_math", "-Ofast"]) + " --prec-div=true --prec-sqrt=true "
            if "tier0_cuda" in path:
                flags += " --fmad=false "
        prefix = ""
        if source.language not in ("cuda", "hip"):
            prefix, map_flags_str = ccache_compile_prefix(driver, config.jittor_path)
            if map_flags_str:
                flags += " " + map_flags_str
        command = '%s"%s" "%s" %s -c -o "%s"' % (prefix, driver, path, flags, output)
        commands.append(fix_cl_flags(command))
        objects.append(output)
    if commands:
        jit_utils.run_cmds(commands, config.cache_path, config.jittor_path,
                           "Compiling " + config.backend + " backend")
    return objects

def find_jittor_path():
    return os.path.dirname(os.path.dirname(__file__))

def make_cache_dir(cache_path):
    """Create a cache directory, tolerating a process that got there first.

    This was ``if not isdir: mkdir``, which two ranks sharing one JITTOR_HOME
    both pass -- the loser then died with ``FileExistsError``. Sharing the cache
    root across ranks is the normal case for a multi-process launch (Jittor's
    own dynamic NCCL bootstrap creates ``.cache/jittor/nccl`` from every rank),
    so the loser-kills-the-worker race was the ordinary path, not an edge one.
    ``makedirs(exist_ok=True)`` also creates a missing parent, which the bare
    ``mkdir`` did not.
    """
    if not os.path.isdir(cache_path):
        LOG.i(f"Create cache dir: {cache_path}")
        os.makedirs(cache_path, exist_ok=True)

def moveback_flags(flags, rm_flags):
    flags = shsplit(flags)
    output = []
    output2 = []
    for s in flags:
        ss = s.replace("\"", "")
        for rm in rm_flags:
            if ss.startswith(rm) or ss.endswith(rm):
                output2.append(s)
                break
        else:
            output.append(s)
    return " ".join(output+output2)

def map_flags(flags, func):
    flags = shsplit(flags)
    output = []
    for s in flags:
        output.append(func(s))
    return " ".join(output)

from .codegen import (
    gen_jit_tests,
    strip_cxx_comments,
    gen_jit_flags,
    parse_var_members,
    gen_jit_op_maker,
)
from jittor_utils.cxx_source import _VAR_MEMBER_DECL, _VAR_MEMBER_LOOSE

from .compilation import (
    _source_path,
    compile,
    compile_custom_op,
    compile_custom_ops,
    _import_custom_op_lib,
    product_build_stamp_path,
    _stat_signature,
    _is_within,
    _include_tree_signature,
    _custom_op_include_dirs,
    custom_op_build_ingredients,
    product_build_is_current,
    _write_product_build_stamp,
    compile_if_stale,
)


def get_full_path_of_executable(name):
    full_path = os.path.abspath(name)
    while os.path.islink(full_path):
        full_path = os.path.realpath(full_path)
    if os.path.isfile(full_path) and os.access(full_path, os.X_OK):
        return full_path
    return get_full_path_of_executable(find_exe(name))

cuda_wheel_stack = None
cuda_include_dirs = []
cuda_lib_dirs = []
cuda_runtime_lib = ""
_loaded_cuda_libraries = {}


def _cuda_library_sort_key(path):
    name = os.path.basename(path)
    return (name.count("."), len(name), name)


def find_cuda_library(name, component=None):
    """Find a CUDA library, including wheel-only versioned SONAME files."""

    if cuda_wheel_stack:
        path = cuda_wheel_stack.find_library(name, component)
        if path:
            return path
    matches = _cuda_library_candidates(name)
    return matches[0] if matches else None


def _cuda_library_candidates(name):
    dirs = cuda_lib_dirs or [globals().get("cuda_lib", ""), globals().get("cuda_bin", "")]
    if os.name == "nt":
        patterns = (name + "64*.dll", name + "*.dll")
    elif platform.system() == "Darwin":
        patterns = ("lib" + name + ".dylib", "lib" + name + ".*.dylib")
    else:
        patterns = ("lib" + name + ".so", "lib" + name + ".so.*")
    matches = []
    for directory in dirs:
        if not directory:
            continue
        for pattern in patterns:
            matches.extend(glob.glob(os.path.join(directory, pattern)))
    matches = [os.path.abspath(path) for path in matches if os.path.isfile(path)]
    return sorted(matches, key=_cuda_library_sort_key)


def _find_external_nvrtc(cuda_major):
    """Only NVRTC has a Toolkit fallback with a known Linux ABI mapping."""
    if platform.system() != "Linux" or install_cuda.cuda_wheel._truthy(
            os.environ.get("JITTOR_CUDA_WHEEL_STRICT")):
        return None
    # Match the runtime wheel, even when a different nvcc compiled the code.
    # Load the checked target so an unversioned alias cannot bypass the check.
    pattern = re.compile(r"libnvrtc\.so\.%d(?:\.[0-9]+)*" % cuda_major)
    for path in _cuda_library_candidates("nvrtc"):
        target = os.path.realpath(path)
        if pattern.fullmatch(os.path.basename(target)):
            return target
    return None


def cuda_library_link_flags(name, path=None):
    path = path or find_cuda_library(name)
    if not path:
        raise RuntimeError("CUDA library lib%s was not found" % name)
    directory = os.path.dirname(path)
    if os.name == "nt":
        return '-L"%s" -l%s' % (directory, name)
    return '-L"%s" -l:%s' % (directory, os.path.basename(path))


def preload_cuda_library(name, required=False):
    """Load a CUDA library and its wheel dependencies into the global scope."""

    if cuda_wheel_stack:
        paths = cuda_wheel_stack.preload_paths(name)
        if not paths and name == "nvrtc":
            path = _find_external_nvrtc(cuda_wheel_stack.cuda_major)
            paths = [path] if path else []
    else:
        path = find_cuda_library(name)
        paths = [path] if path else []
    if required and not paths:
        raise RuntimeError("CUDA library lib%s was not found" % name)
    for path in paths:
        if path not in _loaded_cuda_libraries:
            _loaded_cuda_libraries[path] = ctypes.CDLL(path, dlopen_flags)
    return _loaded_cuda_libraries.get(paths[-1]) if paths else None

def cuda_toolkit_include_dirs(cuda_home, machine=None):
    """Where the toolkit that owns ``nvcc`` keeps its headers.

    A system toolkit has them in ``<home>/include`` (a symlink into
    ``targets/``). A conda toolkit has only ``targets/<target>/include``,
    which is what nvcc itself adds through ``nvcc.profile``
    (``TOP = bin/../targets/<target>``). Host compilation must follow the
    same rule, or ``cuda_runtime.h`` fails on ``crt/host_config.h``.
    """
    machine = machine or platform.machine()
    targets = ["x86_64-linux"]
    if machine in ("aarch64", "arm64"):
        targets = ["sbsa-linux", "aarch64-linux"]
    return [os.path.join(cuda_home, "include")] + [
        os.path.join(cuda_home, "targets", target, "include")
        for target in targets
    ]

def check_cuda():
    if not nvcc_path:
        return
    global cc_flags, has_cuda, is_cuda, core_link_flags, cuda_dir, cuda_lib, cuda_include, cuda_home, cuda_bin
    global cuda_include_dirs, cuda_lib_dirs, cuda_runtime_lib
    global cuda_sdk_flags, cuda_link_flags
    cuda_dir = os.path.dirname(get_full_path_of_executable(nvcc_path))
    cuda_bin = cuda_dir
    cuda_home = os.path.abspath(os.path.join(cuda_dir, ".."))
    # try default nvidia-cuda-toolkit in Ubuntu 20.04
    # assert cuda_dir.endswith("bin") and "cuda" in cuda_dir.lower(), f"Wrong cuda_dir: {cuda_dir}"
    cuda_include = os.path.abspath(os.path.join(cuda_dir, "..", "include"))
    cuda_lib = os.path.abspath(os.path.join(cuda_dir, "..", "lib64"))
    # Conda-style CUDA environments use ``lib`` instead of the system
    # toolkit's ``lib64``. Keep the conventional path first, but accept the
    # layout used by uv/conda-managed toolchains as well.
    if not os.path.isdir(cuda_lib):
        conda_cuda_lib = os.path.abspath(os.path.join(cuda_dir, "..", "lib"))
        if os.path.isdir(conda_cuda_lib):
            cuda_lib = conda_cuda_lib
    if nvcc_path == "/usr/bin/nvcc":
        # this nvcc is install by package manager
        cuda_lib = "/usr/lib/x86_64-linux-gnu"
    cuda_include_dirs = cuda_toolkit_include_dirs(cuda_home)
    cuda_lib_dirs = [cuda_lib, cuda_bin]
    if cuda_wheel_stack:
        cuda_include_dirs = cuda_wheel_stack.include_dirs() + cuda_include_dirs
        cuda_lib_dirs = cuda_wheel_stack.lib_dirs() + cuda_lib_dirs
    cuda_include_dirs = list(dict.fromkeys(
        path for path in cuda_include_dirs if os.path.isdir(path)
    ))
    cuda_lib_dirs = list(dict.fromkeys(
        path for path in cuda_lib_dirs if os.path.isdir(path)
    ))
    cuda_include2 = os.path.join(backend_root(jittor_path, "cuda"), "include")
    cc_flags += " -DHAS_ACCELERATOR -DHAS_CUDA -DIS_CUDA "
    # Put every CUDA runtime call this tree makes on `cudaStreamPerThread`
    # rather than the legacy default stream. The reason is graph capture: the
    # legacy stream cannot be captured, and capturing a repeated step is what
    # collapses its per-launch host cost (7.9 us an operator, against 2.6 us
    # for the launch itself). The host side needs the macro; the device side
    # needs nvcc's `--default-stream per-thread`, added in convert_nvcc_flags
    # below, which is what maps a bare `<<<>>>` onto the same stream.
    # See `compute_stream` in backends/cuda/runtime/driver.cc for why the two
    # halves must not disagree.
    cc_flags += " -D__CUDA_API_PER_THREAD_DEFAULT_STREAM=1 "
    cuda_sdk_flags = "".join(f' -I"{path}"' for path in cuda_include_dirs)
    cuda_sdk_flags += f" -I\"{cuda_include2}\" "
    if os.name == 'nt':
        cuda_lib = os.path.abspath(os.path.join(cuda_dir, "..", "lib", "x64"))
        # cc_flags += f" \"{cuda_lib}\\cudart.lib\" "
        cuda_link_flags = f" -lcudart -L\"{cuda_lib}\" -L\"{cuda_bin}\" "
    else:
        cuda_runtime_lib = find_cuda_library("cudart")
        if not cuda_runtime_lib:
            raise RuntimeError(
                "CUDA compiler was found, but libcudart was not found in %s"
                % cuda_lib_dirs
            )
        cuda_link_flags = " " + cuda_library_link_flags("cudart", cuda_runtime_lib) + " "
    is_cuda = has_cuda = 1

def _write_jit_utils_cache_key(files, output):
    """Write ``<output>.key`` from a child process.

    ``cache_compile`` records the key as a side effect of building, so the only
    way to get one is to run a build. Running it here would replace a library
    this process already has mapped; running it in a child leaves this process
    with a single, settled file to import.
    """
    cmd = compile(cc_path, cc_flags+f" {opt_flags} ", files, output, True, return_cmd=True)
    # Import from the directory that actually holds the freshly built library,
    # which is not necessarily this module's ``cache_path`` once a CUDA suffix
    # has been appended to it.
    script = (
        "import sys\n"
        "sys.path.insert(0, {module_dir!r})\n"
        "import jit_utils_core\n"
        "jit_utils_core.cache_compile({cmd!r}, {cache!r}, {jittor!r})\n"
    ).format(module_dir=os.path.dirname(os.path.abspath(output)),
             cache=cache_path, cmd=cmd, jittor=jittor_path)
    try:
        # The child calls cache_compile(), which takes the same build lock this
        # process holds for the whole import. Holding it across sp.run() makes
        # the child wait for the parent that is waiting for the child. Release
        # the lock while the child builds; the sources are settled here.
        with lock.unlock_scope():
            result = sp.run([sys.executable, "-c", script],
                            stdout=sp.PIPE, stderr=sp.STDOUT)
    except OSError as error:
        LOG.v("cache key child could not start: %s" % error)
        return
    if result.returncode != 0:
        LOG.v("cache key child failed: " + result.stdout.decode("utf8", "replace"))


#: Exit code used when jit_utils was rebuilt and the process must be restarted.
#: Distinct from 1 so a caller can tell "rerun me" apart from a real failure.
JIT_UTILS_UPDATED_EXIT_CODE = 3


def check_cache_compile():
    files = [
        "src/utils/cache_compile.cc",
        "src/utils/log.cc",
        "src/utils/tracer.cc",
        "src/utils/jit_utils.cc",
        "src/utils/str_utils.cc",
    ]
    if os.name == 'nt':
        files = [ x.replace('/', '\\') for x in files ]
    global jit_utils_core_files
    jit_utils_core_files = files
    output = jit_utils.cache_path+'/jit_utils_core'+extension_suffix
    recompile = compile(cc_path, cc_flags+f" {opt_flags} ", files, output, True)
    if recompile and jit_utils.cc:
        # A non-zero code, because nothing the caller asked for was done. With
        # exit 0 a CI job or a training script that touched src/utils/*.cc
        # "succeeded" without running a single line of the user's program, and
        # the only trace was one line of log among hundreds.
        LOG.e("jit_utils was rebuilt and cannot be reloaded in this process. "
              "Nothing else has run: rerun the same command.")
        sys.exit(JIT_UTILS_UPDATED_EXIT_CODE)
    if not jit_utils.cc:
        # The cache key is written by cache_compile, which needs this very
        # library to be importable first. Doing that after importing it would
        # relink the file while this process has it mapped: the linker unlinks
        # the output before writing, so the inode this process holds no longer
        # matches the one on disk, and the loader later resolves jittor_core's
        # dependency to a *second* copy of the same library. Two copies mean two
        # sets of the flags and log-capture state defined in these files, which
        # is why log_capture_scope silently returned nothing after a cold build.
        # Generate the key in a short-lived child, then import the settled file.
        _write_jit_utils_cache_key(files, output)
        with jit_utils.import_scope(import_flags):
            jit_utils.try_import_jit_utils_core()
        if not jit_utils.cc:
            raise RuntimeError(
                f"jit_utils_core was built at {output} but could not be "
                f"imported. The build directory is on sys.path; a stale or "
                f"partially written file there is the usual cause -- remove "
                f"it and run again.")
        if not os.path.isfile(output + ".key"):
            # The child could not run; fall back to the original behaviour so a
            # missing key never blocks startup. The duplicate mapping above is
            # the cost, and the next run starts from a cached key.
            compile(cc_path, cc_flags+f" {opt_flags} ", files, output, True)

def query_cuda_archs():
    """Compute capabilities of the GPUs on this machine, or None if unknown.

    Runs a short child because the CUDA driver cannot be loaded and unloaded
    inside this process. Only bare integers are accepted from its output: the
    child inherits stdout and stderr from a full Jittor import, and *any* line
    it happens to log used to be spliced into the cache directory name -- one
    stray "Create lock file: ..." produced a cache directory named after that
    message, and a second process that did not log it built into a different
    one.

    The answer is cached against the driver version, so the usual import does
    not start a second interpreter at all. That child is also the one that has
    deadlocked: it was started while this process held the build lock, and
    anything it did that needed the lock waited for a holder that was waiting
    for it.
    """
    driver = ""
    try:
        with open("/proc/driver/nvidia/version") as f:
            driver = f.readline().strip()
    except OSError:
        pass
    return jit_utils.probe.cached(
        "cuda_archs", [], lambda: _read_cuda_archs(), extra=driver)


def _read_cuda_archs():
    query_script = os.path.join(os.path.dirname(__file__), "utils", "query_cuda_cc.py")
    try:
        child = sp.run(
            [sys.executable, "-I", "-S", os.path.abspath(query_script)],
            stdout=sp.PIPE, stderr=sp.PIPE,
            env=env_config.child_env(log_v=0, log_silent=1))
    except OSError as error:
        LOG.v(f"could not query cuda archs: {error}")
        return None
    if child.returncode != 0:
        LOG.v("could not query cuda archs: "
              + child.stderr.decode("utf8", "replace"))
        return None
    archs = set()
    for token in child.stdout.decode("utf8", "replace").split():
        if token.isdigit():
            archs.add(token)
        else:
            LOG.v(f"ignoring non-numeric output from query_cuda_cc: {token!r}")
    return sorted(archs)

def parse_nvcc_arch_list(text):
    """The integers in an ``nvcc --list-gpu-arch`` listing."""
    archs = set()
    for token in text.split():
        token = token.strip()
        if token.startswith("compute_") and token[len("compute_"):].isdigit():
            archs.add(int(token[len("compute_"):]))
    return sorted(archs)


def _read_nvcc_archs(nvcc):
    try:
        child = sp.run([nvcc, "--list-gpu-arch"], stdout=sp.PIPE, stderr=sp.PIPE)
    except OSError as error:
        LOG.v(f"could not list nvcc gpu archs: {error}")
        return []
    if child.returncode != 0:
        # --list-gpu-arch arrived in CUDA 11.1. Older toolkits fall back to
        # the version table in the caller.
        LOG.v("could not list nvcc gpu archs: "
              + child.stderr.decode("utf8", "replace"))
        return []
    return parse_nvcc_arch_list(child.stdout.decode("utf8", "replace"))


def query_nvcc_archs(nvcc):
    """Virtual architectures this nvcc can generate code for, newest last.

    This used to be a literal: ``max_arch = 90``, with a version ladder below
    it for older toolkits. A literal ceiling ages into a wrong answer -- every
    CUDA release after the one it was written for reads as 90 -- and the
    consequence is not a missing optimisation but a build that cannot run.
    Empty if this nvcc is too old to be asked (before CUDA 11.1).
    """
    return jit_utils.probe.cached("nvcc_archs:" + nvcc, [nvcc],
                                  lambda: _read_nvcc_archs(nvcc))


def select_cuda_archs(requested, max_arch, min_arch=30):
    """The architectures to actually compile for, sorted and deduplicated.

    Anything below ``min_arch`` is dropped: nvcc cannot target it at all.
    Anything above ``max_arch`` is replaced by ``max_arch``, which is only
    survivable because ``cuda_arch_flags`` keeps that architecture's PTX for
    the driver to JIT -- see the warning below.
    """
    archs = []
    for arch in requested:
        arch = int(arch)
        if arch < min_arch:
            LOG.w(f"CUDA arch({arch})<{min_arch} is not supported")
            continue
        if arch > max_arch:
            LOG.w(f"CUDA arch({arch}) is newer than anything this nvcc can "
                  f"generate code for (highest is {max_arch}). Building for "
                  f"compute_{max_arch} and embedding its PTX, which the driver "
                  f"JIT-compiles for sm_{arch} the first time each kernel runs. "
                  f"A CUDA toolkit that knows sm_{arch} removes that cost.")
            arch = max_arch
        archs.append(arch)
    return sorted(set(archs))


def fast_dev_enabled(environ=None):
    """True when ``JT_FAST_DEV`` requests fast local-dev CUDA compilation.

    When enabled, nvcc omits redundant PTX (``code=compute_XX``) generation
    and emits only SASS (``code=sm_XX``) for the local GPU(s), provided the
    toolkit natively supports all requested compute capabilities. Off by
    default so release/production builds retain PTX forward compatibility.
    """
    environ = os.environ if environ is None else environ
    value = (environ.get("JT_FAST_DEV") or "").strip().lower()
    return value not in ("", "0", "false", "off", "no")


_ccache_probe_cache = {}


def ccache_compile_prefix(driver, repo_jittor_path=None, environ=None):
    """Return ``(launcher_prefix, extra_prefix_map_flags)`` for ``JT_CCACHE=1``.

    Returns ``("", "")`` when ``JT_CCACHE`` is unset/off or neither ``ccache``
    nor ``sccache`` is available on ``PATH``, guaranteeing zero effect by
    default and a clean fallback if no launcher is installed.
    """
    environ = os.environ if environ is None else environ
    value = (environ.get("JT_CCACHE") or "").strip().lower()
    if value in ("", "0", "false", "off", "no") or os.name == "nt":
        return "", ""
    import shutil
    launcher = shutil.which("ccache") or shutil.which("sccache")
    if not launcher:
        return "", ""
    cache_key = (driver, launcher)
    supports_prefix_map = _ccache_probe_cache.get(cache_key)
    if supports_prefix_map is None:
        supports_prefix_map = False
        try:
            probe = sp.run(
                [driver, "-ffile-prefix-map=/tmp=/tmp", "-x", "c++", "-c", "-", "-o", os.devnull],
                input=b"",
                stdout=sp.PIPE,
                stderr=sp.PIPE,
            )
            supports_prefix_map = (probe.returncode == 0)
        except OSError:
            supports_prefix_map = False
        _ccache_probe_cache[cache_key] = supports_prefix_map
    extra = ""
    if supports_prefix_map and repo_jittor_path:
        root = os.path.dirname(core_root(repo_jittor_path))
        extra = f'-ffile-prefix-map="{root}=/jittor-src" '
    return f'"{launcher}" ', extra


def cuda_arch_flags(archs, include_ptx=True):
    """``-gencode`` for each architecture, keeping PTX for the newest one.

    The old form was ``-arch=compute_<min>`` followed by one ``-code=sm_X`` per
    architecture. That has two faults. Every cubin is compiled from the
    *lowest* virtual architecture, so an sm_90 cubin is built from compute_70
    sources and none of the newer instructions are available to it. And the
    product contains cubins only: no PTX. A GPU newer than every ``sm_`` in
    the list therefore has neither a loadable cubin nor anything to JIT, and
    fails at launch with "no kernel image is available for execution on the
    device". PTX for the highest architecture is the only thing that makes a
    build forward compatible at all.
    """
    archs = sorted(set(int(arch) for arch in archs))
    if not archs:
        return ""
    # Two things about the spelling, both learned the hard way.
    #
    # `--generate-code=...` rather than `-gencode ...`: cache_compile parses
    # this command line to find the source files, and takes any token that is
    # not itself an option to be one. Split across two tokens, the value is
    # read as a file name and every CUDA operator fails to compile with
    # "Source read failed: arch=compute_89,...".
    #
    # Two clauses rather than the `code=[sm_X,compute_X]` list: the command
    # goes to a shell, where square brackets are a glob pattern. Unmatched
    # patterns survive today, but nothing here needs to depend on that.
    parts = [f" --generate-code=arch=compute_{arch},code=sm_{arch} "
             for arch in archs]
    if include_ptx:
        top = archs[-1]
        parts.append(f" --generate-code=arch=compute_{top},code=compute_{top} ")
    return "".join(parts)


def check_pybt(gdb_path, python_path):
    if gdb_path=='' or python_path=='':
        return False
    return True
    # return False

def check_debug_flags():
    """Debug symbols, and separately the node-tracking build.

    ``JT_BUILD_DEBUG`` adds both ``-g`` and ``-DNODE_MEMCHECK``. That pairing is
    fine for a deliberate debugging build and useless for a race: NODE_MEMCHECK
    registers every node in a hash table, which changes both the bookkeeping and
    the timing. A reproduction that segfaults in roughly a third of release runs
    went 15 for 15 clean under it -- so the only build that carried line numbers
    was also the one that could not reproduce what the line numbers were for.

    ``JT_BUILD_SYMBOLS`` is the missing half: ``-g`` alone, same code as a
    release build, so a backtrace resolves to a source line without the race
    moving. It costs binary size and nothing else.
    """
    global is_debug
    is_debug = 0
    global cc_flags
    if build_flag("debug"):
        is_debug = 1
        cc_flags += " -g -DNODE_MEMCHECK "
    elif build_flag("symbols"):
        cc_flags += " -g "

def check_save_mem_flags():
    """Warn when the unfinished swapping build is explicitly enabled.

    ``jt_config_macro_flags`` adds the normalized define with the other
    source-controlled JT_* macros later in command-line construction.
    """
    flags = jit_utils.save_mem_build_flags()
    if not flags:
        return
    LOG.w("JT_SAVE_MEM=1: memory swapping is built in. It is unfinished -- "
          "share_with, migrate, the dual allocator and foreign allocators are "
          "all still on its TODO list (src/mem/swap.h) -- and it needs its own "
          "build, so this configuration compiles into a cache directory of "
          "its own.")

cc_flags = " "
# os.RTLD_NOW | os.RTLD_GLOBAL cause segfault when import torch first
import_flags = os.RTLD_NOW | os.RTLD_GLOBAL
# RTLD_DEEPBIND makes a library resolve its symbols to its own definitions
# first, which is what keeps one jittor build from binding to another's. The
# sanitizer runtime refuses to load anything with it -- "incompatible with
# sanitizer runtime", sanitizers#611 -- so an instrumented run has to turn it
# off. JITTOR_NO_DEEPBIND=1, not an automatic detection: the flag also decides
# which copy of a symbol the process binds to, and that should not change
# silently.
if platform.system() == 'Linux' and not os.environ.get("JITTOR_NO_DEEPBIND"):
    import_flags |= os.RTLD_DEEPBIND
# if cc_type=="icc":
#     # weird link problem, icc omp library may conflict and cause segfault
#     import_flags = os.RTLD_NOW | os.RTLD_GLOBAL
dlopen_flags = os.RTLD_NOW | os.RTLD_GLOBAL
# This block assigns to `import_flags`, not `dlopen_flags` -- it has since it was
# written, and the effect is that the first block's decision is taken back here.
# Left as it is (the binding it produces is the one every existing build has),
# but it has to honour the sanitizer opt-out too, or JITTOR_NO_DEEPBIND=1 above
# changes nothing.
if platform.system() == 'Linux' and not os.environ.get("JITTOR_NO_DEEPBIND"):
    import_flags |= os.RTLD_DEEPBIND

with jit_utils.import_scope(import_flags):
    jit_utils.try_import_jit_utils_core()

jittor_path = find_jittor_path()
if os.name == 'nt':
    # prevent windows recompile
    jittor_path = jittor_path.lower()
check_debug_flags()
check_save_mem_flags()

sys.path.append(cache_path)
LOG.i(f"Jittor({__version__}) src: {jittor_path}")
LOG.i(f"{jit_utils.cc_type} at {jit_utils.cc_path}{jit_utils.get_version(jit_utils.cc_path)}")
LOG.i(f"cache_path: {cache_path}")

with jit_utils.import_scope(import_flags):
    jit_utils.try_import_jit_utils_core()

python_path = sys.executable
# sometime python do not return the correct sys executable
# this will happend when multiple python version installed
ex_python_path = python_path + '.' + str(sys.version_info.minor)
if os.path.isfile(ex_python_path):
    python_path = ex_python_path

_NVCC_HOST_CHECK_SOURCE = """
#include <cuda_runtime.h>
__global__ void _jt_nvcc_host_check_kernel(int *x) { *x = 1; }
"""


def _nvcc_host_check(nvcc, extra_includes=()):
    """Compile a minimal kernel with `nvcc` and `cc_path`; return '' or an error.

    Some local nvcc installations fail immediately against a newer host
    compiler or glibc (e.g. CUDA 12.4 refusing g++ 14, or CUDA 12.9 clashing
    with glibc 2.41 math headers). Probing once (cached by compiler identity)
    lets discovery skip a broken local toolkit and fall back to the pip nvcc.
    """
    include_tuple = tuple(extra_includes or ())

    def _run_probe():
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            src = os.path.join(tmpdir, "probe.cu")
            obj = os.path.join(tmpdir, "probe.o")
            with open(src, "w", encoding="utf-8") as handle:
                handle.write(_NVCC_HOST_CHECK_SOURCE)
            cmd = [nvcc, "-c", src, "-o", obj, f"-ccbin={cc_path}"]
            for inc in include_tuple:
                cmd.append(f"-I{inc}")
            proc = sp.run(cmd, stdout=sp.PIPE,
                          stderr=sp.STDOUT, universal_newlines=True)
            if proc.returncode == 0:
                return ""
            lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
            return lines[-1] if lines else f"exit code {proc.returncode}"
    cache_extra = "|".join((cc_path,) + include_tuple)
    try:
        return jit_utils.probe.cached(
            "nvcc_host_check", [nvcc, cc_path], _run_probe, extra=cache_extra)
    except Exception:
        return _run_probe()


def _local_nvcc_version(nvcc, extra_includes=()):
    """Version of a local or jittor-nvcc compiler after checking it works with `cc_path`."""
    version = jit_utils.get_version(nvcc)[1:-1]
    if install_cuda.cuda_wheel.nvcc_fits_stack(version):
        failure = _nvcc_host_check(nvcc, extra_includes=extra_includes)
        if failure:
            raise RuntimeError("cannot compile with %s: %s" % (cc_path, failure))
    return version


def _local_nvcc_candidates():
    """Local nvcc paths in the order the system/JTCUDA search has always used."""
    import shutil
    candidates = []
    if install_cuda.has_installation():
        candidates.append(install_cuda.install_cuda())
    candidates += [
        shutil.which("nvcc"),
        "/usr/local/cuda/bin/nvcc",
        "/usr/bin/nvcc",
        "/opt/cuda/bin/nvcc",
    ]
    return candidates


def _discover_cuda_compiler(requested_backend):
    if requested_backend not in (None, "cuda"):
        return ""
    # Honor explicit JT_BUILD_NVCC_PATH / nvcc_path first (including "" to
    # force a CPU-only build before probing any cached/system installation).
    if build_env("nvcc_path", None) is not None:
        return env_or_try_find("nvcc_path", "nvcc")

    nvcc = None
    # Standard CUDA_HOME / CUDA_PATH take precedence just like PyTorch, so
    # users do not need to duplicate CUDA_HOME into JT_BUILD_NVCC_PATH.
    nvcc_exe = "nvcc.exe" if os.name == "nt" else "nvcc"
    for env_name in ("CUDA_HOME", "CUDA_PATH"):
        cuda_root = os.environ.get(env_name, "").strip()
        if cuda_root:
            nvcc = try_find_exe(os.path.join(cuda_root, "bin", nvcc_exe))
            if nvcc:
                return build_env("nvcc_path", nvcc)

    cuda_wheel = install_cuda.cuda_wheel
    wheel_disabled = cuda_wheel._truthy(os.environ.get("JITTOR_CUDA_WHEEL_DISABLE"))

    if not wheel_disabled:
        # 1. A CUDA 13 wheel stack installed in the active Python environment
        # owns its own nvcc; prefer it over any unrelated system /usr/local/cuda.
        if cuda_wheel.has_full_cuda13_stack():
            wheel_nvcc = cuda_wheel.discover_wheel_nvcc()
            if wheel_nvcc:
                nvcc = try_find_exe(wheel_nvcc)
                if nvcc:
                    return build_env("nvcc_path", nvcc)

        # 2. A CUDA 12 wheel stack supplies all runtime libraries:
        #    (a) Prefer a matching Jittor-provided per-minor nvcc wheel
        #        (`jittor-nvcc-cu128`, etc.) or slim `jtnvcc` cache entry;
        #    (b) Otherwise prefer a local nvcc 12.2-13.x that compiles with
        #        cc_path (preserving support for pre-Turing GPUs);
        #    (c) Finally fall back to the venv's pip CUDA 13 nvcc wheel.
        stack = cuda_wheel.inspect_cuda_wheel_stack().stack
        if stack is not None and stack.cuda_major == 12:
            rt_includes = tuple(stack.include_dirs("cuda_runtime"))
            jt_nvcc = cuda_wheel.discover_jittor_nvcc(stack.cuda_version)
            if jt_nvcc:
                try:
                    _local_nvcc_version(jt_nvcc, extra_includes=rt_includes)
                except (RuntimeError, OSError, ValueError) as error:
                    LOG.w("Not using jittor-nvcc ", jt_nvcc, ": ", error)
                else:
                    LOG.i("Using jittor-nvcc at ", jt_nvcc,
                          "; CUDA libraries come from the pip wheels")
                    return build_env("nvcc_path", jt_nvcc)
            local_nvcc, skipped = cuda_wheel.select_local_nvcc(
                _local_nvcc_candidates(),
                lambda p: _local_nvcc_version(p, extra_includes=rt_includes),
                stack.nvcc_max_major)
            for path, reason in skipped:
                LOG.i("Not using local nvcc ", path, ": ", reason)
            if local_nvcc:
                LOG.i("Found local nvcc at ", local_nvcc,
                      "; CUDA libraries come from the pip wheels")
                return build_env("nvcc_path", local_nvcc)
            pip_nvcc = cuda_wheel.find_pip_nvcc()
            if pip_nvcc:
                driver = install_cuda.get_cuda_driver()
                if driver and tuple(driver[:2]) < (13, 0):
                    tag = "cu" + stack.cuda_version.replace(".", "")
                    LOG.w(
                        f"Selected fallback pip nvcc 13 ({pip_nvcc}) on a driver "
                        f"supporting CUDA {driver[0]}.{driver[1]}; kernels built "
                        f"by nvcc 13 may be rejected by older drivers. Install "
                        f"`jittor-nvcc-{tag}` or run "
                        f"`python -m jittor_utils.install_cuda --nvcc-only --cuda {stack.cuda_version}` "
                        f"to use a matching CUDA {stack.cuda_version} nvcc."
                    )
                LOG.i("No local nvcc fits the CUDA 12 pip wheels; using ", pip_nvcc)
                return build_env("nvcc_path", pip_nvcc)
            low_major, low_minor = cuda_wheel.STACK_NVCC_MIN
            if "cuda_cccl" not in stack.components:
                LOG.i("No local nvcc %d.%d through %d.x fits the CUDA 12 pip "
                      "wheels, which lack %s; searching for the system CUDA" % (
                          low_major, low_minor, stack.nvcc_max_major,
                          cuda_wheel.component_requirement("cuda_cccl")[0]))
            else:
                raise cuda_wheel.CudaWheelError(
                    "CUDA 12 pip libraries are installed, but no local nvcc %d.%d "
                    "through %d.x was found and %s%s is not installed; reinstall "
                    'with `pip install "jittor[cuda12]"`' % (
                        low_major, low_minor, stack.nvcc_max_major,
                        cuda_wheel.CUDA_NVCC_DISTRIBUTION, cuda_wheel.CUDA_NVCC_SPECIFIER))

        # 3. If a pip nvcc wheel is installed in this environment even though
        # its wheel stack did not resolve above, select it so
        # get_cuda_wheel_stack reports the missing/conflicting package cleanly
        # instead of silently picking an unrelated system CUDA.
        wheel_nvcc = cuda_wheel.discover_jittor_nvcc() or cuda_wheel.discover_wheel_nvcc()
        if wheel_nvcc:
            nvcc = try_find_exe(wheel_nvcc)
            if nvcc:
                return build_env("nvcc_path", nvcc)

    if not nvcc and (install_cuda.has_installation() or os.name == 'nt'):
        nvcc = install_cuda.install_cuda()
        if nvcc:
            nvcc = try_find_exe(nvcc)
    if not nvcc:
        nvcc = env_or_try_find('nvcc_path', 'nvcc') or \
            try_find_exe('/usr/local/cuda/bin/nvcc') or \
            try_find_exe('/usr/bin/nvcc') or \
            try_find_exe('/opt/cuda/bin/nvcc')
    if not nvcc:
        nvcc = install_cuda.install_cuda()
        if nvcc:
            nvcc = try_find_exe(nvcc)
    if not nvcc and wheel_disabled:
        try:
            cuda_wheel.importlib_metadata.distribution(
                cuda_wheel.CUDA_NVCC_DISTRIBUTION)
        except cuda_wheel.importlib_metadata.PackageNotFoundError:
            pass
        else:
            LOG.w("JITTOR_CUDA_WHEEL_DISABLE is set, so the pip CUDA "
                  "compiler and libraries are ignored, and no system nvcc was "
                  "found: this build is CPU-only. Unset it to use the pip "
                  "CUDA wheels.")
    return build_env("nvcc_path", nvcc or "")


_requested_backend = _backend_discovery.requested_backend()
nvcc_path = _discover_cuda_compiler(_requested_backend)
gdb_path = env_or_try_find('gdb_path', 'gdb')
addr2line_path = try_find_exe('addr2line')
has_pybt = check_pybt(gdb_path, python_path)

_detected_cuda_archs = None
if nvcc_path:
    # gen cuda key for cache_path
    cu = "cu"
    v = jit_utils.get_version(nvcc_path)[1:-1]
    nvcc_version = list(map(int,v.split('.')))
    cu += v
    cuda_wheel_stack = install_cuda.get_cuda_wheel_stack(v, nvcc_path=nvcc_path)
    if cuda_wheel_stack:
        cu += "_" + cuda_wheel_stack.fingerprint
    archs = query_cuda_archs()
    _detected_cuda_archs = list(archs) if archs else None
    if archs is not None:
        if len(archs) == 0:
            LOG.e("No GPU Device Found!")
        cu += "_sm_" + "_".join(archs)
    LOG.i("cuda key:", cu)
    cache_path = os.path.join(cache_path, cu)
    # Ahead of the plain cache directory, which is already on the path. Any run
    # that imports Jittor without nvcc builds a CPU-only jittor_core into that
    # parent directory, and appending here would leave it earlier on the path --
    # so it wins the import and every CUDA op afterwards fails with
    # "Op ... doesn't have cuda version", for this run and every later one
    # sharing the cache.
    parent_cache = os.path.dirname(cache_path)
    if cache_path in sys.path:
        sys.path.remove(cache_path)
    sys.path.insert(
        sys.path.index(parent_cache) if parent_cache in sys.path else len(sys.path),
        cache_path,
    )


def check_clang_latest_supported_cpu():
    output = run_cmd('clang --print-supported-cpus')
    def find_latest_chip_version(pattern_prefix):
        apple_cpus = [cpu.strip() for cpu in output.split('\n') if pattern_prefix in cpu]
        apple_cpu_id = max([int(cpu[7:]) for cpu in apple_cpus])
        return pattern_prefix + str(apple_cpu_id)
    if 'apple-m' in output:
        return find_latest_chip_version('apple-m')
    else:
        return find_latest_chip_version('apple-a')

# cc_flags += " -Wall -Werror -Wno-unknown-pragmas -std=c++14 -fPIC "
cc_flags += " -Wall -Wno-unknown-pragmas -std=c++14 -fPIC "
if nvcc_path and nvcc_version[0] >= 13 and not (cuda_wheel_stack and cuda_wheel_stack.cuda_major == 12):
    # CCCL 3 (CUDA 13) requires C++17, including host-compiled SDK users.
    # When nvcc 13 builds against a CUDA 12 wheel stack with CCCL 2.x, stay on
    # C++14 so CUDA 12 headers remain consistent.
    cc_flags = cc_flags.replace("-std=c++14", "-std=c++17")
# 1. Arch/CPU specific optimization
if platform.machine() in ["x86_64", "AMD64"]:
    cc_flags += " -march=native "
elif platform.machine() == 'arm64' and platform.system() == "Darwin":
    cc_flags += f" -mcpu={check_clang_latest_supported_cpu()} "
cc_flags += " -fdiagnostics-color=always "

#: Build-configuration macros the C++ sources test with `#ifdef`, and which the
#: environment can turn on. There are only a few, they change rarely, and
#: `tests/compiler/test_jt_config_macros.py` greps the sources and fails if
#: this tuple stops matching -- so the list cannot drift without anyone
#: noticing.
#:
#: This used to be discovered by `cache_compile.cc`, which scanned every source
#: it was already reading for dependency tracking and rewrote the compiler
#: command line in place when it found one. That coupled two unrelated jobs:
#: deciding the command line, which must happen *before* a compile, and
#: collecting dependencies, which the compiler can only report *after* one.
#: While they shared a scanner, the compiler's own `-MD -MF` could not be used
#: for dependencies at all -- the first, cold compile would have gone out
#: without its `-D`. Deciding the flags here, from a declared list, is what
#: separates them (task 9.21).
JT_CONFIG_MACROS = (
    "JT_CHECK_NAN",
    # ``#ifndef``-defaulted in loop_var_analyze_pass.cc; a backend (corex)
    # overrides it with ``-DJT_DEFAULT_PARA_OPT_LEVEL=4`` and so may the
    # environment.
    "JT_DEFAULT_PARA_OPT_LEVEL",
    "JT_GRAPH_BUILD_PROFILE",
    "JT_HAS_HALF_SIMD",
    "JT_HCCL_NO_MPI",
    "JT_NCCL_NO_MPI",
    "JT_SAVE_MEM",
    "JT_SYNC",
    "JT_bfs_executor",
)

def jt_config_macro_flags(environ=None):
    """`-D` flags for the JT_* macros this environment turns on.

    A variable that is unset, empty or "0" is off, which is the same rule the
    scanner used. Everything downstream derives from cc_flags, so setting them
    here reaches the nvcc command line too.
    """
    environ = os.environ if environ is None else environ
    flags = []
    for name in JT_CONFIG_MACROS:
        if name == "JT_SAVE_MEM":
            value = jit_utils.save_mem_build_flags(environ)
            if value:
                flags.append(value)
            continue
        value = environ.get(name)
        if value in (None, "", "0"):
            continue
        flags.append(f" -D{name}={value} ")
    return "".join(flags)

cc_flags += jt_config_macro_flags()
# 2. Non standard include path
if platform.system() == 'Darwin':
    # TODO: if not using apple clang, there is no need to add -lomp
    cc_flags += " -undefined dynamic_lookup -lomp "
    if os.environ.get("CONDA_PREFIX", None):
        cc_flags += f" -L{os.path.join(os.environ['CONDA_PREFIX'], 'lib')} "
    # if platform.machine() == "arm64":
    #     cc_flags += " -I/opt/homebrew/include -L/opt/homebrew/lib  "
    # Homebrew does not symlink the openmp library (libomp >= 15.0.6) into /opt/homebrew/lib
    homebrew_openmp_paths = [
        "/opt/homebrew/opt/libomp",
        "/usr/local/opt/libomp"
    ]
    for openmp_path in homebrew_openmp_paths:
        if os.path.exists(openmp_path):
            cc_flags += f" -I{openmp_path}/include -L{openmp_path}/lib"

# 3. User specified flags
#
# These are *appended*. That is now the only meaning the setting has: the native
# `cc_flags` flag used to be replaced wholesale by the same variable in
# `log.h`'s static initializer, and then overwritten again by the
# `flags.cc_flags = ...` assignment at the end of this file, so one name had two
# documented behaviours of which only this one ever survived. The core no longer
# reads any compiler-owned build flag from the environment (see
# `compiler_owned_flag_names` in `src/utils/log.cc`).
_user_cc_flags = build_env("cc_flags")
if _user_cc_flags is not None:
    cc_flags += _user_cc_flags + ' '

cc_flags += " -lstdc++ -ldl -shared "

opt_flags = ""

py_include = jit_utils.get_py3_include_path()
LOG.v(f"py_include: {py_include}")
extension_suffix = jit_utils.get_py3_extension_suffix()
lib_suffix = extension_suffix.rsplit(".", 1)[0]
LOG.v(f"extension_suffix: {extension_suffix}")
so = ".so" if os.name != 'nt' else ".dll"


kernel_opt_flags = build_env("kernel_flags", "") + opt_flags
if platform.system() == 'Darwin':
    # TODO: if not using apple clang, cannot add -Xpreprocessor
    kernel_opt_flags += " -Xpreprocessor -fopenmp "
elif cc_type != 'cl':
    kernel_opt_flags += " -fopenmp "
def fix_cl_flags(cmd):
    output = shsplit(cmd)
    output2 = []
    libpaths = []
    for s in output:
        if s.startswith("-l:"):
            output2.append(s)
        elif s.startswith("-l") and ("cpython" in s or "lib" in s):
            if platform.system() == 'Darwin':
                fname = s[2:] + ".so"
                for path in reversed(libpaths):
                    full = os.path.join(path, fname).replace("\"", "")
                    if os.path.isfile(full):
                        output2.append(full)
                        break
                else:
                    output2.append(s)
            else:
                output2.append(f"-l:{s[2:]}.so")
        elif s.startswith("-L"):
            libpaths.append(s[2:])
            output2.append(f"{s} -Wl,-rpath,{s[2:]}")
        else:
            output2.append(s)
    return " ".join(output2)

if os.name == 'nt':
    if cc_type == 'g++':
        pass
    elif cc_type == 'cl':
        py3_link_path = jit_utils.get_py3_link_path()
        cc_flags = remove_flags(cc_flags, ["-f", "-m"])
        cc_flags = cc_flags.replace("-std=c++14", "-std=c++17")
        cc_flags = cc_flags.replace("-lstdc++", "")
        cc_flags = cc_flags.replace("-ldl", "")
        cc_flags += f" -L\"{py3_link_path}\" -lpython3{sys.version_info.minor} "
        # System Visual Studio and the bundled toolchain both include
        # Windows headers; neither may redefine C++ min/max APIs as macros.
        cc_flags += " -EHa -MD -utf-8 -DNOMINMAX "
        import jittor_utils
        if jittor_utils.msvc_path:
            mp = jittor_utils.msvc_path
            cc_flags += f' -nologo -I"{mp}\\VC\\include" -I"{mp}\\win10_kits\\include\\ucrt" -I"{mp}\\win10_kits\\include\\shared" -I"{mp}\\win10_kits\\include\\um" '
            cc_flags += f' -L"{mp}\\VC\\lib" -L"{mp}\\win10_kits\\lib\\um\\x64" -L"{mp}\\win10_kits\\lib\\ucrt\\x64" '
        win_libpaths = {}
        def fix_cl_flags(cmd):
            cmd = cmd.replace(".o ", ".obj ")
            cmd = cmd.replace(".o\"", ".obj\"")
            if cmd.endswith(".o"): cmd += "bj"
            if " -o " in cmd:
                if " -shared " in cmd:
                    cmd = cmd.replace(" -o ", " -Fe: ")
                    output = shsplit(cmd.split("-Fe:")[1].strip())[0]
                    cmd += f" -DEF:{output}.def -IGNORE:4102 -IGNORE:4197 -IGNORE:4217 "

                elif " -c -o " in cmd:
                    cmd = cmd.replace(" -c -o ", " -c -Fo: ")
            flags = shsplit(cmd)
            output = []
            output2 = []
            for f in flags:
                if f.startswith("-link"):
                    pass
                elif f.startswith("-l"):
                    output2.append(f[2:]+".lib")
                elif f.startswith("-LIB"):
                    output2.append(f)
                elif f.startswith("-LD"):
                    output.append(f)
                elif f.startswith("-L"):
                    path = f[2:].replace("\"", "")
                    if path not in win_libpaths:
                        win_libpaths[path] = 1
                        os.add_dll_directory(path)
                        os.environ["PATH"] = f";{path};" + os.environ["PATH"]
                    output2.append("-LIBPATH:"+f[2:])
                elif ".lib" in f:
                    output2.append(f)
                elif f.startswith("-DEF:"):
                    output2.append(f)
                elif f.startswith("-W") or f.startswith("-f"):
                    pass
                elif f.startswith("-std="):
                    output.append(f.replace("=", ":"))
                else:
                    output.append(f)
            cmd = " ".join(output)
            if len(output2):
                cmd += " -link " + " ".join(output2)
            cmd = cmd.replace("-include", "-FI")
            cmd = cmd.replace("-shared", "-LD")
            return cmd

if ' -O' not in cc_flags:
    if build_flag("debug"):
        opt_flags += " -O0 "
    else:
        opt_flags += " -O2 "
    # -O3, not -Ofast. `-Ofast` implies `-ffast-math`, which implies
    # `-ffinite-math-only`: a promise that no operand is ever infinite or NaN.
    # The compiler optimises on that promise, and operands that *are* infinite
    # take whatever path the transformed code happens to produce -- `1/0` came
    # back as `nan` instead of `inf`, and `-inf/0` likewise.
    # The wrong answers are plausible rather than obviously broken, which is
    # what makes them expensive: a fully masked attention row subtracts its own
    # `-inf` maximum, and a finite result there produces a well-formed but
    # wrong softmax instead of an obvious `nan`.
    #
    # The project already knew: `nan_checker` had `-Ofast` stripped and `-O2`
    # substituted, because a NaN check compiled under a promise that NaN does
    # not occur cannot work. That exemption was applied where the problem was
    # noticed rather than where it applies.
    #
    # The reassociation `-ffast-math` also grants is not what was making
    # reductions fast: g++ 12.3 does not vectorise the real reduction kernels,
    # because the runtime `storage_stride(0)` blocks it. Accuracy at scale is
    # now `BlockedReductionPass`'s job, stated in the code rather than left to
    # a flag that also breaks arithmetic.
    kernel_opt_flags += " -O3 "
lto_flags = ""
if build_flag("enable_lto"):
    if cc_type == "icc":
        lto_flags = " -flto -ipo -ipo-c "
    elif cc_type == "g++":
        lto_flags = " -flto -fuse-linker-plugin "
    else:
        lto_flags = " -flto "

make_cache_dir(cache_path)
make_cache_dir(os.path.join(cache_path, "jit"))
make_cache_dir(os.path.join(cache_path, "obj_files"))
make_cache_dir(os.path.join(cache_path, "gen"))
make_cache_dir(os.path.join(cache_path, "tmp"))
ck_path = os.path.join(cache_path, "checkpoints")
make_cache_dir(ck_path)

# build cache_compile
cc_flags += f" -I\"{core_root(jittor_path)}\" "
cc_flags += f" -I\"{backend_root(jittor_path, 'cuda')}\" "

cc_flags += py_include

check_cache_compile()
LOG.v(f"Get cache_compile: {jit_utils.cc}")

# check cuda
is_cuda = has_cuda = has_acl = has_rocm = has_corex = 0
cuda_sdk_flags = cuda_link_flags = ""
check_cuda()
if _requested_backend == "cuda" and not has_cuda:
    raise RuntimeError("JT_BACKEND=cuda requires a usable CUDA compiler; "
                       "set JT_BUILD_NVCC_PATH")
nvcc_flags = build_env("nvcc_flags", "")
def convert_nvcc_flags(value):
    return value
if has_cuda:
    nvcc_flags += cc_flags + cuda_sdk_flags
    def convert_nvcc_flags(nvcc_flags):
        # nvcc don't support -Wall option
        if os.name == 'nt':
            nvcc_flags = nvcc_flags.replace("-fp:", "-Xcompiler -fp:")
            nvcc_flags = nvcc_flags.replace("-EH", "-Xcompiler -EH")
            nvcc_flags = nvcc_flags.replace("-M", "-Xcompiler -M")
            nvcc_flags = nvcc_flags.replace("-utf", "-Xcompiler -utf")
            nvcc_flags = nvcc_flags.replace("-nologo", "")
            nvcc_flags = nvcc_flags.replace("-std:", "-std=")
            nvcc_flags = nvcc_flags.replace("-Fo:", "-o")
            nvcc_flags = nvcc_flags.replace("-LD", "-shared")
            nvcc_flags = nvcc_flags.replace("-LIBPATH:", "-L")
            nvcc_flags = nvcc_flags.replace("-link", "")
            def func(x):
                if ".lib" not in x: return x
                x = x.replace("\"", "")
                a = os.path.dirname(x)
                b = os.path.basename(x)
                if not b.endswith(".lib"):
                    return x
                return f"-L\"{a}\" -l{b[:-4]}"
            nvcc_flags = map_flags(nvcc_flags, func)
        if nvcc_version[0] >= 13 and not (cuda_wheel_stack and cuda_wheel_stack.cuda_major == 12):
            pass  # CCCL 3 requires the C++17 dialect selected above.
        elif nvcc_version >= [11,4]:
            nvcc_flags = nvcc_flags.replace("-std=c++17", "-std=c++14 -Xcompiler -std:c++14")
        else:
            nvcc_flags = nvcc_flags.replace("-std=c++17", "")
        nvcc_flags = nvcc_flags.replace("-Wall", "")
        nvcc_flags = nvcc_flags.replace("-Wno-unknown-pragmas", "")
        nvcc_flags = nvcc_flags.replace("-fopenmp", "")
        nvcc_flags = nvcc_flags.replace("-march", "-Xcompiler -march")
        nvcc_flags = nvcc_flags.replace("-Werror", "")
        nvcc_flags = nvcc_flags.replace("-fPIC", "-Xcompiler -fPIC")
        nvcc_flags = nvcc_flags.replace("-fdiagnostics", "-Xcompiler -fdiagnostics")
        # Host-side instrumentation, forwarded to the compiler nvcc drives.
        # Without this an AddressSanitizer build of an operator library fails
        # outright -- "nvcc fatal : Unknown option '-fsanitize=address'" -- and
        # the host half of every kernel stays uninstrumented, which is the half
        # where the heap lives.
        nvcc_flags = nvcc_flags.replace("-fsanitize", "-Xcompiler -fsanitize")
        nvcc_flags = nvcc_flags.replace("-fno-omit-frame-pointer",
                                        "-Xcompiler -fno-omit-frame-pointer")
        runtime_flags = "--cudart=shared"
        if cuda_wheel_stack and os.name != "nt":
            # Component wheels ship only versioned SONAME files (libcudart.so.12
            # or libcudart.so.13), not unversioned libcudart.so. Explicit SONAME
            # linking prevents nvcc 13 from injecting libcudart.so.13 into a
            # CUDA 12 wheel stack and supplies lib's cudadevrt search path.
            if cuda_runtime_lib:
                runtime_flags = ('--cudart=none --library-path="%s" -l:%s'
                                 % (os.path.dirname(cuda_runtime_lib), os.path.basename(cuda_runtime_lib)))
            else:
                runtime_flags = "--cudart=none"
        nvcc_flags += f" -x cu {runtime_flags} -ccbin=\"{cc_path}\" --use_fast_math "
        # The device half of the per-thread default stream; see cc_flags above.
        nvcc_flags += " --default-stream per-thread "
        # nvcc warning is noise
        nvcc_flags += " -w "
        nvcc_flags += f" -I\"{os.path.join(backend_root(jittor_path, 'cuda'), 'include')}\" "
        if build_flag("cuda_debug"):
            nvcc_flags += " -G "
        return nvcc_flags
    nvcc_flags = convert_nvcc_flags(nvcc_flags)

build_config = BuildConfig(
    backend="cuda" if has_cuda else "cpu", cc_path=cc_path, cc_type=cc_type,
    cc_flags=cc_flags, nvcc_path=nvcc_path, nvcc_flags=nvcc_flags,
    kernel_flags=kernel_opt_flags, cache_path=cache_path, jittor_path=jittor_path,
    has_cuda=bool(has_cuda), is_cuda=bool(is_cuda), has_accelerator=bool(has_cuda),
    convert_nvcc_flags=convert_nvcc_flags,
    backend_sources=(
        BuildSource(os.path.join(backend_root(jittor_path, "cuda"), "runtime/driver.cc"), flags=cuda_sdk_flags),
        BuildSource(os.path.join(backend_root(jittor_path, "cuda"), "runtime/nan_checker.cc"), flags=cuda_sdk_flags),
        BuildSource(os.path.join(backend_root(jittor_path, "cuda"), "kernels/debug/nan_checker.cu"),
                    language="cuda", flags=cuda_sdk_flags),
        BuildSource(os.path.join(backend_root(jittor_path, "cuda"), "runtime/strided_copy.cu"),
                    language="cuda", flags=cuda_sdk_flags),
        BuildSource(os.path.join(backend_root(jittor_path, "cuda"), "runtime/tier0_cuda.cu"),
                    language="cuda", flags=cuda_sdk_flags),
        BuildSource(os.path.join(backend_root(jittor_path, "cuda"), "runtime/fast_ops/runtime_state.cu"),
                    language="cuda", flags=cuda_sdk_flags),
        BuildSource(os.path.join(backend_root(jittor_path, "cuda"), "runtime/fast_ops/elementwise_f32.cu"),
                    language="cuda", flags=cuda_sdk_flags),
        BuildSource(os.path.join(backend_root(jittor_path, "cuda"), "runtime/fast_ops/elementwise_16f.cu"),
                    language="cuda", flags=cuda_sdk_flags),
        BuildSource(os.path.join(backend_root(jittor_path, "cuda"), "runtime/fast_ops/reduce_scan.cu"),
                    language="cuda", flags=cuda_sdk_flags),
        BuildSource(os.path.join(backend_root(jittor_path, "cuda"), "runtime/fast_ops/segmented_ops.cu"),
                    language="cuda", flags=cuda_sdk_flags),
        BuildSource(os.path.join(backend_root(jittor_path, "cuda"), "runtime/fast_ops/nn_loss_softmax.cu"),
                    language="cuda", flags=cuda_sdk_flags),
        BuildSource(os.path.join(backend_root(jittor_path, "cuda"), "runtime/fast_ops/sorting_cub.cu"),
                    language="cuda", flags=cuda_sdk_flags),
        BuildSource(os.path.join(backend_root(jittor_path, "cuda"), "runtime/fast_ops/indexing_shape.cu"),
                    language="cuda", flags=cuda_sdk_flags),
        BuildSource(os.path.join(backend_root(jittor_path, "cuda"), "runtime/fast_ops/vision_pool.cu"),
                    language="cuda", flags=cuda_sdk_flags),
        BuildSource(os.path.join(backend_root(jittor_path, "cuda"), "runtime/fast_ops/gemm_sdpa.cu"),
                    language="cuda", flags=cuda_sdk_flags),
        BuildSource(os.path.join(backend_root(jittor_path, "cuda"), "runtime/fast_ops/cat_norm_indexing.cu"),
                    language="cuda", flags=cuda_sdk_flags),
        BuildSource(os.path.join(backend_root(jittor_path, "cuda"), "runtime/fast_ops/strided_to_dense.cu"),
                    language="cuda", flags=cuda_sdk_flags),
        BuildSource(os.path.join(backend_root(jittor_path, "cuda"), "runtime/fast_ops/linalg.cu"),
                    language="cuda", flags=cuda_sdk_flags),
    ) if has_cuda else (),
    backend_link_flags=cuda_link_flags,
    extension_compile_flags=cuda_sdk_flags,
    kernel_compiler=nvcc_path if has_cuda else cc_path,
    kernel_language="cuda" if has_cuda else "cxx",
    kernel_compile_flags=cuda_sdk_flags,
    kernel_device_link=bool(has_cuda),
    kernel_source_roots=(os.path.join(backend_root(jittor_path, "cuda"), "kernels/core"),) if has_cuda else (),
    backend_op_roots=(os.path.join(backend_root(jittor_path, "cuda"), "ops"),) if is_cuda else (),
)
_backend_provider = _backend_discovery.load_backend_provider(_requested_backend)
backend_modules = () if _backend_provider is None else (_backend_provider,)
if _backend_provider is not None:
    configured = _backend_provider.configure(make_backend_context(build_config))
    if not isinstance(configured, BuildConfig):
        raise TypeError("backend configure(context) must return BuildConfig")
    build_config = configured
for _env_name, _env_value in build_config.environment.items():
    os.environ[_env_name] = _env_value

# Only the bootstrap publishes compatibility names. Providers return values;
# they never mutate this module or append into its core source inventory.
cc_path, cc_type, cc_flags = build_config.cc_path, build_config.cc_type, build_config.cc_flags
nvcc_path, nvcc_flags = build_config.nvcc_path, build_config.nvcc_flags
kernel_opt_flags = build_config.kernel_flags
jittor_path, cache_path = build_config.jittor_path, build_config.cache_path
has_accelerator = build_config.has_accelerator
has_cuda, has_acl = build_config.has_cuda, build_config.has_acl
has_rocm, has_corex = build_config.has_rocm, build_config.has_corex
hipcc_path, tikcc_path = build_config.hipcc_path, build_config.tikcc_path
setup_fake_cuda_lib = build_config.setup_fake_cuda_lib
extra_core_files = build_config.extra_core_files
convert_nvcc_flags = build_config.convert_nvcc_flags or convert_nvcc_flags

is_cuda = build_config.is_cuda

# build core
core_output_name = 'jittor_core' + extension_suffix
core_output_path = os.path.join(cache_path, core_output_name)
cc_flags += f' -I\"{cache_path}\" -L\"{cache_path}\" -L\"{jit_utils.cache_path}\" '
cc_flags += f" -l\"jit_utils_core{lib_suffix}\" "

#: The flags the core itself is compiled with, frozen here.
#:
#: ``cc_flags`` keeps growing after this point -- ``-ljittor_core`` goes on as
#: soon as the core is linked, and it is what JIT ops are compiled with. So it
#: cannot be what the stamp records: read again after the import it no longer
#: matches what the build used, every check reports "stale", and the whole
#: point of the stamp is lost. That is not a hypothetical; it is what the
#: first version of this did.
core_cc_flags = cc_flags

#: Source files the core was built from, in compile order. Filled in by
#: :func:`build_core` -- from the build itself, or from the stamp it left
#: behind when there was nothing to build.
files = []

#: Stamp version. Bump it when the meaning of a recorded field changes, so an
#: older stamp is treated as "no stamp" instead of being misread as current.
CORE_BUILD_STAMP_VERSION = 2
CORE_GENERATOR_SIGNATURE_VERSION = 1


def core_build_stamp_path():
    """Where this configuration's core build stamp lives.

    ``JITTOR_CORE_BUILD_STAMP_PATH`` points it somewhere else. That is how a
    test can ask "what happens when the core is not known to be current" about
    a *child* process without answering the question for every other process:
    the stamp is shared by everything using this ``JITTOR_HOME``, and a child
    decides by reading ``os.environ`` itself, so an override is the only seam
    that reaches it. See ``_looks_unbuilt`` in
    ``tests/build/test_import_bootstrap_laziness.py``.
    """
    return os.environ.get("JITTOR_CORE_BUILD_STAMP_PATH") or \
        core_output_path + ".build_stamp.json"


def core_source_signature(root=None):
    """``{relative path: [mtime_ns, size]}`` for every core source file.

    ``root`` overrides the tree that is walked. It exists for the tests: the
    startup configuration on this module is frozen after bootstrap (see
    ``_runtime/state.py``), so ``jittor_path`` can no longer be patched, and a
    walk that can only ever look at the real checkout cannot be shown to
    notice a new or same-size-edited file.

    A walk of ``src/`` and ``backends/`` rather than the individual globs the
    generators use, so that a source or header that did not exist at the last
    build shows up too -- a dependency list recorded from that build can only
    name files that were already there.

    External headers (the toolkit's, Python's, the standard library's) are
    deliberately absent. ``cache_path`` is already partitioned by compiler
    version, Python version and cuda key, so a toolchain change lands in a
    different cache directory and gets a cold build rather than a stale one.
    ACL metadata views also use this check during requests. Independent
    roots are scanned concurrently on ACL, bounded to four host threads per
    call; every invocation still walks and stats every file. No filesystem
    observation or successful validation is retained between calls.
    """
    tree = jittor_path if root is None else root
    roots = [("src", core_root(tree) if root is None else os.path.join(tree, "src"))]
    for backend in ("cpu", "cuda", "acl", "rocm", "corex", "comm"):
        try:
            backend_directory = backend_root(tree, backend)
        except FileNotFoundError:
            continue
        roots.append(("backends/" + backend, backend_directory))

    def scan_root(item):
        top, root_dir = item
        signature = {}
        for directory, _, names in os.walk(root_dir):
            # Only the directory prefix needs normalizing. Repeating relpath
            # for every file re-splits the same absolute roots in hot source
            # checks; each file still gets a fresh stat on every invocation.
            relative = os.path.relpath(directory, root_dir)
            prefix = top if relative == "." else os.path.join(top, relative)
            for name in names:
                path = os.path.join(directory, name)
                try:
                    info = os.stat(path)
                except OSError:
                    continue
                signature[os.path.join(prefix, name)] = \
                    [info.st_mtime_ns, info.st_size]
        return signature

    # Source validation precedes each publication of a writable host alias.
    # Reusing a positive verdict across those accesses would miss external
    # writers. Overlap independent filesystem I/O instead, without adding a
    # persistent pool (or inheritable validation state) to the runtime.
    if len(roots) > 1 and globals().get("build_config") is not None and build_config.backend == "acl":
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(4, len(roots))) as pool:
            parts = list(pool.map(scan_root, roots))
    else:
        parts = map(scan_root, roots)
    signature = {}
    # Preserve root order and propagate worker errors before a result escapes.
    for part in parts:
        signature.update(part)
    return signature


def core_generator_signature():
    """Describe Python code that generates the core translation units.

    These files live outside ``src/`` and ``backends/``, so the source walk used
    by the core stamp cannot see edits to them.  Keep both a cheap stat record
    and a content digest: an editor or checkout normally changes mtime, while
    the digest also catches an in-place same-size/same-mtime replacement.
    Missing files are represented explicitly so a partial installation cannot
    accidentally reuse a stamp made by a complete one.
    """
    paths = [
        os.path.abspath(__file__),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "codegen.py"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "compilation.py"),
        os.path.abspath(pyjt_compiler.__file__),
        os.path.abspath(_build_config_api.__file__),
        os.path.abspath(_backend_discovery.__file__),
        os.path.abspath(_backend_resources_api.__file__),
        os.path.join(jittor_path, "_runtime", "flag_policy.py"),
    ]
    records = {}
    for path in paths:
        relative = os.path.relpath(path, jittor_path)
        try:
            info = os.stat(path)
        except OSError:
            records[relative] = None
            continue
        digest = hashlib.sha256()
        try:
            with open(path, "rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
        except OSError:
            records[relative] = None
            continue
        records[relative] = {
            "mtime_ns": info.st_mtime_ns,
            "size": info.st_size,
            "sha256": digest.hexdigest(),
        }
    return {
        "version": CORE_GENERATOR_SIGNATURE_VERSION,
        "files": records,
    }


def core_build_ingredients():
    """Everything besides the sources that the core's compile commands use.

    Kept as the ingredients rather than the assembled command lines because
    assembling those needs the generated pyjt sources, which is one of the
    steps a current build gets to skip.
    """
    return {
        "version": __version__,
        "cc_path": cc_path,
        "cc_type": cc_type,
        "cc_flags": core_cc_flags,
        "opt_flags": opt_flags,
        "lto_flags": lto_flags,
        "nvcc_path": nvcc_path,
        "nvcc_flags": build_env("nvcc_flags", ""),
        "backend_cuda_archs": list(_detected_cuda_archs) if _detected_cuda_archs else [],
        "extension_suffix": extension_suffix,
        "lib_suffix": lib_suffix,
        "has_cuda": int(bool(has_cuda)),
        "has_accelerator": int(bool(has_accelerator)),
        "has_rocm": int(bool(has_rocm)),
        "is_cuda": int(bool(is_cuda)),
        "extra_core_files": list(extra_core_files),
        "backend_sources": [vars(source) for source in build_config.backend_sources],
        "backend_op_roots": list(build_config.backend_op_roots),
        "backend_link_flags": build_config.backend_link_flags,
        "kernel_compiler": build_config.kernel_compiler,
        "kernel_language": build_config.kernel_language,
        "kernel_compile_flags": build_config.kernel_compile_flags,
        "jit_utils_core_files": list(jit_utils_core_files),
        "os_name": os.name,
        "generators": core_generator_signature(),
    }


def _core_output_signature():
    try:
        info = os.stat(core_output_path)
    except OSError:
        return None
    return [info.st_mtime_ns, info.st_size]


def core_build_is_current(signature=None, ingredients=None):
    """True when ``jittor_core`` is already built from exactly these inputs.

    The point of asking is that finding out the expensive way costs about
    0.9 s of every warm import: regenerating headers that come out
    byte-identical, then handing all ~180 compile commands to a 16-process
    pool so each worker can hash a dependency closure and report that there
    is nothing to do.

    Deliberately conservative in one direction only. A mismatch means "build",
    and building re-runs the full per-file check that was always there, so a
    stamp that is wrong about being stale costs time and nothing else. The one
    way to be wrong in the other direction is to edit a file without changing
    either its size or its nanosecond mtime, which no editor, compiler or
    ``git checkout`` does.
    """
    stamp = None
    try:
        with open(core_build_stamp_path(), "r", encoding="utf8") as handle:
            stamp = json.load(handle)
    except (OSError, ValueError):
        return False
    if not isinstance(stamp, dict):
        return False
    if stamp.get("stamp_version") != CORE_BUILD_STAMP_VERSION:
        return False
    if stamp.get("output") != _core_output_signature():
        return False
    if stamp.get("ingredients") != (ingredients or core_build_ingredients()):
        return False
    if stamp.get("sources") != (signature or core_source_signature()):
        return False
    if not isinstance(stamp.get("files"), list):
        return False
    return stamp


def _write_core_build_stamp(signature, ingredients, compile_order):
    """Record what the core was just built from.

    Written to a temporary name and renamed into place: a reader that arrives
    mid-write must see either the old stamp or the new one, never a truncated
    file that json would reject and that would silently cost the next import
    a full rebuild.
    """
    stamp = {
        "stamp_version": CORE_BUILD_STAMP_VERSION,
        "output": _core_output_signature(),
        "ingredients": ingredients,
        "sources": signature,
        "files": list(compile_order),
    }
    if stamp["output"] is None:
        return
    temporary = core_build_stamp_path() + ".tmp." + str(os.getpid())
    try:
        with open(temporary, "w", encoding="utf8") as handle:
            json.dump(stamp, handle)
        os.replace(temporary, core_build_stamp_path())
    except OSError as error:
        # A read-only or full cache directory must not stop an import that
        # otherwise succeeded; the cost is that the next import checks the
        # expensive way again.
        LOG.v("could not write core build stamp: %s" % error)
        try:
            os.remove(temporary)
        except OSError:
            pass


class BuildNotAllowed(Exception):
    """Raised instead of compiling when builds are not allowed.

    ``import jittor`` is supposed to load a build, not produce one, but for
    most of Jittor's history the difference was invisible: a cache that did
    not match compiled for forty seconds to several minutes and said so only
    through progress lines. There was no way for a deployment to state "this
    import must not build" and be told when it was about to.

    ``JITTOR_NO_BUILD=1`` is that statement. Under it, anything that would
    have to compile raises this instead, naming the explicit entry point that
    is allowed to build. Offline and read-only installations are the reason it
    exists: there the compile does not merely cost a minute, it fails a minute
    later for a reason that has nothing to do with the actual problem.
    """


def build_is_allowed():
    """False when ``JITTOR_NO_BUILD`` forbids compiling during this process."""
    return os.environ.get("JITTOR_NO_BUILD", "0") in ("0", "")


def _refuse_build(what):
    raise BuildNotAllowed(
        "JITTOR_NO_BUILD=1 is set, and %s is not built for this "
        "configuration -- importing jittor would have to compile it.\n"
        "Build it once with the explicit entry point:\n"
        "    python -m jittor_utils.bootstrap\n"
        "then import with the same JITTOR_HOME and the same build flags "
        "(nvcc_path, cc_flags, nvcc_flags), because each combination gets "
        "its own cache directory.\n"
        "cache_path: %s" % (what, cache_path))


#: Stamp version for build products other than the core. Independent of the
#: core's, so either can change meaning without invalidating the other's.
PRODUCT_BUILD_STAMP_VERSION = 1

_SOURCE_EXTENSIONS = (".h", ".hpp", ".cuh", ".inc", ".cc", ".cpp", ".cu", ".c")


def build_core(force=False):
    """Generate the core's sources and compile ``jittor_core``.

    The single entry point for turning ``src/**`` into the core extension:
    the flag and test scanners, the op-maker header, the pyjt bindings, the
    compile order, and the compile itself. It used to be nine hundred lines
    of module body with no name, which is why "does importing jittor build
    anything" had no answer short of reading all of it.

    Returns True if it built, False if the stamp said the build was already
    current -- in which case nothing was generated, no compiler ran, and the
    only cost was stat()ing the source tree.
    """
    global files
    signature = core_source_signature()
    ingredients = core_build_ingredients()

    if not force:
        stamp = core_build_is_current(signature, ingredients)
        if stamp:
            files = stamp["files"]
            LOG.v("core build is current, skipping generation and compile")
            return False
        if not build_is_allowed():
            _refuse_build("jittor_core")

    gen_jit_flags()
    gen_jit_tests()
    op_headers = sorted(glob.glob(core_root(jittor_path)+"/ops/**/*op.h", recursive=True))
    for op_root in build_config.backend_op_roots:
        op_headers += sorted(glob.glob(os.path.join(op_root, "**/*op.h"), recursive=True))
    jit_src = gen_jit_op_maker(op_headers)
    LOG.vvvv(jit_src)
    with open(os.path.join(cache_path, "gen", "jit_op_maker.h"), 'w', encoding='utf8') as f:
        f.write(jit_src)
    # gen pyjt
    pyjt_gen_src = pyjt_compiler.compile(cache_path, jittor_path)

    # initialize order:
    # 1. registers
    # 2. generate source
    # 3. op_utils
    # 4. other
    files2 = pyjt_gen_src
    files4 = glob.glob(core_root(jittor_path)+"/**/*.cc", recursive=True)
    # Companion templates are consumed by OpCompiler, never by the host build.
    files4 = [f for f in files4 if not f.endswith(".jit.cc")]
    # Keep the historical "src/..." spelling: at_beginning/at_last and
    # jit_utils_core_files below are matched with list.remove, which compares
    # strings. 4.15 moved the core out of jittor_path, so the old
    # f[len(jittor_path)+1:] slice would produce garbage; relpath against
    # core_root reproduces exactly the same names, and _source_path maps them
    # back to wherever the core now lives.
    files4 = [os.path.join("src", os.path.relpath(f, core_root(jittor_path)))
              for f in files4]
    indexing_schedule_source = os.path.join(
        backend_root(jittor_path, "cuda"), "kernels", "core", "indexing_schedule_codegen.cc")
    files4.append(indexing_schedule_source)
    if has_accelerator:
        files4 += [path for path in sorted(glob.glob(os.path.join(
            backend_root(jittor_path, "cuda"), "kernels", "core", "*_codegen.cc")))
            if path != indexing_schedule_source]
    for op_root in build_config.backend_op_roots:
        files4 += [path for path in sorted(glob.glob(os.path.join(op_root, "**/*.cc"), recursive=True))
                   if not path.endswith(".jit.cc")]
    at_beginning = [
        "src/ops/op_utils.cc",
        "src/ops/op_register.cc",
        "src/runtime/init.cc",
        "src/core/event_queue.cc",
        "src/mem/allocator/sfrl_allocator.cc",
        "src/mem/allocator.cc",
        "src/type/nano_string.cc",
    ]
    at_last = [
        "src/runtime/profiler/profiler.cc",
        "src/core/executor.cc",
    ]
    if os.name == 'nt':
        at_beginning = [ x.replace('/','\\') for x in at_beginning ]
        at_last = [ x.replace('/','\\') for x in at_last ]
    for i in range(len(at_beginning)):
        files4.remove(at_beginning[i])
        files4.insert(i, at_beginning[i])
    for v in at_last:
        files4.remove(v)
        files4.append(v)
    registers = [ name for name in files4 if "register" in name ]
    for name in registers: files4.remove(name)
    files = registers + files2 + files4
    files += extra_core_files
    for file in jit_utils_core_files:
        files.remove(file)
    LOG.vv("compile order:", files)

    # Everything a build needs, checked once and reported together -- but only
    # when there is actually a build to do. These preconditions used to be
    # checked in whatever order the module-level code ran in, so a user
    # missing three of them found out one `pip install` at a time, paying a
    # cold build between each.
    if not os.path.isfile(core_output_path):
        from jittor_utils import preflight as _preflight
        _preflight.assert_ready(config=build_config)

    try:
        provider_objects = compile_backend_sources(build_config, core_cc_flags+opt_flags+lto_flags)
        compile(cc_path, core_cc_flags+opt_flags+build_config.backend_link_flags,
                files + provider_objects, core_output_name)
    except RuntimeError as error:
        # A build that fails here usually fails for a reason the preconditions
        # above can name. Say all of them, rather than leaving the user with a
        # compiler diagnostic and nothing to act on.
        from jittor_utils import preflight as _preflight
        try:
            _report = _preflight.format_report(_preflight.run_all(config=build_config),
                                               only_problems=True)
        except Exception:
            raise error
        if _report and _report != "all build preconditions satisfied":
            raise RuntimeError("%s\n\nBuild preconditions on this machine:\n%s"
                               % (error, _report))
        raise

    # After the compile, so the stamp records the product that exists now. The
    # signature is the pre-build one on purpose: it is the state the sources
    # were in when this build was decided on, and a source edited *during* the
    # build must leave the stamp stale rather than claim to cover the edit.
    files += [source.path for source in build_config.backend_sources]
    _write_core_build_stamp(signature, ingredients, files)
    return True


if platform.system() == 'Linux':
    from jittor_utils import cuda_wheel as _cuda_wheel
    if cc_type == "g++" and _cuda_wheel.is_jittor_gcc_path(cc_path):
        # Ensure bundled libstdc++.so.6 is loaded before numpy/jittor_core even
        # when Python was started with -S (disabling jittor_gcc.pth).
        try:
            import jittor_gcc._preload  # noqa: F401
        except ImportError:
            _stdcxx = _cuda_wheel.find_jittor_gcc_libstdcxx(cc_path=cc_path)
            if _stdcxx:
                ctypes.CDLL(_stdcxx, os.RTLD_NOW | os.RTLD_GLOBAL)
    libname = {"clang":"omp", "icc":"iomp5", "g++":"gomp"}[cc_type]
    openmp_name = libname
    libname = None
    if cc_type == "g++" and _cuda_wheel.is_jittor_gcc_path(cc_path):
        libname = _cuda_wheel.find_jittor_gcc_openmp(cc_path=cc_path)
    if libname is None:
        libname = ctypes.util.find_library(openmp_name)
    if libname is None and cc_type == "g++":
        libname = _cuda_wheel.find_jittor_gcc_openmp(cc_path=cc_path)
    if libname is None:
        raise RuntimeError(
            f"the OpenMP runtime lib{openmp_name} was not found, and every "
            f"CPU kernel Jittor compiles links against it. Install it "
            f"(libgomp for g++, libomp for clang), install `jittor-gcc` "
            f"(`pip install jittor-gcc --extra-index-url {_cuda_wheel.JITTOR_WHL_INDEX_URL}`), "
            f"or set cc_path to a compiler whose runtime is installed.")
    ctypes.CDLL(libname, os.RTLD_NOW | os.RTLD_GLOBAL)

# NOTE: sw_64 used to disable TLS certificate verification for the whole
# process here. See the note in jittor_utils/__init__.py: use SSL_CERT_FILE or
# certifi instead; nothing jittor does justifies turning it off for the
# application it is imported into.

build_core()
cc_flags += f" -l\"jittor_core{lib_suffix}\" "

if cuda_wheel_stack:
    # jittor_core needs libcudart.so.12/13 by SONAME, and the loader searches
    # LD_LIBRARY_PATH before RUNPATH. Preloading globally binds the wheel's
    # runtime even when a system CUDA sits on LD_LIBRARY_PATH.
    preload_cuda_library("cudart", required=True)

# jittor_core's module init imports numpy's C API. If that is numpy's first
# import, numpy's extension modules and the BLAS they link (numpy wheels ship
# an ILP64 OpenBLAS) are loaded RTLD_GLOBAL under the scope below, and SciPy's
# LP64 OpenBLAS, loaded later, binds its internal symbols to that library:
# LAPACK workspace queries then return garbage ("Too large work array
# required"). Load numpy first, with the process's own dlopen flags.
import numpy as _numpy  # noqa: F401

if _backend_provider is not None and hasattr(_backend_provider, "pre_load_core"):
    _backend_provider.pre_load_core(make_backend_context(build_config))

with jit_utils.import_scope(import_flags):
    import jittor_core as core

flags = core.Flags()

if has_cuda and is_cuda and not hasattr(flags, "cuda_archs"):
    # The core just imported has no CUDA support while this process found nvcc
    # and is about to configure CUDA. The usual cause is a stale CPU-only
    # jittor_core one directory above the CUDA one -- any run that imports
    # Jittor without nvcc builds it there, and it then shadows the CUDA build
    # for every later run that shares the cache. Left unreported, the process
    # keeps going on CPU and every CUDA op fails with "Op ... doesn't have cuda
    # version"; this line would otherwise raise a bare AttributeError. Name the
    # file that actually got imported, which is the one to remove.
    raise RuntimeError(
        "jittor_core was imported from {}, which is built without CUDA "
        "support, but this process found nvcc at {} and expected the CUDA "
        "build in {}. Remove the file named first to stop it shadowing the "
        "CUDA build, or unset nvcc_path to keep running on CPU.".format(
            getattr(core, "__file__", "<unknown>"), nvcc_path, cache_path)
    )

if has_cuda and is_cuda:
    nvcc_flags = " " + build_env("nvcc_flags", "") + " "
    nvcc_flags += convert_nvcc_flags(cc_flags)
    nvcc_version = list(jit_utils.get_int_version(nvcc_path))
    max_arch = _nvcc_max_arch(nvcc_path)
    if max_arch is None:
        max_arch = 86
    if len(flags.cuda_archs):
        raw_archs = [int(a) for a in flags.cuda_archs]
        needs_ptx = any(a > max_arch for a in raw_archs)
        archs = select_cuda_archs(raw_archs, max_arch)
        flags.cuda_archs = archs
        nvcc_flags += cuda_arch_flags(
            archs, include_ptx=(not fast_dev_enabled()) or needs_ptx)


_HEADER_EXTENSIONS = (".h", ".hpp", ".cuh", ".inc")


def _normalize_abi_flags(text):
    """Strip checkout- and JITTOR_HOME-specific paths from compiler flags."""
    parent_cache = os.path.dirname(os.path.normpath(cache_path))
    repo_root = os.path.dirname(core_root(jittor_path))
    pairs = [
        (os.path.normpath(cache_path), "<CACHE_PATH>"),
        (parent_cache, "<PARENT_CACHE_PATH>"),
        (os.path.normpath(jittor_path), "<JITTOR_PATH>"),
        (repo_root, "<REPO_ROOT>"),
    ]
    pairs.sort(key=lambda item: len(item[0]), reverse=True)
    out = text
    for old, new in pairs:
        if old:
            out = out.replace(old, new)
    return out


def core_abi_fingerprint():
    """Content-addressed SHA-256 fingerprint of the core/backend ABI.

    Independent of worktree path and JITTOR_HOME so identical source trees
    with identical toolchains/flags produce the same fingerprint, while any
    edit to any core/backend header or ABI-affecting build flag immediately
    produces a different fingerprint.
    """
    header_entries = []
    roots = [("src", core_root(jittor_path))]
    for backend in ("cpu", "cuda", "acl", "rocm", "corex", "comm"):
        try:
            roots.append(("backends/" + backend, backend_root(jittor_path, backend)))
        except FileNotFoundError:
            continue
    stat_sig = {}
    for top, root_dir in roots:
        for directory, _, names in os.walk(root_dir):
            for name in names:
                if not name.endswith(_HEADER_EXTENSIONS):
                    continue
                path = os.path.join(directory, name)
                rel = os.path.join(top, os.path.relpath(path, root_dir)).replace("\\", "/")
                try:
                    info = os.stat(path)
                except OSError:
                    continue
                stat_sig[rel] = [info.st_mtime_ns, info.st_size]
                header_entries.append((rel, path))
    for gen_name in ("jit_flags.h", "jit_op_maker.h"):
        gen_path = os.path.join(cache_path, "gen", gen_name)
        try:
            info = os.stat(gen_path)
            rel = "gen/" + gen_name
            stat_sig[rel] = [info.st_mtime_ns, info.st_size]
            header_entries.append((rel, gen_path))
        except OSError:
            pass
    header_entries.sort(key=lambda item: item[0])

    gen_sig = core_generator_signature()
    gen_hashes = {
        rel: (rec["sha256"] if isinstance(rec, dict) else None)
        for rel, rec in sorted(gen_sig.get("files", {}).items())
    }
    abi_config = {
        "abi_version": 2,
        "cc_type": cc_type,
        "cc_version": jit_utils.get_version(cc_path),
        "target_arch": jit_utils.target_arch_key(),
        "extension_suffix": extension_suffix,
        "has_cuda": int(bool(has_cuda)),
        "is_cuda": int(bool(is_cuda)),
        "nvcc_version": jit_utils.get_version(nvcc_path) if nvcc_path else "",
        "cuda_archs": list(flags.cuda_archs) if hasattr(flags, "cuda_archs") else [],
        "core_cc_flags": _normalize_abi_flags(core_cc_flags),
        "opt_flags": opt_flags,
        "lto_flags": lto_flags,
        "nvcc_flags": build_env("nvcc_flags", ""),
        "save_mem": jit_utils.save_mem_build_flags(),
        "graph_build_profile": int(
            (os.environ.get("JT_GRAPH_BUILD_PROFILE") or "").strip() not in ("", "0")),
        "fast_dev": int(fast_dev_enabled()),
        "generators": gen_hashes,
    }
    config_digest = hashlib.sha256(
        json.dumps(abi_config, sort_keys=True, separators=(",", ":")).encode("utf8")
    ).hexdigest()

    cache_file = os.path.join(cache_path, "core_abi.json")
    try:
        with open(cache_file, "r", encoding="utf8") as handle:
            cached = json.load(handle)
        if (isinstance(cached, dict)
                and cached.get("config_digest") == config_digest
                and cached.get("stat_sig") == stat_sig
                and isinstance(cached.get("fingerprint"), str)
                and len(cached["fingerprint"]) == 64):
            return cached["fingerprint"]
    except (OSError, ValueError):
        pass

    hasher = hashlib.sha256()
    hasher.update(config_digest.encode("utf8"))
    hasher.update(b"\n")
    for rel, path in header_entries:
        hasher.update(rel.encode("utf8"))
        hasher.update(b"\0")
        try:
            if rel.startswith("gen/"):
                # Generated headers like gen/jit_op_maker.h embed cache_path and
                # repo_root paths; strip checkout/home paths so identical source
                # trees across worktrees or JITTOR_HOMEs share one ABI fingerprint.
                with open(path, "r", encoding="utf8", errors="replace") as handle:
                    text = _normalize_abi_flags(handle.read())
                hasher.update(text.encode("utf8"))
            else:
                with open(path, "rb") as handle:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        hasher.update(chunk)
        except OSError:
            hasher.update(b"<missing>")
        hasher.update(b"\0")
    fingerprint = hasher.hexdigest()

    tmp_file = cache_file + ".tmp." + str(os.getpid())
    try:
        with open(tmp_file, "w", encoding="utf8") as handle:
            json.dump({
                "config_digest": config_digest,
                "stat_sig": stat_sig,
                "fingerprint": fingerprint,
            }, handle)
        os.replace(tmp_file, cache_file)
    except OSError:
        try:
            os.remove(tmp_file)
        except OSError:
            pass
    return fingerprint


def _configure_shared_cache_abi():
    shared = (os.environ.get("JITTOR_SHARED_CACHE") or "").strip()
    stamp_path = os.path.join(cache_path, "core_abi.stamp")
    if not shared and not os.path.isfile(stamp_path):
        return
    fingerprint = core_abi_fingerprint()
    core.set_core_abi_fingerprint(fingerprint)
    try:
        existing = None
        if os.path.isfile(stamp_path):
            with open(stamp_path, "r", encoding="utf8") as handle:
                existing = handle.read().strip()
        if existing != fingerprint:
            tmp_stamp = stamp_path + ".tmp." + str(os.getpid())
            with open(tmp_stamp, "w", encoding="utf8") as handle:
                handle.write(fingerprint + "\n")
            os.replace(tmp_stamp, stamp_path)
    except OSError:
        pass


flags.cc_path = cc_path
flags.cc_type = cc_type
flags.cc_flags = cc_flags + kernel_opt_flags
flags.nvcc_path = nvcc_path
flags.nvcc_flags = nvcc_flags
flags.python_path = python_path
flags.cache_path = cache_path
flags.jittor_path = jittor_path
flags.gdb_path = gdb_path
flags.addr2line_path = addr2line_path
flags.has_pybt = has_pybt
_configure_shared_cache_abi()

build_config = build_config.evolve(
    cc_flags=cc_flags, nvcc_flags=nvcc_flags, is_cuda=bool(is_cuda),
    kernel_flags=kernel_opt_flags,
)

# The accelerator JIT compiler is configured, not inferred from flags: the
# core's `configure_accelerator_compiler` is the only way it learns which
# compiler builds a device kernel. Without this call every accelerator JIT op
# fails with "Accelerator compiler is not configured", which is what an
# unconfigured accelerator looks like from the inside.
if build_config.has_accelerator and build_config.kernel_compiler:
    accelerator_compile_flags = build_config.kernel_compile_flags
    if build_config.kernel_language == "cuda":
        accelerator_compile_flags += nvcc_flags
    elif build_config.kernel_language == "hip":
        # HIP kernels are complete shared libraries too: the SDK flags alone
        # omit the core/generated headers, symbols and shared-library options.
        accelerator_compile_flags += cc_flags + opt_flags + kernel_opt_flags
        accelerator_compile_flags += build_config.backend_link_flags
    core.configure_accelerator_compiler(
        build_config.kernel_compiler,
        accelerator_compile_flags,
        build_config.kernel_language,
        build_config.kernel_source_suffix,
        list(build_config.kernel_flag_filter),
        build_config.kernel_device_link,
    )
jit_utils.configure_module_build(_module_build_services(build_config))

# Hand the one lock descriptor over to C++. Both sides now take flock() on
# this single open file description; before this line the C++ side took a
# POSIX record lock on a descriptor of its own, which excluded neither the
# Python side nor anything else, and whose release was tied to whichever
# descriptor happened to be closed first.
lock.jittor_lock.bind_core(core)
