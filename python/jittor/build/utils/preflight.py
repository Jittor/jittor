# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""One pass over everything a Jittor build needs, reported all at once.

`import jittor` is a build system, and its preconditions used to be checked by
the order the module-level code happened to run in: find a compiler, stop; find
Python headers, stop; find OpenMP, stop. A user missing three of them learns
about them one `pip install` at a time, and each round trip costs another cold
build. Worse, several of the conditions were not checked at all and surfaced
much later as something else -- a full disk as scattered compile failures, an
unreachable mirror as a truncated archive.

So: check everything, report everything, and say for each item whether Jittor
can fix it itself or the user has to.

    python -m jittor_utils.preflight          # human-readable report
    python -m jittor_utils.preflight --json   # same thing for scripts

Nothing here imports jittor or compiles anything; it is safe to run on a
machine where `import jittor` does not work, which is the case it exists for.
"""

from __future__ import print_function

import collections
import ctypes.util
import json
import os
import platform
import shutil
import subprocess
import sys

#: One finding. ``status`` is "ok", "warn" or "fail"; only "fail" stops a
#: build. ``fixable`` says whether Jittor can resolve it without the user
#: doing anything -- that is the difference between "we will download this for
#: you" and "install a compiler".
Result = collections.namedtuple("Result", "name status detail remedy fixable")


def _ok(name, detail):
    return Result(name, "ok", detail, "", False)


def _fail(name, detail, remedy, fixable=False):
    return Result(name, "fail", detail, remedy, fixable)


def _warn(name, detail, remedy, fixable=False):
    return Result(name, "warn", detail, remedy, fixable)


def build_env(name, default=None):
    """A build setting, from ``JT_BUILD_<NAME>`` or its deprecated old name.

    Imported lazily, like everything else this module borrows from
    ``jittor_utils``: it has to keep running on a machine where importing the
    package fails, which is the case it exists for.
    """
    from jittor_utils.env_config import build_env as lookup
    return lookup(name, default)


def check_compiler(cc_path=None):
    """A C++ compiler Jittor can drive."""
    if cc_path is None:
        cc_path = build_env("cc_path") or ""
    if not cc_path and platform.system() == "Linux":
        from jittor_utils import cuda_wheel
        cc_path = cuda_wheel.discover_jittor_gcc() or ""
    if not cc_path:
        for candidate in ("g++", "clang++", "clang", "icc"):
            found = shutil.which(candidate)
            if found:
                cc_path = found
                break
    if not cc_path:
        from jittor_utils import cuda_wheel
        return _fail(
            "c++ compiler", "no g++, clang++ or icc on PATH",
            "install a C++ compiler (Debian/Ubuntu: `apt install g++`; "
            "RHEL/Fedora: `dnf install gcc-c++`; Linux without root: "
            "`pip install jittor-gcc --extra-index-url %s`; macOS: "
            "`xcode-select --install`), or set cc_path to one that is "
            "installed" % cuda_wheel.JITTOR_WHL_INDEX_URL)
    if not os.path.isfile(cc_path) and not shutil.which(cc_path):
        return _fail(
            "c++ compiler", "cc_path=%s does not exist" % cc_path,
            "point cc_path at a compiler that exists, or unset it to let "
            "Jittor search PATH")
    return _ok("c++ compiler", cc_path)


def check_python_headers():
    """``Python.h``, which every compiled Jittor object includes."""
    includes: list = []
    configured = build_env("python_config_path")
    if configured and os.path.isfile(configured):
        try:
            output = subprocess.check_output(
                [configured, "--includes"], stderr=subprocess.STDOUT,
                universal_newlines=True)
            includes.extend(
                token[2:] for token in output.split()
                if token.startswith("-I") and len(token) > 2)
        except (OSError, subprocess.CalledProcessError):
            pass
    import sysconfig
    include = sysconfig.get_paths().get("include")
    if include:
        includes.append(include)
    candidates = list(dict.fromkeys(path for path in includes if path))
    for path in candidates:
        if os.path.isfile(os.path.join(path, "Python.h")):
            return _ok("python headers", os.path.join(path, "Python.h"))
    version = "%d.%d" % (sys.version_info[0], sys.version_info[1])
    return _fail(
        "python headers",
        "Python.h not found in %s" % (candidates or "any known include dir"),
        "install the development headers for this interpreter "
        "(Debian/Ubuntu: `apt install python%s-dev`; conda: the headers ship "
        "with the interpreter, so a missing one means a broken environment). "
        "This must be the headers for %s, not for the system python."
        % (version, sys.executable))


def check_openmp(cc_type=None, cc_path=None):
    """The OpenMP runtime every CPU kernel links against."""
    if platform.system() != "Linux":
        return _ok("openmp", "not required on " + platform.system())
    from jittor_utils import cuda_wheel
    if cc_path is None:
        cc_path = (build_env("cc_path")
                   or cuda_wheel.discover_jittor_gcc()
                   or shutil.which("g++")
                   or "")
    if cc_type is None:
        cc_type = "clang" if "clang" in os.path.basename(cc_path) else "g++"
    library = {"clang": "omp", "icc": "iomp5", "g++": "gomp"}.get(cc_type, "gomp")
    found = None
    if library == "gomp" and cuda_wheel.is_jittor_gcc_path(cc_path):
        found = cuda_wheel.find_jittor_gcc_openmp(cc_path=cc_path)
    if not found:
        found = ctypes.util.find_library(library)
    if not found and library == "gomp":
        found = cuda_wheel.find_jittor_gcc_openmp(cc_path=cc_path)
    if not found:
        return _fail(
            "openmp runtime", "lib%s not found" % library,
            "install it (Debian/Ubuntu: `apt install libgomp1` for g++, "
            "`apt install libomp-dev` for clang; Linux without root: "
            "`pip install jittor-gcc --extra-index-url %s`), or set cc_path "
            "to a compiler whose runtime is installed"
            % cuda_wheel.JITTOR_WHL_INDEX_URL)
    return _ok("openmp runtime", found)


def check_disk_space(path=None, minimum_mb=None):
    """Room for a build. A full disk does not announce itself.

    It surfaces as a truncated object file that the cache records as complete,
    and then as scattered compile failures and segfaults in operators that have
    nothing to do with anything the user changed.
    """
    if path is None:
        from jittor_utils import cache_root
        path = cache_root()
    if minimum_mb is None:
        try:
            minimum_mb = float(os.environ.get("JT_MIN_FREE_SPACE_MB", 512))
        except ValueError:
            minimum_mb = 512.0
    probe = path
    while probe and not os.path.isdir(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    try:
        stat = os.statvfs(probe)
    except (OSError, AttributeError, ValueError):
        return _warn("disk space", "cannot be measured on this filesystem", "")
    free_mb = stat.f_bavail * stat.f_frsize / float(1 << 20)
    detail = "%.0f MB free at %s" % (free_mb, probe)
    remedy = ("free some space, point JITTOR_HOME at a larger filesystem, or "
              "run `python -m jittor_utils.clean_cache core`")
    if free_mb < minimum_mb:
        return _fail("disk space", detail, remedy, fixable=True)
    if free_mb < 2048:
        return _warn("disk space", detail + "; a cold build writes on the "
                     "order of 1 GB", remedy, fixable=True)
    return _ok("disk space", detail)


def _asset_present(asset, cache, mirror):
    from jittor_utils import misc
    _, digest = _digest_of(asset)
    for directory in (cache, mirror):
        if not directory:
            continue
        # The cache keeps each archive in a directory named after the asset
        # (`<cache>/mkl/dnnl_....tgz`); an offline mirror is flat.
        for path in (os.path.join(directory, asset.key, asset.filename),
                     os.path.join(directory, asset.filename)):
            if digest and misc.check_file_exist(path, digest):
                return True
            if not digest and os.path.isfile(path):
                return True
    return False


def _digest_of(asset):
    from jittor_utils import manifest
    return manifest.digest_of(asset)


def _is_executable_file(path):
    return bool(path) and os.path.isfile(path) and bool(shutil.which(path))


def _discover_jtcuda_nvcc():
    """Read-only probe for an already-extracted bundled jtcuda nvcc."""
    from jittor_utils import cache_root, install_cuda, manifest
    jtcuda_root = os.path.join(cache_root(), "jtcuda")
    if not os.path.isdir(jtcuda_root):
        return None
    driver = install_cuda.get_cuda_driver()
    if not driver:
        return None
    if "JTCUDA_VERSION" in os.environ:
        driver = [int(part) for part in os.environ["JTCUDA_VERSION"].split(".")]
    asset = manifest.jtcuda_asset(driver, windows=os.name == "nt")
    if asset is None:
        return None
    nvcc_exe = "nvcc.exe" if os.name == "nt" else "nvcc"
    candidate = os.path.join(jtcuda_root, asset.filename[:-4], "bin", nvcc_exe)
    return candidate if _is_executable_file(candidate) else None


def _local_nvcc_candidates():
    candidates = [_discover_jtcuda_nvcc(), shutil.which("nvcc")]
    if os.name == "posix":
        candidates.extend([
            "/usr/local/cuda/bin/nvcc",
            "/usr/bin/nvcc",
            "/opt/cuda/bin/nvcc",
        ])
    return [c for c in candidates if _is_executable_file(c)]


def _probe_nvcc_version(path):
    """Return nvcc's ``X.Y.Z`` version string, raising ``RuntimeError`` on failure."""
    from jittor_utils import get_version
    try:
        return get_version(path)[1:-1]
    except (RuntimeError, OSError, ValueError):
        raise
    except Exception as error:
        # jittor_utils.run_cmd raises plain Exception on non-zero exit status.
        raise RuntimeError(str(error)) from error


def _is_usable_nvcc(path):
    """True when an auto-discovered nvcc is executable and answers --version."""
    if not _is_executable_file(path):
        return False
    try:
        _probe_nvcc_version(path)
        return True
    except (RuntimeError, OSError, ValueError):
        return False


def _discover_nvcc_state():
    """Read-only nvcc discovery aligned with compiler._discover_cuda_compiler.

    Returns ``(resolved_path, error_message)`` so broken wheel stacks or
    unreadable cache errors surface as structured preflight failures instead of
    silently falling back to another compiler.
    """
    from jittor_utils import cuda_wheel

    nvcc_exe = "nvcc.exe" if os.name == "nt" else "nvcc"
    for env_name in ("CUDA_HOME", "CUDA_PATH"):
        cuda_root = os.environ.get(env_name, "").strip()
        if cuda_root:
            candidate = os.path.join(cuda_root, "bin", nvcc_exe)
            if _is_usable_nvcc(candidate):
                return candidate, None

    wheel_disabled = cuda_wheel._truthy(os.environ.get("JITTOR_CUDA_WHEEL_DISABLE"))
    if not wheel_disabled:
        try:
            if cuda_wheel.has_full_cuda13_stack():
                wheel_nvcc = cuda_wheel.discover_wheel_nvcc()
                if wheel_nvcc and _is_usable_nvcc(wheel_nvcc):
                    return wheel_nvcc, None

            stack = cuda_wheel.inspect_cuda_wheel_stack().stack
            if stack is not None and stack.cuda_major == 12:
                jt_nvcc = cuda_wheel.discover_jittor_nvcc(stack.cuda_version)
                if jt_nvcc and _is_usable_nvcc(jt_nvcc):
                    return jt_nvcc, None
                local_nvcc, _skipped = cuda_wheel.select_local_nvcc(
                    _local_nvcc_candidates(),
                    _probe_nvcc_version,
                    stack.nvcc_max_major,
                )
                if local_nvcc:
                    return local_nvcc, None
                pip_nvcc = cuda_wheel.find_pip_nvcc()
                if pip_nvcc and _is_usable_nvcc(pip_nvcc):
                    return pip_nvcc, None
                if "cuda_cccl" in stack.components:
                    low_major, low_minor = cuda_wheel.STACK_NVCC_MIN
                    return None, (
                        "CUDA 12 pip wheels require local nvcc %d.%d through %d.x "
                        "or %s%s"
                        % (
                            low_major,
                            low_minor,
                            stack.nvcc_max_major,
                            cuda_wheel.CUDA_NVCC_DISTRIBUTION,
                            cuda_wheel.CUDA_NVCC_SPECIFIER,
                        )
                    )

            # Incomplete/conflicting pip wheel stack with a pip nvcc installed:
            # match compiler._discover_cuda_compiler step 3 so check_cuda
            # reports the broken wheel stack instead of silently picking PATH.
            wheel_nvcc = cuda_wheel.discover_jittor_nvcc() or cuda_wheel.discover_wheel_nvcc()
            if wheel_nvcc and _is_usable_nvcc(wheel_nvcc):
                return wheel_nvcc, None
        except (cuda_wheel.CudaWheelError, OSError, ValueError) as error:
            return None, str(error)

    try:
        for candidate in _local_nvcc_candidates():
            if _is_usable_nvcc(candidate):
                return candidate, None
    except (OSError, ValueError) as error:
        return None, str(error)
    return None, None


def _requested_backend(config=None):
    if config is not None:
        return config.backend, None
    from jittor_utils import backend_discovery
    try:
        return backend_discovery.requested_backend(), None
    except RuntimeError as error:
        return None, str(error)


def required_build_assets(config=None):
    """Archives used by the selected bootstrap, not optional lazy libraries."""
    from jittor_utils import manifest
    if config is not None:
        backend = config.backend
        nvcc = config.nvcc_path
    else:
        backend, backend_error = _requested_backend()
        if backend_error:
            return ()
        nvcc = build_env("nvcc_path")
        if nvcc == "":
            return ()
        if backend is None:
            if nvcc is None:
                nvcc, discovery_error = _discover_nvcc_state()
                if discovery_error:
                    return ()
            backend = "cuda" if nvcc else "cpu"
    if backend not in ("cuda", "corex"):
        return ()
    # Explicit empty string disables CUDA compiler discovery.
    if nvcc == "":
        return ()
    # Matches compile_extern.setup_cub: newer SDKs supply CUB themselves.
    if nvcc is None:
        nvcc, discovery_error = _discover_nvcc_state()
        if discovery_error:
            return ()
    if not nvcc:
        return (manifest.CUB,)
    if config is None and not shutil.which(nvcc):
        return ()
    try:
        version = _probe_nvcc_version(nvcc).split(".", 1)[0]
    except (RuntimeError, OSError, ValueError):
        # check_cuda() will report the broken nvcc as a structured FAIL item
        # instead of aborting run_all() before the report is assembled.
        return ()
    return (manifest.CUB,) if int(version) < 11 else ()


def check_third_party(cache=None, mirror=None, assets=None, config=None):
    """Which downloads a cold build still needs, if any."""
    if cache is None:
        from jittor_utils import cache_root
        cache = cache_root()
    if mirror is None:
        mirror = os.environ.get("JITTOR_OFFLINE_PATH") or None
    wanted = required_build_assets(config) if assets is None else tuple(assets)
    missing = [asset.filename for asset in wanted
               if not _asset_present(asset, cache, mirror)]
    if not missing:
        return _ok("third-party archives", "all present, no network needed")
    return _warn(
        "third-party archives", "%d still to download: %s"
        % (len(missing), ", ".join(missing)),
        "they are fetched automatically; to install without a network, run "
        "`nox -s prefetch` on a connected machine and point "
        "JITTOR_OFFLINE_PATH at the directory it fills",
        fixable=True)


def check_network(needed=True, host=None, timeout=5.0):
    """Whether the archive host answers. Skipped when nothing is missing."""
    if not needed:
        return _ok("network", "not needed, every archive is already on disk")
    if host is None:
        from jittor_utils import manifest
        from urllib.parse import urlparse
        host = urlparse(manifest.ASSET_BASE).hostname
    import socket
    try:
        socket.setdefaulttimeout(timeout)
        socket.create_connection((host, 443), timeout=timeout).close()
    except Exception as error:
        return _fail(
            "network", "cannot reach %s: %s" % (host, error),
            "Jittor needs it once, to fetch MKL and cub. On a machine with no "
            "network, run `nox -s prefetch` elsewhere and point "
            "JITTOR_OFFLINE_PATH at the directory it fills",
            fixable=True)
    return _ok("network", "%s reachable" % host)


def check_cuda(nvcc_path=None):
    """nvcc and, if the pip CUDA stack is installed, whether it is coherent."""
    if nvcc_path is None:
        nvcc_path = build_env("nvcc_path")
    if nvcc_path == "":
        return _ok("cuda", "nvcc_path is empty, this is a CPU-only build")
    if nvcc_path is not None:
        resolved = shutil.which(nvcc_path)
        if not resolved:
            problem = ("is not an executable file" if os.path.isfile(nvcc_path)
                       else "does not exist")
            return _fail(
                "cuda", "nvcc_path=%s %s" % (nvcc_path, problem),
                'point JT_BUILD_NVCC_PATH (or nvcc_path) at an nvcc executable '
                'that exists, unset it to let Jittor search, or set it to "" '
                "for a CPU-only build")
        display_path = nvcc_path if os.path.isfile(nvcc_path) else resolved
    else:
        resolved, discovery_error = _discover_nvcc_state()
        if discovery_error:
            return _fail(
                "cuda", discovery_error,
                'reinstall with `pip install "jittor[cuda12]"` or '
                '`pip install "jittor[cu13]"`, or point JT_BUILD_NVCC_PATH at '
                "a working nvcc")
        display_path = resolved
    has_driver = os.path.exists("/proc/driver/nvidia/version")
    if not resolved:
        if not has_driver:
            return _ok("cuda", "no GPU driver and no nvcc, CPU-only build")
        return _warn(
            "cuda", "this machine has an NVIDIA driver but no nvcc was found",
            'install a CUDA wheel stack (`pip install "jittor[cuda12]"` or '
            '`pip install "jittor[cu13]"`), install a system CUDA toolkit '
            'and set CUDA_HOME / put nvcc on PATH, or set JT_BUILD_NVCC_PATH="" '
            "to make the CPU-only build explicit",
            fixable=False)
    from jittor_utils import cuda_wheel
    try:
        version = _probe_nvcc_version(resolved)
    except (RuntimeError, OSError, ValueError) as error:
        return _fail(
            "cuda", "cannot run nvcc at %s: %s" % (display_path, error),
            'point JT_BUILD_NVCC_PATH (or nvcc_path) at a working nvcc '
            'executable, or set it to "" for a CPU-only build')
    results = [_ok("cuda", display_path)]
    try:
        report = cuda_wheel.inspect_cuda_wheel_stack(version, nvcc_path=resolved)
        strict_wheels = cuda_wheel._truthy(os.environ.get("JITTOR_CUDA_WHEEL_STRICT"))
        if report.stack is None and cuda_wheel.is_wheel_nvcc_path(resolved):
            results.append(_fail(
                "cuda pip wheels",
                report.reason or "the CUDA wheel stack is unavailable",
                'reinstall with `pip install "jittor[cuda12]"` or '
                '`pip install "jittor[cu13]"`',
                fixable=True))
        elif report.stack is None and report.reason and (strict_wheels or report.broken):
            results.append(_fail(
                "cuda pip wheels", report.reason,
                'reinstall with `pip install "jittor[cuda12]"` or '
                '`pip install "jittor[cu13]"`, or unset JITTOR_CUDA_WHEEL_STRICT '
                "to fall back to the system CUDA",
                fixable=True))
        elif report.stack is None and report.present:
            results.append(_warn(
                "cuda pip wheels", report.reason,
                "the build falls back to the CUDA on this system; reinstall "
                'with `pip install "jittor[cuda12]"` or '
                '`pip install "jittor[cu13]"` if you want the pip CUDA stack',
                fixable=True))
    except (cuda_wheel.CudaWheelError, OSError, ValueError) as error:
        results.append(_fail(
            "cuda pip wheels",
            "could not be inspected: %s" % error,
            'reinstall with `pip install "jittor[cuda12]"` or '
            '`pip install "jittor[cu13]"`'))
    return results


def check_cache_isolation():
    """Which slot of the cache this process will use.

    The cache directory used to be named after the current git branch, so this
    check warned about git. It no longer is -- switching branches now reuses
    the cache and rebuilds only what changed -- and the remaining thing worth
    reporting is which explicitly named slot is in effect, because two runs
    that must not share a cache have to differ here or in JITTOR_HOME.
    """
    slot = build_env("cache_name")
    if slot:
        return _ok("cache isolation", "cache_name=%s" % slot)
    return _ok("cache isolation",
               "default slot; set cache_name (or JITTOR_HOME) to isolate "
               "concurrent runs from each other")


def run_all(config=None):
    """Every check, in the order a build would hit them."""
    results = []
    backend, backend_error = _requested_backend(config=config)
    if backend_error:
        results.append(_fail("backend", backend_error, "set JT_BACKEND explicitly"))
    results.append(check_compiler(config.cc_path if config is not None else None))
    results.append(check_python_headers())
    results.append(check_openmp(
        config.cc_type if config is not None else None,
        config.cc_path if config is not None else None))
    results.append(check_disk_space())
    third_party = check_third_party(config=config)
    results.append(third_party)
    results.append(check_network(needed=third_party.status != "ok"))
    if backend_error:
        cuda = _ok("cuda", "skipped until backend selection is resolved")
    elif config is not None:
        cuda = (check_cuda(config.nvcc_path) if config.backend == "cuda"
                else _ok("cuda", "not required by selected backend"))
    elif backend not in (None, "cuda"):
        cuda = _ok("cuda", "not required by selected backend (%s)" % backend)
    else:
        cuda = check_cuda()
    results.extend(cuda if isinstance(cuda, list) else [cuda])
    results.append(check_cache_isolation())
    return results


def failures(results):
    return [result for result in results if result.status == "fail"]


def format_report(results, only_problems=False):
    """One message describing everything that is wrong, not just the first."""
    lines = []
    marks = {"ok": "ok  ", "warn": "WARN", "fail": "FAIL"}
    for result in results:
        if only_problems and result.status == "ok":
            continue
        lines.append("%s %-20s %s" % (marks[result.status], result.name,
                                      result.detail))
        if result.remedy:
            who = "Jittor can do this for you" if result.fixable \
                else "needs you"
            lines.append("       -> %s (%s)" % (result.remedy, who))
    if not lines:
        return "all build preconditions satisfied"
    return "\n".join(lines)


def assert_ready(config=None):
    """Raise once, naming every unmet precondition.

    The point is the *once*. Checking these in the order the module-level code
    happens to run means a user missing three of them pays three cold builds to
    find out.
    """
    results = run_all(config=config)
    bad = failures(results)
    if bad:
        raise RuntimeError(
            "Jittor cannot build here. %d precondition(s) are not met:\n%s\n"
            "Run `%s -m jittor_utils.preflight` to see the full report."
            % (len(bad), format_report(results, only_problems=True),
               sys.executable))
    return results


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    results = run_all()
    if "--json" in argv:
        print(json.dumps([result._asdict() for result in results], indent=1))
    else:
        print(format_report(results))
    return 1 if failures(results) else 0


if __name__ == "__main__":
    sys.exit(main())
