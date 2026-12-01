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


def required_build_assets(config=None):
    """Archives used by the selected bootstrap, not optional lazy libraries."""
    from jittor_utils import manifest, get_version
    if config is not None:
        backend = config.backend
        nvcc = config.nvcc_path
    else:
        backend = os.environ.get("JT_BACKEND")
        nvcc = build_env("nvcc_path")
        if backend is None:
            nvcc = shutil.which("nvcc") if nvcc is None else nvcc
            backend = "cuda" if nvcc else "cpu"
    if backend not in ("cuda", "corex"):
        return ()
    # Matches compile_extern.setup_cub: newer SDKs supply CUB themselves.
    if not nvcc:
        nvcc = shutil.which("nvcc")
    if not nvcc:
        return (manifest.CUB,)
    version = get_version(nvcc).strip("()").split(".", 1)[0]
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
    resolved = nvcc_path or shutil.which("nvcc")
    if not resolved:
        try:
            from jittor_utils import cuda_wheel
            resolved = cuda_wheel.discover_jittor_nvcc() or cuda_wheel.discover_wheel_nvcc()
        except Exception:
            resolved = None
    has_driver = os.path.exists("/proc/driver/nvidia/version")
    if not resolved:
        if not has_driver:
            return _ok("cuda", "no GPU driver and no nvcc, CPU-only build")
        return _warn(
            "cuda", "this machine has an NVIDIA driver but no nvcc on PATH",
            'install a CUDA wheel stack (`pip install "jittor[cuda12]"` or '
            '`pip install "jittor[cu13]"`), install a system CUDA toolkit '
            'and put nvcc on PATH, or set nvcc_path="" to make the CPU-only '
            "build explicit",
            fixable=False)
    results = [_ok("cuda", resolved)]
    try:
        from jittor_utils import cuda_wheel
        from jittor_utils import get_version
        version = get_version(resolved)[1:-1]
        report = cuda_wheel.inspect_cuda_wheel_stack(version, nvcc_path=resolved)
        if report.stack is None and report.present:
            status = _fail if report.broken else _warn
            results.append(status(
                "cuda pip wheels", report.reason,
                "the build falls back to the CUDA on this system; reinstall "
                'with `pip install "jittor[cuda12]"` or '
                '`pip install "jittor[cu13]"` if you want the pip CUDA stack',
                fixable=True))
    except Exception as error:
        results.append(_warn("cuda pip wheels",
                             "could not be inspected: %s" % error, ""))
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
    results.append(check_compiler(config.cc_path if config is not None else None))
    results.append(check_python_headers())
    results.append(check_openmp(
        config.cc_type if config is not None else None,
        config.cc_path if config is not None else None))
    results.append(check_disk_space())
    third_party = check_third_party(config=config)
    results.append(third_party)
    results.append(check_network(needed=third_party.status != "ok"))
    cuda = (check_cuda(config.nvcc_path) if config is not None and config.backend == "cuda"
            else _ok("cuda", "not required by selected backend") if config is not None
            else check_cuda())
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
