# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************

"""Discover a coherent NVIDIA CUDA component-wheel installation.

Supports both CUDA 12.x component-wheel stacks (separate ``site-packages/nvidia/<pkg>``
prefixes, compiled with a fitting local nvcc 12.2–13.x or the pip CUDA 13 nvcc
fallback + CCCL 2.x) and CUDA 13.x wheel stacks (shared ``site-packages/nvidia/cu13``
toolchain/math prefix plus sibling ``nvidia/cudnn`` and ``nvidia/nccl``).
"""

from __future__ import print_function

import collections
import glob
import hashlib
import os
import re
from typing import Dict, List, Optional, Tuple

try:
    from importlib import metadata as importlib_metadata
except ImportError:  # Python 3.7
    import importlib_metadata


class CudaWheelError(RuntimeError):
    pass


# Keep these matrices in sync with pyproject.toml's CUDA extras.
#
# CUDA 12 components use ranges inside the CUDA 12 family rather than exact
# pins so jittor[cuda12] can co-install with PyTorch 2.5+ (which pins its own
# exact CUDA 12 minor) and so version-specific extras (`cu124`, `cu126`,
# `cu128`, `cu129`) all resolve through the same stack class. CUDA 12 libraries
# preserve SONAME ABI across minor versions, and the stack fingerprint keys the
# compilation cache by the exact installed component versions.
CUDA12_COMPONENTS: Tuple[Tuple[str, str, str, str], ...] = (
    ("cuda_runtime", "nvidia-cuda-runtime-cu12", ">=12.2.140,<13", "nvidia/cuda_runtime"),
    # CUB, Thrust and libcu++ for kernels that include them (argsort, cumsum,
    # where, arg_reduce, ...). Placed ahead of the compiler's own CCCL: CUDA 13
    # nvcc ships CCCL 3, which requires CUDA 13 runtime headers and C++17 and
    # fails to compile against CUDA 12 runtime headers. 12.9.27 is the final
    # CCCL 2.x wheel and works across nvcc 12.2–13.x.
    ("cuda_cccl", "nvidia-cuda-cccl-cu12", "==12.9.27", "nvidia/cuda_cccl"),
    ("cublas", "nvidia-cublas-cu12", ">=12.2.5.6,<13", "nvidia/cublas"),
    ("cuda_nvrtc", "nvidia-cuda-nvrtc-cu12", ">=12.2.140,<13", "nvidia/cuda_nvrtc"),
    # Accepted at runtime from 8.9.7, while jittor[cuda12] / cu12* request >=9
    # so cuDNN fused attention (nvidia-cudnn-frontend >=1.30) is active.
    ("cudnn", "nvidia-cudnn-cu12", ">=8.9.7,<10", "nvidia/cudnn"),
    ("cufft", "nvidia-cufft-cu12", ">=11.0.8.103,<12", "nvidia/cufft"),
    ("curand", "nvidia-curand-cu12", ">=10.3.3.141,<11", "nvidia/curand"),
    ("cusparse", "nvidia-cusparse-cu12", ">=12.1.2.141,<13", "nvidia/cusparse"),
    ("nvjitlink", "nvidia-nvjitlink-cu12", ">=12.2.140,<13", "nvidia/nvjitlink"),
    ("nvtx", "nvidia-nvtx-cu12", ">=12.2.140,<13", "nvidia/nvtx"),
    ("nccl", "nvidia-nccl-cu12", ">=2.18.3,<3", "nvidia/nccl"),
)

#: CUDA 12 components a stack may lack. Without the CCCL 2.x wheel an nvcc 12.x
#: compiles CUB/Thrust with its own CCCL; nvcc 13 requires the wheel. On Windows
#: NVIDIA does not publish NCCL wheels.
CUDA12_OPTIONAL_COMPONENTS = frozenset(("cuda_cccl",))
OPTIONAL_COMPONENTS = CUDA12_OPTIONAL_COMPONENTS

# CUDA 13 core toolchain wheels share ``nvidia/cu13``. Their minor versions
# must match coherently (e.g. all 13.0.x or all 13.4.x) so an unconstrained
# transitive dependency on nvidia-nvvm/crt cannot silently mix minors.
CUDA13_CORE_COMPONENTS: Tuple[Tuple[str, str, str, str], ...] = (
    ("cuda_nvcc", "nvidia-cuda-nvcc", ">=13.0.88,<14", "nvidia/cu13"),
    ("cuda_runtime", "nvidia-cuda-runtime", ">=13.0.96,<14", "nvidia/cu13"),
    ("cuda_crt", "nvidia-cuda-crt", ">=13.0.88,<14", "nvidia/cu13"),
    ("nvvm", "nvidia-nvvm", ">=13.0.88,<14", "nvidia/cu13"),
    ("cccl", "nvidia-cuda-cccl", ">=13.0.85,<14", "nvidia/cu13"),
)

# Backwards-compatible alias for the required CUDA 13 toolchain components.
CUDA13_COMPONENTS = CUDA13_CORE_COMPONENTS

# Optional math/communication wheels for the full CUDA 13 stack
# (`jittor[cu13]` / `jittor[cu130]`). Kept optional at inspection time so a
# minimal toolchain-only CUDA 13 install still resolves cleanly.
CUDA13_MATH_COMPONENTS: Tuple[Tuple[str, str, str, str], ...] = (
    ("cublas", "nvidia-cublas", ">=13.0,<14", "nvidia/cu13"),
    ("cuda_nvrtc", "nvidia-cuda-nvrtc", ">=13.0.88,<14", "nvidia/cu13"),
    ("cudnn", "nvidia-cudnn-cu13", ">=9,<10", "nvidia/cudnn"),
    ("cufft", "nvidia-cufft", ">=12.0,<13", "nvidia/cu13"),
    ("curand", "nvidia-curand", ">=10.4,<11", "nvidia/cu13"),
    ("cusparse", "nvidia-cusparse", ">=12.6,<13", "nvidia/cu13"),
    ("nvjitlink", "nvidia-nvjitlink", ">=13.0.88,<14", "nvidia/cu13"),
    ("nvtx", "nvidia-nvtx", ">=13.0,<14", "nvidia/cu13"),
    ("nccl", "nvidia-nccl-cu13", ">=2.27,<3", "nvidia/nccl"),
)

CUDA13_ALL_COMPONENTS: Tuple[Tuple[str, str, str, str], ...] = (
    CUDA13_CORE_COMPONENTS + CUDA13_MATH_COMPONENTS
)
CUDA13_OPTIONAL_COMPONENTS = frozenset(name for name, _, _, _ in CUDA13_MATH_COMPONENTS)
CUDA13_TOOLCHAIN_MINOR_COMPONENTS = ("cuda_nvcc", "cuda_runtime", "cuda_crt", "nvvm")

# Compilers that build against the CUDA 12 runtime headers above.
STACK_NVCC_MIN = (12, 2)
STACK_NVCC_MAX_MAJOR = 13
STACK_NVCC_MAX_MAJOR_WITHOUT_CCCL = 12

# Standalone pip nvcc (CUDA 13.x; CUDA 12's nvidia-cuda-nvcc-cu12 ships only
# ptxas/nvvm without the nvcc driver executable).
CUDA_NVCC_DISTRIBUTION = "nvidia-cuda-nvcc"
CUDA_NVCC_SPECIFIER = ">=13.0.88,<14"
CUDA_NVCC_RELATIVE_PATH = os.path.join("nvidia", "cu13", "bin", "nvcc")
CUDA_CCCL_DISTRIBUTION = "nvidia-cuda-cccl"
CUDA_CCCL_SPECIFIER = ">=13.0.85,<14"
CUDA_CCCL_RELATIVE_PATH = os.path.join("nvidia", "cu13", "include", "cccl")

# Jittor-provided per-minor CUDA 12 nvcc wheels (built by
# tools/release/build_nvcc_wheel.py) and slim jtnvcc cache entries.
JITTOR_NVCC_MINORS: Tuple[Tuple[int, int], ...] = (
    (12, 9), (12, 8), (12, 6), (12, 4), (12, 2),
)

# Jittor-provided relocatable Linux host C++ compiler wheel (built by
# tools/release/build_gcc_wheel.py).
JITTOR_GCC_DISTRIBUTION = "jittor-gcc"
JITTOR_GCC_RELATIVE_PATH = os.path.join("jittor_gcc", "bin", "g++")
JITTOR_WHL_INDEX_URL = "https://cg.cs.tsinghua.edu.cn/jittor/assets/whl/"


#: The versioned split libraries a cuDNN wheel is made of, by major version.
#: cuDNN 9 renamed every one of them: the six ``<domain>_<infer|train>``
#: libraries became a graph/ops/cnn/adv split plus the engine and heuristic
#: libraries. They are listed in dependency order -- each depends on the ones
#: before it -- because that is the order they have to be loaded in.
CUDNN_SPLIT_LIBRARIES = {
    8: (
        "cudnn_ops_infer", "cudnn_ops_train",
        "cudnn_cnn_infer", "cudnn_cnn_train",
        "cudnn_adv_infer", "cudnn_adv_train",
    ),
    9: (
        "cudnn_graph", "cudnn_ops", "cudnn_cnn", "cudnn_adv",
        "cudnn_heuristic",
        "cudnn_engines_precompiled", "cudnn_engines_runtime_compiled",
    ),
}

#: Supported cuDNN majors, newest last.
CUDNN_MAJORS = tuple(sorted(CUDNN_SPLIT_LIBRARIES))


LIBRARY_COMPONENTS = {
    "cudart": "cuda_runtime",
    "cublas": "cublas",
    "cublasLt": "cublas",
    "nvrtc": "cuda_nvrtc",
    "nvrtc-builtins": "cuda_nvrtc",
    "cudnn": "cudnn",
    "cufft": "cufft",
    "curand": "curand",
    "cusparse": "cusparse",
    "nvJitLink": "nvjitlink",
    "nvToolsExt": "nvtx",
    "nvtx3interop": "nvtx",
    "nccl": "nccl",
}
for _names in CUDNN_SPLIT_LIBRARIES.values():
    for _name in _names:
        LIBRARY_COMPONENTS[_name] = "cudnn"
del _names, _name

#: The NVTX C API (``nvtxRangePushA``, ``nvtxRangePop``, ...) as a shared
#: library, either of which works: the nvtx wheel ships libnvToolsExt through
#: CUDA 12.8 and libnvtx3interop (same entry points) from CUDA 12.9 / 13.x.
NVTX_LIBRARIES = ("nvToolsExt", "nvtx3interop")


#: What has to be loaded, in order, before the named library. cuDNN's entry
#: depends on its major version, so it is built per stack by
#: ``CudaWheelStack.preload_order`` rather than listed here.
PRELOAD_ORDER = {
    "cudart": ("cudart",),
    "cublas": ("cublasLt", "cublas"),
    "cufft": ("cudart", "cufft"),
    "curand": ("cudart", "curand"),
    "cusparse": ("cudart", "nvJitLink", "cusparse"),
    "nvToolsExt": ("nvToolsExt",),
    "nvtx3interop": ("nvtx3interop",),
    "nccl": ("cudart", "nccl"),
}

#: What cuDNN needs loaded before its own split libraries.
CUDNN_PRELOAD_PREFIX = ("cudart", "cublasLt", "cublas", "nvrtc")


def cudnn_preload_order(cudnn_major):
    """Everything to load before calling into cuDNN `cudnn_major`, in order."""
    return (CUDNN_PRELOAD_PREFIX
            + CUDNN_SPLIT_LIBRARIES[cudnn_major]
            + ("cudnn",))


def _specifier_matches(specifier, version):
    """Whether `version` satisfies a comma-separated version specifier.

    ``==`` compares the version string as written, which is what an exact pin
    means: 12.2.140 and 12.2.140.1 are different wheels. The ordering
    operators compare the leading numeric fields, so ``<10`` excludes every
    10.x and ``>=8.9.7`` admits 8.9.7.29.
    """
    actual = _version_tuple(version)
    for clause in specifier.split(","):
        clause = clause.strip()
        for operator in ("==", "!=", ">=", "<=", ">", "<"):
            if clause.startswith(operator):
                wanted = clause[len(operator):].strip()
                break
        else:
            raise CudaWheelError("unparsable version specifier %r" % specifier)
        if operator == "==":
            if str(version) != wanted:
                return False
            continue
        if operator == "!=":
            if str(version) == wanted:
                return False
            continue
        bound = _version_tuple(wanted)
        if operator == ">=" and not actual >= bound:
            return False
        if operator == "<=" and not actual <= bound:
            return False
        if operator == ">" and not actual > bound:
            return False
        if operator == "<" and not actual < bound:
            return False
    return True


def reference_version(specifier):
    """A concrete version satisfying `specifier`; the pin itself when exact.

    Only for callers that need *a* version of a component -- fixtures and
    diagnostics. It is deliberately the lowest accepted version, so a test
    built on it exercises the oldest thing this jittor claims to support.
    """
    for clause in specifier.split(","):
        clause = clause.strip()
        if clause.startswith("=="):
            return clause[2:].strip()
        if clause.startswith(">="):
            return clause[2:].strip()
    raise CudaWheelError("no concrete version in specifier %r" % specifier)


def _natural_version_key(path):
    name = os.path.basename(path)
    return tuple(int(x) for x in re.findall(r"\d+", name))


def _unique_existing(paths):
    output = []
    for path in paths:
        path = os.path.abspath(os.fspath(path))
        if os.path.isdir(path) and path not in output:
            output.append(path)
    return output


def _version_tuple(version):
    return tuple(int(x) for x in re.findall(r"\d+", str(version))[:3])


def _truthy(value):
    return str(value or "").strip().lower() in ("1", "true", "yes", "on")


def _normalized_name(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def _nvcc_relative_path():
    exe = "nvcc.exe" if os.name == "nt" else "nvcc"
    return os.path.join("nvidia", "cu13", "bin", exe)


class CudaWheelStack:
    """Resolved paths and versions for one supported CUDA 12 wheel stack."""

    component_specs: Tuple[Tuple[str, str, str, str], ...] = CUDA12_COMPONENTS

    def __init__(self, components, versions):
        self.components = dict(components)
        self.versions = dict(versions)
        version_text = ";".join(
            "%s=%s" % (name, self.versions.get(name, "absent"))
            for name, _, _, _ in self.component_specs
        )
        digest = hashlib.sha256(version_text.encode("ascii")).hexdigest()[:12]
        self.fingerprint = "pipcu%s_%s" % (
            self.cuda_version.replace(".", ""), digest)

    @property
    def cuda_version(self):
        """``major.minor`` of the CUDA runtime wheel, e.g. ``"12.8"``."""
        parts = _version_tuple(self.versions.get("cuda_runtime", ""))
        if len(parts) >= 2:
            return "%d.%d" % (parts[0], parts[1])
        return "12.2"

    @property
    def cuda_major(self):
        parts = _version_tuple(self.cuda_version)
        return parts[0] if parts else 12

    @property
    def nvcc_max_major(self):
        """The newest nvcc major that builds against this stack."""
        if "cuda_cccl" in self.components:
            return STACK_NVCC_MAX_MAJOR
        return STACK_NVCC_MAX_MAJOR_WITHOUT_CCCL

    @property
    def cudnn_major(self):
        """The cuDNN major version in this stack, which decides its layout."""
        major = _version_tuple(self.versions.get("cudnn", ""))
        return major[0] if major else None

    def component_dir(self, component):
        return self.components.get(component)

    def include_dirs(self, component=None):
        if component is not None:
            roots = [self.component_dir(component)]
        else:
            roots = [self.components.get(name) for name, _, _, _ in self.component_specs]
        return _unique_existing(
            os.path.join(root, "include") for root in roots if root
        )

    def lib_dirs(self, component=None):
        if component is not None:
            roots = [self.component_dir(component)]
        else:
            roots = [self.components.get(name) for name, _, _, _ in self.component_specs]
        return _unique_existing(
            os.path.join(root, "lib") for root in roots if root
        )

    def find_library(self, name, component=None):
        component = component or LIBRARY_COMPONENTS.get(name)
        dirs = self.lib_dirs(component) if component else self.lib_dirs()
        # No macOS branch: NVIDIA publishes no macOS CUDA wheels, so a stack
        # object never exists there to look a .dylib up in.
        if os.name == "nt":
            patterns = (name + "64*.dll", name + "*.dll")
        else:
            patterns = ("lib" + name + ".so", "lib" + name + ".so.*")
        matches = []
        for directory in dirs:
            for pattern in patterns:
                matches.extend(glob.glob(os.path.join(directory, pattern)))
        matches = [os.path.abspath(path) for path in matches if os.path.isfile(path)]
        if not matches:
            return None
        # Prefer the ABI SONAME (for example .so.12) over a patch-version file.
        matches.sort(key=lambda path: (
            os.path.basename(path).count("."),
            len(os.path.basename(path)),
            _natural_version_key(path),
        ))
        return matches[0]

    def linker_flags(self, name):
        path = self.find_library(name)
        if not path:
            raise CudaWheelError("CUDA wheel library lib%s was not found" % name)
        directory = os.path.dirname(path)
        if os.name == "nt":
            return '-L"%s" -l%s' % (directory, name)
        return '-L"%s" -l:%s' % (directory, os.path.basename(path))

    def preload_order(self, name):
        """What to load, in order, before `name`."""
        if name == "cudnn":
            major = self.cudnn_major
            if major in CUDNN_SPLIT_LIBRARIES:
                return cudnn_preload_order(major)
            return ("cudnn",)
        return PRELOAD_ORDER.get(name, (name,))

    def preload_paths(self, name):
        names = self.preload_order(name)
        paths = []
        for dependency in names:
            path = self.find_library(dependency)
            if path and path not in paths:
                paths.append(path)
        return paths

    def owns_path(self, path):
        path = os.path.realpath(os.path.abspath(os.path.expanduser(path)))
        for root in self.components.values():
            try:
                if os.path.commonpath((path, os.path.realpath(root))) == os.path.realpath(root):
                    return True
            except ValueError:
                pass
        return False


class Cuda13WheelStack(CudaWheelStack):
    """Resolved paths and versions for a CUDA 13.x wheel stack."""

    component_specs = CUDA13_ALL_COMPONENTS

    @property
    def cuda_version(self):
        parts = _version_tuple(self.versions.get("cuda_runtime", ""))
        if len(parts) >= 2:
            return "%d.%d" % (parts[0], parts[1])
        return "13.0"

    @property
    def nvcc_max_major(self):
        return 13

    def component_dir(self, component):
        root = super(Cuda13WheelStack, self).component_dir(component)
        if root is not None:
            return root
        if component == "cuda_nvrtc":
            # Optional CUDA 13 NVRTC wheel installs into the selected
            # compiler's shared cu13 prefix even when not listed separately.
            return self.components["cuda_nvcc"]
        if component == "cudnn":
            # NVIDIA's CUDA 13 wheels share nvidia/cu13, while cuDNN ships
            # under sibling nvidia/cudnn. Tie to the selected toolchain prefix
            # instead of mixing libraries from another environment.
            sibling = os.path.join(os.path.dirname(self.components["cuda_nvcc"]), "cudnn")
            return sibling if os.path.isdir(sibling) else None
        if component == "nccl":
            sibling = os.path.join(os.path.dirname(self.components["cuda_nvcc"]), "nccl")
            return sibling if os.path.isdir(sibling) else None
        return None

    def include_dirs(self, component=None):
        paths = super(Cuda13WheelStack, self).include_dirs(component)
        if component is None or component == "cccl":
            paths += _unique_existing([os.path.join(self.components["cccl"], "include", "cccl")])
        return list(dict.fromkeys(paths))

    def preload_order(self, name):
        if name == "cudnn":
            if "cudnn" in self.components and self.cudnn_major in CUDNN_SPLIT_LIBRARIES:
                return cudnn_preload_order(self.cudnn_major)
            # Minimal toolchain-only install with sibling nvidia/cudnn dir:
            # avoid dragging unrelated libraries, but still load any split
            # libraries present alongside libcudnn.
            return ("cudnn",)
        if name in ("cublas", "cufft", "curand", "cusparse", "nccl"):
            component = LIBRARY_COMPONENTS.get(name)
            if component and component in self.components:
                return PRELOAD_ORDER.get(name, (name,))
            return (name,)
        return PRELOAD_ORDER.get(name, (name,))


def nvcc_fits_stack(nvcc_version, max_major=STACK_NVCC_MAX_MAJOR):
    """Whether an nvcc of this version can build against a CUDA 12 stack."""
    version = _version_tuple(nvcc_version)
    return (len(version) >= 2 and version[:2] >= STACK_NVCC_MIN
            and version[0] <= max_major)


def select_local_nvcc(candidates, version_of, max_major=STACK_NVCC_MAX_MAJOR):
    """The first local nvcc that fits the stack, and why the others did not.

    ``candidates`` are paths in preference order; ``version_of(path)`` returns
    the nvcc version, or raises when that nvcc is unusable here (for example
    it rejects the host compiler). A pip nvcc is not local and is skipped here.
    Returns ``(path or None, [(path, reason), ...])``.
    """
    skipped = []
    seen = set()
    for path in candidates:
        if not path:
            continue
        real = os.path.realpath(path)
        if real in seen:
            continue
        seen.add(real)
        if (is_nvidia_wheel_path(path) or is_nvidia_wheel_path(real)
                or is_jittor_nvcc_path(path) or is_jittor_nvcc_path(real)):
            continue
        if not os.path.isfile(real) or not os.access(real, os.X_OK):
            continue
        try:
            version = version_of(path)
        except (RuntimeError, OSError, ValueError) as error:
            skipped.append((path, str(error)))
            continue
        version_text = ".".join(str(part) for part in _version_tuple(version))
        if nvcc_fits_stack(version_text, max_major):
            return path, skipped
        skipped.append((path, "nvcc %s is outside %d.%d through %d.x" % (
            version_text, STACK_NVCC_MIN[0], STACK_NVCC_MIN[1], max_major)))
    return None, skipped


def discover_wheel_nvcc(distribution=None, require_cccl=False):
    """Find the NVIDIA pip nvcc executable, without overriding an explicit compiler."""
    if os.name not in ("posix", "nt"):
        return None
    distribution = distribution or importlib_metadata.distribution
    try:
        dist = distribution(CUDA_NVCC_DISTRIBUTION)
    except importlib_metadata.PackageNotFoundError:
        return None
    if not _specifier_matches(CUDA_NVCC_SPECIFIER, str(dist.version)):
        raise CudaWheelError(
            "%s%s is required, found %s" % (
                CUDA_NVCC_DISTRIBUTION, CUDA_NVCC_SPECIFIER, dist.version))
    rel = _nvcc_relative_path()
    path = os.path.abspath(os.fspath(dist.locate_file(rel)))
    if not os.path.isfile(path) or (os.name == "posix" and not os.access(path, os.X_OK)):
        raise CudaWheelError(
            "%s does not contain an executable %s" % (CUDA_NVCC_DISTRIBUTION, rel))
    if require_cccl:
        try:
            cccl = distribution(CUDA_CCCL_DISTRIBUTION)
        except importlib_metadata.PackageNotFoundError:
            raise CudaWheelError(
                "%s is installed but %s%s is not; reinstall jittor[cuda12] or jittor[cu13]" % (
                    CUDA_NVCC_DISTRIBUTION, CUDA_CCCL_DISTRIBUTION, CUDA_CCCL_SPECIFIER))
        if not _specifier_matches(CUDA_CCCL_SPECIFIER, str(cccl.version)):
            raise CudaWheelError(
                "%s%s is required, found %s" % (
                    CUDA_CCCL_DISTRIBUTION, CUDA_CCCL_SPECIFIER, cccl.version))
        cccl_dir = os.path.abspath(os.fspath(cccl.locate_file(CUDA_CCCL_RELATIVE_PATH)))
        if not os.path.isdir(cccl_dir):
            raise CudaWheelError(
                "%s==%s does not contain %s" % (
                    CUDA_CCCL_DISTRIBUTION, cccl.version, CUDA_CCCL_RELATIVE_PATH))
    return path


def discover_jittor_nvcc(cuda_version=None, distribution=None, cache_home=None):
    """Find a Jittor-provided per-version ``jittor-nvcc-cu<MM>`` wheel or slim
    ``jtnvcc`` cache entry matching ``cuda_version`` (e.g. ``"12.8"``).

    When ``cuda_version`` is provided, the exact minor package
    (``jittor-nvcc-cu128``) is preferred over other installed CUDA 12 minors.
    """
    if os.name not in ("posix", "nt"):
        return None
    distribution = distribution or importlib_metadata.distribution
    exe = "nvcc.exe" if os.name == "nt" else "nvcc"

    requested: Optional[Tuple[int, int]] = None
    if cuda_version:
        parsed = _version_tuple(cuda_version)
        if len(parsed) >= 2:
            requested = (parsed[0], parsed[1])

    candidate_minors: List[Tuple[int, int]] = []
    if requested is not None and requested[0] == 12:
        candidate_minors.append(requested)
    for pair in JITTOR_NVCC_MINORS:
        if pair not in candidate_minors:
            candidate_minors.append(pair)

    for major, minor in candidate_minors:
        tag = "cu%d%d" % (major, minor)
        dist_name = "jittor-nvcc-" + tag
        try:
            dist = distribution(dist_name)
        except importlib_metadata.PackageNotFoundError:
            continue
        actual_ver = _version_tuple(str(dist.version))
        if len(actual_ver) < 2 or actual_ver[:2] != (major, minor):
            raise CudaWheelError(
                "%s requires nvcc %d.%d.x, found %s" % (
                    dist_name, major, minor, dist.version))
        rel = os.path.join("jittor_nvcc", tag, "bin", exe)
        path = os.path.abspath(os.fspath(dist.locate_file(rel)))
        if not os.path.isfile(path) or (os.name == "posix" and not os.access(path, os.X_OK)):
            raise CudaWheelError(
                "%s does not contain an executable %s" % (dist_name, rel))
        return path

    # Fallback: slim jtnvcc cache (~/.cache/jittor/jtnvcc/cu12.8/bin/nvcc)
    base_home = cache_home
    if base_home is None:
        base_home = os.environ.get("JITTOR_HOME")
    if not base_home:
        user_home = os.path.expanduser("~")
        cfg_path = os.path.join(user_home, ".cache", "jittor", "config.json")
        configured_home = None
        if os.path.isfile(cfg_path):
            try:
                import json as _json
                with open(cfg_path, "r") as _cfg_file:
                    _cfg = _json.load(_cfg_file)
                if isinstance(_cfg, dict) and isinstance(_cfg.get("JITTOR_HOME"), str) and _cfg["JITTOR_HOME"]:
                    configured_home = _cfg["JITTOR_HOME"]
            except (ValueError, OSError):
                configured_home = None
        base_home = configured_home or user_home
    jtnvcc_root = os.path.join(base_home, ".cache", "jittor", "jtnvcc")
    if os.path.isdir(jtnvcc_root):
        for major, minor in candidate_minors:
            cand = os.path.join(jtnvcc_root, "cu%d.%d" % (major, minor), "bin", exe)
            if os.path.isfile(cand) and (os.name != "posix" or os.access(cand, os.X_OK)):
                return os.path.abspath(cand)
    return None


def find_pip_nvcc(distribution=None):
    """Return the NVIDIA pip nvcc executable with CCCL verified, or ``None``."""
    return discover_wheel_nvcc(distribution=distribution, require_cccl=True)


def requirers_of(dist_name, found_version, distributions=None):
    """Installed packages that require `dist_name` at a stated version that
    `found_version` satisfies -- the ones that plausibly put it there.

    Requirements behind an ``extra`` marker are skipped: metadata does not
    record which extras were installed, so they say nothing about this
    environment. That also skips jittor's own CUDA extras.
    """
    distributions = distributions or importlib_metadata.distributions
    wanted = _normalized_name(dist_name)
    found: List[str] = []
    for dist in distributions():
        for requirement in dist.requires or ():
            spec, _, marker = requirement.partition(";")
            if "extra" in marker:
                continue
            match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(.*)", spec)
            if not match or _normalized_name(match.group(1)) != wanted:
                continue
            version_spec = match.group(2).strip().strip("()").strip()
            if not version_spec:
                continue
            try:
                if not _specifier_matches(version_spec, found_version):
                    continue
            except CudaWheelError:
                pass
            line = "%s %s requires %s%s" % (
                dist.metadata["Name"], dist.version, dist_name, version_spec)
            if line not in found:
                found.append(line)
    return tuple(found)


def _validate_cuda13_stack(stack):
    root = stack.components["cuda_nvcc"]
    core_roots = [stack.components[name] for name, _, _, _ in CUDA13_CORE_COMPONENTS]
    if any(os.path.realpath(path) != os.path.realpath(root) for path in core_roots):
        raise CudaWheelError(
            "CUDA 13 compiler/runtime/CCCL wheels must share one nvidia/cu13 prefix")
    # Ensure compiler/runtime/crt/nvvm belong to the same CUDA 13.x minor
    # release so an unbounded transitive dependency cannot mix minors.
    nvcc_ver = stack.versions["cuda_nvcc"]
    nvcc_minor = _version_tuple(nvcc_ver)[:2]
    for component in CUDA13_TOOLCHAIN_MINOR_COMPONENTS[1:]:
        comp_ver = stack.versions[component]
        if _version_tuple(comp_ver)[:2] != nvcc_minor:
            dist_name = dict((n, d) for n, d, _, _ in CUDA13_CORE_COMPONENTS)[component]
            raise CudaWheelError(
                "CUDA 13 toolchain minor mismatch: %s is %s, expected %d.%d.x to match %s %s" % (
                    dist_name, comp_ver, nvcc_minor[0], nvcc_minor[1],
                    CUDA_NVCC_DISTRIBUTION, nvcc_ver))
    nvcc_rel = os.path.join("bin", "nvcc.exe" if os.name == "nt" else "nvcc")
    required = (
        nvcc_rel, "include/cuda_runtime.h", "include/crt/host_config.h",
        "nvvm/libdevice/libdevice.10.bc",
        "nvvm/bin/cicc.exe" if os.name == "nt" else "nvvm/bin/cicc",
        "lib/x64/cudadevrt.lib" if os.name == "nt" else "lib/libcudadevrt.a",
        "include/cccl/cub/cub.cuh", "include/cccl/thrust/version.h",
        "include/cccl/cuda/std/version",
    )
    for path in required:
        if not os.path.isfile(os.path.join(root, path)):
            raise CudaWheelError("CUDA 13 wheel toolchain is missing %s" % path)
    if not stack.find_library("cudart"):
        raise CudaWheelError("libcudart is missing from the CUDA 13 wheel toolchain")

    # Validate any optional math/comm wheels that are installed.
    optional_headers = {
        "cublas": "cublas.h",
        "cudnn": "cudnn.h",
        "cufft": "cufft.h",
        "curand": "curand.h",
        "cusparse": "cusparse.h",
        "nccl": "nccl.h",
    }
    for component, header in optional_headers.items():
        if component not in stack.components:
            continue
        if not any(os.path.isfile(os.path.join(path, header))
                   for path in stack.include_dirs(component)):
            raise CudaWheelError(
                "%s %s is missing from the NVIDIA wheel" % (component, header))
    optional_libs = {
        "cublas": ("cublas", "cublasLt"),
        "cuda_nvrtc": ("nvrtc", "nvrtc-builtins"),
        "cufft": ("cufft",),
        "curand": ("curand",),
        "cusparse": ("cusparse",),
        "nvjitlink": ("nvJitLink",),
        "nccl": ("nccl",),
    }
    for component, names in optional_libs.items():
        if component not in stack.components:
            continue
        for name in names:
            if not stack.find_library(name):
                raise CudaWheelError(
                    "lib%s is missing from the NVIDIA CUDA 13 wheel stack" % name)
    if "cudnn" in stack.components:
        if stack.cudnn_major not in CUDNN_SPLIT_LIBRARIES:
            raise CudaWheelError(
                "cuDNN %s is not supported; jittor supports cuDNN %s" % (
                    stack.versions.get("cudnn"),
                    " and ".join(str(v) for v in CUDNN_MAJORS)))
        for name in ("cudnn",) + CUDNN_SPLIT_LIBRARIES[stack.cudnn_major]:
            if not stack.find_library(name):
                raise CudaWheelError(
                    "lib%s is missing from the NVIDIA CUDA 13 wheel stack" % name)
    if "nvtx" in stack.components:
        if not any(stack.find_library(name) for name in NVTX_LIBRARIES):
            raise CudaWheelError(
                "neither %s is in the NVIDIA CUDA 13 wheel stack" % " nor ".join(
                    "lib" + name for name in NVTX_LIBRARIES))


def _validate_cuda12_stack(stack):
    required_headers = {
        "cuda_runtime": "cuda_runtime.h",
        "cuda_cccl": os.path.join("cub", "cub.cuh"),
        "cublas": "cublas.h",
        "cudnn": "cudnn.h",
        "cufft": "cufft.h",
        "curand": "curand.h",
        "cusparse": "cusparse.h",
        "nccl": "nccl.h",
    }
    optional = _cuda12_optional_components()
    for component, header in required_headers.items():
        if component in optional and component not in stack.components:
            continue
        if not any(os.path.isfile(os.path.join(path, header))
                   for path in stack.include_dirs(component)):
            raise CudaWheelError(
                "%s %s is missing from the NVIDIA wheel" % (component, header)
            )
    if stack.cudnn_major not in CUDNN_SPLIT_LIBRARIES:
        raise CudaWheelError(
            "cuDNN %s is not supported; jittor supports cuDNN %s"
            % (stack.versions.get("cudnn"),
               " and ".join(str(v) for v in CUDNN_MAJORS)))
    required_libraries = (
        "cudart", "cublas", "cublasLt", "nvrtc", "nvrtc-builtins", "cudnn",
    ) + CUDNN_SPLIT_LIBRARIES[stack.cudnn_major] + (
        "cufft", "curand", "cusparse", "nvJitLink",
    )
    if "nccl" not in optional or "nccl" in stack.components:
        required_libraries = required_libraries + ("nccl",)
    for name in required_libraries:
        if not stack.find_library(name):
            raise CudaWheelError("lib%s is missing from the NVIDIA wheel stack" % name)
    if not any(stack.find_library(name) for name in NVTX_LIBRARIES):
        raise CudaWheelError(
            "neither %s is in the NVIDIA wheel stack" % " nor ".join(
                "lib" + name for name in NVTX_LIBRARIES))


def _cuda12_optional_components():
    if os.name == "nt":
        return CUDA12_OPTIONAL_COMPONENTS | frozenset(("nccl",))
    return CUDA12_OPTIONAL_COMPONENTS


#: What ``inspect_cuda_wheel_stack`` returns.
#:
#: ``stack``     the resolved stack, or None
#: ``reason``    why it is None, in one sentence, or None on success
#: ``present``   how many of the component distributions are installed at all,
#:               at any version
#: ``broken``    the stack resolved completely at accepted versions and then
#:               failed validation (or an incomplete CUDA 13 wheel stack used
#:               with a wheel nvcc)
#: ``requirers`` for a component outside its range, the installed packages
#:               whose requirement the out-of-range version satisfies
CudaWheelReport = collections.namedtuple(
    "CudaWheelReport", "stack reason present broken requirers",
    defaults=((),))


def _has_distribution(distribution, dist_name):
    try:
        distribution(dist_name)
    except importlib_metadata.PackageNotFoundError:
        return False
    return True


def _has_cuda13_math_wheels(distribution):
    for _, dist_name, _, _ in CUDA13_MATH_COMPONENTS:
        if _has_distribution(distribution, dist_name):
            return True
    return False


def _has_cuda12_cccl_wheel(distribution):
    try:
        dist = distribution("nvidia-cuda-cccl-cu12")
    except importlib_metadata.PackageNotFoundError:
        return False
    return _specifier_matches(component_requirement("cuda_cccl")[1], str(dist.version))


def _inspect_cuda12(nvcc_version, distribution, distributions):
    optional_set = _cuda12_optional_components()
    components: Dict[str, str] = {}
    versions: Dict[str, str] = {}
    reason: Optional[str] = None
    requirers: Tuple[str, ...] = ()
    for component, dist_name, specifier, relative_path in CUDA12_COMPONENTS:
        optional = component in optional_set
        try:
            dist = distribution(dist_name)
        except importlib_metadata.PackageNotFoundError:
            if not optional:
                reason = reason or "%s is not installed" % dist_name
            continue
        actual = str(dist.version)
        if optional and not _specifier_matches(specifier, actual):
            continue
        if not _specifier_matches(specifier, actual):
            if reason is None:
                reason = "%s%s is required, found %s" % (
                    dist_name, specifier, actual)
                requirers = requirers_of(dist_name, actual, distributions)
                if requirers:
                    reason += " (%s)" % "; ".join(requirers)
            continue
        root = os.path.abspath(os.fspath(dist.locate_file(relative_path)))
        if not os.path.isdir(root):
            reason = reason or (
                "%s does not contain %s" % (dist_name, relative_path))
            continue
        components[component] = root
        versions[component] = actual

    if reason is not None:
        return CudaWheelReport(
            None, reason, _count_installed(distribution, CUDA12_COMPONENTS),
            False, requirers)
    stack = CudaWheelStack(components, versions)
    try:
        _validate_cuda12_stack(stack)
    except CudaWheelError as error:
        # Every required CUDA 12 wheel is present inside its range and the
        # stack is still unusable.
        return CudaWheelReport(None, str(error), len(components), True)
    if nvcc_version and not nvcc_fits_stack(nvcc_version, stack.nvcc_max_major):
        return CudaWheelReport(
            None,
            "nvcc %s needs %s%s, whose CCCL 2.x builds against the CUDA 12 "
            "runtime headers; install it or use nvcc %d.%d through %d.x" % (
                (nvcc_version,) + component_requirement("cuda_cccl")
                + (STACK_NVCC_MIN[0], STACK_NVCC_MIN[1], stack.nvcc_max_major)),
            len(components), False)
    return CudaWheelReport(stack, None, len(components), False)


def _inspect_cuda13(distribution, nvcc_path, distributions):
    using_system_nvcc = bool(nvcc_path) and not is_nvidia_wheel_path(nvcc_path)
    components: Dict[str, str] = {}
    versions: Dict[str, str] = {}
    reason: Optional[str] = None
    requirers: Tuple[str, ...] = ()
    for component, dist_name, specifier, relative_path in CUDA13_ALL_COMPONENTS:
        optional = component in CUDA13_OPTIONAL_COMPONENTS
        try:
            dist = distribution(dist_name)
        except importlib_metadata.PackageNotFoundError:
            if not optional:
                reason = reason or "%s is not installed" % dist_name
            continue
        actual = str(dist.version)
        if not _specifier_matches(specifier, actual):
            if reason is None:
                reason = "%s%s is required, found %s" % (
                    dist_name, specifier, actual)
                requirers = requirers_of(dist_name, actual, distributions)
                if requirers:
                    reason += " (%s)" % "; ".join(requirers)
            continue
        root = os.path.abspath(os.fspath(dist.locate_file(relative_path)))
        if not os.path.isdir(root):
            reason = reason or (
                "%s does not contain %s" % (dist_name, relative_path))
            continue
        components[component] = root
        versions[component] = actual

    if reason is not None:
        present = _count_installed(distribution, CUDA13_ALL_COMPONENTS)
        is_broken = present > 0 and not using_system_nvcc
        return CudaWheelReport(None, reason, present, is_broken, requirers)
    stack = Cuda13WheelStack(components, versions)
    try:
        _validate_cuda13_stack(stack)
    except CudaWheelError as error:
        return CudaWheelReport(
            None, str(error), len(components), not using_system_nvcc)
    return CudaWheelReport(stack, None, len(components), False)


def has_full_cuda13_stack(distribution=None):
    """Whether a CUDA 13 wheel stack (without a CUDA 12 runtime stack) is installed."""
    if os.name not in ("posix", "nt"):
        return False
    if _truthy(os.environ.get("JITTOR_CUDA_WHEEL_DISABLE")):
        return False
    distribution = distribution or importlib_metadata.distribution
    if _has_distribution(distribution, "nvidia-cuda-runtime-cu12") and not _has_cuda13_math_wheels(distribution):
        return False
    if not _has_distribution(distribution, CUDA_NVCC_DISTRIBUTION):
        return False
    return _inspect_cuda13(distribution, None, None).stack is not None


def inspect_cuda_wheel_stack(nvcc_version=None, distribution=None, nvcc_path=None,
                             distributions=None):
    """Resolve the active CUDA 12.x or 13.x wheel stack and explain failures.

    * With ``nvcc`` 12.2–12.x: resolves the CUDA 12 wheel stack.
    * With ``nvcc`` 13.x: prefers the CUDA 12 wheel stack when a CUDA 12
      runtime + CCCL 2.x wheel stack is installed without CUDA 13 math wheels
      (the ``jittor[cuda12]`` / ``jittor[cu12*]`` pip-nvcc-fallback layout);
      otherwise resolves the CUDA 13 wheel stack (or falls back to CUDA 12
      diagnostics if only CUDA 12 wheels are present).
    * With ``nvcc_version=None``: detects whichever wheel stack is installed.

    When ``nvcc_path`` points to a system or ``CUDA_HOME`` compiler (outside
    ``site-packages/nvidia/``), an incomplete or version-mismatched pip wheel
    set is treated as a clean fallback to that system CUDA toolkit rather than
    a broken wheel install.
    """
    if os.name not in ("posix", "nt"):
        return CudaWheelReport(None, None, 0, False)
    if _truthy(os.environ.get("JITTOR_CUDA_WHEEL_DISABLE")):
        return CudaWheelReport(
            None, "JITTOR_CUDA_WHEEL_DISABLE is set", 0, False)

    if nvcc_version is not None:
        parsed = _version_tuple(nvcc_version)
        if len(parsed) < 2 or parsed[:2] < STACK_NVCC_MIN or parsed[0] > STACK_NVCC_MAX_MAJOR:
            return CudaWheelReport(
                None,
                "jittor CUDA wheels require nvcc %d.%d through %d.x, found %s" % (
                    STACK_NVCC_MIN[0], STACK_NVCC_MIN[1], STACK_NVCC_MAX_MAJOR,
                    nvcc_version),
                0, False)
        major = parsed[0]
    else:
        major = None

    distribution = distribution or importlib_metadata.distribution

    if major == 12:
        return _inspect_cuda12(nvcc_version, distribution, distributions)

    if major == 13:
        has_cu12_runtime = _has_distribution(distribution, "nvidia-cuda-runtime-cu12")
        has_cu13_math = _has_cuda13_math_wheels(distribution)
        if has_cu12_runtime and not has_cu13_math and _has_cuda12_cccl_wheel(distribution):
            return _inspect_cuda12(nvcc_version, distribution, distributions)
        has_cu13_core = any(
            _has_distribution(distribution, dist_name)
            for _, dist_name, _, _ in CUDA13_CORE_COMPONENTS
        )
        if has_cu13_core or has_cu13_math:
            return _inspect_cuda13(distribution, nvcc_path, distributions)
        if has_cu12_runtime:
            return _inspect_cuda12(nvcc_version, distribution, distributions)
        return _inspect_cuda13(distribution, nvcc_path, distributions)

    # nvcc_version is None: auto-select whichever wheel stack is installed.
    has_cu12_runtime = _has_distribution(distribution, "nvidia-cuda-runtime-cu12")
    has_cu13_math = _has_cuda13_math_wheels(distribution)
    if has_cu12_runtime and not has_cu13_math:
        return _inspect_cuda12(None, distribution, distributions)
    if has_cu13_math or _has_distribution(distribution, CUDA_NVCC_DISTRIBUTION):
        return _inspect_cuda13(distribution, nvcc_path, distributions)
    return _inspect_cuda12(None, distribution, distributions)


def component_requirement(component):
    """``(distribution, specifier)`` of one of CUDA12_COMPONENTS."""
    for name, dist_name, specifier, _ in CUDA12_COMPONENTS:
        if name == component:
            return dist_name, specifier
    raise KeyError(component)


def _count_installed(distribution, specs=CUDA12_COMPONENTS):
    """How many of the component distributions exist at any version."""
    present = 0
    for _, dist_name, _, _ in specs:
        try:
            distribution(dist_name)
        except importlib_metadata.PackageNotFoundError:
            continue
        present += 1
    return present


def discover_cuda_wheel_stack(nvcc_version=None, distribution=None, strict=None,
                              nvcc_path=None, distributions=None):
    """Return the selected supported wheel stack, or ``None``.

    ``strict`` unset means "raise for a failure that can only be a broken
    pip CUDA install". ``strict=True`` raises for any failure to resolve.
    """
    report = inspect_cuda_wheel_stack(
        nvcc_version, distribution, nvcc_path=nvcc_path,
        distributions=distributions)
    if report.stack is not None:
        return report.stack
    if strict is None:
        strict = report.broken
    if strict and report.reason:
        raise CudaWheelError(report.reason)
    return None


def is_nvidia_wheel_path(path):
    """Whether a path has the standard ``site-packages/nvidia`` layout."""
    if not path:
        return False
    normalized = os.path.abspath(os.path.expanduser(path)).replace("\\", "/")
    return "/site-packages/nvidia/" in normalized + "/"


def is_jittor_nvcc_path(path):
    """Whether a path belongs to a ``jittor-nvcc-cu*`` wheel installation."""
    if not path:
        return False
    normalized = os.path.abspath(os.path.expanduser(path)).replace("\\", "/")
    return "/site-packages/jittor_nvcc/" in normalized + "/"


def is_wheel_nvcc_path(path):
    """Whether ``path`` comes from an NVIDIA or Jittor pip nvcc wheel."""
    return is_nvidia_wheel_path(path) or is_jittor_nvcc_path(path)


def is_jittor_gcc_path(path):
    """Whether ``path`` belongs to a ``jittor-gcc`` wheel installation."""
    if not path:
        return False
    normalized = os.path.abspath(os.path.expanduser(path)).replace("\\", "/")
    return "/jittor_gcc/" in normalized + "/"


def discover_jittor_gcc(distribution=None):
    """Return the path to ``jittor_gcc/bin/g++`` if ``jittor-gcc`` is installed."""
    if os.name != "posix":
        return None
    distribution = distribution or importlib_metadata.distribution
    try:
        dist = distribution(JITTOR_GCC_DISTRIBUTION)
    except importlib_metadata.PackageNotFoundError:
        return None
    path = os.path.abspath(os.fspath(dist.locate_file(JITTOR_GCC_RELATIVE_PATH)))
    if not os.path.isfile(path) or not os.access(path, os.X_OK):
        return None
    return path


def jittor_gcc_lib_dir(cc_path=None, distribution=None):
    """Return ``jittor_gcc/lib`` for ``cc_path`` or an installed ``jittor-gcc``."""
    if os.name != "posix":
        return None
    root_cc = cc_path if is_jittor_gcc_path(cc_path) else discover_jittor_gcc(distribution)
    if not root_cc:
        return None
    lib_dir = os.path.abspath(os.path.join(os.path.dirname(root_cc), "..", "lib"))
    if os.path.isdir(lib_dir):
        return lib_dir
    return None


def find_jittor_gcc_openmp(cc_path=None, distribution=None):
    """Return ``jittor_gcc/lib/libgomp.so.1`` when bundled by ``jittor-gcc``."""
    lib_dir = jittor_gcc_lib_dir(cc_path=cc_path, distribution=distribution)
    if not lib_dir:
        return None
    candidate = os.path.join(lib_dir, "libgomp.so.1")
    if os.path.isfile(candidate):
        return candidate
    return None


def find_jittor_gcc_libstdcxx(cc_path=None, distribution=None):
    """Return ``jittor_gcc/<triplet>/lib/libstdc++.so.6`` when bundled."""
    if os.name != "posix":
        return None
    root_cc = cc_path if is_jittor_gcc_path(cc_path) else discover_jittor_gcc(distribution)
    if not root_cc:
        return None
    pkg_root = os.path.abspath(os.path.join(os.path.dirname(root_cc), ".."))
    for pattern in (
        os.path.join(pkg_root, "*-conda-linux-gnu", "lib", "libstdc++.so.6"),
        os.path.join(pkg_root, "lib", "libstdc++.so.6"),
    ):
        matches = sorted(glob.glob(pattern))
        for candidate in matches:
            if os.path.isfile(candidate):
                return candidate
    return None
