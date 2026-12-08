"""Native HIP/ROCm backend provider.

This provider owns the native HIP runtime, hipBLAS/rocPRIM/hipRAND libraries
and FP32 inference kernels with optional native MIOpen convolution acceleration.
Distributed launches use RCCL through the shared NCCL-compatible provider.
"""
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path
from jittor_utils.build_config import BuildConfig, BuildContext, BuildSource
from jittor_utils.backend_resources import backend_root


def _rocm_home():
    return os.path.abspath(os.environ.get("ROCM_HOME") or os.environ.get("ROCM_PATH") or os.environ.get("HIP_PATH") or "/opt/rocm")


def _detect_rocm_archs(home):
    """Return deduplicated target GFX architectures for HIP offload builds.

    Respects JT_ROCM_ARCH / ROCM_ARCH / HIP_OFFLOAD_ARCH overrides:
    - "all" / "default" / "none": omit --offload-arch (toolchain default fatbin)
    - comma/space-separated gfx targets (e.g. "gfx928"): use exact targets
    - unset / "auto": probe rocm_agent_enumerator and filter out gfx000.
    """
    override = (
        os.environ.get("JT_ROCM_ARCH")
        or os.environ.get("ROCM_ARCH")
        or os.environ.get("HIP_OFFLOAD_ARCH")
        or ""
    ).strip()
    if override.lower() in ("all", "default", "none"):
        return ()
    if override and override.lower() != "auto":
        tokens = [t.strip() for t in re.split(r"[,;\s]+", override) if t.strip()]
        return tuple(dict.fromkeys(tokens))
    enumerator = os.path.join(home, "bin", "rocm_agent_enumerator")
    if not os.path.isfile(enumerator):
        enumerator = shutil.which("rocm_agent_enumerator")
    if not enumerator:
        return ()
    try:
        proc = subprocess.run(
            [enumerator], capture_output=True, text=True, timeout=5, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return ()
    if proc.returncode != 0:
        return ()
    archs = []
    for line in proc.stdout.splitlines():
        arch = line.strip()
        if arch.startswith("gfx") and arch != "gfx000" and arch not in archs:
            archs.append(arch)
    return tuple(archs)


def _rocm_offload_arch_flags(archs):
    if not archs:
        return ""
    return " " + " ".join(shlex.quote("--offload-arch=" + arch) for arch in archs)


def _runtime_library(home):
    sdk = Path(home)
    candidates = (sdk / "lib", sdk / "lib64", sdk / "hip/lib", sdk / "hip/lib64")
    runtime = next((path / "libamdhip64.so" for path in candidates
                    if (path / "libamdhip64.so").is_file()), None)
    if runtime is None:
        raise RuntimeError("ROCm runtime library libamdhip64.so is missing under " + str(home))
    return runtime


def _runtime_link_flags(home):
    directory = _runtime_library(home).parent
    return " " + " ".join(shlex.quote(flag) for flag in (
        "-L" + str(directory), "-Wl,-rpath," + str(directory), "-lamdhip64")) + " "


def _cxx17_minimum(flags):
    # ROCm 7.x rocPRIM needs C++17. The effective -std is the last
    # occurrence; keep a user-selected newer standard and GNU dialect.
    standard = None
    for flag in shlex.split(flags):
        match = re.fullmatch(r"--?std=(c\+\+|gnu\+\+)(.+)", flag)
        if match:
            standard = match.groups()
    if standard is None:
        return flags + " -std=c++17"
    dialect, version = standard
    if version in ("98", "03", "0x", "11", "1y", "14"):
        return flags + " -std=" + dialect + "17"
    return flags


def _hip_sdk_version(home):
    header = Path(home) / "include" / "hip" / "hip_version.h"
    if not header.is_file():
        raise RuntimeError("ROCm HIP version header is missing: " + str(header))
    source = header.read_text(encoding="utf-8")
    parts = []
    for name in ("MAJOR", "MINOR", "PATCH"):
        values = re.findall(
            r"^\s*#\s*define\s+HIP_VERSION_" + name
            + r"\s+([0-9]+)\s*(?=$|//|/\*)", source, re.MULTILINE)
        if len(values) != 1:
            raise RuntimeError("ROCm HIP version header must define one numeric HIP_VERSION_"
                               + name + ": " + str(header))
        parts.append(str(int(values[0])))
    return ".".join(parts)


def configure(context: BuildContext) -> BuildConfig:
    config = context.config
    home = _rocm_home()
    hipcc = os.environ.get("hipcc_path") or os.path.join(home, "bin", "hipcc")
    hipcc = shutil.which(hipcc) or (hipcc if os.path.isfile(hipcc) else None)
    if not hipcc:
        raise RuntimeError("ROCm was selected but hipcc is unavailable")
    include = os.path.join(home, "include")
    if not os.path.isdir(include):
        raise RuntimeError("ROCm development headers are missing: " + include)
    hip_version = _hip_sdk_version(home)
    rocm_archs = _detect_rocm_archs(home)
    arch_flags = _rocm_offload_arch_flags(rocm_archs)
    link_flags = _runtime_link_flags(home)
    root = Path(__file__).resolve().parent
    cuda_root = Path(backend_root(context.config.jittor_path, "cuda"))
    sdk_flags = " -D__HIP_PLATFORM_AMD__ -I" + shlex.quote(include)
    cc_flags = config.cc_flags
    if int(hip_version.split(".")[0]) >= 7:
        cc_flags = _cxx17_minimum(cc_flags)
    flags = cc_flags + " -DHAS_CUDA -DIS_ROCM -DHAS_ACCELERATOR" + sdk_flags + " -I" + shlex.quote(str(cuda_root / "include"))
    runtime = root / "runtime" / "driver.cc"
    ops = root / "ops"
    ptds_flag = " -fgpu-default-stream=per-thread"
    return config.evolve(backend="rocm", has_rocm=True, has_cuda=True, is_cuda=False,
        has_accelerator=True, hipcc_path=hipcc, nvcc_path=hipcc, cc_flags=flags,
        nvcc_flags=flags + " -x hip" + ptds_flag + arch_flags, kernel_compiler=hipcc, kernel_language="hip",
        kernel_compile_flags=sdk_flags + " -x hip" + ptds_flag + arch_flags + " --gpu-max-threads-per-block=1024 -include hip/hip_runtime.h -I" + shlex.quote(str(cuda_root / "include")),
        backend_link_flags=config.backend_link_flags + link_flags,
        backend_sources=config.backend_sources + (
            BuildSource(str(runtime), language="hip", flags=flags + ptds_flag),
            BuildSource(str(ops / "multi_tensor_clip.cu"), language="hip",
                        flags=flags + " -std=c++17" + ptds_flag + arch_flags),
        ),
        backend_op_roots=(str(ops),),
        resources=dict(config.resources, rocm_home=home, rocm_runtime=runtime,
                       hip_version=hip_version, rocm_archs=rocm_archs),
        environment=dict(config.environment, use_mkl="0"))


def pre_load_core(context: BuildContext) -> None:
    # Hygon DTK's libamdhip64 is a symlink to libgalaxyhip. On DTK 26.10,
    # loading this runtime as a dependency of the DEEPBIND core and calling
    # hipGetDeviceCount from a C++ static initializer crashes. Complete the
    # runtime's standalone load first, without changing the process env or
    # disabling DEEPBIND for Jittor. Standard AMD HIP keeps its old load order.
    runtime = _runtime_library(context.config.resources["rocm_home"])
    if runtime.resolve().name.startswith("libgalaxyhip.so"):
        context.load_library(str(runtime), os.RTLD_NOW | os.RTLD_GLOBAL)


def install_extern(context: BuildContext) -> bool:
    from .libraries.install import install_libraries
    return bool(install_libraries(context))


def post_process(context: BuildContext) -> None:
    from .libraries.install import install_kernels
    install_kernels()
    from .kernels import install_kernels as install_native_kernels
    install_native_kernels()
    from .kernels.optim import install_kernels as install_optim_kernels
    install_optim_kernels()
