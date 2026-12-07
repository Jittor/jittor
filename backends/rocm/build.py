"""Source-owned ROCm library builds; no compiler or driver side effects."""

from dataclasses import dataclass
from pathlib import Path
import shlex


@dataclass(frozen=True)
class LibraryBuild:
    name: str
    sources: tuple
    include_dirs: tuple
    library_dirs: tuple
    libraries: tuple
    defines: tuple = ()

    @property
    def extra_flags(self):
        args = ["-D" + name for name in self.defines]
        args += ["-I" + path for path in self.include_dirs]
        args += ["-L" + path for path in self.library_dirs]
        args += ["-Wl,-rpath," + path for path in self.library_dirs]
        args += ["-l" + name for name in self.libraries]
        return " " + " ".join(shlex.quote(arg) for arg in args) + " "


_LIBRARIES = {
    "hipfft": (
        "hipfft/hipfft.h", ("hipfft",),
        ("hipfft/hipfft_real_op.h", "hipfft/hipfft_real_op.cc"),
    ),
    "hiprand": (
        "hiprand/hiprand_kernel.h", (),
        ("hiprand/hiprand_random_op.h", "hiprand/hiprand_random_op.cc",
         "hiprand/random.h", "hiprand/random.cu"),
    ),
    "hipblas": (
        "hipblas/hipblas.h", ("hipblas",),
        ("hipblas/hipblas_matmul_op.h", "hipblas/hipblas_matmul_op.cc", "hipblas/gemm_layout.h",
         "hipblas/hipblas_wrapper.h", "hipblas/hipblas_wrapper.cc",
         "hipblas/linear_bias.h", "hipblas/linear_bias.cu",
         "hipblas/hipblas_batched_matmul_op.h", "hipblas/hipblas_batched_matmul_op.cc",
         "hipblas/tiny_batched_matmul.h", "hipblas/tiny_batched_matmul.cu",
         "hipblas/hipblas_sdpa_math_op.h", "hipblas/hipblas_sdpa_math_op.cc",
         "hipblas/sdpa_math.h", "hipblas/sdpa_math.cu",
         "hipblas/hipblas_attention_rows_op.h", "hipblas/hipblas_attention_rows_op.cc",
         "hipblas/hipblas_triton_causal_op.h", "hipblas/hipblas_triton_causal_op.cc",
         "hipblas/hipblas_conv_inference_op.h", "hipblas/hipblas_conv_inference_op.cc",
         "hipblas/convolution.h", "hipblas/convolution.cu",
         "hipblas/rocm_conv3d_op.h", "hipblas/rocm_conv3d_op.cc",
         "hipblas/conv3d_direct.h", "hipblas/conv3d_direct.cu",
         "hipblas/hipblas_capabilities.cc"),
    ),
    "rocprim": (
        "rocprim/device/device_scan.hpp", (),
        ("rocprim/rocprim_cumsum_op.h", "rocprim/rocprim_cumsum_op.cc",
         "rocprim/scan.h", "rocprim/scan.cu", "rocprim/arg_reduce.h", "rocprim/arg_reduce.cu",
         "rocprim/rocm_arg_reduce_op.h", "rocprim/rocm_arg_reduce_op.cc",
         "rocprim/rocprim_argsort_op.h", "rocprim/rocprim_argsort_op.cc",
         "rocprim/argsort.h", "rocprim/argsort.cu", "rocprim/argsort_impl.h",
         "rocprim/argsort_u16.cu", "rocprim/argsort_u32.cu", "rocprim/argsort_u64.cu"),
    ),
}


_OPTIONAL_HIPBLAS_PROVIDERS = (
    (
        (("rocblas", "rocblas/rocblas.h"), ("rocsolver", "rocsolver/rocsolver.h")),
        ("rocsolver", "rocblas"),
        ("rocsolver/rocsolver_utils.h",
         "rocsolver/rocsolver_solve_op.h", "rocsolver/rocsolver_solve_op.cc",
         "rocsolver/rocsolver_svd_op.h", "rocsolver/rocsolver_svd_op.cc"),
        (),
    ),
    (
        (("hipblaslt", "hipblaslt/hipblaslt.h"),),
        ("hipblaslt",),
        ("hipblas/hipblas_linear_bias_op.h", "hipblas/hipblas_linear_bias_op.cc",
         "hipblas/hipblaslt_gemm.h", "hipblas/hipblaslt_gemm.cc"),
        ("HAS_ROCM_HIPBLASLT",),
    ),
    (
        (("MIOpen", "miopen/miopen.h", "miopen"),),
        ("MIOpen",),
        ("miopen/miopen_conv.h", "miopen/miopen_conv.cc",
         "miopen/miopen_conv2d_op.h", "miopen/miopen_conv2d_op.cc",
         "miopen/miopen_conv_transpose2d_op.h", "miopen/miopen_conv_transpose2d_op.cc",
         "miopen/miopen_bn_forward_op.h", "miopen/miopen_bn_forward_op.cc",
         "miopen/miopen_bn_backward_op.h", "miopen/miopen_bn_backward_op.cc",
         "miopen/miopen_rnn_inference_op.h", "miopen/miopen_rnn_inference_op.cc"),
        ("HAS_ROCM_MIOPEN",),
    ),
)


def _resolve_sdk_component(sdk, lib, header, subdir=None):
    sub = subdir or lib
    inc = next((p for p in (sdk / "include", sdk / sub / "include") if (p / header).is_file()), None)
    so = next((p for p in (sdk / "lib", sdk / "lib64", sdk / sub / "lib", sdk / sub / "lib64")
               if (p / ("lib" + lib + ".so")).is_file()), None)
    if inc is None or so is None:
        return None
    return str(inc), str(so)


def library_build(rocm_home, backend_root, name, *, optional=False):
    """Resolve a complete provider or fail before attempting compilation.

    Only providers with native implementations are selectable. MIOpen and RCCL
    must not inherit an apparent implementation by compiling CUDA sources.
    """
    if name not in _LIBRARIES:
        raise NotImplementedError("no native ROCm library provider: " + name)
    header, libraries, relative_sources = _LIBRARIES[name]
    sdk = Path(rocm_home).resolve()
    root = Path(backend_root).resolve() / "libraries"
    include_candidates = (sdk / "include", sdk / name / "include")
    includes = tuple(str(path) for path in include_candidates if (path / header).is_file())
    if not includes:
        if optional:
            return None
        raise RuntimeError("ROCm %s development header is missing under %s: %s"
                           % (name, sdk, header))
    library_dirs = []
    candidates = (sdk / "lib", sdk / "lib64", sdk / name / "lib", sdk / name / "lib64")
    for library in libraries:
        directory = next((path for path in candidates
                          if (path / ("lib" + library + ".so")).is_file()), None)
        if directory is None:
            if optional:
                return None
            raise RuntimeError("ROCm development library lib%s.so is missing under %s"
                               % (library, sdk))
        if str(directory) not in library_dirs:
            library_dirs.append(str(directory))
    # Optional providers (rocSOLVER, hipBLASLt, MIOpen) attach to the hipBLAS
    # extension when present in the SDK; otherwise hipBLAS remains self-contained.
    defines = ()
    if name == "hipblas":
        for deps, extra_libs, extra_sources, extra_defines in _OPTIONAL_HIPBLAS_PROVIDERS:
            resolved = [_resolve_sdk_component(sdk, *dep) for dep in deps]
            if all(item is not None for item in resolved):
                includes += tuple(inc for inc, _ in resolved)
                library_dirs.extend(so for _, so in resolved if so not in library_dirs)
                libraries += extra_libs
                relative_sources += extra_sources
                defines += extra_defines
    sources = tuple(str(root / source) for source in relative_sources)
    for source in sources:
        if not Path(source).is_file():
            raise RuntimeError("ROCm provider source is missing: " + source)
    # HIP headers are shared by all providers, including the header-only rocPRIM.
    includes = tuple(dict.fromkeys((str(sdk / "include"),) + includes + (str(root),)))
    return LibraryBuild(name, sources, includes, tuple(library_dirs), libraries, defines)
