"""Explicit GemmEx inference path using the executor's own cuBLAS stream."""
import jittor as jt
from jittor._core.dtypes import dtype_name
from jittor._runtime.backend_libraries import get_library_ops
from jittor.kernels import _has_nvidia_cuda


_HEADER = r"""
#include <cublas_v2.h>
namespace jittor {
cublasHandle_t cublas_bind_stream();
}
"""
_SOURCE = r"""
    float one = 1.f;
    float zero = 0.f;
    cublasHandle_t h = jittor::cublas_bind_stream();
    int k = in0_shape1, m = in1_shape0, n = in0_shape0;
    auto status = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N,
                               m, n, k, &one,
                               in1_p, CUDA_R_16BF, k,
                               in0_p, CUDA_R_16BF, k,
                               &zero, out0_p, CUDA_R_16BF, m,
                               CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    CHECK(status == CUBLAS_STATUS_SUCCESS);
"""


_PAIR_CHECKS = r"""
    CHECK(reinterpret_cast<uintptr_t>(in0_p) % 4 == 0);
    CHECK(reinterpret_cast<uintptr_t>(in1_p) % 4 == 0);
"""


def project(x, weight, *, require_pair_alignment=False):
    if not jt.flags.no_grad:
        raise RuntimeError("cublas_linear requires no_grad")
    if not isinstance(x, jt.Var) or not isinstance(weight, jt.Var):
        raise TypeError("cublas_linear expects two Jittor tensors")
    if (x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1]
            or not x.numel() or not weight.numel()
            or max(*x.shape, *weight.shape) > 2**31 - 1):
        raise ValueError("cublas_linear requires compatible nonempty 2D matrices with int32 dimensions")
    if dtype_name(x.dtype) != "bfloat16" or dtype_name(weight.dtype) != "bfloat16":
        raise TypeError("cublas_linear requires bfloat16 operands")
    if not x._storage_is_contiguous() or not weight._storage_is_contiguous():
        raise ValueError("cublas_linear requires contiguous operands")
    if (not jt.flags.use_cuda or not _has_nvidia_cuda()
            or any(v.placement_backend not in (-1, 1)
                   or v.device_id not in (-1, jt.current_device()) for v in (x, weight))
            or get_library_ops("cublas") is None):
        raise ValueError("cublas_linear requires operands on the current NVIDIA CUDA device with cuBLAS")
    return jt.code([x.shape[0], weight.shape[0]], x.dtype, [x, weight],
                   cuda_header=_HEADER, cuda_src=(_PAIR_CHECKS + _SOURCE if require_pair_alignment else _SOURCE))
