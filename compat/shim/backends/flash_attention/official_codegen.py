"""FlashAttention official codegen implementation."""
from __future__ import annotations
from jittor._core.dtypes import dtype_name as _jittor_dtype_name
import pathlib

def _official_stub_source(build_dir: str, root: pathlib.Path) -> str:
    import importlib as _importlib
    _facade = _importlib.import_module(__package__)
    path = _facade.pathlib.Path(build_dir) / "flashattn_jittor_bwd_stubs.cu"
    compiled = _facade._official_compiled_specs(root)
    fwd_lines = []
    split_lines = []
    bwd_lines = []
    for dtype in _facade._OFFICIAL_FLASH_ATTN_DTYPES:
        ctype = "cutlass::half_t" if _jittor_dtype_name(dtype) == "fp16" else "cutlass::bfloat16_t"
        for dim in _facade._OFFICIAL_FLASH_ATTN_HEAD_DIMS:
            for causal in (False, True):
                cbool = "true" if causal else "false"
                if ("fwd", dtype, dim, causal) not in compiled:
                    fwd_lines.append("JT_FLASHATTN_FWD_STUB(%s, %s, %s)" % (ctype, dim, cbool))
                if ("split", dtype, dim, causal) not in compiled:
                    split_lines.append("JT_FLASHATTN_SPLIT_FWD_STUB(%s, %s, %s)" % (ctype, dim, cbool))
                if ("bwd", dtype, dim, causal) not in compiled:
                    bwd_lines.append("JT_FLASHATTN_BWD_STUB(%s, %s, %s)" % (
                        ctype, dim, cbool))

    body = r'''
#include <stdexcept>
#include <cuda_runtime.h>
#include "namespace_config.h"
#include <cutlass/numeric_types.h>
#include "flash.h"

namespace FLASH_NAMESPACE {
template<typename T, int Headdim, bool Is_causal>
void run_mha_fwd_(Flash_fwd_params&, cudaStream_t) {
    throw std::runtime_error("flashattn_jittor official backend was built without this forward kernel; set JITTOR_FLASH_ATTN_HEAD_DIMS=all or include the requested head dimension");
}

template<typename T, int Headdim, bool Is_causal>
void run_mha_fwd_splitkv_dispatch(Flash_fwd_params&, cudaStream_t) {
    throw std::runtime_error("flashattn_jittor official backend was built without this split forward kernel; set JITTOR_FLASH_ATTN_HEAD_DIMS=all or include the requested head dimension");
}

template<typename T, int Headdim, bool Is_causal>
void run_mha_bwd_(Flash_bwd_params&, cudaStream_t) {
    throw std::runtime_error("flashattn_jittor official backend was built without this backward kernel; set JITTOR_FLASH_ATTN_HEAD_DIMS=all or include the requested head dimension");
}

#define JT_FLASHATTN_FWD_STUB(DTYPE, HDIM, CAUSAL) \
template void run_mha_fwd_<DTYPE, HDIM, CAUSAL>(Flash_fwd_params&, cudaStream_t);

#define JT_FLASHATTN_SPLIT_FWD_STUB(DTYPE, HDIM, CAUSAL) \
template void run_mha_fwd_splitkv_dispatch<DTYPE, HDIM, CAUSAL>(Flash_fwd_params&, cudaStream_t);

#define JT_FLASHATTN_BWD_STUB(DTYPE, HDIM, CAUSAL) \
template void run_mha_bwd_<DTYPE, HDIM, CAUSAL>(Flash_bwd_params&, cudaStream_t);

%s
%s
%s
#undef JT_FLASHATTN_FWD_STUB
#undef JT_FLASHATTN_SPLIT_FWD_STUB
#undef JT_FLASHATTN_BWD_STUB
} // namespace FLASH_NAMESPACE
''' % ("\n".join(fwd_lines), "\n".join(split_lines), "\n".join(bwd_lines))
    try:
        old = path.read_text(encoding="utf-8")
    except OSError:
        old = None
    if old != body:
        path.write_text(body, encoding="utf-8")
    return _facade.os.fspath(path)


def _official_packed_source(build_dir: str) -> str:
    import importlib as _importlib
    _facade = _importlib.import_module(__package__)
    path = _facade.pathlib.Path(build_dir) / "flashattn_jittor_packed_fwd.cu"
    body = r'''
#include <algorithm>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cutlass/numeric_types.h>

#include "namespace_config.h"
#include "hardware_info.h"
#include "flash.h"
#include "static_switch.h"

namespace jtorch { namespace detail {
void data_ptrs(std::initializer_list<jtorch::Tensor> tensors, void** out);
}} // namespace jtorch::detail

namespace FLASH_NAMESPACE {

static at::Tensor jt_readonly_tensor(py::handle obj, const char *name) {
    TORCH_CHECK(!obj.is_none(), name, " must be a Jittor Var");
    TORCH_CHECK(::jtorch::detail::is_jittor_var(obj.ptr()), name, " must be a Jittor Var");
    return ::jtorch::detail::tensor_from_pyvar_readonly(obj.ptr());
}

static inline int jt_round_multiple(int x, int m) {
    return (x + m - 1) / m * m;
}

static void jt_run_mha_fwd(Flash_fwd_params &params, cudaStream_t stream) {
    FP16_SWITCH(!params.is_bf16, [&] {
        HEADDIM_SWITCH(params.d, [&] {
            BOOL_SWITCH(params.is_causal, Is_causal, [&] {
                run_mha_fwd_<elem_type, kHeadDim, Is_causal>(params, stream);
            });
        });
    });
}

static void jt_check_cuda(const at::Tensor &x, const char *name) {
    TORCH_CHECK(x.is_cuda(), name, " must be on CUDA");
}

static at::TensorOptions jt_cuda_options(at::ScalarType dtype) {
    return torch::dtype(dtype).device(torch::kCUDA);
}

static void jt_fill_params(
        Flash_fwd_params &params,
        at::ScalarType dtype,
        int batch_size,
        int seqlen_q,
        int seqlen_k,
        int num_heads,
        int num_heads_k,
        int head_size,
        void *q_ptr,
        void *k_ptr,
        void *v_ptr,
        int64_t q_batch_stride,
        int64_t k_batch_stride,
        int64_t v_batch_stride,
        int64_t q_row_stride,
        int64_t k_row_stride,
        int64_t v_row_stride,
        int64_t q_head_stride,
        int64_t k_head_stride,
        int64_t v_head_stride,
        at::Tensor &out,
        void *out_ptr,
        void *cu_seqlens_q,
        void *cu_seqlens_k,
        at::Tensor &softmax_lse,
        void *softmax_lse_ptr,
        float softmax_scale,
        bool is_causal,
        int window_size_left,
        int window_size_right,
        bool unpadded_lse) {
    params = {};
    params.is_bf16 = dtype == torch::kBFloat16;
    params.q_ptr = q_ptr;
    params.k_ptr = k_ptr;
    params.v_ptr = v_ptr;
    params.q_batch_stride = q_batch_stride;
    params.k_batch_stride = k_batch_stride;
    params.v_batch_stride = v_batch_stride;
    params.q_row_stride = q_row_stride;
    params.k_row_stride = k_row_stride;
    params.v_row_stride = v_row_stride;
    params.q_head_stride = q_head_stride;
    params.k_head_stride = k_head_stride;
    params.v_head_stride = v_head_stride;
    params.o_ptr = out_ptr;
    params.o_batch_stride = out.stride(0);
    params.o_row_stride = out.stride(-3);
    params.o_head_stride = out.stride(-2);
    params.p_ptr = nullptr;
    params.softmax_lse_ptr = softmax_lse_ptr;
    params.b = batch_size;
    params.h = num_heads;
    params.h_k = num_heads_k;
    params.h_h_k_ratio = num_heads / num_heads_k;
    params.seqlen_q = seqlen_q;
    params.seqlen_k = seqlen_k;
    params.seqlen_q_rounded = jt_round_multiple(seqlen_q, 128);
    params.seqlen_k_rounded = jt_round_multiple(seqlen_k, 128);
    params.d = head_size;
    params.d_rounded = jt_round_multiple(head_size, head_size <= 128 ? 32 : 64);
    params.cu_seqlens_q = static_cast<int *>(cu_seqlens_q);
    params.cu_seqlens_k = static_cast<int *>(cu_seqlens_k);
    params.scale_softmax = softmax_scale;
    params.scale_softmax_log2 = softmax_scale * M_LOG2E;
    params.p_dropout = 1.f;
    params.p_dropout_in_uint8_t = 255;
    params.rp_dropout = 1.f;
    params.scale_softmax_rp_dropout = softmax_scale;
    if (window_size_left >= seqlen_k) { window_size_left = -1; }
    if (window_size_right >= seqlen_k) { window_size_right = -1; }
    if (is_causal) { window_size_right = 0; }
    params.is_causal = window_size_left < 0 && window_size_right == 0;
    if (window_size_left < 0 && window_size_right >= 0) { window_size_left = seqlen_k; }
    if (window_size_left >= 0 && window_size_right < 0) { window_size_right = seqlen_k; }
    params.window_size_left = window_size_left;
    params.window_size_right = window_size_right;
    params.is_seqlens_k_cumulative = true;
    params.unpadded_lse = unpadded_lse;
    params.num_splits = 1;
    params.total_q = unpadded_lse ? out.size(0) : 0;
}

static void jt_finish_and_run(Flash_fwd_params &params, void *rng_state_ptr) {
    params.rng_state = reinterpret_cast<uint64_t *>(rng_state_ptr);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    jt_run_mha_fwd(params, stream);
}

// A graph-visible Jittor CodeOp owns every input and output allocation. This
// entry only launches the official kernel; it never allocates a Tensor or
// evaluates another lazy graph while an executor is running.
static void jt_raw_dense_fwd(
        void *q, void *k, void *v, void *out, float *lse,
        int b, int m, int n, int h, int hk, int d,
        float scale, bool causal, int wl, int wr, bool bf16, cudaStream_t stream) {
    Flash_fwd_params p = {};
    p.is_bf16 = bf16;
    p.q_ptr = q; p.k_ptr = k; p.v_ptr = v; p.o_ptr = out;
    p.q_batch_stride = int64_t(m) * h * d;
    p.k_batch_stride = p.v_batch_stride = int64_t(n) * hk * d;
    p.o_batch_stride = int64_t(m) * h * d;
    p.q_row_stride = p.o_row_stride = h * d;
    p.k_row_stride = p.v_row_stride = hk * d;
    p.q_head_stride = p.k_head_stride = p.v_head_stride = p.o_head_stride = d;
    p.softmax_lse_ptr = lse;
    p.b = b; p.h = h; p.h_k = hk; p.h_h_k_ratio = h / hk;
    p.seqlen_q = m; p.seqlen_k = n;
    p.seqlen_q_rounded = jt_round_multiple(m, 128);
    p.seqlen_k_rounded = jt_round_multiple(n, 128);
    p.d = d; p.d_rounded = jt_round_multiple(d, d <= 128 ? 32 : 64);
    p.scale_softmax = scale; p.scale_softmax_log2 = scale * M_LOG2E;
    p.p_dropout = 1.f; p.p_dropout_in_uint8_t = 255; p.rp_dropout = 1.f;
    p.scale_softmax_rp_dropout = scale;
    if (wl >= n) wl = -1;
    if (wr >= n) wr = -1;
    if (causal) wr = 0;
    p.is_causal = wl < 0 && wr == 0;
    if (wl < 0 && wr >= 0) wl = n;
    if (wl >= 0 && wr < 0) wr = n;
    p.window_size_left = wl; p.window_size_right = wr;
    p.is_seqlens_k_cumulative = true;
    p.num_splits = 1;
    jt_run_mha_fwd(p, stream);
}

at::Tensor
jt_fwd(py::handle q_obj,
       py::handle k_obj,
       py::handle v_obj,
       float softmax_scale,
       bool is_causal,
       int window_size_left,
       int window_size_right) {
    auto q = jt_readonly_tensor(q_obj, "q");
    auto k = jt_readonly_tensor(k_obj, "k");
    auto v = jt_readonly_tensor(v_obj, "v");
    // Bind the *input's* device, not 0. `at::cuda::CUDAGuard` is how the kernel
    // launch picks its device, so a hardcoded 0 ran the kernel on device 0 while
    // the pointers belonged to another device: index 0 was fine and every
    // non-zero index died with cudaErrorIllegalAddress. The dense entry
    // (csrc/flash_attn/flash_api.cpp) has always guarded with `q.device()`; these
    // packed/direct entries did not. This mirrors it.
    at::cuda::CUDAGuard device_guard{q.device()};
    TORCH_CHECK(q.dim() == 4, "q must be [batch, seqlen_q, heads, dim]");
    TORCH_CHECK(k.dim() == 4 && v.dim() == 4, "k/v must be [batch, seqlen_k, heads, dim]");
    TORCH_CHECK(q.dtype() == torch::kFloat16 || q.dtype() == torch::kBFloat16,
                "q must be fp16 or bf16");
    TORCH_CHECK(k.dtype() == q.dtype(), "k dtype mismatch");
    TORCH_CHECK(v.dtype() == q.dtype(), "v dtype mismatch");
    const int batch_size = q.size(0);
    const int seqlen_q = q.size(1);
    const int seqlen_k = k.size(1);
    const int num_heads = q.size(2);
    const int num_heads_k = k.size(2);
    const int head_size = q.size(3);
    TORCH_CHECK(batch_size == k.size(0) && batch_size == v.size(0), "q/k/v batch mismatch");
    TORCH_CHECK(k.size(1) == v.size(1), "k/v seqlen mismatch");
    TORCH_CHECK(k.size(2) == v.size(2), "k/v heads mismatch");
    TORCH_CHECK(head_size == k.size(3) && head_size == v.size(3), "q/k/v head dim mismatch");
    TORCH_CHECK(num_heads % num_heads_k == 0, "Number of heads in key/value must divide query heads");
    auto opts = jt_cuda_options(q.dtype());
    auto out = torch::empty({batch_size, seqlen_q, num_heads, head_size}, opts);
    auto softmax_lse = torch::empty({batch_size, num_heads, seqlen_q}, opts.dtype(torch::kFloat));
    void *ptrs[5];
    ::jtorch::detail::data_ptrs({q, k, v, out, softmax_lse}, ptrs);
    jt_check_cuda(q, "q");
    jt_check_cuda(k, "k");
    jt_check_cuda(v, "v");
    Flash_fwd_params params;
    jt_fill_params(params, q.dtype(), batch_size, seqlen_q, seqlen_k,
                   num_heads, num_heads_k, head_size,
                   ptrs[0], ptrs[1], ptrs[2],
                   q.stride(0), k.stride(0), v.stride(0),
                   q.stride(1), k.stride(1), v.stride(1),
                   q.stride(2), k.stride(2), v.stride(2),
                   out, ptrs[3], nullptr, nullptr, softmax_lse, ptrs[4], softmax_scale,
                   is_causal, window_size_left, window_size_right, false);
    jt_finish_and_run(params, nullptr);
    return out;
}

static void jt_check_real_contiguous(py::handle obj, const char *name) {
    if (py::hasattr(obj, "_storage_is_contiguous")) {
        TORCH_CHECK(obj.attr("_storage_is_contiguous")().cast<bool>(),
                    name, " must have contiguous storage");
    }
}

static void jt_check_ptr_aligned16(const void *ptr, int64_t numel, const char *name) {
    if (numel > 0) {
        TORCH_CHECK(ptr != nullptr && (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u,
                    name, " data pointer must be 16-byte aligned");
    }
}

static int jt_validate_cu_seqlens(const void *cu_dev_ptr, int batch_size,
                                  int total_tokens, int max_seqlen,
                                  cudaStream_t stream, const char *name) {
    TORCH_CHECK(batch_size >= 0, name, " must have length >= 1");
    TORCH_CHECK(max_seqlen >= 0, name, " max_seqlen must be non-negative");
    TORCH_CHECK(cu_dev_ptr != nullptr, name, " device pointer is null");
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) {
        TORCH_CHECK(cap_status == cudaStreamCaptureStatusNone,
                    name, " cannot be validated during CUDA stream capture");
    }
    std::vector<int32_t> host_cu(static_cast<size_t>(batch_size) + 1u);
    TORCH_CHECK(
        cudaMemcpyAsync(host_cu.data(), cu_dev_ptr,
                        host_cu.size() * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, stream) == cudaSuccess
        && cudaStreamSynchronize(stream) == cudaSuccess,
        "failed to read ", name, " for bounds validation");
    TORCH_CHECK(host_cu[0] == 0, name, " must start at 0");
    for (int i = 0; i < batch_size; ++i) {
        const int32_t start = host_cu[i];
        const int32_t end = host_cu[i + 1];
        TORCH_CHECK(end >= start, name, " must be monotonically non-decreasing");
        TORCH_CHECK(end <= total_tokens, name, " exceeds total token count");
        TORCH_CHECK(end - start <= max_seqlen, name, " segment length exceeds max_seqlen");
    }
    return static_cast<int>(host_cu[batch_size]);
}

__global__ static void jt_fill_f32_value(float *ptr, int64_t n, float val) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        ptr[i] = val;
    }
}

at::Tensor
jt_varlen_fwd(py::handle q_obj,
              py::handle k_obj,
              py::handle v_obj,
              py::handle cu_seqlens_q_obj,
              py::handle cu_seqlens_k_obj,
              int max_seqlen_q,
              int max_seqlen_k,
              float softmax_scale,
              bool is_causal,
              int window_size_left,
              int window_size_right) {
    auto q = jt_readonly_tensor(q_obj, "q");
    auto k = jt_readonly_tensor(k_obj, "k");
    auto v = jt_readonly_tensor(v_obj, "v");
    auto cu_seqlens_q = jt_readonly_tensor(cu_seqlens_q_obj, "cu_seqlens_q");
    auto cu_seqlens_k = jt_readonly_tensor(cu_seqlens_k_obj, "cu_seqlens_k");
    // Bind the *input's* device, not 0. `at::cuda::CUDAGuard` is how the kernel
    // launch picks its device, so a hardcoded 0 ran the kernel on device 0 while
    // the pointers belonged to another device: index 0 was fine and every
    // non-zero index died with cudaErrorIllegalAddress. The dense entry
    // (csrc/flash_attn/flash_api.cpp) has always guarded with `q.device()`; these
    // packed/direct entries did not. This mirrors it.
    at::cuda::CUDAGuard device_guard{q.device()};
    TORCH_CHECK(q.dim() == 3, "q must be [total_q, heads, dim]");
    TORCH_CHECK(k.dim() == 3 && v.dim() == 3, "k/v must be [total_k, heads, dim]");
    TORCH_CHECK(q.dtype() == torch::kFloat16 || q.dtype() == torch::kBFloat16,
                "q must be fp16 or bf16");
    TORCH_CHECK(k.dtype() == q.dtype(), "k dtype mismatch");
    TORCH_CHECK(v.dtype() == q.dtype(), "v dtype mismatch");
    TORCH_CHECK(cu_seqlens_q.dim() == 1 && cu_seqlens_k.dim() == 1,
                "cu_seqlens tensors must be 1D");
    TORCH_CHECK(cu_seqlens_q.dtype() == torch::kInt32 && cu_seqlens_k.dtype() == torch::kInt32,
                "cu_seqlens tensors must be int32");
    jt_check_real_contiguous(q_obj, "q");
    jt_check_real_contiguous(k_obj, "k");
    jt_check_real_contiguous(v_obj, "v");
    jt_check_real_contiguous(cu_seqlens_q_obj, "cu_seqlens_q");
    jt_check_real_contiguous(cu_seqlens_k_obj, "cu_seqlens_k");
    TORCH_CHECK(max_seqlen_q >= 0 && max_seqlen_k >= 0,
                "max_seqlen_q and max_seqlen_k must be non-negative");
    TORCH_CHECK(cu_seqlens_q.numel() >= 1 && cu_seqlens_k.numel() == cu_seqlens_q.numel(),
                "cu_seqlens_q and cu_seqlens_k must have matching length >= 1");
    const int batch_size = cu_seqlens_q.numel() - 1;
    const int total_q = q.size(0);
    const int total_k = k.size(0);
    const int num_heads = q.size(1);
    const int num_heads_k = k.size(1);
    const int head_size = q.size(2);
    TORCH_CHECK(k.size(0) == v.size(0), "k/v total length mismatch");
    TORCH_CHECK(k.size(1) == v.size(1), "k/v heads mismatch");
    TORCH_CHECK(head_size == k.size(2) && head_size == v.size(2), "q/k/v head dim mismatch");
    TORCH_CHECK(head_size > 0 && head_size <= 256 && head_size % 8 == 0,
                "head_size must be a multiple of 8 in (0, 256]");
    TORCH_CHECK(num_heads_k > 0 && num_heads % num_heads_k == 0,
                "Number of heads in key/value must be positive and divide query heads");
    auto opts = jt_cuda_options(q.dtype());
    auto out = torch::empty({total_q, num_heads, head_size}, opts);
    auto softmax_lse = torch::empty({num_heads, total_q}, opts.dtype(torch::kFloat));
    void *ptrs[7];
    ::jtorch::detail::data_ptrs({q, k, v, cu_seqlens_q, cu_seqlens_k,
                                 out, softmax_lse}, ptrs);
    jt_check_cuda(q, "q");
    jt_check_cuda(k, "k");
    jt_check_cuda(v, "v");
    jt_check_cuda(cu_seqlens_q, "cu_seqlens_q");
    jt_check_cuda(cu_seqlens_k, "cu_seqlens_k");
    jt_check_ptr_aligned16(ptrs[0], q.numel(), "q");
    jt_check_ptr_aligned16(ptrs[1], k.numel(), "k");
    jt_check_ptr_aligned16(ptrs[2], v.numel(), "v");
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int used_q = jt_validate_cu_seqlens(
        ptrs[3], batch_size, total_q, max_seqlen_q, stream, "cu_seqlens_q");
    const int used_k = jt_validate_cu_seqlens(
        ptrs[4], batch_size, total_k, max_seqlen_k, stream, "cu_seqlens_k");
    if (batch_size == 0 || num_heads == 0 || total_q == 0 || total_k == 0
            || max_seqlen_q == 0 || max_seqlen_k == 0 || used_q == 0 || used_k == 0) {
        if (out.numel() > 0) {
            cudaMemsetAsync(ptrs[5], 0, (size_t)out.numel() * out.element_size(), stream);
        }
        return out;
    }
    if (used_q < total_q && out.numel() > 0) {
        cudaMemsetAsync(ptrs[5], 0, (size_t)out.numel() * out.element_size(), stream);
    }
    Flash_fwd_params params;
    jt_fill_params(params, q.dtype(), batch_size, max_seqlen_q, max_seqlen_k,
                   num_heads, num_heads_k, head_size,
                   ptrs[0], ptrs[1], ptrs[2],
                   0, 0, 0,
                   q.stride(0), k.stride(0), v.stride(0),
                   q.stride(1), k.stride(1), v.stride(1),
                   out, ptrs[5],
                   ptrs[3],
                   ptrs[4],
                   softmax_lse, ptrs[6], softmax_scale, is_causal,
                   window_size_left, window_size_right, true);
    jt_finish_and_run(params, nullptr);
    return out;
}

at::Tensor
jt_varlen_qkvpacked_fwd(py::handle qkv_obj,
                        py::handle cu_seqlens_obj,
                        int max_seqlen,
                        float softmax_scale,
                        bool is_causal,
                        int window_size_left,
                        int window_size_right) {
    auto qkv = jt_readonly_tensor(qkv_obj, "qkv");
    auto cu_seqlens = jt_readonly_tensor(cu_seqlens_obj, "cu_seqlens");
    // Bind the *input's* device, not 0. `at::cuda::CUDAGuard` is how the kernel
    // launch picks its device, so a hardcoded 0 ran the kernel on device 0 while
    // the pointers belonged to another device: index 0 was fine and every
    // non-zero index died with cudaErrorIllegalAddress. The dense entry
    // (csrc/flash_attn/flash_api.cpp) has always guarded with `q.device()`; these
    // packed/direct entries did not. This mirrors it.
    at::cuda::CUDAGuard device_guard{qkv.device()};
    TORCH_CHECK(qkv.dim() == 4, "qkv must be [total, 3, heads, dim]");
    TORCH_CHECK(qkv.size(1) == 3, "qkv packed dimension must be 3");
    TORCH_CHECK(cu_seqlens.dtype() == torch::kInt32, "cu_seqlens must be int32");
    TORCH_CHECK(qkv.dtype() == torch::kFloat16 || qkv.dtype() == torch::kBFloat16,
                "qkv must be fp16 or bf16");
    TORCH_CHECK(cu_seqlens.dim() == 1 && cu_seqlens.numel() >= 1,
                "cu_seqlens must be 1D with length >= 1");
    TORCH_CHECK(max_seqlen >= 0, "max_seqlen must be non-negative");
    jt_check_real_contiguous(qkv_obj, "qkv");
    jt_check_real_contiguous(cu_seqlens_obj, "cu_seqlens");
    const int batch_size = cu_seqlens.numel() - 1;
    const int total_q = qkv.size(0);
    const int num_heads = qkv.size(2);
    const int head_size = qkv.size(3);
    TORCH_CHECK(head_size > 0 && head_size <= 256 && head_size % 8 == 0, "unsupported head size");
    auto opts = jt_cuda_options(qkv.dtype());
    auto out = torch::empty({total_q, num_heads, head_size}, opts);
    auto softmax_lse = torch::empty({num_heads, total_q}, opts.dtype(torch::kFloat));
    auto rng_state = torch::empty({2}, opts.dtype(torch::kInt64));
    void *ptrs[5];
    ::jtorch::detail::data_ptrs({qkv, cu_seqlens, out, softmax_lse, rng_state}, ptrs);
    jt_check_cuda(qkv, "qkv");
    jt_check_cuda(cu_seqlens, "cu_seqlens");
    jt_check_ptr_aligned16(ptrs[0], qkv.numel(), "qkv");
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int used_q = jt_validate_cu_seqlens(
        ptrs[1], batch_size, total_q, max_seqlen, stream, "cu_seqlens");
    if (batch_size == 0 || num_heads == 0 || total_q == 0 || max_seqlen == 0 || used_q == 0) {
        if (out.numel() > 0) {
            cudaMemsetAsync(ptrs[2], 0, (size_t)out.numel() * out.element_size(), stream);
        }
        return out;
    }
    if (used_q < total_q && out.numel() > 0) {
        cudaMemsetAsync(ptrs[2], 0, (size_t)out.numel() * out.element_size(), stream);
    }
    char *base = reinterpret_cast<char *>(ptrs[0]);
    const int64_t elem = qkv.element_size();
    const int64_t fused_stride = qkv.stride(1);
    Flash_fwd_params params;
    jt_fill_params(params, qkv.dtype(), batch_size, max_seqlen, max_seqlen,
                   num_heads, num_heads, head_size,
                   base,
                   base + fused_stride * elem,
                   base + 2 * fused_stride * elem,
                   0, 0, 0,
                   qkv.stride(0), qkv.stride(0), qkv.stride(0),
                   qkv.stride(2), qkv.stride(2), qkv.stride(2),
                   out, ptrs[2],
                   ptrs[1],
                   ptrs[1],
                   softmax_lse, ptrs[3], softmax_scale, is_causal,
                   window_size_left, window_size_right, true);
    jt_finish_and_run(params, ptrs[4]);
    return out;
}

at::Tensor
jt_varlen_kvpacked_fwd(py::handle q_obj,
                       py::handle kv_obj,
                       py::handle cu_seqlens_q_obj,
                       py::handle cu_seqlens_k_obj,
                       int max_seqlen_q,
                       int max_seqlen_k,
                       float softmax_scale,
                       bool is_causal,
                       int window_size_left,
                       int window_size_right) {
    auto q = jt_readonly_tensor(q_obj, "q");
    auto kv = jt_readonly_tensor(kv_obj, "kv");
    auto cu_seqlens_q = jt_readonly_tensor(cu_seqlens_q_obj, "cu_seqlens_q");
    auto cu_seqlens_k = jt_readonly_tensor(cu_seqlens_k_obj, "cu_seqlens_k");
    // Bind the *input's* device, not 0. `at::cuda::CUDAGuard` is how the kernel
    // launch picks its device, so a hardcoded 0 ran the kernel on device 0 while
    // the pointers belonged to another device: index 0 was fine and every
    // non-zero index died with cudaErrorIllegalAddress. The dense entry
    // (csrc/flash_attn/flash_api.cpp) has always guarded with `q.device()`; these
    // packed/direct entries did not. This mirrors it.
    at::cuda::CUDAGuard device_guard{q.device()};
    TORCH_CHECK(q.dim() == 3, "q must be [total_q, heads, dim]");
    TORCH_CHECK(kv.dim() == 4 && kv.size(1) == 2, "kv must be [total_k, 2, heads, dim]");
    TORCH_CHECK(q.dtype() == torch::kFloat16 || q.dtype() == torch::kBFloat16,
                "q must be fp16 or bf16");
    TORCH_CHECK(kv.dtype() == q.dtype(), "kv dtype mismatch");
    TORCH_CHECK(cu_seqlens_q.dim() == 1 && cu_seqlens_k.dim() == 1,
                "cu_seqlens tensors must be 1D");
    TORCH_CHECK(cu_seqlens_q.dtype() == torch::kInt32 && cu_seqlens_k.dtype() == torch::kInt32,
                "cu_seqlens tensors must be int32");
    jt_check_real_contiguous(q_obj, "q");
    jt_check_real_contiguous(kv_obj, "kv");
    jt_check_real_contiguous(cu_seqlens_q_obj, "cu_seqlens_q");
    jt_check_real_contiguous(cu_seqlens_k_obj, "cu_seqlens_k");
    TORCH_CHECK(max_seqlen_q >= 0 && max_seqlen_k >= 0,
                "max_seqlen_q and max_seqlen_k must be non-negative");
    TORCH_CHECK(cu_seqlens_q.numel() >= 1 && cu_seqlens_k.numel() == cu_seqlens_q.numel(),
                "cu_seqlens_q and cu_seqlens_k must have matching length >= 1");
    const int batch_size = cu_seqlens_q.numel() - 1;
    const int total_q = q.size(0);
    const int total_k = kv.size(0);
    const int num_heads = q.size(1);
    const int num_heads_k = kv.size(2);
    const int head_size = q.size(2);
    TORCH_CHECK(head_size > 0 && head_size <= 256 && head_size % 8 == 0,
                "head_size must be a multiple of 8 in (0, 256]");
    TORCH_CHECK(num_heads_k > 0 && num_heads % num_heads_k == 0,
                "Number of heads in key/value must be positive and divide query heads");
    TORCH_CHECK(head_size == kv.size(3), "q/kv head dim mismatch");
    auto opts = jt_cuda_options(q.dtype());
    auto out = torch::empty({total_q, num_heads, head_size}, opts);
    auto softmax_lse = torch::empty({num_heads, total_q}, opts.dtype(torch::kFloat));
    auto rng_state = torch::empty({2}, opts.dtype(torch::kInt64));
    void *ptrs[7];
    ::jtorch::detail::data_ptrs({q, kv, cu_seqlens_q, cu_seqlens_k,
                                 out, softmax_lse, rng_state}, ptrs);
    jt_check_cuda(q, "q");
    jt_check_cuda(kv, "kv");
    jt_check_cuda(cu_seqlens_q, "cu_seqlens_q");
    jt_check_cuda(cu_seqlens_k, "cu_seqlens_k");
    jt_check_ptr_aligned16(ptrs[0], q.numel(), "q");
    jt_check_ptr_aligned16(ptrs[1], kv.numel(), "kv");
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int used_q = jt_validate_cu_seqlens(
        ptrs[2], batch_size, total_q, max_seqlen_q, stream, "cu_seqlens_q");
    const int used_k = jt_validate_cu_seqlens(
        ptrs[3], batch_size, total_k, max_seqlen_k, stream, "cu_seqlens_k");
    if (batch_size == 0 || num_heads == 0 || total_q == 0 || total_k == 0
            || max_seqlen_q == 0 || max_seqlen_k == 0 || used_q == 0 || used_k == 0) {
        if (out.numel() > 0) {
            cudaMemsetAsync(ptrs[4], 0, (size_t)out.numel() * out.element_size(), stream);
        }
        return out;
    }
    if (used_q < total_q && out.numel() > 0) {
        cudaMemsetAsync(ptrs[4], 0, (size_t)out.numel() * out.element_size(), stream);
    }
    char *kv_base = reinterpret_cast<char *>(ptrs[1]);
    const int64_t elem = kv.element_size();
    const int64_t fused_stride = kv.stride(1);
    Flash_fwd_params params;
    jt_fill_params(params, q.dtype(), batch_size, max_seqlen_q, max_seqlen_k,
                   num_heads, num_heads_k, head_size,
                   ptrs[0],
                   kv_base,
                   kv_base + fused_stride * elem,
                   0, 0, 0,
                   q.stride(0), kv.stride(0), kv.stride(0),
                   q.stride(1), kv.stride(2), kv.stride(2),
                   out, ptrs[4],
                   ptrs[2],
                   ptrs[3],
                   softmax_lse, ptrs[5], softmax_scale, is_causal,
                   window_size_left, window_size_right, true);
    jt_finish_and_run(params, ptrs[6]);
    return out;
}

at::Tensor
jt_qkvpacked_fwd(py::handle qkv_obj,
                 float softmax_scale,
                 bool is_causal,
                 int window_size_left,
    int window_size_right) {
    auto qkv = jt_readonly_tensor(qkv_obj, "qkv");
    // Bind the *input's* device, not 0. `at::cuda::CUDAGuard` is how the kernel
    // launch picks its device, so a hardcoded 0 ran the kernel on device 0 while
    // the pointers belonged to another device: index 0 was fine and every
    // non-zero index died with cudaErrorIllegalAddress. The dense entry
    // (csrc/flash_attn/flash_api.cpp) has always guarded with `q.device()`; these
    // packed/direct entries did not. This mirrors it.
    at::cuda::CUDAGuard device_guard{qkv.device()};
    TORCH_CHECK(qkv.dim() == 5 && qkv.size(2) == 3, "qkv must be [batch, seqlen, 3, heads, dim]");
    TORCH_CHECK(qkv.dtype() == torch::kFloat16 || qkv.dtype() == torch::kBFloat16,
                "qkv must be fp16 or bf16");
    const int batch_size = qkv.size(0);
    const int seqlen = qkv.size(1);
    const int num_heads = qkv.size(3);
    const int head_size = qkv.size(4);
    auto opts = jt_cuda_options(qkv.dtype());
    auto out = torch::empty({batch_size, seqlen, num_heads, head_size}, opts);
    auto softmax_lse = torch::empty({batch_size, num_heads, seqlen}, opts.dtype(torch::kFloat));
    auto rng_state = torch::empty({2}, opts.dtype(torch::kInt64));
    void *ptrs[4];
    ::jtorch::detail::data_ptrs({qkv, out, softmax_lse, rng_state}, ptrs);
    jt_check_cuda(qkv, "qkv");
    char *base = reinterpret_cast<char *>(ptrs[0]);
    const int64_t elem = qkv.element_size();
    const int64_t fused_stride = qkv.stride(2);
    Flash_fwd_params params;
    jt_fill_params(params, qkv.dtype(), batch_size, seqlen, seqlen,
                   num_heads, num_heads, head_size,
                   base,
                   base + fused_stride * elem,
                   base + 2 * fused_stride * elem,
                   qkv.stride(0), qkv.stride(0), qkv.stride(0),
                   qkv.stride(1), qkv.stride(1), qkv.stride(1),
                   qkv.stride(3), qkv.stride(3), qkv.stride(3),
                   out, ptrs[1], nullptr, nullptr, softmax_lse, ptrs[2], softmax_scale,
                   is_causal, window_size_left, window_size_right, false);
    jt_finish_and_run(params, ptrs[3]);
    return out;
}

at::Tensor
jt_kvpacked_fwd(py::handle q_obj,
                py::handle kv_obj,
                float softmax_scale,
                bool is_causal,
                int window_size_left,
    int window_size_right) {
    auto q = jt_readonly_tensor(q_obj, "q");
    auto kv = jt_readonly_tensor(kv_obj, "kv");
    // Bind the *input's* device, not 0. `at::cuda::CUDAGuard` is how the kernel
    // launch picks its device, so a hardcoded 0 ran the kernel on device 0 while
    // the pointers belonged to another device: index 0 was fine and every
    // non-zero index died with cudaErrorIllegalAddress. The dense entry
    // (csrc/flash_attn/flash_api.cpp) has always guarded with `q.device()`; these
    // packed/direct entries did not. This mirrors it.
    at::cuda::CUDAGuard device_guard{q.device()};
    TORCH_CHECK(q.dim() == 4, "q must be [batch, seqlen_q, heads, dim]");
    TORCH_CHECK(kv.dim() == 5 && kv.size(2) == 2, "kv must be [batch, seqlen_k, 2, heads, dim]");
    TORCH_CHECK(q.dtype() == torch::kFloat16 || q.dtype() == torch::kBFloat16,
                "q must be fp16 or bf16");
    TORCH_CHECK(kv.dtype() == q.dtype(), "kv dtype mismatch");
    const int batch_size = q.size(0);
    const int seqlen_q = q.size(1);
    const int seqlen_k = kv.size(1);
    const int num_heads = q.size(2);
    const int num_heads_k = kv.size(3);
    const int head_size = q.size(3);
    TORCH_CHECK(num_heads % num_heads_k == 0, "Number of heads in key/value must divide query heads");
    TORCH_CHECK(head_size == kv.size(4), "q/kv head dim mismatch");
    auto opts = jt_cuda_options(q.dtype());
    auto out = torch::empty({batch_size, seqlen_q, num_heads, head_size}, opts);
    auto softmax_lse = torch::empty({batch_size, num_heads, seqlen_q}, opts.dtype(torch::kFloat));
    auto rng_state = torch::empty({2}, opts.dtype(torch::kInt64));
    void *ptrs[5];
    ::jtorch::detail::data_ptrs({q, kv, out, softmax_lse, rng_state}, ptrs);
    jt_check_cuda(q, "q");
    jt_check_cuda(kv, "kv");
    char *kv_base = reinterpret_cast<char *>(ptrs[1]);
    const int64_t elem = kv.element_size();
    const int64_t fused_stride = kv.stride(2);
    Flash_fwd_params params;
    jt_fill_params(params, q.dtype(), batch_size, seqlen_q, seqlen_k,
                   num_heads, num_heads_k, head_size,
                   ptrs[0],
                   kv_base,
                   kv_base + fused_stride * elem,
                   q.stride(0), kv.stride(0), kv.stride(0),
                   q.stride(1), kv.stride(1), kv.stride(1),
                   q.stride(2), kv.stride(3), kv.stride(3),
                   out, ptrs[2], nullptr, nullptr, softmax_lse, ptrs[3], softmax_scale,
                   is_causal, window_size_left, window_size_right, false);
    jt_finish_and_run(params, ptrs[4]);
    return out;
}


void run_mha_bwd(Flash_bwd_params &params, cudaStream_t stream);

static inline int jt_num_sm(int dev) {
    int n = 1;
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
    return n > 0 ? n : 1;
}

static void jt_fill_bwd_params(
        Flash_bwd_params &params,
        at::ScalarType dtype,
        int batch_size,
        int seqlen_q,
        int seqlen_k,
        int seqlen_q_rounded,
        int seqlen_k_rounded,
        int num_heads,
        int num_heads_k,
        int head_size,
        int head_size_rounded,
        void *q_ptr, void *k_ptr, void *v_ptr, void *o_ptr, void *do_ptr,
        void *dq_ptr, void *dk_ptr, void *dv_ptr,
        int64_t q_bs, int64_t k_bs, int64_t v_bs, int64_t o_bs, int64_t do_bs,
        int64_t dq_bs, int64_t dk_bs, int64_t dv_bs,
        int64_t q_rs, int64_t k_rs, int64_t v_rs, int64_t o_rs, int64_t do_rs,
        int64_t dq_rs, int64_t dk_rs, int64_t dv_rs,
        int64_t q_hs, int64_t k_hs, int64_t v_hs, int64_t o_hs, int64_t do_hs,
        int64_t dq_hs, int64_t dk_hs, int64_t dv_hs,
        void *cu_seqlens_q, void *cu_seqlens_k,
        void *dq_accum_ptr,
        void *softmax_lse_ptr, void *dsoftmax_sum_ptr,
        float softmax_scale, bool is_causal,
        int window_size_left, int window_size_right,
        bool deterministic, bool unpadded_lse, int total_q,
        int64_t dq_accum_split_stride) {
    params = {};
    params.is_bf16 = dtype == torch::kBFloat16;
    params.q_ptr = q_ptr; params.k_ptr = k_ptr; params.v_ptr = v_ptr; params.o_ptr = o_ptr;
    params.q_batch_stride = q_bs; params.k_batch_stride = k_bs; params.v_batch_stride = v_bs; params.o_batch_stride = o_bs;
    params.q_row_stride = q_rs; params.k_row_stride = k_rs; params.v_row_stride = v_rs; params.o_row_stride = o_rs;
    params.q_head_stride = q_hs; params.k_head_stride = k_hs; params.v_head_stride = v_hs; params.o_head_stride = o_hs;
    params.do_ptr = do_ptr;
    params.do_batch_stride = do_bs; params.do_row_stride = do_rs; params.do_head_stride = do_hs;
    params.dq_ptr = dq_ptr; params.dk_ptr = dk_ptr; params.dv_ptr = dv_ptr;
    params.dq_batch_stride = dq_bs; params.dk_batch_stride = dk_bs; params.dv_batch_stride = dv_bs;
    params.dq_row_stride = dq_rs; params.dk_row_stride = dk_rs; params.dv_row_stride = dv_rs;
    params.dq_head_stride = dq_hs; params.dk_head_stride = dk_hs; params.dv_head_stride = dv_hs;
    params.dq_accum_ptr = dq_accum_ptr;
    params.dk_accum_ptr = nullptr;
    params.dv_accum_ptr = nullptr;
    params.dq_accum_split_stride = dq_accum_split_stride;
    params.p_ptr = nullptr;
    params.softmax_lse_ptr = softmax_lse_ptr;
    params.dsoftmax_sum = dsoftmax_sum_ptr;
    params.b = batch_size;
    params.h = num_heads;
    params.h_k = num_heads_k;
    params.h_h_k_ratio = num_heads / num_heads_k;
    params.seqlen_q = seqlen_q;
    params.seqlen_k = seqlen_k;
    params.seqlen_q_rounded = seqlen_q_rounded;
    params.seqlen_k_rounded = seqlen_k_rounded;
    params.d = head_size;
    params.d_rounded = head_size_rounded;
    params.cu_seqlens_q = static_cast<int *>(cu_seqlens_q);
    params.cu_seqlens_k = static_cast<int *>(cu_seqlens_k);
    params.scale_softmax = softmax_scale;
    params.scale_softmax_log2 = softmax_scale * M_LOG2E;
    params.p_dropout = 1.f;
    params.p_dropout_in_uint8_t = 255;
    params.rp_dropout = 1.f;
    params.scale_softmax_rp_dropout = softmax_scale;
    if (window_size_left >= seqlen_k) { window_size_left = -1; }
    if (window_size_right >= seqlen_k) { window_size_right = -1; }
    if (is_causal) { window_size_right = 0; }
    params.is_causal = window_size_left < 0 && window_size_right == 0;
    if (window_size_left < 0 && window_size_right >= 0) { window_size_left = seqlen_k; }
    if (window_size_left >= 0 && window_size_right < 0) { window_size_right = seqlen_k; }
    params.window_size_left = window_size_left;
    params.window_size_right = window_size_right;
    params.is_seqlens_k_cumulative = true;
    params.unpadded_lse = unpadded_lse;
    params.total_q = unpadded_lse ? total_q : 0;
    params.deterministic = deterministic;
    params.rng_state = nullptr;
}

std::vector<at::Tensor>
jt_fwd_train(py::handle q_obj, py::handle k_obj, py::handle v_obj,
             float softmax_scale, bool is_causal,
             int window_size_left, int window_size_right) {
    jt_check_real_contiguous(q_obj, "q");
    jt_check_real_contiguous(k_obj, "k");
    jt_check_real_contiguous(v_obj, "v");
    auto q = jt_readonly_tensor(q_obj, "q");
    auto k = jt_readonly_tensor(k_obj, "k");
    auto v = jt_readonly_tensor(v_obj, "v");
    jt_check_cuda(q, "q");
    jt_check_cuda(k, "k");
    jt_check_cuda(v, "v");
    at::cuda::CUDAGuard device_guard{q.device()};
    TORCH_CHECK(k.device() == q.device() && v.device() == q.device(),
                "q/k/v must be on the same CUDA device");
    TORCH_CHECK(q.dim() == 4, "q must be [batch, seqlen_q, heads, dim]");
    TORCH_CHECK(k.dim() == 4 && v.dim() == 4, "k/v must be [batch, seqlen_k, heads, dim]");
    TORCH_CHECK(q.dtype() == torch::kFloat16 || q.dtype() == torch::kBFloat16,
                "q must be fp16 or bf16");
    TORCH_CHECK(k.dtype() == q.dtype() && v.dtype() == q.dtype(),
                "k/v dtype must match q");
    TORCH_CHECK(q.stride(-1) == 1 && k.stride(-1) == 1 && v.stride(-1) == 1,
                "q/k/v must have contiguous last dimension");
    const int batch_size = q.size(0);
    const int seqlen_q = q.size(1);
    const int seqlen_k = k.size(1);
    const int num_heads = q.size(2);
    const int num_heads_k = k.size(2);
    const int head_size = q.size(3);
    TORCH_CHECK(k.size(0) == batch_size && v.size(0) == batch_size, "q/k/v batch mismatch");
    TORCH_CHECK(k.size(1) == v.size(1), "k/v seqlen mismatch");
    TORCH_CHECK(k.size(2) == v.size(2), "k/v heads mismatch");
    TORCH_CHECK(head_size == k.size(3) && head_size == v.size(3), "q/k/v head dim mismatch");
    TORCH_CHECK(head_size > 0 && head_size <= 256 && head_size % 8 == 0,
                "head_size must be a multiple of 8 in (0, 256]");
    TORCH_CHECK(num_heads_k > 0 && num_heads % num_heads_k == 0,
                "Number of heads in key/value must be positive and divide query heads");
    auto opts = jt_cuda_options(q.dtype());
    auto out = torch::empty({batch_size, seqlen_q, num_heads, head_size}, opts);
    auto softmax_lse = torch::empty({batch_size, num_heads, seqlen_q}, opts.dtype(torch::kFloat));
    if (batch_size == 0 || num_heads == 0 || seqlen_q == 0) {
        return {out, softmax_lse};
    }
    void *ptrs[5];
    ::jtorch::detail::data_ptrs({q, k, v, out, softmax_lse}, ptrs);
    jt_check_ptr_aligned16(ptrs[0], q.numel(), "q");
    jt_check_ptr_aligned16(ptrs[1], k.numel(), "k");
    jt_check_ptr_aligned16(ptrs[2], v.numel(), "v");
    if (seqlen_k == 0) {
        auto stream = at::cuda::getCurrentCUDAStream().stream();
        if (out.numel() > 0) {
            cudaMemsetAsync(ptrs[3], 0, (size_t)out.numel() * out.element_size(), stream);
        }
        if (softmax_lse.numel() > 0) {
            const int64_t n = softmax_lse.numel();
            const int blocks = static_cast<int>(std::min<int64_t>((n + 255) / 256, 65535));
            jt_fill_f32_value<<<blocks, 256, 0, stream>>>(
                static_cast<float *>(ptrs[4]), n, INFINITY);
        }
        return {out, softmax_lse};
    }
    Flash_fwd_params params;
    jt_fill_params(params, q.dtype(), batch_size, seqlen_q, seqlen_k,
                   num_heads, num_heads_k, head_size,
                   ptrs[0], ptrs[1], ptrs[2],
                   q.stride(0), k.stride(0), v.stride(0),
                   q.stride(1), k.stride(1), v.stride(1),
                   q.stride(2), k.stride(2), v.stride(2),
                   out, ptrs[3], nullptr, nullptr, softmax_lse, ptrs[4], softmax_scale,
                   is_causal, window_size_left, window_size_right, false);
    jt_finish_and_run(params, nullptr);
    return {out, softmax_lse};
}

std::vector<at::Tensor>
jt_varlen_fwd_train(py::handle q_obj, py::handle k_obj, py::handle v_obj,
                    py::handle cu_seqlens_q_obj, py::handle cu_seqlens_k_obj,
                    int max_seqlen_q, int max_seqlen_k,
                    float softmax_scale, bool is_causal,
                    int window_size_left, int window_size_right) {
    jt_check_real_contiguous(q_obj, "q");
    jt_check_real_contiguous(k_obj, "k");
    jt_check_real_contiguous(v_obj, "v");
    jt_check_real_contiguous(cu_seqlens_q_obj, "cu_seqlens_q");
    jt_check_real_contiguous(cu_seqlens_k_obj, "cu_seqlens_k");
    auto q = jt_readonly_tensor(q_obj, "q");
    auto k = jt_readonly_tensor(k_obj, "k");
    auto v = jt_readonly_tensor(v_obj, "v");
    auto cu_seqlens_q = jt_readonly_tensor(cu_seqlens_q_obj, "cu_seqlens_q");
    auto cu_seqlens_k = jt_readonly_tensor(cu_seqlens_k_obj, "cu_seqlens_k");
    jt_check_cuda(q, "q");
    jt_check_cuda(k, "k");
    jt_check_cuda(v, "v");
    jt_check_cuda(cu_seqlens_q, "cu_seqlens_q");
    jt_check_cuda(cu_seqlens_k, "cu_seqlens_k");
    at::cuda::CUDAGuard device_guard{q.device()};
    TORCH_CHECK(k.device() == q.device() && v.device() == q.device()
                && cu_seqlens_q.device() == q.device() && cu_seqlens_k.device() == q.device(),
                "all inputs must be on the same CUDA device");
    TORCH_CHECK(q.dim() == 3, "q must be [total_q, heads, dim]");
    TORCH_CHECK(k.dim() == 3 && v.dim() == 3, "k/v must be [total_k, heads, dim]");
    TORCH_CHECK(cu_seqlens_q.dim() == 1 && cu_seqlens_k.dim() == 1,
                "cu_seqlens tensors must be 1D");
    TORCH_CHECK(q.dtype() == torch::kFloat16 || q.dtype() == torch::kBFloat16,
                "q must be fp16 or bf16");
    TORCH_CHECK(k.dtype() == q.dtype() && v.dtype() == q.dtype(),
                "k/v dtype must match q");
    TORCH_CHECK(cu_seqlens_q.dtype() == torch::kInt32 && cu_seqlens_k.dtype() == torch::kInt32,
                "cu_seqlens tensors must be int32");
    TORCH_CHECK(q.stride(-1) == 1 && k.stride(-1) == 1 && v.stride(-1) == 1,
                "q/k/v must have contiguous last dimension");
    TORCH_CHECK(cu_seqlens_q.is_contiguous() && cu_seqlens_k.is_contiguous(),
                "cu_seqlens tensors must be contiguous");
    TORCH_CHECK(max_seqlen_q >= 0 && max_seqlen_k >= 0,
                "max_seqlen_q and max_seqlen_k must be non-negative");
    TORCH_CHECK(cu_seqlens_q.numel() >= 1 && cu_seqlens_k.numel() == cu_seqlens_q.numel(),
                "cu_seqlens_q and cu_seqlens_k must have matching length >= 1");
    const int batch_size = cu_seqlens_q.numel() - 1;
    const int total_q = q.size(0);
    const int total_k = k.size(0);
    const int num_heads = q.size(1);
    const int num_heads_k = k.size(1);
    const int head_size = q.size(2);
    TORCH_CHECK(k.size(0) == v.size(0), "k/v total length mismatch");
    TORCH_CHECK(k.size(1) == v.size(1), "k/v heads mismatch");
    TORCH_CHECK(head_size == k.size(2) && head_size == v.size(2), "q/k/v head dim mismatch");
    TORCH_CHECK(head_size > 0 && head_size <= 256 && head_size % 8 == 0,
                "head_size must be a multiple of 8 in (0, 256]");
    TORCH_CHECK(num_heads_k > 0 && num_heads % num_heads_k == 0,
                "Number of heads in key/value must be positive and divide query heads");
    auto opts = jt_cuda_options(q.dtype());
    auto out = torch::empty({total_q, num_heads, head_size}, opts);
    auto softmax_lse = torch::empty({num_heads, total_q}, opts.dtype(torch::kFloat));
    void *ptrs[7];
    ::jtorch::detail::data_ptrs({q, k, v, cu_seqlens_q, cu_seqlens_k, out, softmax_lse}, ptrs);
    jt_check_ptr_aligned16(ptrs[0], q.numel(), "q");
    jt_check_ptr_aligned16(ptrs[1], k.numel(), "k");
    jt_check_ptr_aligned16(ptrs[2], v.numel(), "v");
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int used_q = jt_validate_cu_seqlens(
        ptrs[3], batch_size, total_q, max_seqlen_q, stream, "cu_seqlens_q");
    const int used_k = jt_validate_cu_seqlens(
        ptrs[4], batch_size, total_k, max_seqlen_k, stream, "cu_seqlens_k");
    if (batch_size == 0 || num_heads == 0 || total_q == 0 || total_k == 0
            || max_seqlen_q == 0 || max_seqlen_k == 0 || used_q == 0 || used_k == 0) {
        if (out.numel() > 0) {
            cudaMemsetAsync(ptrs[5], 0, (size_t)out.numel() * out.element_size(), stream);
        }
        if (softmax_lse.numel() > 0) {
            const int64_t n = softmax_lse.numel();
            const int blocks = static_cast<int>(std::min<int64_t>((n + 255) / 256, 65535));
            jt_fill_f32_value<<<blocks, 256, 0, stream>>>(
                static_cast<float *>(ptrs[6]), n, INFINITY);
        }
        return {out, softmax_lse};
    }
    if (used_q < total_q) {
        cudaMemsetAsync(ptrs[5], 0, (size_t)out.numel() * out.element_size(), stream);
        const int64_t n = softmax_lse.numel();
        const int blocks = static_cast<int>(std::min<int64_t>((n + 255) / 256, 65535));
        jt_fill_f32_value<<<blocks, 256, 0, stream>>>(
            static_cast<float *>(ptrs[6]), n, INFINITY);
    }
    Flash_fwd_params params;
    jt_fill_params(params, q.dtype(), batch_size, max_seqlen_q, max_seqlen_k,
                   num_heads, num_heads_k, head_size,
                   ptrs[0], ptrs[1], ptrs[2],
                   0, 0, 0,
                   q.stride(0), k.stride(0), v.stride(0),
                   q.stride(1), k.stride(1), v.stride(1),
                   out, ptrs[5], ptrs[3], ptrs[4],
                   softmax_lse, ptrs[6], softmax_scale, is_causal,
                   window_size_left, window_size_right, true);
    jt_finish_and_run(params, nullptr);
    return {out, softmax_lse};
}

std::vector<at::Tensor>
jt_bwd_fast(py::handle dout_obj, py::handle q_obj, py::handle k_obj, py::handle v_obj,
            py::handle out_obj, py::handle softmax_lse_obj,
            float softmax_scale, bool is_causal,
            int window_size_left, int window_size_right, bool deterministic) {
    jt_check_real_contiguous(dout_obj, "dout");
    jt_check_real_contiguous(q_obj, "q");
    jt_check_real_contiguous(k_obj, "k");
    jt_check_real_contiguous(v_obj, "v");
    jt_check_real_contiguous(out_obj, "out");
    jt_check_real_contiguous(softmax_lse_obj, "softmax_lse");
    auto dout = jt_readonly_tensor(dout_obj, "dout");
    auto q = jt_readonly_tensor(q_obj, "q");
    auto k = jt_readonly_tensor(k_obj, "k");
    auto v = jt_readonly_tensor(v_obj, "v");
    auto out = jt_readonly_tensor(out_obj, "out");
    auto softmax_lse = jt_readonly_tensor(softmax_lse_obj, "softmax_lse");
    jt_check_cuda(dout, "dout");
    jt_check_cuda(q, "q");
    jt_check_cuda(k, "k");
    jt_check_cuda(v, "v");
    jt_check_cuda(out, "out");
    jt_check_cuda(softmax_lse, "softmax_lse");
    at::cuda::CUDAGuard device_guard{q.device()};
    TORCH_CHECK(dout.device() == q.device() && k.device() == q.device()
                && v.device() == q.device() && out.device() == q.device()
                && softmax_lse.device() == q.device(),
                "all inputs must be on the same CUDA device");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4
                && dout.dim() == 4 && out.dim() == 4,
                "q/k/v/dout/out must be 4D [batch, seqlen, heads, dim]");
    TORCH_CHECK(softmax_lse.dim() == 3,
                "softmax_lse must be 3D [batch, heads, seqlen_q]");
    TORCH_CHECK(q.dtype() == torch::kFloat16 || q.dtype() == torch::kBFloat16,
                "q must be fp16 or bf16");
    TORCH_CHECK(k.dtype() == q.dtype() && v.dtype() == q.dtype()
                && dout.dtype() == q.dtype() && out.dtype() == q.dtype(),
                "k/v/dout/out dtype must match q");
    TORCH_CHECK(softmax_lse.dtype() == torch::kFloat,
                "softmax_lse must be float32");
    TORCH_CHECK(q.stride(-1) == 1 && k.stride(-1) == 1 && v.stride(-1) == 1
                && dout.stride(-1) == 1 && out.stride(-1) == 1,
                "q/k/v/dout/out must have contiguous last dimension");
    TORCH_CHECK(softmax_lse.is_contiguous(), "softmax_lse must be contiguous");
    const int batch_size = q.size(0);
    const int seqlen_q = q.size(1);
    const int seqlen_k = k.size(1);
    const int num_heads = q.size(2);
    const int num_heads_k = k.size(2);
    const int head_size = q.size(3);
    TORCH_CHECK(k.size(0) == batch_size && v.size(0) == batch_size, "q/k/v batch mismatch");
    TORCH_CHECK(k.size(1) == v.size(1), "k/v seqlen mismatch");
    TORCH_CHECK(k.size(2) == v.size(2), "k/v heads mismatch");
    TORCH_CHECK(head_size == k.size(3) && head_size == v.size(3), "q/k/v head dim mismatch");
    TORCH_CHECK(dout.sizes() == q.sizes() && out.sizes() == q.sizes(),
                "dout/out shape must match q");
    TORCH_CHECK(softmax_lse.size(0) == batch_size && softmax_lse.size(1) == num_heads
                && softmax_lse.size(2) == seqlen_q,
                "softmax_lse shape must be [batch, heads, seqlen_q]");
    TORCH_CHECK(head_size > 0 && head_size <= 256 && head_size % 8 == 0,
                "head_size must be a multiple of 8 in (0, 256]");
    TORCH_CHECK(num_heads_k > 0 && num_heads % num_heads_k == 0,
                "Number of heads in key/value must be positive and divide query heads");
    const int head_size_rounded = head_size <= 192 ? jt_round_multiple(head_size, 32) : 256;
    const int seqlen_q_rounded = jt_round_multiple(seqlen_q, 128);
    const int seqlen_k_rounded = jt_round_multiple(seqlen_k, 128);
    auto opts = jt_cuda_options(q.dtype());
    auto dq = torch::empty({batch_size, seqlen_q, num_heads, head_size}, opts);
    auto dk = torch::empty({batch_size, seqlen_k, num_heads_k, head_size}, opts);
    auto dv = torch::empty({batch_size, seqlen_k, num_heads_k, head_size}, opts);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (batch_size == 0 || num_heads == 0 || seqlen_q == 0 || seqlen_k == 0) {
        void *early_ptrs[8];
        ::jtorch::detail::data_ptrs({dout, q, k, v, out, dq, dk, dv}, early_ptrs);
        jt_check_ptr_aligned16(early_ptrs[0], dout.numel(), "dout");
        jt_check_ptr_aligned16(early_ptrs[1], q.numel(), "q");
        jt_check_ptr_aligned16(early_ptrs[2], k.numel(), "k");
        jt_check_ptr_aligned16(early_ptrs[3], v.numel(), "v");
        jt_check_ptr_aligned16(early_ptrs[4], out.numel(), "out");
        if (dq.numel() > 0) {
            cudaMemsetAsync(early_ptrs[5], 0, (size_t)dq.numel() * dq.element_size(), stream);
        }
        if (dk.numel() > 0) {
            cudaMemsetAsync(early_ptrs[6], 0, (size_t)dk.numel() * dk.element_size(), stream);
        }
        if (dv.numel() > 0) {
            cudaMemsetAsync(early_ptrs[7], 0, (size_t)dv.numel() * dv.element_size(), stream);
        }
        return {dq, dk, dv};
    }
    auto softmax_d = torch::empty({batch_size, num_heads, seqlen_q_rounded}, opts.dtype(torch::kFloat));
    at::Tensor dq_accum;
    int64_t dq_accum_split_stride = 0;
    if (!deterministic) {
        dq_accum = torch::empty({batch_size, seqlen_q_rounded, num_heads, head_size_rounded}, opts.dtype(torch::kFloat));
    } else {
        const int64_t bh = static_cast<int64_t>(batch_size) * num_heads;
        const int nsplits = static_cast<int>((jt_num_sm(q.device().index()) + bh - 1) / bh);
        dq_accum = torch::empty({nsplits, batch_size, seqlen_q_rounded, num_heads, head_size_rounded}, opts.dtype(torch::kFloat));
        dq_accum_split_stride = dq_accum.stride(0);
    }
    const bool is_gqa = (num_heads_k != num_heads);
    auto dk_exp = is_gqa ? torch::empty({batch_size, seqlen_k, num_heads, head_size}, opts) : dk;
    auto dv_exp = is_gqa ? torch::empty({batch_size, seqlen_k, num_heads, head_size}, opts) : dv;
    void *ptrs[11];
    ::jtorch::detail::data_ptrs({dout, q, k, v, out, softmax_lse, dq, dk_exp, dv_exp, softmax_d, dq_accum}, ptrs);
    jt_check_ptr_aligned16(ptrs[0], dout.numel(), "dout");
    jt_check_ptr_aligned16(ptrs[1], q.numel(), "q");
    jt_check_ptr_aligned16(ptrs[2], k.numel(), "k");
    jt_check_ptr_aligned16(ptrs[3], v.numel(), "v");
    jt_check_ptr_aligned16(ptrs[4], out.numel(), "out");
    if (deterministic && dq_accum.numel() > 0) {
        cudaMemsetAsync(ptrs[10], 0, (size_t)dq_accum.numel() * sizeof(float), stream);
    }
    Flash_bwd_params params;
    jt_fill_bwd_params(
        params, q.dtype(), batch_size, seqlen_q, seqlen_k,
        seqlen_q_rounded, seqlen_k_rounded, num_heads, num_heads_k, head_size, head_size_rounded,
        ptrs[1], ptrs[2], ptrs[3], ptrs[4], ptrs[0], ptrs[6], ptrs[7], ptrs[8],
        q.stride(0), k.stride(0), v.stride(0), out.stride(0), dout.stride(0),
        dq.stride(0), dk_exp.stride(0), dv_exp.stride(0),
        q.stride(1), k.stride(1), v.stride(1), out.stride(1), dout.stride(1),
        dq.stride(1), dk_exp.stride(1), dv_exp.stride(1),
        q.stride(2), k.stride(2), v.stride(2), out.stride(2), dout.stride(2),
        dq.stride(2), dk_exp.stride(2), dv_exp.stride(2),
        nullptr, nullptr, ptrs[10], ptrs[5], ptrs[9],
        softmax_scale, is_causal, window_size_left, window_size_right,
        deterministic, false, 0, dq_accum_split_stride);
    if (seqlen_q > 0 && seqlen_k > 0) {
        run_mha_bwd(params, stream);
    } else {
        if (dq.numel() > 0) {
            cudaMemsetAsync(ptrs[6], 0, (size_t)dq.numel() * dq.element_size(), stream);
        }
        if (dk_exp.numel() > 0) {
            cudaMemsetAsync(ptrs[7], 0, (size_t)dk_exp.numel() * dk_exp.element_size(), stream);
        }
        if (dv_exp.numel() > 0) {
            cudaMemsetAsync(ptrs[8], 0, (size_t)dv_exp.numel() * dv_exp.element_size(), stream);
        }
    }
    if (is_gqa) {
        at::sum_out(dk, at::reshape(dk_exp, {batch_size, seqlen_k, num_heads_k, num_heads / num_heads_k, head_size}), {3});
        at::sum_out(dv, at::reshape(dv_exp, {batch_size, seqlen_k, num_heads_k, num_heads / num_heads_k, head_size}), {3});
    }
    return {dq, dk, dv};
}

std::vector<at::Tensor>
jt_varlen_bwd_fast(py::handle dout_obj, py::handle q_obj, py::handle k_obj, py::handle v_obj,
                   py::handle out_obj, py::handle softmax_lse_obj,
                   py::handle cu_seqlens_q_obj, py::handle cu_seqlens_k_obj,
                   int max_seqlen_q, int max_seqlen_k,
                   float softmax_scale, bool is_causal,
                   int window_size_left, int window_size_right, bool deterministic) {
    jt_check_real_contiguous(dout_obj, "dout");
    jt_check_real_contiguous(q_obj, "q");
    jt_check_real_contiguous(k_obj, "k");
    jt_check_real_contiguous(v_obj, "v");
    jt_check_real_contiguous(out_obj, "out");
    jt_check_real_contiguous(softmax_lse_obj, "softmax_lse");
    jt_check_real_contiguous(cu_seqlens_q_obj, "cu_seqlens_q");
    jt_check_real_contiguous(cu_seqlens_k_obj, "cu_seqlens_k");
    auto dout = jt_readonly_tensor(dout_obj, "dout");
    auto q = jt_readonly_tensor(q_obj, "q");
    auto k = jt_readonly_tensor(k_obj, "k");
    auto v = jt_readonly_tensor(v_obj, "v");
    auto out = jt_readonly_tensor(out_obj, "out");
    auto softmax_lse = jt_readonly_tensor(softmax_lse_obj, "softmax_lse");
    auto cu_seqlens_q = jt_readonly_tensor(cu_seqlens_q_obj, "cu_seqlens_q");
    auto cu_seqlens_k = jt_readonly_tensor(cu_seqlens_k_obj, "cu_seqlens_k");
    jt_check_cuda(dout, "dout");
    jt_check_cuda(q, "q");
    jt_check_cuda(k, "k");
    jt_check_cuda(v, "v");
    jt_check_cuda(out, "out");
    jt_check_cuda(softmax_lse, "softmax_lse");
    jt_check_cuda(cu_seqlens_q, "cu_seqlens_q");
    jt_check_cuda(cu_seqlens_k, "cu_seqlens_k");
    at::cuda::CUDAGuard device_guard{q.device()};
    TORCH_CHECK(dout.device() == q.device() && k.device() == q.device()
                && v.device() == q.device() && out.device() == q.device()
                && softmax_lse.device() == q.device()
                && cu_seqlens_q.device() == q.device()
                && cu_seqlens_k.device() == q.device(),
                "all inputs must be on the same CUDA device");
    TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3
                && dout.dim() == 3 && out.dim() == 3,
                "q/k/v/dout/out must be 3D [total, heads, dim]");
    TORCH_CHECK(softmax_lse.dim() == 2,
                "softmax_lse must be 2D [heads, total_q]");
    TORCH_CHECK(cu_seqlens_q.dim() == 1 && cu_seqlens_k.dim() == 1,
                "cu_seqlens tensors must be 1D");
    TORCH_CHECK(q.dtype() == torch::kFloat16 || q.dtype() == torch::kBFloat16,
                "q must be fp16 or bf16");
    TORCH_CHECK(k.dtype() == q.dtype() && v.dtype() == q.dtype()
                && dout.dtype() == q.dtype() && out.dtype() == q.dtype(),
                "k/v/dout/out dtype must match q");
    TORCH_CHECK(softmax_lse.dtype() == torch::kFloat,
                "softmax_lse must be float32");
    TORCH_CHECK(cu_seqlens_q.dtype() == torch::kInt32 && cu_seqlens_k.dtype() == torch::kInt32,
                "cu_seqlens tensors must be int32");
    TORCH_CHECK(q.stride(-1) == 1 && k.stride(-1) == 1 && v.stride(-1) == 1
                && dout.stride(-1) == 1 && out.stride(-1) == 1,
                "q/k/v/dout/out must have contiguous last dimension");
    TORCH_CHECK(softmax_lse.is_contiguous(), "softmax_lse must be contiguous");
    TORCH_CHECK(cu_seqlens_q.is_contiguous() && cu_seqlens_k.is_contiguous(),
                "cu_seqlens tensors must be contiguous");
    TORCH_CHECK(max_seqlen_q >= 0 && max_seqlen_k >= 0,
                "max_seqlen_q and max_seqlen_k must be non-negative");
    TORCH_CHECK(cu_seqlens_q.numel() >= 1 && cu_seqlens_k.numel() == cu_seqlens_q.numel(),
                "cu_seqlens_q and cu_seqlens_k must have matching length >= 1");
    const int batch_size = cu_seqlens_q.numel() - 1;
    const int total_q = q.size(0);
    const int total_k = k.size(0);
    const int num_heads = q.size(1);
    const int num_heads_k = k.size(1);
    const int head_size = q.size(2);
    TORCH_CHECK(k.size(0) == v.size(0), "k/v total length mismatch");
    TORCH_CHECK(k.size(1) == v.size(1), "k/v heads mismatch");
    TORCH_CHECK(head_size == k.size(2) && head_size == v.size(2), "q/k/v head dim mismatch");
    TORCH_CHECK(dout.sizes() == q.sizes() && out.sizes() == q.sizes(),
                "dout/out shape must match q");
    TORCH_CHECK(softmax_lse.size(0) == num_heads && softmax_lse.size(1) == total_q,
                "softmax_lse shape must be [heads, total_q]");
    TORCH_CHECK(head_size > 0 && head_size <= 256 && head_size % 8 == 0,
                "head_size must be a multiple of 8 in (0, 256]");
    TORCH_CHECK(num_heads_k > 0 && num_heads % num_heads_k == 0,
                "Number of heads in key/value must be positive and divide query heads");
    const int head_size_rounded = head_size <= 192 ? jt_round_multiple(head_size, 32) : 256;
    const int seqlen_q_rounded = jt_round_multiple(max_seqlen_q, 128);
    const int seqlen_k_rounded = jt_round_multiple(max_seqlen_k, 128);
    const int total_q_padded_rounded = total_q + batch_size * 128;
    auto opts = jt_cuda_options(q.dtype());
    auto dq = torch::empty({total_q, num_heads, head_size}, opts);
    auto dk = torch::empty({total_k, num_heads_k, head_size}, opts);
    auto dv = torch::empty({total_k, num_heads_k, head_size}, opts);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    int used_q = 0;
    int used_k = 0;
    {
        void *early_ptrs[10];
        ::jtorch::detail::data_ptrs({dout, q, k, v, out, cu_seqlens_q, cu_seqlens_k, dq, dk, dv}, early_ptrs);
        jt_check_ptr_aligned16(early_ptrs[0], dout.numel(), "dout");
        jt_check_ptr_aligned16(early_ptrs[1], q.numel(), "q");
        jt_check_ptr_aligned16(early_ptrs[2], k.numel(), "k");
        jt_check_ptr_aligned16(early_ptrs[3], v.numel(), "v");
        jt_check_ptr_aligned16(early_ptrs[4], out.numel(), "out");
        used_q = jt_validate_cu_seqlens(
            early_ptrs[5], batch_size, total_q, max_seqlen_q, stream, "cu_seqlens_q");
        used_k = jt_validate_cu_seqlens(
            early_ptrs[6], batch_size, total_k, max_seqlen_k, stream, "cu_seqlens_k");
        if (batch_size == 0 || num_heads == 0 || total_q == 0 || total_k == 0
                || max_seqlen_q == 0 || max_seqlen_k == 0
                || used_q == 0 || used_k == 0) {
            if (dq.numel() > 0) {
                cudaMemsetAsync(early_ptrs[7], 0, (size_t)dq.numel() * dq.element_size(), stream);
            }
            if (dk.numel() > 0) {
                cudaMemsetAsync(early_ptrs[8], 0, (size_t)dk.numel() * dk.element_size(), stream);
            }
            if (dv.numel() > 0) {
                cudaMemsetAsync(early_ptrs[9], 0, (size_t)dv.numel() * dv.element_size(), stream);
            }
            return {dq, dk, dv};
        }
    }
    auto softmax_d = torch::empty({num_heads, total_q_padded_rounded}, opts.dtype(torch::kFloat));
    at::Tensor dq_accum;
    int64_t dq_accum_split_stride = 0;
    if (!deterministic) {
        dq_accum = torch::empty({total_q_padded_rounded, num_heads, head_size_rounded}, opts.dtype(torch::kFloat));
    } else {
        const int64_t bh = static_cast<int64_t>(batch_size) * num_heads;
        const int nsplits = static_cast<int>((jt_num_sm(q.device().index()) + bh - 1) / bh);
        dq_accum = torch::empty({nsplits, total_q_padded_rounded, num_heads, head_size_rounded}, opts.dtype(torch::kFloat));
        dq_accum_split_stride = dq_accum.stride(0);
    }
    const bool is_gqa = (num_heads_k != num_heads);
    auto dk_exp = is_gqa ? torch::empty({total_k, num_heads, head_size}, opts) : dk;
    auto dv_exp = is_gqa ? torch::empty({total_k, num_heads, head_size}, opts) : dv;
    void *ptrs[13];
    ::jtorch::detail::data_ptrs({dout, q, k, v, out, softmax_lse, cu_seqlens_q, cu_seqlens_k,
                                 dq, dk_exp, dv_exp, softmax_d, dq_accum}, ptrs);
    if (deterministic && dq_accum.numel() > 0) {
        cudaMemsetAsync(ptrs[12], 0, (size_t)dq_accum.numel() * sizeof(float), stream);
    }
    Flash_bwd_params params;
    jt_fill_bwd_params(
        params, q.dtype(), batch_size, max_seqlen_q, max_seqlen_k,
        seqlen_q_rounded, seqlen_k_rounded, num_heads, num_heads_k, head_size, head_size_rounded,
        ptrs[1], ptrs[2], ptrs[3], ptrs[4], ptrs[0], ptrs[8], ptrs[9], ptrs[10],
        0, 0, 0, 0, 0, 0, 0, 0,
        q.stride(0), k.stride(0), v.stride(0), out.stride(0), dout.stride(0),
        dq.stride(0), dk_exp.stride(0), dv_exp.stride(0),
        q.stride(1), k.stride(1), v.stride(1), out.stride(1), dout.stride(1),
        dq.stride(1), dk_exp.stride(1), dv_exp.stride(1),
        ptrs[6], ptrs[7], ptrs[12], ptrs[5], ptrs[11],
        softmax_scale, is_causal, window_size_left, window_size_right,
        deterministic, true, total_q, dq_accum_split_stride);
    if (max_seqlen_q > 0 && max_seqlen_k > 0 && total_q > 0 && total_k > 0 && used_q > 0 && used_k > 0) {
        if (used_q < total_q && dq.numel() > 0) {
            cudaMemsetAsync(ptrs[8], 0, (size_t)dq.numel() * dq.element_size(), stream);
        }
        if (used_k < total_k) {
            if (dk_exp.numel() > 0) {
                cudaMemsetAsync(ptrs[9], 0, (size_t)dk_exp.numel() * dk_exp.element_size(), stream);
            }
            if (dv_exp.numel() > 0) {
                cudaMemsetAsync(ptrs[10], 0, (size_t)dv_exp.numel() * dv_exp.element_size(), stream);
            }
        }
        run_mha_bwd(params, stream);
    } else {
        if (dq.numel() > 0) {
            cudaMemsetAsync(ptrs[8], 0, (size_t)dq.numel() * dq.element_size(), stream);
        }
        if (dk_exp.numel() > 0) {
            cudaMemsetAsync(ptrs[9], 0, (size_t)dk_exp.numel() * dk_exp.element_size(), stream);
        }
        if (dv_exp.numel() > 0) {
            cudaMemsetAsync(ptrs[10], 0, (size_t)dv_exp.numel() * dv_exp.element_size(), stream);
        }
    }
    if (is_gqa) {
        at::sum_out(dk, at::reshape(dk_exp, {total_k, num_heads_k, num_heads / num_heads_k, head_size}), {2});
        at::sum_out(dv, at::reshape(dv_exp, {total_k, num_heads_k, num_heads / num_heads_k, head_size}), {2});
    }
    return {dq, dk, dv};
}

} // namespace FLASH_NAMESPACE

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_raw_dense_fwd_address", []() {
        return reinterpret_cast<uintptr_t>(&FLASH_NAMESPACE::jt_raw_dense_fwd);
    });
    m.def("fwd", &FLASH_NAMESPACE::jt_fwd, "Jittor direct forward");
    m.def("varlen_fwd", &FLASH_NAMESPACE::jt_varlen_fwd, "Jittor direct varlen forward");
    m.def("varlen_qkvpacked_fwd", &FLASH_NAMESPACE::jt_varlen_qkvpacked_fwd, "Jittor direct varlen qkvpacked forward");
    m.def("varlen_kvpacked_fwd", &FLASH_NAMESPACE::jt_varlen_kvpacked_fwd, "Jittor direct varlen kvpacked forward");
    m.def("qkvpacked_fwd", &FLASH_NAMESPACE::jt_qkvpacked_fwd, "Jittor direct qkvpacked forward");
    m.def("kvpacked_fwd", &FLASH_NAMESPACE::jt_kvpacked_fwd, "Jittor direct kvpacked forward");
    m.def("fwd_train", &FLASH_NAMESPACE::jt_fwd_train, "Jittor direct training forward");
    m.def("varlen_fwd_train", &FLASH_NAMESPACE::jt_varlen_fwd_train, "Jittor direct varlen training forward");
    m.def("bwd_fast", &FLASH_NAMESPACE::jt_bwd_fast, "Jittor direct backward");
    m.def("varlen_bwd_fast", &FLASH_NAMESPACE::jt_varlen_bwd_fast, "Jittor direct varlen backward");
}
'''
    try:
        old = path.read_text(encoding="utf-8")
    except OSError:
        old = None
    if old != body:
        path.write_text(body, encoding="utf-8")
    return _facade.os.fspath(path)
