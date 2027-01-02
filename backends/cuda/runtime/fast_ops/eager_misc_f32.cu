// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
// Precompiled FP32 eager CUDA kernels (strict-IEEE mean / fused affine+mean,
// 2D row/pair gather, dim-0 index_add, stream-ordered async memset/memcpy)
// and primary-context / user-stream cached cuBLAS SGEMM eager launcher.
// Compiled once at build time with `--prec-div=true --prec-sqrt=true --fmad=false`.
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>
#if !defined(_WIN32)
#include <dlfcn.h>
#include <unistd.h>
#endif

#include "common.cuh"
#include "mem/allocator.h"
#include "runtime/backend_streams.h"
#include "runtime/cuda_streams.h"
#include "runtime/graph_capture.h"
#include "utils/flags.h"

namespace jittor {

#if !defined(_WIN32)
DECLARE_FLAG(string, nvcc_path);
#endif

namespace {
using namespace fast_ops_detail;

__device__ __forceinline__ float eager_warp_reduce_sum(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float eager_block_reduce_sum(float local) {
    __shared__ float s_warp[8];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid = static_cast<int>(threadIdx.x) >> 5;
    local = eager_warp_reduce_sum(local);
    if (lane == 0) s_warp[wid] = local;
    __syncthreads();
    float out = 0.0f;
    if (wid == 0) {
        const float v = (lane < 8) ? s_warp[lane] : 0.0f;
        out = eager_warp_reduce_sum(v);
    }
    return out;
}

__global__ void k_eager_mean_partial_f32(const float* __restrict__ x,
                                         float* __restrict__ out,
                                         int64_t n, int single_block) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    if (n >= 4 && is_aligned16(x)) {
        const int64_t n4 = n >> 2;
        const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
        for (int64_t i = tid; i < n4; i += stride) {
            const float4 v = x4[i];
            s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
        }
        const int64_t tail_base = n4 << 2;
        if (blockIdx.x == 0 && threadIdx.x < 4) {
            const int64_t idx = tail_base + threadIdx.x;
            if (idx < n) s0 += x[idx];
        }
    } else {
        for (int64_t i = tid; i < n; i += stride) {
            s0 += x[i];
        }
    }
    const float sum = eager_block_reduce_sum((s0 + s1) + (s2 + s3));
    if (threadIdx.x == 0) {
        out[blockIdx.x] = single_block ? static_cast<float>(static_cast<double>(sum) / static_cast<double>(n)) : sum;
    }
}

__device__ __forceinline__ float apply_affine_strict(float x, float a, float b, int mode) {
    switch (mode) {
        case 0: return __fadd_rn(__fmul_rn(x, a), b);
        case 1: return __fsub_rn(__fmul_rn(x, a), b);
        case 2: return __fsub_rn(b, __fmul_rn(x, a));
        case 3: return __fmul_rn(x, a);
        case 4: return __fadd_rn(x, b);
        case 5: return __fsub_rn(x, b);
        default: return __fsub_rn(b, x);
    }
}

__global__ void k_eager_affine_mean_partial_f32(const float* __restrict__ src,
                                                float* __restrict__ dst,
                                                float* __restrict__ partial,
                                                int64_t n, float a, float b,
                                                int mode, int single_block) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    if (n >= 4 && is_aligned16(src) && is_aligned16(dst)) {
        const int64_t n4 = n >> 2;
        const float4* __restrict__ s4 = reinterpret_cast<const float4*>(src);
        float4* __restrict__ d4 = reinterpret_cast<float4*>(dst);
        for (int64_t i = tid; i < n4; i += stride) {
            const float4 v = s4[i];
            float4 r;
            r.x = apply_affine_strict(v.x, a, b, mode);
            r.y = apply_affine_strict(v.y, a, b, mode);
            r.z = apply_affine_strict(v.z, a, b, mode);
            r.w = apply_affine_strict(v.w, a, b, mode);
            d4[i] = r;
            s0 += r.x; s1 += r.y; s2 += r.z; s3 += r.w;
        }
        const int64_t tail_base = n4 << 2;
        if (blockIdx.x == 0 && threadIdx.x < 4) {
            const int64_t idx = tail_base + threadIdx.x;
            if (idx < n) {
                const float rv = apply_affine_strict(src[idx], a, b, mode);
                dst[idx] = rv;
                s0 += rv;
            }
        }
    } else {
        for (int64_t i = tid; i < n; i += stride) {
            const float rv = apply_affine_strict(src[i], a, b, mode);
            dst[i] = rv;
            s0 += rv;
        }
    }
    const float sum = eager_block_reduce_sum((s0 + s1) + (s2 + s3));
    if (threadIdx.x == 0) {
        partial[blockIdx.x] = single_block ? static_cast<float>(static_cast<double>(sum) / static_cast<double>(n)) : sum;
    }
}

__global__ void k_eager_mean_finish_f32(const float* __restrict__ partial,
                                        float* __restrict__ out,
                                        int blocks, int64_t n) {
    double acc = 0.0;
    for (int i = static_cast<int>(threadIdx.x); i < blocks; i += static_cast<int>(blockDim.x)) {
        acc += static_cast<double>(partial[i]);
    }
    __shared__ double s_val[256];
    s_val[threadIdx.x] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (static_cast<int>(threadIdx.x) < s) s_val[threadIdx.x] += s_val[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out[0] = static_cast<float>(s_val[0] / static_cast<double>(n));
    }
}

__device__ __forceinline__ int64_t eager_bounded_index(
        int64_t v, int64_t size, int dim, IndexFault* fault) {
    const int64_t w = v < 0 ? v + size : v;
    if (w < 0 || w >= size) {
        if (fault && atomicCAS(&fault->claimed, 0, 1) == 0) {
            fault->index = v;
            fault->size = size;
            __threadfence_system();
            fault->dim = dim;
            __threadfence_system();
        } else {
            printf("[jittor] index %lld is out of bounds for dimension %d "
                   "with size %lld\n",
                   static_cast<long long>(v), dim, static_cast<long long>(size));
        }
        __trap();
        return 0;
    }
    return w;
}

__global__ void k_eager_gather_rows_2d_f32(const float* __restrict__ x,
                                           const void* __restrict__ idx_raw,
                                           float* __restrict__ out,
                                           int64_t N, int64_t E, int64_t C,
                                           int64_t bpr, int idx_i32,
                                           IndexFault* fault) {
    const int64_t total_blocks = E * bpr;
    const bool vec16 = ((C * 4LL) & 15LL) == 0LL;
    const int64_t n_vec = C >> 2;
    for (int64_t blk = static_cast<int64_t>(blockIdx.x); blk < total_blocks;
            blk += static_cast<int64_t>(gridDim.x)) {
        const int64_t row = blk / bpr;
        const int64_t tile = blk - row * bpr;
        int64_t src_idx = idx_i32
            ? static_cast<int64_t>(reinterpret_cast<const int*>(idx_raw)[row])
            : reinterpret_cast<const int64_t*>(idx_raw)[row];
        src_idx = eager_bounded_index(src_idx, N, 0, fault);
        float* __restrict__ dst_row = out + row * C;
        const float* __restrict__ src_row = x + src_idx * C;
        const int64_t start = tile * blockDim.x + threadIdx.x;
        const int64_t step = bpr * blockDim.x;
        if (vec16 && is_aligned16(dst_row) && is_aligned16(src_row)) {
            uint4* __restrict__ dv = reinterpret_cast<uint4*>(dst_row);
            const uint4* __restrict__ sv = reinterpret_cast<const uint4*>(src_row);
            for (int64_t i = start; i < n_vec; i += step) dv[i] = sv[i];
        } else {
            for (int64_t c = start; c < C; c += step) dst_row[c] = src_row[c];
        }
    }
}

__global__ void k_eager_gather_pairs_2d_f32(const float* __restrict__ x,
                                            const void* __restrict__ idx0_raw,
                                            const void* __restrict__ idx1_raw,
                                            float* __restrict__ out,
                                            int64_t N, int64_t K, int64_t E,
                                            int idx0_i32, int idx1_i32,
                                            IndexFault* fault) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            e < E; e += stride) {
        int64_t r = idx0_i32
            ? static_cast<int64_t>(reinterpret_cast<const int*>(idx0_raw)[e])
            : reinterpret_cast<const int64_t*>(idx0_raw)[e];
        int64_t c = idx1_i32
            ? static_cast<int64_t>(reinterpret_cast<const int*>(idx1_raw)[e])
            : reinterpret_cast<const int64_t*>(idx1_raw)[e];
        r = eager_bounded_index(r, N, 0, fault);
        c = eager_bounded_index(c, K, 1, fault);
        out[e] = x[r * K + c];
    }
}

__global__ void k_eager_index_add_dim0_f32(float* __restrict__ out,
                                           const void* __restrict__ idx_raw,
                                           const float* __restrict__ val,
                                           const float* __restrict__ scale,
                                           int64_t E, int64_t N, int64_t C,
                                           int64_t bpr, float alpha,
                                           int has_scale, int has_alpha, int idx_i32,
                                           IndexFault* fault) {
    const int64_t total_blocks = E * bpr;
    for (int64_t blk = static_cast<int64_t>(blockIdx.x); blk < total_blocks;
            blk += static_cast<int64_t>(gridDim.x)) {
        const int64_t row = blk / bpr;
        const int64_t tile = blk - row * bpr;
        int64_t dst = idx_i32
            ? static_cast<int64_t>(reinterpret_cast<const int*>(idx_raw)[row])
            : reinterpret_cast<const int64_t*>(idx_raw)[row];
        dst = eager_bounded_index(dst, N, 0, fault);
        const float sf = has_scale ? scale[row] : 1.0f;
        float* __restrict__ dst_row = out + dst * C;
        const float* __restrict__ val_row = val + row * C;
        const int64_t start = tile * blockDim.x + threadIdx.x;
        const int64_t step = bpr * blockDim.x;
        if (!has_scale && !has_alpha) {
            for (int64_t c = start; c < C; c += step) atomicAdd(dst_row + c, val_row[c]);
        } else if (has_scale && !has_alpha) {
            for (int64_t c = start; c < C; c += step) atomicAdd(dst_row + c, val_row[c] * sf);
        } else if (!has_scale && has_alpha) {
            for (int64_t c = start; c < C; c += step) atomicAdd(dst_row + c, val_row[c] * alpha);
        } else {
            for (int64_t c = start; c < C; c += step) atomicAdd(dst_row + c, (val_row[c] * sf) * alpha);
        }
    }
}

#if !defined(_WIN32)
std::string g_wheel_cublas_dirs;

struct FastCublasEager {
    using cublasHandle_t = void*;
    using cublasStatus_t = int;
    static constexpr cublasStatus_t kSuccess = 0;

    bool available = false;
    void* cublas_h = nullptr;
    cublasStatus_t (*cublasCreate_v2)(cublasHandle_t*) = nullptr;
    cublasStatus_t (*cublasDestroy_v2)(cublasHandle_t) = nullptr;
    cublasStatus_t (*cublasSetStream_v2)(cublasHandle_t, void*) = nullptr;
    cublasStatus_t (*cublasSetMathMode)(cublasHandle_t, int) = nullptr;
    cublasStatus_t (*cublasSgemm_v2)(cublasHandle_t, int, int, int, int, int,
                                     const float*, const float*, int,
                                     const float*, int,
                                     const float*, float*, int) = nullptr;

    struct UserHandleEntry {
        int device = -1;
        void* ctx = nullptr;
        cublasHandle_t handle = nullptr;
    };

    std::mutex mu;
    // Only primary-context handles are cached here; non-primary secondary
    // contexts are rejected fail-closed so destroyed contexts never leak
    // or collide on recycled CUcontext addresses.
    std::unordered_map<void*, cublasHandle_t> by_ctx;
    std::unordered_map<uint64, UserHandleEntry> by_user_stream;
    bool destroy_cb_registered = false;
    void* last_ctx = nullptr;
    cublasHandle_t last_handle = nullptr;

    static std::atomic<FastCublasEager*>& initialized_ptr() {
        static std::atomic<FastCublasEager*> ptr{nullptr};
        return ptr;
    }

    static FastCublasEager& instance() {
        static FastCublasEager* inst = new FastCublasEager();
        static std::once_flag once;
        std::call_once(once, [&]() {
            inst->init();
            initialized_ptr().store(inst, std::memory_order_release);
        });
        return *inst;
    }

    void destroy_primary_handle(cublasHandle_t h, int device, void* /*ctx*/) {
        if (!h || !cublasDestroy_v2) return;
        PrimaryCtxCleanupScope ctx_scope(device);
        if (ctx_scope.active) {
            cublasDestroy_v2(h);
        }
    }

    uint64_t cached_handle_count() {
        std::lock_guard<std::mutex> g(mu);
        return static_cast<uint64_t>(by_ctx.size() + by_user_stream.size());
    }

    static void on_user_stream_destroy(int /*device*/, uint64 stream_handle) {
        FastCublasEager* self = initialized_ptr().load(std::memory_order_acquire);
        if (!self) return;
        UserHandleEntry entry{};
        {
            std::lock_guard<std::mutex> g(self->mu);
            auto it = self->by_user_stream.find(stream_handle);
            if (it == self->by_user_stream.end()) return;
            entry = it->second;
            self->by_user_stream.erase(it);
        }
        self->destroy_primary_handle(entry.handle, entry.device, entry.ctx);
    }

    bool bind_symbols_from(void* handle, bool close_on_fail) {
        if (!handle) return false;
        auto load_cb = [&](auto& fn, const char* sym) -> bool {
            using FnT = typename std::remove_reference<decltype(fn)>::type;
            fn = reinterpret_cast<FnT>(dlsym(handle, sym));
            return fn != nullptr;
        };
        if (load_cb(cublasCreate_v2, "cublasCreate_v2") &&
            load_cb(cublasDestroy_v2, "cublasDestroy_v2") &&
            load_cb(cublasSetStream_v2, "cublasSetStream_v2") &&
            load_cb(cublasSetMathMode, "cublasSetMathMode") &&
            load_cb(cublasSgemm_v2, "cublasSgemm_v2")) {
            cublas_h = (handle == RTLD_DEFAULT) ? nullptr : handle;
            available = true;
            return true;
        }
        cublasCreate_v2 = nullptr;
        cublasDestroy_v2 = nullptr;
        cublasSetStream_v2 = nullptr;
        cublasSetMathMode = nullptr;
        cublasSgemm_v2 = nullptr;
        if (close_on_fail && handle != RTLD_DEFAULT) dlclose(handle);
        return false;
    }

    void init() {
        ensure_cuda_driver_api_loaded();
        std::vector<std::string> dirs;
        std::vector<std::string> explicit_files;
        auto add_dir = [&](const std::string& d) {
            if (!d.empty() && std::find(dirs.begin(), dirs.end(), d) == dirs.end())
                dirs.push_back(d);
        };
        auto add_colon_dirs = [&](const std::string& list, bool allow_files) {
            size_t pos = 0;
            while (pos < list.size()) {
                size_t next = list.find(':', pos);
                if (next == std::string::npos) next = list.size();
                if (next > pos) {
                    std::string item = list.substr(pos, next - pos);
                    if (allow_files && item.find(".so") != std::string::npos) {
                        explicit_files.push_back(item);
                        auto slash = item.rfind('/');
                        if (slash != std::string::npos) add_dir(item.substr(0, slash));
                    } else {
                        add_dir(item);
                    }
                }
                pos = next + 1;
            }
        };
        auto add_root = [&](const std::string& r) {
            if (r.empty()) return;
            add_dir(r + "/lib64");
            add_dir(r + "/lib");
            add_dir(r + "/targets/x86_64-linux/lib");
            add_dir(r + "/targets/aarch64-linux/lib");
        };

        std::string explicit_slot0;
        std::string wheel_dirs;
        {
            std::lock_guard<std::mutex> lk(lib_path_mutex());
            explicit_slot0 = registered_lib_path(0);
            wheel_dirs = g_wheel_cublas_dirs;
        }
        // Precedence: explicit slot 0 -> nvcc_path -> CUDA_HOME -> CUDA_PATH
        // -> LD_LIBRARY_PATH -> nvidia.cublas pip-wheel fallback -> /usr/local/cuda.
        if (!explicit_slot0.empty()) add_colon_dirs(explicit_slot0, true);
        if (!nvcc_path.empty()) {
            auto s1 = nvcc_path.rfind('/');
            if (s1 != std::string::npos) {
                std::string bin_dir = nvcc_path.substr(0, s1);
                auto s2 = bin_dir.rfind('/');
                if (s2 != std::string::npos) {
                    std::string root = bin_dir.substr(0, s2);
                    add_root(root);
                    auto s3 = root.rfind('/');
                    if (s3 != std::string::npos)
                        add_dir(root.substr(0, s3) + "/cublas/lib");
                }
            }
        }
        if (const char* ch = std::getenv("CUDA_HOME")) add_root(ch);
        if (const char* ch = std::getenv("CUDA_PATH")) add_root(ch);
        if (const char* ldp = std::getenv("LD_LIBRARY_PATH")) add_colon_dirs(ldp, false);
        if (!wheel_dirs.empty()) add_colon_dirs(wheel_dirs, false);
        add_root("/usr/local/cuda");

        const char* lt_names[] = {"libcublasLt.so.12", "libcublasLt.so.13", "libcublasLt.so", "libcublasLt.so.11"};
        const char* names[] = {"libcublas.so.12", "libcublas.so.13", "libcublas.so", "libcublas.so.11"};
        auto preload_lt_in_dir = [&](const std::string& d) {
            for (const char* lnm : lt_names) {
                std::string lp = d + "/" + lnm;
                if (access(lp.c_str(), R_OK) == 0) {
                    void* lh = dlopen(lp.c_str(), RTLD_LAZY | RTLD_GLOBAL);
                    if (lh) {
                        if (dlsym(lh, "cublasLtCreate") != nullptr) return;
                        dlclose(lh);
                    }
                }
            }
        };

        for (const auto& f : explicit_files) {
            if (access(f.c_str(), R_OK) == 0) {
                auto slash = f.rfind('/');
                if (slash != std::string::npos) preload_lt_in_dir(f.substr(0, slash));
                void* h = dlopen(f.c_str(), RTLD_LAZY | RTLD_LOCAL);
                if (bind_symbols_from(h, true)) return;
            }
        }
        for (const auto& d : dirs) {
            preload_lt_in_dir(d);
            for (const char* nm : names) {
                std::string p = d + "/" + nm;
                if (access(p.c_str(), R_OK) == 0) {
                    void* h = dlopen(p.c_str(), RTLD_LAZY | RTLD_LOCAL);
                    if (bind_symbols_from(h, true)) return;
                }
            }
        }
        for (const char* nm : {"libcublas.so.12", "libcublas.so.13", "libcublas.so"}) {
            if (void* h = dlopen(nm, RTLD_LAZY | RTLD_NOLOAD)) {
                if (bind_symbols_from(h, false)) return;
            }
            if (void* h = dlopen(nm, RTLD_LAZY | RTLD_LOCAL)) {
                if (bind_symbols_from(h, true)) return;
            }
        }
        bind_symbols_from(RTLD_DEFAULT, false);
    }

    cublasHandle_t get_primary_handle(void* ctx) {
        if (!available || !ctx) return nullptr;
        std::lock_guard<std::mutex> g(mu);
        if (ctx == last_ctx && last_handle) {
            return last_handle;
        }
        auto it = by_ctx.find(ctx);
        if (it != by_ctx.end()) {
            last_ctx = ctx;
            last_handle = it->second;
            return it->second;
        }
        cublasHandle_t h = nullptr;
        if (cublasCreate_v2(&h) != kSuccess || !h) return nullptr;
        cublasSetMathMode(h, 0); // CUBLAS_DEFAULT_MATH (strict FP32, no TF32)
        by_ctx.emplace(ctx, h);
        last_ctx = ctx;
        last_handle = h;
        return h;
    }

    cublasHandle_t get_primary_user_stream_handle(int dev_id, void* ctx, uint64 user_stream) {
        if (!available || !ctx || !user_stream) return nullptr;
        UserHandleEntry stale{};
        cublasHandle_t result = nullptr;
        {
            std::lock_guard<std::mutex> g(mu);
            auto it = by_user_stream.find(user_stream);
            if (it != by_user_stream.end()) {
                if (it->second.device == dev_id && it->second.ctx == ctx) {
                    return it->second.handle;
                }
                stale = it->second;
                by_user_stream.erase(it);
            }
            if (!destroy_cb_registered) {
                register_cuda_user_stream_destroy_callback(&FastCublasEager::on_user_stream_destroy);
                destroy_cb_registered = true;
            }
            cublasHandle_t h = nullptr;
            if (cublasCreate_v2(&h) != kSuccess || !h) {
                result = nullptr;
            } else {
                cublasSetMathMode(h, 0);
                if (cublasSetStream_v2(h, reinterpret_cast<void*>(user_stream)) != kSuccess) {
                    if (cublasDestroy_v2) cublasDestroy_v2(h);
                    result = nullptr;
                } else {
                    by_user_stream.emplace(user_stream, UserHandleEntry{dev_id, ctx, h});
                    result = h;
                }
            }
        }
        if (stale.handle) destroy_primary_handle(stale.handle, stale.device, stale.ctx);
        return result;
    }

    bool can_launch_in_current_ctx(int dev_id) const {
        if (!available) return false;
        if (graph_capture_active()) return false;
        // Never call cudart on an unbound or mismatched-device thread: doing so
        // would implicitly activate Device 0's primary context or validate the
        // wrong device before launch.
        int bound_dev = -1;
        if (query_bound_cuda_device_no_bind(bound_dev) != CallerDeviceQuery::Bound
                || bound_dev != dev_id)
            return false;
        // Fail closed on secondary contexts: decline eager fast path so the
        // standard cuBLAS/allocator path raises the canonical primary-context error.
        if (PREDICT_BRANCH_NOT_TAKEN(!cuda_is_primary_context(dev_id)))
            return false;
        const uint64 user_stream = cuda_user_stream_get_current(dev_id);
        const bool use_user_stream = user_stream != 0
            && !backend_compute_stream_ptds_forced(dev_id);
        cudaStream_t stream = use_user_stream
            ? reinterpret_cast<cudaStream_t>(user_stream)
            : reinterpret_cast<cudaStream_t>(
                  backend_stream(Device{BackendId::Cuda, dev_id}, BackendStreamKind::Compute).handle);
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        // Fail closed if stream capture status cannot be queried cleanly.
        if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess
                || cap_status != cudaStreamCaptureStatusNone) {
            cudaGetLastError();
            return false;
        }
        return true;
    }

    bool launch_sgemm_nt(const float* x, const float* w, float* y,
                         int M, int N, int K, int dev_id) {
        if (!available) return false;
        int bound_dev = -1;
        if (query_bound_cuda_device_no_bind(bound_dev) != CallerDeviceQuery::Bound
                || bound_dev != dev_id)
            return false;
        cuda_assert_primary_context(dev_id);
        void* ctx = nullptr;
        if (cuda_ctx_get_current(&ctx) != 0 || !ctx) return false;
        const uint64 user_stream = cuda_user_stream_get_current(dev_id);
        const bool use_user_stream = user_stream != 0
            && !graph_capture_active()
            && !backend_compute_stream_ptds_forced(dev_id);

        cublasHandle_t h = nullptr;
        if (PREDICT_BRANCH_NOT_TAKEN(use_user_stream)) {
            if (cuda_user_stream_is_owned(dev_id, user_stream)) {
                h = get_primary_user_stream_handle(dev_id, ctx, user_stream);
                if (!h) return false;
            } else {
                // Non-owning external stream in primary context: reuse the
                // primary-context handle and rebind stream.
                h = get_primary_handle(ctx);
                if (!h) return false;
                if (cublasSetStream_v2(h, reinterpret_cast<void*>(user_stream)) != kSuccess)
                    return false;
            }
        } else {
            h = get_primary_handle(ctx);
            if (!h) return false;
            Device dev{BackendId::Cuda, dev_id};
            void* stream = backend_stream(dev, BackendStreamKind::Compute).handle;
            if (cublasSetStream_v2(h, stream) != kSuccess) return false;
        }
        const float one = 1.0f;
        const float zero = 0.0f;
        // Row-major Y[M,N] = X[M,K] @ W[N,K]^T  <=>  Col-major Y^T[N,M] = W[N,K] @ X^T[K,M]
        return cublasSgemm_v2(h, 1 /*OP_T*/, 0 /*OP_N*/, N, M, K,
                              &one, w, K, x, K, &zero, y, N) == kSuccess;
    }
};
#endif

} // namespace

bool cuda_fast_eager_mean_f32(const float* x, float* out_mean, int64_t n, int dev_id) {
    cudaStream_t stream = fast_ops_stream(dev_id);
    const int64_t work = n >= 4 ? (n >> 2) : n;
    const int blocks = static_cast<int>(std::min<int64_t>(512, std::max<int64_t>(1, (work + 255) / 256)));
    if (blocks == 1) {
        k_eager_mean_partial_f32<<<1, 256, 0, stream>>>(x, out_mean, n, 1);
        return cudaGetLastError() == cudaSuccess;
    }
    Device dev{BackendId::Cuda, dev_id};
    Allocator* alloc = get_allocator(dev, false);
    Allocation partial(alloc, static_cast<size_t>(blocks) * sizeof(float));
    float* partial_ptr = static_cast<float*>(partial.ptr);
    k_eager_mean_partial_f32<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(x, partial_ptr, n, 0);
    if (cudaGetLastError() != cudaSuccess) return false;
    k_eager_mean_finish_f32<<<1, 256, 0, stream>>>(partial_ptr, out_mean, blocks, n);
    return cudaGetLastError() == cudaSuccess;
}

bool cuda_fast_eager_affine_mean_f32(const float* src, float* dst, float* out_mean,
                                     int64_t n, float a, float b, int mode, int dev_id) {
    cudaStream_t stream = fast_ops_stream(dev_id);
    const int64_t work = n >= 4 ? (n >> 2) : n;
    const int blocks = static_cast<int>(std::min<int64_t>(512, std::max<int64_t>(1, (work + 255) / 256)));
    if (blocks == 1) {
        k_eager_affine_mean_partial_f32<<<1, 256, 0, stream>>>(src, dst, out_mean, n, a, b, mode, 1);
        return cudaGetLastError() == cudaSuccess;
    }
    Device dev{BackendId::Cuda, dev_id};
    Allocator* alloc = get_allocator(dev, false);
    Allocation partial(alloc, static_cast<size_t>(blocks) * sizeof(float));
    float* partial_ptr = static_cast<float*>(partial.ptr);
    k_eager_affine_mean_partial_f32<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
        src, dst, partial_ptr, n, a, b, mode, 0);
    if (cudaGetLastError() != cudaSuccess) return false;
    k_eager_mean_finish_f32<<<1, 256, 0, stream>>>(partial_ptr, out_mean, blocks, n);
    return cudaGetLastError() == cudaSuccess;
}

bool cuda_fast_eager_memset_zero_async(void* ptr, size_t nbytes, int dev_id) {
    if (nbytes == 0) return true;
    return cudaMemsetAsync(ptr, 0, nbytes, fast_ops_stream(dev_id)) == cudaSuccess;
}

bool cuda_fast_eager_memcpy_htod_async(void* dst, const void* src, size_t nbytes, int dev_id) {
    if (nbytes == 0) return true;
    return cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyHostToDevice, fast_ops_stream(dev_id)) == cudaSuccess;
}

bool cuda_fast_eager_gather_rows_2d_f32(const float* x, const void* idx, float* out,
                                        int64_t N, int64_t E, int64_t C,
                                        int idx_i32, int dev_id) {
    if (N < 0 || E < 0 || C < 0) return false;
    if (E == 0) return true;
    if (N == 0) return false;
    if (C == 0) return true;
    const bool vec16 = ((C * 4LL) & 15LL) == 0LL;
    const int64_t work_per_row = vec16 ? (C >> 2) : C;
    const int64_t bpr = std::max<int64_t>(1, std::min<int64_t>((work_per_row + 255) / 256, 16));
    const int blocks = static_cast<int>(std::min<int64_t>(E * bpr, 65535));
    k_eager_gather_rows_2d_f32<<<static_cast<unsigned int>(blocks), 256, 0, fast_ops_stream(dev_id)>>>(
        x, idx, out, N, E, C, bpr, idx_i32, device_index_fault());
    return cudaGetLastError() == cudaSuccess;
}

bool cuda_fast_eager_gather_pairs_2d_f32(const float* x, const void* idx0, const void* idx1,
                                         float* out, int64_t N, int64_t K, int64_t E,
                                         int idx0_i32, int idx1_i32, int dev_id) {
    if (N < 0 || K < 0 || E < 0) return false;
    if (E == 0) return true;
    if (N == 0 || K == 0) return false;
    const int blocks = static_cast<int>(std::min<int64_t>((E + 255) / 256, 65535));
    k_eager_gather_pairs_2d_f32<<<static_cast<unsigned int>(blocks), 256, 0, fast_ops_stream(dev_id)>>>(
        x, idx0, idx1, out, N, K, E, idx0_i32, idx1_i32, device_index_fault());
    return cudaGetLastError() == cudaSuccess;
}

bool cuda_fast_eager_index_add_dim0_f32(float* out, const void* idx, const float* val,
                                        const float* scale, int64_t E, int64_t N, int64_t C,
                                        float alpha, int has_scale, int has_alpha,
                                        int idx_i32, int dev_id) {
    if (E < 0 || N < 0 || C < 0) return false;
    if (E == 0) return true;
    if (N == 0) return false;
    if (C == 0) return true;
    const int64_t bpr = std::max<int64_t>(1, std::min<int64_t>((C + 255) / 256, 32));
    const int blocks = static_cast<int>(std::min<int64_t>(E * bpr, 65535));
    k_eager_index_add_dim0_f32<<<static_cast<unsigned int>(blocks), 256, 0, fast_ops_stream(dev_id)>>>(
        out, idx, val, scale, E, N, C, bpr, alpha, has_scale, has_alpha, idx_i32, device_index_fault());
    return cudaGetLastError() == cudaSuccess;
}

bool cuda_fast_cublas_eager_available() {
#if !defined(_WIN32)
    return FastCublasEager::instance().available;
#else
    return false;
#endif
}

bool cuda_fast_cublas_eager_can_launch(int dev_id) {
#if !defined(_WIN32)
    return FastCublasEager::instance().can_launch_in_current_ctx(dev_id);
#else
    (void)dev_id;
    return false;
#endif
}

bool cuda_fast_cublas_eager_sgemm_nt(const float* x, const float* w, float* y,
                                     int M, int N, int K, int dev_id) {
#if !defined(_WIN32)
    return FastCublasEager::instance().launch_sgemm_nt(x, w, y, M, N, K, dev_id);
#else
    (void)x; (void)w; (void)y; (void)M; (void)N; (void)K; (void)dev_id;
    return false;
#endif
}

uint64_t cuda_fast_cublas_eager_cached_handle_count() {
#if !defined(_WIN32)
    FastCublasEager* inst = FastCublasEager::initialized_ptr().load(std::memory_order_acquire);
    return inst ? inst->cached_handle_count() : 0;
#else
    return 0;
#endif
}

void cuda_fast_cublas_eager_set_wheel_dirs(const char* dirs) {
#if !defined(_WIN32)
    if (!dirs || !*dirs) return;
    std::lock_guard<std::mutex> lk(lib_path_mutex());
    g_wheel_cublas_dirs = dirs;
#else
    (void)dirs;
#endif
}

} // namespace jittor
