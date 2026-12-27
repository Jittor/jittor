#include "bindings/pyjt/fast/py_fast_internal.h"
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
#include <dirent.h>
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace jittor {
using CudaDirectSubmit = int (*)(void*, void*);
static int cuda_direct_launch_with_scope(CudaDirectSubmit submit, void* args) {
    try {
        ExecutorEntryScope entry;
        DirectLaunchScope launch;
        auto stream = launch.begin_compute({BackendId::Cuda, current_device()});
        int rc = submit(args, stream.handle);
        launch.complete();
        return rc;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return -1;
    }
}

PyObject* cuda_direct_launch_guard() {
    return PyCapsule_New(reinterpret_cast<void*>(&cuda_direct_launch_with_scope),
                         "jittor.cuda_direct_launch_guard.v1", nullptr);
}

namespace compat_fast_detail {

PyObject* tracing_fn = nullptr;
PyObject* concat_fallback_fn = nullptr;
PyObject* concat_selector_state = nullptr;
PyObject* getitem_selector_state = nullptr;
#if PY_VERSION_HEX >= 0x03090000
PyObject* eager_tensor_type = nullptr;
#endif

#if defined(IS_CUDA) && !defined(IS_COREX)
VarPtr try_eager_cuda_code(const NanoVector& shape, NanoString dtype, Var* const* inputs,
                           size_t count, NativeCudaCode kernel, const char* name) {
    if (!runtime_flag_no_grad() || keep_graph || save_mem || profiler_enable
            || graph_capture_active() || state_capture_active()
            || async_exec_inflight.load(std::memory_order_acquire))
        return {};
    const auto placement = inputs[0]->placement;
    if (!placement.explicit_backend || placement.device.backend != BackendId::Cuda
            || placement.device.index != current_device()
            || placement.device.index < 0 || placement.device.index >= 64)
        return {};
    const auto ambient = frontend_placement_request();
    if (ambient.explicit_backend && ambient != placement) return {};
    for (size_t i = 0; i != count; ++i) {
        const auto* input = inputs[i];
        if (!input->is_finished() || input->flag(VarFlags::_kept)
                || input->flag(VarFlags::_execution_failed) || !input->mem_ptr
                || !input->allocator || !input->allocator->is_cuda()
                || input->placement != placement || input->device_id != placement.device.index
                || !input->is_contiguous())
            return {};
    }
    TryExecutorEntryScope entry;
    if (!entry.owns) return {};
    // Normal batches acquire/release this same stream under the same lock.
    // Once the worker is idle (entry.owns && !async_exec_inflight), acquire
    // transfers stream ownership via a non-blocking GPU event wait.
    VarPtr output = alloc_cuda_var(shape, dtype, placement.device.index, shape.size() == 0);
    LaunchRecord launch;
    launch.origin = capture_launch_origin();
    std::strncpy(launch.name, name, sizeof(launch.name) - 1);
    LaunchOperationScope launch_scope(launch);
    DirectLaunchScope launch_guard;
    const auto compute_stream = launch_guard.begin_compute(placement.device, true);
    LaunchErrorScope error_scope(placement.device, true,
                                 reinterpret_cast<uintptr_t>(compute_stream.handle));
    StepTraceDirectOpScope trace(name, placement.device.index, output->size);
    kernel.launch(inputs, output, kernel);
    launch_guard.complete();
    output->finish_pending_liveness();
    return output;
}

void run_cat_pair(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    cuda_fast_cat_pair(inputs[0]->ptr<void>(), inputs[1]->ptr<void>(), out->ptr<void>(),
        out->dsize(), kernel.first, kernel.second, out->num);
}

void run_eager_binary(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    if (out->dtype() == ns_float32) {
        cuda_fast_binary_f32(static_cast<FastBinaryOp>(kernel.first), inputs[0]->ptr<float>(),
            inputs[1]->ptr<float>(), out->ptr<float>(), out->num);
    } else {
        cuda_fast_binary_16f(static_cast<FastBinaryOp>(kernel.first), inputs[0]->mem_ptr,
            inputs[1]->mem_ptr, out->mem_ptr, out->num, out->dtype() == ns_bfloat16 ? 1 : 0);
    }
}

void run_eager_gelu(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    if (out->dtype() == ns_float32) {
        cuda_fast_unary_f32(static_cast<FastUnaryOp>(kernel.first), inputs[0]->ptr<float>(),
            out->ptr<float>(), out->num, 0, 0, 0);
    } else {
        cuda_fast_unary_16f(static_cast<FastUnaryOp>(kernel.first), inputs[0]->mem_ptr,
            out->mem_ptr, out->num, 0, 0, 0, out->dtype() == ns_bfloat16 ? 1 : 0);
    }
}

void run_eager_layer_norm(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    cuda_fast_layer_norm_f32(inputs[0]->ptr<float>(), inputs[1]->ptr<float>(),
        kernel.second ? inputs[2]->ptr<float>() : nullptr, out->ptr<float>(),
        out->num / kernel.first, kernel.first, kernel.scalar);
}

void run_eager_row_product(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    CHECK(cuda_fast_row_product_f32(inputs[0]->ptr<float>(), inputs[1]->ptr<float>(),
        out->ptr<float>(), kernel.first, kernel.second));
}

void run_eager_gemv_16f(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    cuda_fast_gemv_16f(
        inputs[0]->mem_ptr, inputs[1]->mem_ptr, out->mem_ptr,
        kernel.first, kernel.second, inputs[1]->shape[1],
        inputs[0]->dtype() == ns_bfloat16 ? 1 : 0, 0, nullptr);
}

void run_eager_gemv_16f_bias(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    cuda_fast_gemv_16f_bias(
        inputs[0]->mem_ptr, inputs[1]->mem_ptr, inputs[2]->mem_ptr, out->mem_ptr,
        kernel.first, kernel.second, inputs[1]->shape[1],
        inputs[0]->dtype() == ns_bfloat16 ? 1 : 0, 0, nullptr);
}


#if !defined(_WIN32)
// Self-contained NVRTC-compiled float4-vectorized reduction & fused affine+mean
// kernels (compiled once per process, launched directly on compute stream).
struct FastMeanNvrtc {
    using nvrtcResult = int;
    using nvrtcProgram = void*;
    using CUresult = int;
    using CUmodule = void*;
    using CUfunction = void*;
    using CUstream = void*;
    using CUcontext = void*;
    using CUdevice = int;
    static constexpr nvrtcResult kNvrtcSuccess = 0;
    static constexpr CUresult kCudaSuccess = 0;
    static constexpr int kAttrMajor = 75;
    static constexpr int kAttrMinor = 76;

    struct CtxEntry {
        CUmodule mod = nullptr;
        CUfunction fn_mean_partial = nullptr;
        CUfunction fn_affine_mean_partial = nullptr;
        CUfunction fn_mean_finish = nullptr;
        CUfunction fn_swiglu = nullptr;
        CUfunction fn_gather_rows_2d = nullptr;
        CUfunction fn_gather_pairs_2d = nullptr;
        CUfunction fn_index_add_dim0 = nullptr;
    };

    bool available = false;
    void* builtins_h = nullptr;
    void* nvrtc_h = nullptr;
    void* cuda_h = nullptr;

    nvrtcResult (*nvrtcCreateProgram)(nvrtcProgram*, const char*, const char*,
                                      int, const char* const*, const char* const*) = nullptr;
    nvrtcResult (*nvrtcDestroyProgram)(nvrtcProgram*) = nullptr;
    nvrtcResult (*nvrtcCompileProgram)(nvrtcProgram, int, const char* const*) = nullptr;
    nvrtcResult (*nvrtcGetPTXSize)(nvrtcProgram, size_t*) = nullptr;
    nvrtcResult (*nvrtcGetPTX)(nvrtcProgram, char*) = nullptr;

    CUresult (*cuModuleLoadDataEx)(CUmodule*, const void*, unsigned int, void*, void**) = nullptr;
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*cuLaunchKernel)(CUfunction,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, CUstream, void**, void**) = nullptr;
    CUresult (*cuCtxGetCurrent)(CUcontext*) = nullptr;
    CUresult (*cuCtxGetDevice)(CUdevice*) = nullptr;
    CUresult (*cuDeviceGetAttribute)(int*, int, CUdevice) = nullptr;
    CUresult (*cuMemsetD8Async)(unsigned long long, unsigned char, size_t, CUstream) = nullptr;
    CUresult (*cuMemcpyHtoDAsync)(unsigned long long, const void*, size_t, CUstream) = nullptr;

    std::mutex mu;
    std::unordered_map<int, std::string> ptx_by_arch;
    std::unordered_map<void*, CtxEntry> by_ctx;
    void* last_ctx = nullptr;
    CtxEntry last_entry{};

    static FastMeanNvrtc& instance() {
        static FastMeanNvrtc* inst = new FastMeanNvrtc();
        static std::once_flag once;
        std::call_once(once, [&]() { inst->init(); });
        return *inst;
    }

    void init() {
        cuda_h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!cuda_h) cuda_h = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
        if (!cuda_h) return;
        auto load_cu = [&](auto& fn, const char* sym) -> bool {
            using FnT = typename std::remove_reference<decltype(fn)>::type;
            fn = reinterpret_cast<FnT>(dlsym(cuda_h, sym));
            return fn != nullptr;
        };
        if (!load_cu(cuModuleLoadDataEx, "cuModuleLoadDataEx") ||
            !load_cu(cuModuleGetFunction, "cuModuleGetFunction") ||
            !load_cu(cuLaunchKernel, "cuLaunchKernel") ||
            !load_cu(cuCtxGetCurrent, "cuCtxGetCurrent") ||
            !load_cu(cuCtxGetDevice, "cuCtxGetDevice") ||
            !load_cu(cuDeviceGetAttribute, "cuDeviceGetAttribute")) {
            return;
        }
        load_cu(cuMemsetD8Async, "cuMemsetD8Async");
        if (!load_cu(cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2"))
            load_cu(cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync");

        std::vector<std::string> dirs;
        auto add_dir = [&](const std::string& d) {
            if (!d.empty() && std::find(dirs.begin(), dirs.end(), d) == dirs.end())
                dirs.push_back(d);
        };
        auto add_root = [&](const std::string& r) {
            if (r.empty()) return;
            add_dir(r + "/lib64");
            add_dir(r + "/lib");
            add_dir(r + "/targets/x86_64-linux/lib");
            add_dir(r + "/targets/aarch64-linux/lib");
        };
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
                        add_dir(root.substr(0, s3) + "/cuda_nvrtc/lib");
                }
            }
        }
        if (const char* ch = std::getenv("CUDA_HOME")) add_root(ch);
        if (const char* ch = std::getenv("CUDA_PATH")) add_root(ch);
        add_root("/usr/local/cuda");

        for (const auto& d : dirs) {
            if (!builtins_h) {
                DIR* dp = opendir(d.c_str());
                if (dp) {
                    while (struct dirent* ent = readdir(dp)) {
                        std::string n = ent->d_name;
                        if (n.rfind("libnvrtc-builtins.so", 0) == 0 && n.find(".alt.") == std::string::npos) {
                            std::string p = d + "/" + n;
                            void* h = dlopen(p.c_str(), RTLD_LAZY | RTLD_GLOBAL);
                            if (h) { builtins_h = h; break; }
                        }
                    }
                    closedir(dp);
                }
            }
            const char* names[] = {"libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so.11.2"};
            for (const char* nm : names) {
                std::string p = d + "/" + nm;
                if (access(p.c_str(), R_OK) == 0) {
                    nvrtc_h = dlopen(p.c_str(), RTLD_LAZY | RTLD_LOCAL);
                    if (nvrtc_h) break;
                }
            }
            if (nvrtc_h) break;
        }
        if (!nvrtc_h) nvrtc_h = dlopen("libnvrtc.so.12", RTLD_LAZY | RTLD_LOCAL);
        if (!nvrtc_h) nvrtc_h = dlopen("libnvrtc.so", RTLD_LAZY | RTLD_LOCAL);
        if (!nvrtc_h) return;

        auto load_nv = [&](auto& fn, const char* sym) -> bool {
            using FnT = typename std::remove_reference<decltype(fn)>::type;
            fn = reinterpret_cast<FnT>(dlsym(nvrtc_h, sym));
            return fn != nullptr;
        };
        if (!load_nv(nvrtcCreateProgram, "nvrtcCreateProgram") ||
            !load_nv(nvrtcDestroyProgram, "nvrtcDestroyProgram") ||
            !load_nv(nvrtcCompileProgram, "nvrtcCompileProgram") ||
            !load_nv(nvrtcGetPTXSize, "nvrtcGetPTXSize") ||
            !load_nv(nvrtcGetPTX, "nvrtcGetPTX")) {
            return;
        }
        available = true;
    }

    static const char* kernel_source() {
        return R"(
extern "C" {

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float local) {
    __shared__ float s_warp[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    local = warp_reduce_sum(local);
    if (lane == 0) s_warp[wid] = local;
    __syncthreads();
    float out = 0.0f;
    if (wid == 0) {
        float v = (lane < 8) ? s_warp[lane] : 0.0f;
        out = warp_reduce_sum(v);
    }
    return out;
}

__global__ void k_mean_partial_f32(const float* __restrict__ x, float* __restrict__ out,
                                   long long n, int single_block) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    if (n >= 4 && (((unsigned long long)x) & 15ull) == 0ull) {
        long long n4 = n >> 2;
        const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
        for (long long i = tid; i < n4; i += stride) {
            float4 v = x4[i];
            s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
        }
        long long tail_base = n4 << 2;
        if (blockIdx.x == 0 && threadIdx.x < 4) {
            long long idx = tail_base + threadIdx.x;
            if (idx < n) s0 += x[idx];
        }
    } else {
        for (long long i = tid; i < n; i += stride) {
            s0 += x[i];
        }
    }
    float sum = block_reduce_sum((s0 + s1) + (s2 + s3));
    if (threadIdx.x == 0) {
        out[blockIdx.x] = single_block ? (float)((double)sum / (double)n) : sum;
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

__global__ void k_affine_mean_partial_f32(const float* __restrict__ src,
                                          float* __restrict__ dst,
                                          float* __restrict__ partial,
                                          long long n, float a, float b,
                                          int mode, int single_block) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    if (n >= 4 && (((unsigned long long)src) & 15ull) == 0ull
            && (((unsigned long long)dst) & 15ull) == 0ull) {
        long long n4 = n >> 2;
        const float4* __restrict__ s4 = reinterpret_cast<const float4*>(src);
        float4* __restrict__ d4 = reinterpret_cast<float4*>(dst);
        for (long long i = tid; i < n4; i += stride) {
            float4 v = s4[i];
            float4 r;
            r.x = apply_affine_strict(v.x, a, b, mode);
            r.y = apply_affine_strict(v.y, a, b, mode);
            r.z = apply_affine_strict(v.z, a, b, mode);
            r.w = apply_affine_strict(v.w, a, b, mode);
            d4[i] = r;
            s0 += r.x; s1 += r.y; s2 += r.z; s3 += r.w;
        }
        long long tail_base = n4 << 2;
        if (blockIdx.x == 0 && threadIdx.x < 4) {
            long long idx = tail_base + threadIdx.x;
            if (idx < n) {
                float rv = apply_affine_strict(src[idx], a, b, mode);
                dst[idx] = rv;
                s0 += rv;
            }
        }
    } else {
        for (long long i = tid; i < n; i += stride) {
            float rv = apply_affine_strict(src[i], a, b, mode);
            dst[i] = rv;
            s0 += rv;
        }
    }
    float sum = block_reduce_sum((s0 + s1) + (s2 + s3));
    if (threadIdx.x == 0) {
        partial[blockIdx.x] = single_block ? (float)((double)sum / (double)n) : sum;
    }
}

__global__ void k_mean_finish_f32(const float* __restrict__ partial,
                                  float* __restrict__ out,
                                  int blocks, long long n) {
    double acc = 0.0;
    for (int i = threadIdx.x; i < blocks; i += blockDim.x) {
        acc += (double)partial[i];
    }
    __shared__ double s_val[256];
    s_val[threadIdx.x] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) s_val[threadIdx.x] += s_val[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out[0] = (float)(s_val[0] / (double)n);
    }
}

__global__ void k_swiglu_f32(const float* __restrict__ gate,
                             const float* __restrict__ up,
                             float* __restrict__ out,
                             long long n) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long stride = (long long)gridDim.x * blockDim.x;
    if (n >= 4 && ((((unsigned long long)gate | (unsigned long long)up | (unsigned long long)out) & 15ull) == 0ull)) {
        long long n4 = n >> 2;
        const float4* __restrict__ g4 = reinterpret_cast<const float4*>(gate);
        const float4* __restrict__ u4 = reinterpret_cast<const float4*>(up);
        float4* __restrict__ o4 = reinterpret_cast<float4*>(out);
        for (long long i = tid; i < n4; i += stride) {
            float4 g = g4[i];
            float4 u = u4[i];
            float4 r;
            r.x = (g.x / (1.0f + expf(-g.x))) * u.x;
            r.y = (g.y / (1.0f + expf(-g.y))) * u.y;
            r.z = (g.z / (1.0f + expf(-g.z))) * u.z;
            r.w = (g.w / (1.0f + expf(-g.w))) * u.w;
            o4[i] = r;
        }
        long long tail = n4 << 2;
        if (blockIdx.x == 0 && threadIdx.x < 4) {
            long long i = tail + threadIdx.x;
            if (i < n) {
                float gx = gate[i];
                out[i] = (gx / (1.0f + expf(-gx))) * up[i];
            }
        }
    } else {
        for (long long i = tid; i < n; i += stride) {
            float gx = gate[i];
            out[i] = (gx / (1.0f + expf(-gx))) * up[i];
        }
    }
}

struct JtIndexFault {
    long long index;
    long long size;
    int dim;
    int claimed;
};

__device__ int printf(const char*, ...);

__device__ __forceinline__ long long jt_bounded_index(
        long long v, long long size, int dim, JtIndexFault* fault) {
    long long w = v < 0 ? v + size : v;
    if (w < 0 || w >= size) {
        if (fault && atomicCAS(&fault->claimed, 0, 1) == 0) {
            fault->index = v;
            fault->size = size;
            __threadfence_system();
            fault->dim = dim;
            __threadfence_system();
        } else {
            printf("[jittor] index %lld is out of bounds for dimension %d "
                   "with size %lld\n", v, dim, size);
        }
        __trap();
        return 0;
    }
    return w;
}

__global__ void k_gather_rows_2d_f32(const float* __restrict__ x,
                                     const void* __restrict__ idx_raw,
                                     float* __restrict__ out,
                                     long long N, long long E, long long C,
                                     long long bpr, int idx_i32,
                                     JtIndexFault* fault) {
    long long total_blocks = E * bpr;
    bool vec16 = ((C * 4LL) & 15LL) == 0LL;
    long long n_vec = C >> 2;
    for (long long blk = (long long)blockIdx.x; blk < total_blocks; blk += (long long)gridDim.x) {
        long long row = blk / bpr;
        long long tile = blk - row * bpr;
        long long src_idx = idx_i32
            ? (long long)(reinterpret_cast<const int*>(idx_raw)[row])
            : reinterpret_cast<const long long*>(idx_raw)[row];
        src_idx = jt_bounded_index(src_idx, N, 0, fault);
        float* __restrict__ dst_row = out + row * C;
        const float* __restrict__ src_row = x + src_idx * C;
        long long start = tile * blockDim.x + threadIdx.x;
        long long step = bpr * blockDim.x;
        if (vec16 && ((((unsigned long long)dst_row | (unsigned long long)src_row) & 15ull) == 0ull)) {
            uint4* __restrict__ dv = reinterpret_cast<uint4*>(dst_row);
            const uint4* __restrict__ sv = reinterpret_cast<const uint4*>(src_row);
            for (long long i = start; i < n_vec; i += step) dv[i] = sv[i];
        } else {
            for (long long c = start; c < C; c += step) dst_row[c] = src_row[c];
        }
    }
}

__global__ void k_gather_pairs_2d_f32(const float* __restrict__ x,
                                      const void* __restrict__ idx0_raw,
                                      const void* __restrict__ idx1_raw,
                                      float* __restrict__ out,
                                      long long N, long long K, long long E,
                                      int idx0_i32, int idx1_i32,
                                      JtIndexFault* fault) {
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x; e < E; e += stride) {
        long long r = idx0_i32
            ? (long long)(reinterpret_cast<const int*>(idx0_raw)[e])
            : reinterpret_cast<const long long*>(idx0_raw)[e];
        long long c = idx1_i32
            ? (long long)(reinterpret_cast<const int*>(idx1_raw)[e])
            : reinterpret_cast<const long long*>(idx1_raw)[e];
        r = jt_bounded_index(r, N, 0, fault);
        c = jt_bounded_index(c, K, 1, fault);
        out[e] = x[r * K + c];
    }
}

__global__ void k_index_add_dim0_f32(float* __restrict__ out,
                                     const void* __restrict__ idx_raw,
                                     const float* __restrict__ val,
                                     const float* __restrict__ scale,
                                     long long E, long long N, long long C,
                                     long long bpr, float alpha,
                                     int has_scale, int has_alpha, int idx_i32,
                                     JtIndexFault* fault) {
    long long total_blocks = E * bpr;
    for (long long blk = (long long)blockIdx.x; blk < total_blocks; blk += (long long)gridDim.x) {
        long long row = blk / bpr;
        long long tile = blk - row * bpr;
        long long dst = idx_i32
            ? (long long)(reinterpret_cast<const int*>(idx_raw)[row])
            : reinterpret_cast<const long long*>(idx_raw)[row];
        dst = jt_bounded_index(dst, N, 0, fault);
        float sf = has_scale ? scale[row] : 1.0f;
        float* __restrict__ dst_row = out + dst * C;
        const float* __restrict__ val_row = val + row * C;
        long long start = tile * blockDim.x + threadIdx.x;
        long long step = bpr * blockDim.x;
        if (!has_scale && !has_alpha) {
            for (long long c = start; c < C; c += step) atomicAdd(dst_row + c, val_row[c]);
        } else if (has_scale && !has_alpha) {
            for (long long c = start; c < C; c += step) atomicAdd(dst_row + c, val_row[c] * sf);
        } else if (!has_scale && has_alpha) {
            for (long long c = start; c < C; c += step) atomicAdd(dst_row + c, val_row[c] * alpha);
        } else {
            for (long long c = start; c < C; c += step) atomicAdd(dst_row + c, (val_row[c] * sf) * alpha);
        }
    }
}

} // extern "C"
)";
    }

    bool compile_ptx(int arch, std::string& ptx_out) {
        int candidates[3] = {arch, 80, 70};
        for (int c = 0; c < 3; ++c) {
            int a = candidates[c];
            if (a <= 0) continue;
            if (c > 0 && a >= arch) continue;
            nvrtcProgram prog = nullptr;
            if (nvrtcCreateProgram(&prog, kernel_source(), "fast_mean.cu", 0, nullptr, nullptr) != kNvrtcSuccess)
                return false;
            std::string arch_opt = "--gpu-architecture=compute_" + std::to_string(a);
            const char* opts[] = {arch_opt.c_str(), "--fmad=false"};
            nvrtcResult rc = nvrtcCompileProgram(prog, 2, opts);
            if (rc == kNvrtcSuccess) {
                size_t ptx_sz = 0;
                if (nvrtcGetPTXSize(prog, &ptx_sz) == kNvrtcSuccess && ptx_sz > 0) {
                    ptx_out.resize(ptx_sz);
                    if (nvrtcGetPTX(prog, &ptx_out[0]) == kNvrtcSuccess) {
                        nvrtcDestroyProgram(&prog);
                        return true;
                    }
                }
            }
            nvrtcDestroyProgram(&prog);
        }
        return false;
    }

    bool get_entry(CtxEntry& out) {
        if (!available) return false;
        CUcontext ctx = nullptr;
        if (cuCtxGetCurrent(&ctx) != kCudaSuccess || !ctx) return false;
        if (!PREDICT_BRANCH_NOT_TAKEN(!(ctx == last_ctx && last_entry.fn_mean_partial))) {
            out = last_entry;
            return true;
        }
        std::lock_guard<std::mutex> g(mu);
        auto it = by_ctx.find(ctx);
        if (it != by_ctx.end()) {
            last_ctx = ctx;
            last_entry = it->second;
            out = it->second;
            return true;
        }
        CUdevice cdev = 0;
        if (cuCtxGetDevice(&cdev) != kCudaSuccess) return false;
        int major = 7, minor = 0;
        cuDeviceGetAttribute(&major, kAttrMajor, cdev);
        cuDeviceGetAttribute(&minor, kAttrMinor, cdev);
        int arch = major * 10 + minor;
        auto pit = ptx_by_arch.find(arch);
        if (pit == ptx_by_arch.end()) {
            std::string ptx;
            if (!compile_ptx(arch, ptx)) return false;
            pit = ptx_by_arch.emplace(arch, std::move(ptx)).first;
        }
        CtxEntry entry{};
        if (cuModuleLoadDataEx(&entry.mod, pit->second.c_str(), 0, nullptr, nullptr) != kCudaSuccess)
            return false;
        if (cuModuleGetFunction(&entry.fn_mean_partial, entry.mod, "k_mean_partial_f32") != kCudaSuccess ||
            cuModuleGetFunction(&entry.fn_affine_mean_partial, entry.mod, "k_affine_mean_partial_f32") != kCudaSuccess ||
            cuModuleGetFunction(&entry.fn_mean_finish, entry.mod, "k_mean_finish_f32") != kCudaSuccess ||
            cuModuleGetFunction(&entry.fn_swiglu, entry.mod, "k_swiglu_f32") != kCudaSuccess ||
            cuModuleGetFunction(&entry.fn_gather_rows_2d, entry.mod, "k_gather_rows_2d_f32") != kCudaSuccess ||
            cuModuleGetFunction(&entry.fn_gather_pairs_2d, entry.mod, "k_gather_pairs_2d_f32") != kCudaSuccess ||
            cuModuleGetFunction(&entry.fn_index_add_dim0, entry.mod, "k_index_add_dim0_f32") != kCudaSuccess) {
            return false;
        }
        by_ctx.emplace(ctx, entry);
        last_ctx = ctx;
        last_entry = entry;
        out = entry;
        return true;
    }

    bool launch_mean(const float* x, float* out_mean, int64_t n, int dev_id) {
        CtxEntry e{};
        if (!get_entry(e)) return false;
        Device dev{BackendId::Cuda, dev_id};
        CUstream stream = static_cast<CUstream>(backend_stream(dev, BackendStreamKind::Compute).handle);
        int64_t work = n >= 4 ? (n >> 2) : n;
        int blocks = static_cast<int>(std::min<int64_t>(512, std::max<int64_t>(1, (work + 255) / 256)));
        long long n_ll = static_cast<long long>(n);
        if (blocks == 1) {
            int single = 1;
            const void* x_p = x;
            void* o_p = out_mean;
            void* args[] = {&x_p, &o_p, &n_ll, &single};
            return cuLaunchKernel(e.fn_mean_partial, 1, 1, 1, 256, 1, 1, 0, stream, args, nullptr) == kCudaSuccess;
        }
        Allocator* alloc = get_allocator(dev, false);
        Allocation partial(alloc, static_cast<size_t>(blocks) * sizeof(float));
        int single = 0;
        const void* x_p = x;
        void* p_p = partial.ptr;
        void* o_p = out_mean;
        void* args1[] = {&x_p, &p_p, &n_ll, &single};
        if (cuLaunchKernel(e.fn_mean_partial, static_cast<unsigned int>(blocks), 1, 1,
                           256, 1, 1, 0, stream, args1, nullptr) != kCudaSuccess)
            return false;
        void* args2[] = {&p_p, &o_p, &blocks, &n_ll};
        return cuLaunchKernel(e.fn_mean_finish, 1, 1, 1, 256, 1, 1, 0, stream, args2, nullptr) == kCudaSuccess;
    }

    bool launch_affine_mean(const float* src, float* dst, float* out_mean,
                            int64_t n, float a, float b, int mode, int dev_id) {
        CtxEntry e{};
        if (!get_entry(e)) return false;
        Device dev{BackendId::Cuda, dev_id};
        CUstream stream = static_cast<CUstream>(backend_stream(dev, BackendStreamKind::Compute).handle);
        int64_t work = n >= 4 ? (n >> 2) : n;
        int blocks = static_cast<int>(std::min<int64_t>(512, std::max<int64_t>(1, (work + 255) / 256)));
        long long n_ll = static_cast<long long>(n);
        const void* s_p = src;
        void* d_p = dst;
        if (blocks == 1) {
            int single = 1;
            void* o_p = out_mean;
            void* args[] = {&s_p, &d_p, &o_p, &n_ll, &a, &b, &mode, &single};
            return cuLaunchKernel(e.fn_affine_mean_partial, 1, 1, 1, 256, 1, 1, 0, stream, args, nullptr) == kCudaSuccess;
        }
        Allocator* alloc = get_allocator(dev, false);
        Allocation partial(alloc, static_cast<size_t>(blocks) * sizeof(float));
        int single = 0;
        void* p_p = partial.ptr;
        void* o_p = out_mean;
        void* args1[] = {&s_p, &d_p, &p_p, &n_ll, &a, &b, &mode, &single};
        if (cuLaunchKernel(e.fn_affine_mean_partial, static_cast<unsigned int>(blocks), 1, 1,
                           256, 1, 1, 0, stream, args1, nullptr) != kCudaSuccess)
            return false;
        void* args2[] = {&p_p, &o_p, &blocks, &n_ll};
        return cuLaunchKernel(e.fn_mean_finish, 1, 1, 1, 256, 1, 1, 0, stream, args2, nullptr) == kCudaSuccess;
    }

    bool memset_zero_async(void* ptr, size_t nbytes, int dev_id) {
        if (!available || !cuMemsetD8Async) return false;
        if (nbytes == 0) return true;
        Device dev{BackendId::Cuda, dev_id};
        CUstream stream = static_cast<CUstream>(backend_stream(dev, BackendStreamKind::Compute).handle);
        unsigned long long dptr = reinterpret_cast<unsigned long long>(ptr);
        return cuMemsetD8Async(dptr, 0, nbytes, stream) == kCudaSuccess;
    }

    bool memcpy_htod_async(void* dst, const void* src, size_t nbytes, int dev_id) {
        if (!available || !cuMemcpyHtoDAsync) return false;
        if (nbytes == 0) return true;
        Device dev{BackendId::Cuda, dev_id};
        CUstream stream = static_cast<CUstream>(backend_stream(dev, BackendStreamKind::Compute).handle);
        unsigned long long dptr = reinterpret_cast<unsigned long long>(dst);
        return cuMemcpyHtoDAsync(dptr, src, nbytes, stream) == kCudaSuccess;
    }

    bool launch_swiglu_f32(const float* gate, const float* up, float* out, int64_t n, int dev_id) {
        CtxEntry e{};
        if (!get_entry(e)) return false;
        Device dev{BackendId::Cuda, dev_id};
        CUstream stream = static_cast<CUstream>(backend_stream(dev, BackendStreamKind::Compute).handle);
        int64_t work = n >= 4 ? (n >> 2) : n;
        int blocks = static_cast<int>(std::min<int64_t>(65535, std::max<int64_t>(1, (work + 255) / 256)));
        long long n_ll = static_cast<long long>(n);
        const void* g_p = gate;
        const void* u_p = up;
        void* o_p = out;
        void* args[] = {&g_p, &u_p, &o_p, &n_ll};
        return cuLaunchKernel(e.fn_swiglu, static_cast<unsigned int>(blocks), 1, 1,
                              256, 1, 1, 0, stream, args, nullptr) == kCudaSuccess;
    }

    bool launch_gather_rows_2d_f32(const float* x, const void* idx, float* out,
                                   int64_t N, int64_t E, int64_t C, int idx_i32, int dev_id) {
        static_assert(offsetof(IndexFault, index) == 0 && offsetof(IndexFault, size) == 8
                      && offsetof(IndexFault, dim) == 16 && offsetof(IndexFault, claimed) == 20
                      && sizeof(IndexFault) == 24, "JtIndexFault ABI mismatch");
        if (E <= 0 || C <= 0 || N <= 0) return true;
        CtxEntry e{};
        if (!get_entry(e)) return false;
        Device dev{BackendId::Cuda, dev_id};
        CUstream stream = static_cast<CUstream>(backend_stream(dev, BackendStreamKind::Compute).handle);
        bool vec16 = ((C * 4LL) & 15LL) == 0LL;
        int64_t work_per_row = vec16 ? (C >> 2) : C;
        long long bpr = static_cast<long long>(std::max<int64_t>(1, std::min<int64_t>((work_per_row + 255) / 256, 16)));
        int blocks = static_cast<int>(std::min<int64_t>(E * bpr, 65535));
        long long N_ll = static_cast<long long>(N);
        long long E_ll = static_cast<long long>(E);
        long long C_ll = static_cast<long long>(C);
        const void* x_p = x;
        const void* i_p = idx;
        void* o_p = out;
        void* fault_p = device_index_fault();
        void* args[] = {&x_p, &i_p, &o_p, &N_ll, &E_ll, &C_ll, &bpr, &idx_i32, &fault_p};
        return cuLaunchKernel(e.fn_gather_rows_2d, static_cast<unsigned int>(blocks), 1, 1,
                              256, 1, 1, 0, stream, args, nullptr) == kCudaSuccess;
    }

    bool launch_gather_pairs_2d_f32(const float* x, const void* idx0, const void* idx1,
                                    float* out, int64_t N, int64_t K, int64_t E,
                                    int idx0_i32, int idx1_i32, int dev_id) {
        if (E <= 0 || N <= 0 || K <= 0) return true;
        CtxEntry e{};
        if (!get_entry(e)) return false;
        Device dev{BackendId::Cuda, dev_id};
        CUstream stream = static_cast<CUstream>(backend_stream(dev, BackendStreamKind::Compute).handle);
        int blocks = static_cast<int>(std::min<int64_t>((E + 255) / 256, 65535));
        long long N_ll = static_cast<long long>(N);
        long long K_ll = static_cast<long long>(K);
        long long E_ll = static_cast<long long>(E);
        const void* x_p = x;
        const void* i0_p = idx0;
        const void* i1_p = idx1;
        void* o_p = out;
        void* fault_p = device_index_fault();
        void* args[] = {&x_p, &i0_p, &i1_p, &o_p, &N_ll, &K_ll, &E_ll, &idx0_i32, &idx1_i32, &fault_p};
        return cuLaunchKernel(e.fn_gather_pairs_2d, static_cast<unsigned int>(blocks), 1, 1,
                              256, 1, 1, 0, stream, args, nullptr) == kCudaSuccess;
    }

    bool launch_index_add_dim0_f32(float* out, const void* idx, const float* val,
                                   const float* scale, int64_t E, int64_t N, int64_t C,
                                   float alpha, int has_scale, int has_alpha,
                                   int idx_i32, int dev_id) {
        if (E <= 0 || N <= 0 || C <= 0) return true;
        CtxEntry e{};
        if (!get_entry(e)) return false;
        Device dev{BackendId::Cuda, dev_id};
        CUstream stream = static_cast<CUstream>(backend_stream(dev, BackendStreamKind::Compute).handle);
        long long bpr = static_cast<long long>(std::max<int64_t>(1, std::min<int64_t>((C + 255) / 256, 32)));
        int blocks = static_cast<int>(std::min<int64_t>(E * bpr, 65535));
        long long E_ll = static_cast<long long>(E);
        long long N_ll = static_cast<long long>(N);
        long long C_ll = static_cast<long long>(C);
        void* o_p = out;
        const void* i_p = idx;
        const void* v_p = val;
        const void* s_p = scale;
        void* fault_p = device_index_fault();
        void* args[] = {&o_p, &i_p, &v_p, &s_p, &E_ll, &N_ll, &C_ll, &bpr, &alpha, &has_scale, &has_alpha, &idx_i32, &fault_p};
        return cuLaunchKernel(e.fn_index_add_dim0, static_cast<unsigned int>(blocks), 1, 1,
                              256, 1, 1, 0, stream, args, nullptr) == kCudaSuccess;
    }
};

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
    int (*cuStreamIsCapturing)(void*, int*) = nullptr;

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

    void destroy_primary_handle(cublasHandle_t h, int device, void* /*ctx*/) {
        if (!h || !cublasDestroy_v2) return;
        PrimaryCtxCleanupScope ctx_scope(device);
        if (ctx_scope.active) {
            cublasDestroy_v2(h);
        }
    }

    uint64 cached_handle_count() {
        std::lock_guard<std::mutex> g(mu);
        return by_ctx.size() + by_user_stream.size();
    }

    static void on_user_stream_destroy(int /*device*/, uint64 stream_handle) {
        auto& self = instance();
        UserHandleEntry entry{};
        {
            std::lock_guard<std::mutex> g(self.mu);
            auto it = self.by_user_stream.find(stream_handle);
            if (it == self.by_user_stream.end()) return;
            entry = it->second;
            self.by_user_stream.erase(it);
        }
        self.destroy_primary_handle(entry.handle, entry.device, entry.ctx);
    }

    static FastCublasEager& instance() {
        static FastCublasEager* inst = new FastCublasEager();
        static std::once_flag once;
        std::call_once(once, [&]() { inst->init(); });
        return *inst;
    }

    void init() {
        if (!FastMeanNvrtc::instance().cuCtxGetCurrent) return;
        std::vector<std::string> dirs;
        auto add_dir = [&](const std::string& d) {
            if (!d.empty() && std::find(dirs.begin(), dirs.end(), d) == dirs.end())
                dirs.push_back(d);
        };
        auto add_root = [&](const std::string& r) {
            if (r.empty()) return;
            add_dir(r + "/lib64");
            add_dir(r + "/lib");
            add_dir(r + "/targets/x86_64-linux/lib");
            add_dir(r + "/targets/aarch64-linux/lib");
        };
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
        if (const char* ldp = std::getenv("LD_LIBRARY_PATH")) {
            std::string s(ldp);
            size_t pos = 0;
            while (pos < s.size()) {
                size_t next = s.find(':', pos);
                if (next == std::string::npos) next = s.size();
                if (next > pos) add_dir(s.substr(pos, next - pos));
                pos = next + 1;
            }
        }
        if (PyGILState_Check()) {
            PyObject* nc = PyImport_ImportModule("nvidia.cublas");
            if (nc) {
                PyObject* paths = PyObject_GetAttrString(nc, "__path__");
                if (paths) {
                    PyObject* it = PyObject_GetIter(paths);
                    if (it) {
                        while (PyObject* item = PyIter_Next(it)) {
                            if (PyUnicode_Check(item)) {
                                const char* p = PyUnicode_AsUTF8(item);
                                if (p && *p) {
                                    add_dir(std::string(p) + "/lib");
                                    add_dir(std::string(p) + "/lib64");
                                }
                            }
                            Py_DECREF(item);
                        }
                        Py_DECREF(it);
                    }
                    Py_DECREF(paths);
                }
                Py_DECREF(nc);
            }
            PyErr_Clear();
        }
        add_root("/usr/local/cuda");

        void* cublaslt_h = nullptr;
        const char* lt_names[] = {"libcublasLt.so.12", "libcublasLt.so.13", "libcublasLt.so", "libcublasLt.so.11"};
        const char* names[] = {"libcublas.so.12", "libcublas.so.13", "libcublas.so", "libcublas.so.11"};
        for (const auto& d : dirs) {
            if (!cublaslt_h) {
                for (const char* lnm : lt_names) {
                    std::string lp = d + "/" + lnm;
                    if (access(lp.c_str(), R_OK) == 0) {
                        cublaslt_h = dlopen(lp.c_str(), RTLD_LAZY | RTLD_GLOBAL);
                        if (cublaslt_h) break;
                    }
                }
            }
            for (const char* nm : names) {
                std::string p = d + "/" + nm;
                if (access(p.c_str(), R_OK) == 0) {
                    cublas_h = dlopen(p.c_str(), RTLD_LAZY | RTLD_LOCAL);
                    if (cublas_h) break;
                }
            }
            if (cublas_h) break;
        }
        (void)cublaslt_h;
        if (!cublas_h) cublas_h = dlopen("libcublas.so.12", RTLD_LAZY | RTLD_LOCAL);
        if (!cublas_h) cublas_h = dlopen("libcublas.so", RTLD_LAZY | RTLD_LOCAL);
        void* sym_src = cublas_h ? cublas_h : RTLD_DEFAULT;

        auto load_cb = [&](auto& fn, const char* sym) -> bool {
            using FnT = typename std::remove_reference<decltype(fn)>::type;
            fn = reinterpret_cast<FnT>(dlsym(sym_src, sym));
            return fn != nullptr;
        };
        if (!load_cb(cublasCreate_v2, "cublasCreate_v2") ||
            !load_cb(cublasDestroy_v2, "cublasDestroy_v2") ||
            !load_cb(cublasSetStream_v2, "cublasSetStream_v2") ||
            !load_cb(cublasSetMathMode, "cublasSetMathMode") ||
            !load_cb(cublasSgemm_v2, "cublasSgemm_v2")) {
            return;
        }
        void* cu_lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
        if (!cu_lib) cu_lib = RTLD_DEFAULT;
        cuStreamIsCapturing = reinterpret_cast<int(*)(void*, int*)>(dlsym(cu_lib, "cuStreamIsCapturing"));
        available = true;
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
                    by_user_stream.emplace(
                        user_stream, UserHandleEntry{dev_id, ctx, h});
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
        // Fail closed on secondary contexts: decline eager fast path so the
        // standard cuBLAS/allocator path raises the canonical primary-context error.
        if (PREDICT_BRANCH_NOT_TAKEN(!cuda_is_primary_context(dev_id)))
            return false;
        if (cuStreamIsCapturing) {
            const uint64 user_stream = cuda_user_stream_get_current(dev_id);
            const bool use_user_stream = user_stream != 0
                && !backend_compute_stream_ptds_forced(dev_id);
            void* stream = use_user_stream
                ? reinterpret_cast<void*>(user_stream)
                : backend_stream(Device{BackendId::Cuda, dev_id}, BackendStreamKind::Compute).handle;
            int cap_status = 0;
            // Fail closed if stream capture status cannot be queried cleanly.
            if (cuStreamIsCapturing(stream, &cap_status) != 0 || cap_status != 0)
                return false;
        }
        return true;
    }

    bool launch_sgemm_nt(const float* x, const float* w, float* y,
                         int M, int N, int K, int dev_id) {
        if (!available) return false;
        cuda_assert_primary_context(dev_id);
        void* ctx = nullptr;
        if (FastMeanNvrtc::instance().cuCtxGetCurrent(&ctx) != 0 || !ctx) return false;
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

Var* unwrap_ready_cuda_view(Var* v) {
    if (!v) return nullptr;
    static const auto clone_id = get_op_id("clone");
    static const auto reshape_id = get_op_id("reshape");
    Var* cur = v;
    for (int hop = 0; hop < 4 && cur; ++hop) {
        if (cur->is_finished()) {
            return (cur->mem_ptr && cur->allocator && cur->allocator->is_cuda()
                    && cur->is_contiguous()) ? cur : nullptr;
        }
        if (!cur->is_contiguous()) return nullptr;
        Op* op = cur->input();
        if (!op || op->_inputs.size() != 1 || op_has_control_deps(op)) return nullptr;
        if (!op->is_op(reshape_id) && !op->is_op(clone_id)) return nullptr;
        Var* src = op->input(0);
        if (!src || !src->is_contiguous() || src->dtype() != cur->dtype()
                || src->num != cur->num || src->placement != cur->placement)
            return nullptr;
        cur = src;
    }
    return nullptr;
}

void run_eager_sgemm_nt(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    CHECK(FastCublasEager::instance().launch_sgemm_nt(
        inputs[0]->ptr<float>(), inputs[1]->ptr<float>(), out->ptr<float>(),
        static_cast<int>(kernel.first), static_cast<int>(kernel.second),
        static_cast<int>(inputs[1]->shape[1]), out->device_id));
}

void run_eager_swiglu_f32(Var* const* inputs, Var* out, const NativeCudaCode&) {
    CHECK(FastMeanNvrtc::instance().launch_swiglu_f32(
        inputs[0]->ptr<float>(), inputs[1]->ptr<float>(), out->ptr<float>(),
        out->num, out->device_id));
}

void run_eager_gather_rows_2d_f32(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    const int64 C = kernel.first;
    const int64 N = kernel.second >> 1;
    const int idx_i32 = static_cast<int>(kernel.second & 1);
    CHECK(FastMeanNvrtc::instance().launch_gather_rows_2d_f32(
        inputs[0]->ptr<float>(), inputs[1]->mem_ptr, out->ptr<float>(),
        N, inputs[1]->num, C, idx_i32, out->device_id));
}

void run_eager_gather_pairs_2d_f32(Var* const* inputs, Var* out, const NativeCudaCode& kernel) {
    const int64 N = kernel.first >> 1;
    const int i0_i32 = static_cast<int>(kernel.first & 1);
    const int64 K = kernel.second >> 1;
    const int i1_i32 = static_cast<int>(kernel.second & 1);
    CHECK(FastMeanNvrtc::instance().launch_gather_pairs_2d_f32(
        inputs[0]->ptr<float>(), inputs[1]->mem_ptr, inputs[2]->mem_ptr, out->ptr<float>(),
        N, K, inputs[1]->num, i0_i32, i1_i32, out->device_id));
}

bool fast_mean_nvrtc_available() { return FastMeanNvrtc::instance().available; }
bool fast_cublas_eager_available() { return FastCublasEager::instance().available; }
bool fast_cublas_eager_can_launch(int dev_id) {
    return FastCublasEager::instance().can_launch_in_current_ctx(dev_id);
}
bool fast_mean_nvrtc_launch_mean(const float* x, float* out_mean, int64_t n, int dev_id) {
    return FastMeanNvrtc::instance().launch_mean(x, out_mean, n, dev_id);
}
bool fast_mean_nvrtc_launch_affine_mean(const float* src, float* dst, float* out_mean,
                                        int64_t n, float a, float b, int mode, int dev_id) {
    return FastMeanNvrtc::instance().launch_affine_mean(src, dst, out_mean, n, a, b, mode, dev_id);
}
bool fast_mean_nvrtc_memset_zero_async(void* ptr, size_t nbytes, int dev_id) {
    return FastMeanNvrtc::instance().memset_zero_async(ptr, nbytes, dev_id);
}
bool fast_mean_nvrtc_memcpy_htod_async(void* dst, const void* src, size_t nbytes, int dev_id) {
    return FastMeanNvrtc::instance().memcpy_htod_async(dst, src, nbytes, dev_id);
}
bool fast_mean_nvrtc_launch_index_add_dim0_f32(float* out, const void* idx, const float* val,
                                               const float* scale, int64_t E, int64_t N, int64_t C,
                                               float alpha, int has_scale, int has_alpha,
                                               int idx_i32, int dev_id) {
    return FastMeanNvrtc::instance().launch_index_add_dim0_f32(
        out, idx, val, scale, E, N, C, alpha, has_scale, has_alpha, idx_i32, dev_id);
}
#endif
#endif

bool concat_selector_unchanged() {
    if (!concat_fallback_fn || !concat_selector_state) return false;
    PyObject* owner = PyTuple_GET_ITEM(concat_selector_state, 0);
    PyObject* dispatch = PyTuple_GET_ITEM(concat_selector_state, 2);
    return PyDict_GetItemString(owner, "select_kernel") == PyTuple_GET_ITEM(concat_selector_state, 1)
        && PyDict_GetItemString(dispatch, "dispatch_context") == PyTuple_GET_ITEM(concat_selector_state, 3)
        && PyDict_GetItemString(dispatch, "_NATIVE_SELECT") == PyTuple_GET_ITEM(concat_selector_state, 4);
}

bool getitem_selector_unchanged() {
    if (!getitem_selector_state) return false;
    static PyObject* k_try_dispatch = PyUnicode_InternFromString("try_dispatch");
    static PyObject* k_select_kernel = PyUnicode_InternFromString("select_kernel");
    static PyObject* k_dispatch_context = PyUnicode_InternFromString("dispatch_context");
    static PyObject* k_native_select = PyUnicode_InternFromString("_NATIVE_SELECT");
    PyObject* owner = PyTuple_GET_ITEM(getitem_selector_state, 0);
    PyObject* dispatch = PyTuple_GET_ITEM(getitem_selector_state, 2);
    return PyDict_GetItem(owner, k_try_dispatch) == PyTuple_GET_ITEM(getitem_selector_state, 1)
        && PyDict_GetItem(dispatch, k_select_kernel) == PyTuple_GET_ITEM(getitem_selector_state, 3)
        && PyDict_GetItem(dispatch, k_dispatch_context) == PyTuple_GET_ITEM(getitem_selector_state, 4)
        && PyDict_GetItem(dispatch, k_native_select) == PyTuple_GET_ITEM(getitem_selector_state, 5);
}

bool cached_retain_owner(PyTypeObject* type) {
    static PyTypeObject* last_type = nullptr;
    static bool last_retain = false;
    if (type == last_type) return last_retain;
    bool retain = false;
    if (type != &PyjtVarHolder.ht_type) {
        static PyObject* ownership = PyUnicode_InternFromString("_frontend_view_base_ownership");
        PyObjHolder requested(PyObject_GetAttr(reinterpret_cast<PyObject*>(type), ownership));
        if (!requested.obj) {
            PyErr_Clear();
        } else if (PyBool_Check(requested.obj)) {
            retain = requested.obj == Py_True;
        }
    }
    last_type = type;
    last_retain = retain;
    return retain;
}

PyObject* make_py_var_typed(PyTypeObject* vh_type, VarPtr&& vp, bool schedule_pending) {
    if (eager_param_type && vh_type == reinterpret_cast<PyTypeObject*>(eager_param_type)
            && eager_tensor_type) {
        vh_type = reinterpret_cast<PyTypeObject*>(eager_tensor_type);
    }
    PyObjHolder obj(vh_type->tp_alloc(vh_type, 0));
    if (!obj.obj) return nullptr;
    auto* ptr = GET_RAW_PTR(VarHolder, obj.obj);
    new (ptr) VarHolder(std::move(vp));
    GET_INITED_FLAG(VarHolder, 1, obj.obj) = 1;
    ptr->bind_python_owner(obj.obj, cached_retain_owner(vh_type));
    if (schedule_pending) schedule_pending_from_python(ptr);
    return obj.release();
}

} // namespace compat_fast_detail

using namespace compat_fast_detail;

void compat_fast_bind(PyObject* tracing, PyObject* concat_fallback, PyObject* selector_state,
                      PyObject* getitem_state) {
    if (concat_fallback == Py_None) concat_fallback = nullptr;
    if (selector_state == Py_None) selector_state = nullptr;
    if (getitem_state == Py_None) getitem_state = nullptr;
    if (concat_fallback && !PyCallable_Check(concat_fallback))
        throw std::invalid_argument("concat continuation must be callable");
    if (selector_state && (!PyTuple_CheckExact(selector_state)
            || PyTuple_GET_SIZE(selector_state) != 5
            || !PyDict_Check(PyTuple_GET_ITEM(selector_state, 0))
            || !PyDict_Check(PyTuple_GET_ITEM(selector_state, 2))))
        throw std::invalid_argument("invalid concat selector state");
    if (getitem_state && (!PyTuple_CheckExact(getitem_state)
            || PyTuple_GET_SIZE(getitem_state) != 6
            || !PyDict_Check(PyTuple_GET_ITEM(getitem_state, 0))
            || !PyDict_Check(PyTuple_GET_ITEM(getitem_state, 2))))
        throw std::invalid_argument("invalid getitem selector state");
    Py_XINCREF(tracing);
    Py_XINCREF(concat_fallback);
    Py_XINCREF(selector_state);
    Py_XINCREF(getitem_state);
    Py_XDECREF(tracing_fn);
    Py_XDECREF(concat_fallback_fn);
    Py_XDECREF(concat_selector_state);
    Py_XDECREF(getitem_selector_state);
    tracing_fn = tracing;
    concat_fallback_fn = concat_fallback;
    concat_selector_state = selector_state;
    getitem_selector_state = getitem_state;
}

uint64 fast_cublas_eager_cached_handle_count() {
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(_WIN32)
    return FastCublasEager::instance().cached_handle_count();
#else
    return 0;
#endif
}

} // namespace jittor
