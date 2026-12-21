#pragma once
#include "core/executor.h"
#include "core/var.h"
#include "runtime/backend.h"
#include <hip/hip_runtime.h>
#include <rocsolver/rocsolver.h>
#include <map>
#include <array>
#include <algorithm>
#include <climits>

namespace jittor {
namespace rocm_solver {

inline void check_hip(hipError_t status, const char* routine) {
    CHECK(status == hipSuccess) << routine << hipGetErrorString(status);
}

inline void check_solver(rocblas_status status, const char* routine) {
    CHECK(status == rocblas_status_success) << routine << "rocBLAS status" << int(status);
}

// rocSOLVER's handle and internal workspace live on the owning device. Keep
// them separate from hipBLAS matmul (especially its relaxed FP32 policy),
// and private to the executor thread so an overlapping call cannot rebind a
// live handle's stream. The stream is fetched from the backend for each run.
struct Handle {
    rocblas_handle handle;
    hipStream_t stream;
};

struct HandleCache {
    std::map<int, rocblas_handle> devices;
    ~HandleCache() {
        int saved = -1;
        if (hipGetDevice(&saved) != hipSuccess) return;
        for (const auto& entry : devices) {
            if (hipSetDevice(entry.first) == hipSuccess)
                rocblas_destroy_handle(entry.second);
        }
        hipSetDevice(saved);
    }
};

inline Handle bind_handle(int device) {
    const auto& ops = backend_ops(BackendId::Rocm);
    CHECK(ops.current_device() == device) << "rocSOLVER: incorrect current device";
    static thread_local HandleCache cache;
    auto& handle = cache.devices[device];
    if (!handle) check_solver(rocblas_create_handle(&handle), "rocblas_create_handle");
    auto stream = static_cast<hipStream_t>(ops.compute_stream(device));
    check_solver(rocblas_set_stream(handle, stream), "rocblas_set_stream");
    return {handle, stream};
}

// The SDK takes rocblas_int dimensions and a strided batch count. Each
// matrix factorization requires a mutable copy as well as its library
// workspace. Plan them together and reuse the same memory across chunks.
constexpr size_t workspace_limit = size_t(256) << 20;

struct Plan {
    int count;
    size_t workspace;
};

inline size_t query_bytes(rocblas_handle handle, int m, int n, int rhs, int batches) {
    check_solver(rocblas_start_device_memory_size_query(handle), "start rocSOLVER workspace query");
    const int k = std::min(m, n);
    auto status = rhs ? rocsolver_sgesv_strided_batched(handle, n, rhs,
        nullptr,n,rocblas_stride(n)*n,nullptr,n,nullptr,n,rocblas_stride(n)*rhs,nullptr,batches)
        : rocsolver_sgesvd_strided_batched(handle,rocblas_svect_singular,rocblas_svect_singular,
            n,m,nullptr,n,rocblas_stride(n)*m,nullptr,k,nullptr,n,rocblas_stride(n)*k,
            nullptr,k,rocblas_stride(m)*k,nullptr,k,rocblas_outofplace,nullptr,batches);
    size_t bytes = 0;
    check_solver(rocblas_stop_device_memory_size_query(handle, &bytes), "finish rocSOLVER workspace query");
    if (status == rocblas_status_invalid_size || status == rocblas_status_not_implemented)
        return workspace_limit + 1;
    if (status != rocblas_status_size_increased && status != rocblas_status_size_unchanged)
        check_solver(status, "rocSOLVER workspace query");
    return bytes;
}

inline Plan plan_for(int device, int m, int n, int rhs, int batches) {
    if (m <= 0 || n <= 0 || batches <= 0 || rhs < 0 || (rhs && m != n)
        || int64(m)*n > INT_MAX || int64(n)*rhs > INT_MAX) return {0,0};
    using Key = std::array<int,5>;
    static thread_local std::map<Key,Plan> cache;
    Key key{device,m,n,rhs,batches};
    auto found = cache.find(key);
    if (found != cache.end()) return found->second;
    auto h = bind_handle(device);
    size_t matrix = size_t(m)*n*sizeof(float);
    size_t aux = rhs ? size_t(n)*sizeof(rocblas_int) : size_t(std::min(m,n))*sizeof(float);
    Plan plan{0,0};
    int trial = std::min<size_t>(batches, workspace_limit/(matrix+aux));
    while (trial > 0) {
        auto bytes = query_bytes(h.handle,m,n,rhs,trial);
        int tail = batches%trial;
        if (tail) bytes = std::max(bytes, query_bytes(h.handle,m,n,rhs,tail));
        if (bytes <= workspace_limit - trial*(matrix+aux)) {
            plan = {trial,bytes};
            break;
        }
        trial /= 2;
    }
    if (cache.size() >= 128) cache.clear();
    cache.emplace(key,plan);
    return plan;
}

struct Workspace {
    rocblas_handle handle;
    Workspace(rocblas_handle handle, void* data, size_t bytes) : handle(handle) {
        check_solver(rocblas_set_workspace(handle,data,bytes), "attach rocSOLVER workspace");
    }
    ~Workspace() { rocblas_set_workspace(handle,nullptr,0); }
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;
};

inline int batch_count(Var* a) {
    int rank = a->shape.size();
    USER_CHECK(rank >= 2 && a->dtype() == ns_float32 && a->is_contiguous())
        << "rocSOLVER requires contiguous FP32 matrices";
    int64 m = a->shape[rank-2], n = a->shape[rank-1];
    USER_CHECK(m > 0 && m <= INT_MAX && n > 0 && n <= INT_MAX && m*n <= INT_MAX && a->num > 0)
        << "rocSOLVER matrix dimensions exceed SDK integer range";
    int64 batches = a->num / (m*n);
    USER_CHECK(batches > 0 && batches <= INT_MAX) << "rocSOLVER batch exceeds SDK integer range";
    return int(batches);
}

} // namespace rocm_solver
} // namespace jittor
