#include "hipblas_triton_causal_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/backend.h"
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <fstream>
#include <map>
#include <mutex>
#include <tuple>
#include <vector>
#include <cstdio>
#include <unistd.h>

namespace jittor {
EXTERN_LIB void register_cleanup_callback(void (*cb)());
DECLARE_RUNTIME_FLAG(bool, no_grad);
namespace {

constexpr int64 max_hsaco = 32LL << 20;
constexpr size_t max_modules = 128;

void check_hip(hipError_t status, const char* operation) {
    CHECK(status == hipSuccess) << operation << ": " << hipGetErrorString(status);
}

void log_hip(hipError_t status, const char* operation) {
    if (status != hipSuccess)
        std::fprintf(stderr, "%s: %s\n", operation, hipGetErrorString(status));
}

struct Module {
    hipModule_t module = nullptr;
    hipFunction_t function = nullptr;
    uint64 touched = 0;
};
using Key = std::tuple<int, string, string>;
struct Cache {
    std::mutex mutex;
    std::map<Key, Module> modules;
    uint64 clock = 0;
    bool registered = false;
    pid_t pid = getpid();
};

// Explicit cleanup callback runs before HIP runtime teardown, not a C++
// static destructor. The object itself intentionally survives process exit.
Cache& cache() {
    static Cache* cache = new Cache;
    return *cache;
}

void clear_modules() {
    auto& c = cache();
    // Forked children must not touch the parent's GPU handles.
    if (c.pid != getpid()) return;
    std::lock_guard<std::mutex> lock(c.mutex);
    int previous = -1;
    auto status = hipGetDevice(&previous);
    if (status != hipSuccess) {
        log_hip(status, "HCU attention cleanup current device");
        c.modules.clear();
        c.registered = false;
        return;
    }
    int synced_device = -1;
    for (auto& item : c.modules) {
        int device = std::get<0>(item.first);
        if (device != synced_device) {
            status = hipSetDevice(device);
            if (status != hipSuccess) {
                log_hip(status, "HCU attention cleanup select device");
                continue;
            }
            status = hipDeviceSynchronize();
            if (status != hipSuccess) {
                log_hip(status, "HCU attention cleanup synchronize");
                continue;
            }
            synced_device = device;
        }
        log_hip(hipModuleUnload(item.second.module), "HCU attention unload module");
    }
    log_hip(hipSetDevice(previous), "HCU attention cleanup restore device");
    c.modules.clear();
    c.clock = 0;
    c.registered = false;
}

Module& module_for(Cache& c, const Key& key) {
    auto found = c.modules.find(key);
    if (found != c.modules.end()) {
        found->second.touched = ++c.clock;
        return found->second;
    }
    if (!c.registered) {
        register_cleanup_callback(&clear_modules);
        c.registered = true;
    }
    if (c.modules.size() >= max_modules) {
        // A code object can still be referenced by submitted device work.
        // Synchronize only on the exceptional cache eviction path, never
        // on routine inference. Modules are shared by runtime sequence lengths,
        // compact head groups and dimensions in the same physical tile.
        auto oldest = std::min_element(c.modules.begin(), c.modules.end(),
            [](const auto& a, const auto& b) { return a.second.touched < b.second.touched; });
        int previous = std::get<0>(key);
        int victim = std::get<0>(oldest->first);
        check_hip(hipSetDevice(victim), "HCU attention eviction select device");
        auto sync_status = hipDeviceSynchronize();
        auto unload_status = sync_status == hipSuccess
            ? hipModuleUnload(oldest->second.module) : sync_status;
        auto restore_status = hipSetDevice(previous);
        check_hip(restore_status, "HCU attention eviction restore device");
        check_hip(sync_status, "HCU attention eviction synchronize");
        check_hip(unload_status, "HCU attention evict module");
        c.modules.erase(oldest);
    }
    const auto& path = std::get<1>(key);
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    CHECK(file.good()) << "Cannot open HCU attention HSACO: " << path;
    const int64 size = static_cast<int64>(file.tellg());
    CHECK(size > 0 && size <= max_hsaco) << "Invalid HCU attention HSACO size";
    vector<char> data((size_t)size);
    file.seekg(0);
    file.read(data.data(), size);
    CHECK(file.good()) << "Cannot read complete HCU attention HSACO: " << path;
    Module loaded;
    check_hip(hipModuleLoadData(&loaded.module, data.data()), "HCU attention load HSACO");
    auto status = hipModuleGetFunction(&loaded.function, loaded.module, std::get<2>(key).c_str());
    if (status != hipSuccess) {
        log_hip(hipModuleUnload(loaded.module), "HCU attention unload rejected module");
        check_hip(status, "HCU attention get function");
    }
    loaded.touched = ++c.clock;
    return c.modules.emplace(key, loaded).first->second;
}

int geometry(Var* q, Var* k, Var* v, int length, int heads, int group, int bm, int warps, int shared, bool is_causal, bool short_strided, bool token_major, bool token_output) {
    USER_CHECK(q->shape.size() == 4 && k->shape.size() == 4 && k->shape == v->shape
        && q->shape[0] == k->shape[0] && q->shape[2] == k->shape[2]
        && q->shape[3] == k->shape[3]
        && (q->dtype() == ns_bfloat16 || q->dtype() == ns_float16)
        && k->dtype() == q->dtype() && v->dtype() == q->dtype())
        << "HCU fused attention needs matching FP16/BF16 [B,H,L,D] tensors";
    const int64 dim = q->shape[3];
    const bool valid_short = short_strided && !is_causal && group==1 && bm==32
        && length>=64 && length<=256 && dim>=16 && dim<=64 && (dim & (dim-1))==0;
    USER_CHECK(q->shape[2] == length && (valid_short || (!short_strided && length >= 512 && length <= 4096 && bm==64))
        && dim > 0 && dim <= 128 && group > 0
        && heads == q->shape[1] && heads > 0 && heads % group == 0
        && k->shape[1] == heads/group && warps == 4 && shared >= 0 && shared <= (1 << 20))
        << "Invalid HCU fused attention geometry or launch metadata";
    USER_CHECK(q->shape[0] > 0 && int64(q->shape[0])*heads <= 65535 && q->num <= INT32_MAX)
        << "HCU fused attention exceeds the grid or 32-bit offset range";
    USER_CHECK(!short_strided || !token_major) << "HCU attention layout flags are mutually exclusive";
    USER_CHECK(!token_output || (token_major && !short_strided))
        << "HCU token output requires the long packed-token input layout";
    if (token_major) {
        const int64 row_stride = heads * dim;
        USER_CHECK(!is_causal && group == 1 && heads > 1 && dim % 8 == 0)
            << "Invalid token-major HCU attention geometry";
        for (Var* operand : {q, k, v}) {
            const auto& strides = operand->storage_strides;
            USER_CHECK(!operand->storage_offset_bytes && strides.size() == 4
                && strides[0] == length * row_stride && strides[1] == dim
                && strides[2] == row_stride && strides[3] == 1)
                << "HCU token-major attention requires a packed [B,L,H,D] view";
        }
    } else if (short_strided) {
        for (Var* value : {q,k,v}) {
            USER_CHECK(value->storage_stride(3)==1);
            int64 span = 0;
            for (int axis = 0; axis < 4; ++axis) {
                const int64 stride = value->storage_stride(axis), extent = value->shape[axis]-1;
                USER_CHECK(stride>=0 && stride<=INT32_MAX && extent>=0 && (extent==0 || stride <= (INT32_MAX-span)/extent));
                span += extent*stride;
            }
        }
    }
    return int(q->shape[0]*q->shape[1]);
}

} // namespace

string rocm_triton_causal_arch(int device) {
    hipDeviceProp_t props{};
    check_hip(hipGetDeviceProperties(&props, device), "HCU attention query architecture");
    if (props.warpSize != 64) return "";
    string arch(props.gcnArchName);
    return arch.substr(0, arch.find(':'));
}

VarPtr HipblasTritonCausalOp::forward_before_construct(Var* q, Var* k, Var* v,
        string binary_path, string kernel_name, int length, int heads, int group,
        int bm, int warps, int shared, bool is_causal, bool short_strided, bool token_major, bool token_output) {
    if (short_strided || token_major || token_output || (q->is_contiguous() && k->is_contiguous() && v->is_contiguous()))
        return nullptr;
    // Long kernels still consume dense BHLD. The generated binding now
    // accepts strided storage for the short variant; retain the old direct
    // long-op materialization behavior, not just the Python wrapper's.
    auto dense_q = contiguous_storage(q);
    auto dense_k = contiguous_storage(k);
    auto dense_v = contiguous_storage(v);
    auto make = op_constructor<VarPtr, Var*, Var*, Var*, string, string,
        int, int, int, int, int, int, bool, bool, bool, bool>("hipblas_triton_causal");
    return make(dense_q.ptr, dense_k.ptr, dense_v.ptr, std::move(binary_path), std::move(kernel_name),
                length, heads, group, bm, warps, shared, is_causal, false, false, false);
}

HipblasTritonCausalOp::HipblasTritonCausalOp(Var* q, Var* k, Var* v,
        string binary_path, string kernel_name, int length, int heads, int group, int bm, int warps, int shared, bool is_causal, bool short_strided, bool token_major, bool token_output)
    : q(q), k(k), v(v), binary_path(std::move(binary_path)), kernel_name(std::move(kernel_name)),
      length(length), heads(heads), group(group), bm(bm), warps(warps), shared(shared), is_causal(is_causal), short_strided(short_strided), token_major(token_major), token_output(token_output) {
    USER_CHECK(runtime_flag_no_grad()) << "HCU fused attention is an inference-only operator";
    geometry(q,k,v,length,heads,group,bm,warps,shared,is_causal,short_strided,token_major,token_output);
    USER_CHECK(!this->binary_path.empty() && !this->kernel_name.empty());
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_cuda, 1);
    result = create_output(nullptr, q->dtype());
}

void HipblasTritonCausalOp::infer_shape() {
    if (short_strided || token_output) result->set_shape(NanoVector{q->shape[0],q->shape[2],q->shape[1],q->shape[3]});
    else result->set_shape(q->shape);
}

void HipblasTritonCausalOp::run() {
    const int bh = geometry(q,k,v,length,heads,group,bm,warps,shared,is_causal,short_strided,token_major,token_output);
    const auto& backend = backend_ops(BackendId::Rocm);
    const int device = result->device_id;
    CHECK(device == backend.current_device()) << "HCU attention wrong execution device";
    auto stream = static_cast<hipStream_t>(backend.compute_stream(device));
    auto& c = cache();
    CHECK(c.pid == getpid()) << "HCU device modules cannot be reused after fork";
    std::lock_guard<std::mutex> lock(c.mutex);
    auto& loaded = module_for(c, Key(device,binary_path,kernel_name));
    // The installed HCU Triton 3.8 ABI supplies two trailing scratch pointers,
    // both null because the compiler metadata admitted only scratch-free code.
    void *qp=q->mem_ptr, *kp=k->mem_ptr, *vp=v->mem_ptr, *op=result->mem_ptr;
    void *global_scratch=nullptr, *profile_scratch=nullptr;
    int dim = q->shape[3];
    float log2_scale = float(std::log2(std::exp(1.0)) / std::sqrt(double(dim)));
    if (short_strided) {
        int strides[9];
        int i = 0;
        for (Var* value : {q,k,v})
            for (int axis = 0; axis < 3; ++axis) strides[i++] = int(value->storage_stride(axis));
        void *params[]={&qp,&kp,&vp,&op,&length,&heads,&strides[0],&strides[1],&strides[2],
            &strides[3],&strides[4],&strides[5],&strides[6],&strides[7],&strides[8],&global_scratch,&profile_scratch};
        check_hip(hipModuleLaunchKernel(loaded.function,(length+bm-1)/bm,bh,1,
            warps*64,1,1,shared,stream,params,nullptr), "HCU Triton short attention launch");
    } else {
        void *params[]={&qp,&kp,&vp,&op,&length,&dim,&group,&log2_scale,&global_scratch,&profile_scratch};
        check_hip(hipModuleLaunchKernel(loaded.function,(length+bm-1)/bm,bh,1,
            warps*64,1,1,shared,stream,params,nullptr), "HCU Triton attention launch");
    }
}

} // namespace jittor
