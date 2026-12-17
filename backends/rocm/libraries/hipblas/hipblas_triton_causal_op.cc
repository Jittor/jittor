#include "hipblas_triton_causal_op.h"
#include "core/var.h"
#include "ops/op_register.h"
#include "runtime/backend.h"
#include "mem/allocator.h"
#include "runtime/graph_capture.h"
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

bool stream_capturing(hipStream_t stream) {
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    check_hip(hipStreamIsCapturing(stream, &capture), "HCU attention capture query");
    return capture != hipStreamCaptureStatusNone;
}

struct Module {
    hipModule_t module = nullptr;
    hipFunction_t function = nullptr;
    uint64 touched = 0;
    bool recorded = false;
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

Cache& training_cache() {
    static Cache* cache = new Cache;
    return *cache;
}

void clear_cache(Cache& c) {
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

void clear_modules() { clear_cache(cache()); }
void clear_training_modules() { clear_cache(training_cache()); }

Module& module_for(Cache& c, const Key& key, bool persistent = false, bool capturing = false) {
    auto found = c.modules.find(key);
    if (found != c.modules.end()) {
        found->second.touched = ++c.clock;
        return found->second;
    }
    USER_CHECK(!capturing) << "HCU attention requires a warmed HSACO module before stream capture";
    if (!c.registered) {
        register_cleanup_callback(persistent ? &clear_training_modules : &clear_modules);
        c.registered = true;
    }
    if (!persistent && !capturing && c.modules.size() >= max_modules) {
        // A code object can still be referenced by submitted device work.
        // Synchronize only on the exceptional cache eviction path, never
        // on routine inference. Modules are shared by runtime sequence lengths,
        // compact head groups and dimensions in the same physical tile.
        auto oldest = c.modules.end();
        for (auto it = c.modules.begin(); it != c.modules.end(); ++it)
            if (!it->second.recorded && (oldest == c.modules.end()
                    || it->second.touched < oldest->second.touched)) oldest = it;
        // Recorded graphs can launch long after this cache lookup. Device
        // synchronization alone cannot make unloading their modules safe.
        if (oldest != c.modules.end()) {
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

int geometry(Var* q, Var* k, Var* v, int length, int heads, int group, int bm, int warps, int shared, bool is_causal, bool short_strided, bool token_major, bool token_output, int key_length, bool aligned_buffers) {
    USER_CHECK(q->shape.size() == 4 && k->shape.size() == 4 && k->shape == v->shape
        && q->shape[0] == k->shape[0] && q->shape[3] == k->shape[3]
        && (q->dtype() == ns_bfloat16 || q->dtype() == ns_float16)
        && k->dtype() == q->dtype() && v->dtype() == q->dtype())
        << "HCU fused attention needs matching FP16/BF16 [B,H,L,D] tensors";
    const int64 dim = q->shape[3];
    USER_CHECK(k->shape[2] == (key_length ? key_length : length)
        && (!key_length || (!is_causal && !short_strided && key_length >= 64
            && key_length <= 512 && key_length * 2 <= length && dim >= 32 && dim % 8 == 0)))
        << "HCU fused rectangular attention needs a short unmasked key sequence";
    const bool valid_short = short_strided && !is_causal && group==1 && bm==32
        && length>=64 && length<=256 && dim>=16 && dim<=64 && (dim & (dim-1))==0;
    const bool wide = bm == 128 && warps == 8 && aligned_buffers && !is_causal;
    USER_CHECK(q->shape[2] == length && (valid_short || (!short_strided && length >= 512 && length <= 32768 && (bm==64 || wide)))
        && dim > 0 && dim <= 128 && group > 0
        && heads == q->shape[1] && heads > 0 && heads % group == 0
        && k->shape[1] == heads/group && (wide || warps == 4) && shared >= 0 && shared <= 65536)
        << "Invalid HCU fused attention geometry or launch metadata";
    USER_CHECK(q->shape[0] > 0 && int64(q->shape[0])*heads <= 65535 && q->num <= INT32_MAX && k->num <= INT32_MAX)
        << "HCU fused attention exceeds the grid or 32-bit offset range";
    USER_CHECK(!aligned_buffers || (!short_strided && dim == 128 && length % 64 == 0
        && int64(q->shape[0]) * heads * ((length+127)/128*128) * dim <= INT32_MAX/2
        && int64(k->shape[0]) * (heads/group) * ((k->shape[2]+63)/64*64) * dim <= INT32_MAX/2))
        << "HCU aligned buffer attention exceeds its layout or byte-offset range";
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
                && strides[0] == operand->shape[2] * row_stride && strides[1] == dim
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
    if (device < 0) return "";
    hipDeviceProp_t props{};
    check_hip(hipGetDeviceProperties(&props, device), "HCU attention query architecture");
    if (props.warpSize != 64) return "";
    string arch(props.gcnArchName);
    return arch.substr(0, arch.find(':'));
}

VarPtr HipblasTritonCausalOp::forward_before_construct(Var* q, Var* k, Var* v,
        string binary_path, string kernel_name, int length, int heads, int group,
        int bm, int warps, int shared, bool is_causal, bool short_strided, bool token_major, bool token_output, int key_length, bool aligned_buffers) {
    if (short_strided || token_major || token_output || (q->is_contiguous() && k->is_contiguous() && v->is_contiguous()))
        return nullptr;
    // Long kernels still consume dense BHLD. The generated binding now
    // accepts strided storage for the short variant; retain the old direct
    // long-op materialization behavior, not just the Python wrapper's.
    auto dense_q = contiguous_storage(q);
    auto dense_k = contiguous_storage(k);
    auto dense_v = contiguous_storage(v);
    auto make = op_constructor<VarPtr, Var*, Var*, Var*, string, string,
        int, int, int, int, int, int, bool, bool, bool, bool, int, bool>("hipblas_triton_causal");
    return make(dense_q.ptr, dense_k.ptr, dense_v.ptr, std::move(binary_path), std::move(kernel_name),
                length, heads, group, bm, warps, shared, is_causal, false, false, false, key_length, aligned_buffers);
}

HipblasTritonCausalOp::HipblasTritonCausalOp(Var* q, Var* k, Var* v,
        string binary_path, string kernel_name, int length, int heads, int group, int bm, int warps, int shared, bool is_causal, bool short_strided, bool token_major, bool token_output, int key_length, bool aligned_buffers)
    : q(q), k(k), v(v), binary_path(std::move(binary_path)), kernel_name(std::move(kernel_name)),
      length(length), heads(heads), group(group), bm(bm), warps(warps), shared(shared), key_length(key_length), is_causal(is_causal), short_strided(short_strided), token_major(token_major), token_output(token_output), aligned_buffers(aligned_buffers) {
    saved_output = lse = dout = second = third = delta = nullptr;
    USER_CHECK(runtime_flag_no_grad()) << "HCU fused attention is an inference-only operator";
    geometry(q,k,v,length,heads,group,bm,warps,shared,is_causal,short_strided,token_major,token_output,key_length,aligned_buffers);
    USER_CHECK(!this->binary_path.empty() && !this->kernel_name.empty());
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_cuda, 1);
    result = create_output(nullptr, q->dtype());
}

namespace {
void check_training_layout(Var* x) {
    USER_CHECK(x->shape.size()==4 && x->storage_stride(3)==1);
    int64 span=0;
    for (int axis=0; axis<4; ++axis) {
        const int64 stride=x->storage_stride(axis), extent=x->shape[axis]-1+(axis==2?127:0);
        USER_CHECK(extent>=0 && stride>=0 && stride<=INT32_MAX
            && (extent==0 || stride<=(INT32_MAX/2-span)/extent));
        span+=extent*stride;
    }
}
}

HipblasTritonCausalOp::HipblasTritonCausalOp(Var* q, Var* k, Var* v,
        vector<Var*>&& saved, vector<string> paths, vector<string> names,
        vector<int> tiles, vector<int> shared_sizes, double scale, vector<int> training_warps)
    : q(q), k(k), v(v), training(true), paths(std::move(paths)), names(std::move(names)),
      tiles(std::move(tiles)), shared_sizes(std::move(shared_sizes)),
      training_warps(std::move(training_warps)), scale(float(scale)) {
    saved_output = lse = dout = second = third = delta = nullptr;
    USER_CHECK(saved.empty() || saved.size()==3);
    for (Var* x : {q,k,v}) check_training_layout(x);
    USER_CHECK((q->dtype()==ns_float16 || q->dtype()==ns_bfloat16)
        && k->dtype()==q->dtype() && v->dtype()==q->dtype()
        && k->shape==v->shape && q->shape[0]==k->shape[0]
        && q->shape[3]==k->shape[3] && (q->shape[3]==64 || q->shape[3]==128 || q->shape[3]==256)
        && k->shape[1]>0 && q->shape[1]>0 && q->shape[1]%k->shape[1]==0
        && q->shape[0]>0 && q->shape[2]>0 && k->shape[2]>0
        && q->shape[2]<=4096 && k->shape[2]<=4096
        && int64(q->shape[0])*q->shape[1]*(q->shape[2]+127)*q->shape[3]<=INT32_MAX/2
        && int64(k->shape[0])*k->shape[1]*(k->shape[2]+127)*k->shape[3]<=INT32_MAX/2
        && int64(q->shape[0])*q->shape[1]<=65535 && std::isfinite(scale));
    const size_t count=saved.empty()?2:6;
    USER_CHECK(this->paths.size()==count && this->names.size()==count
        && this->tiles.size()==count && this->shared_sizes.size()==count
        && this->training_warps.size()==count);
    for (size_t i=0; i<count; ++i) {
        USER_CHECK(!this->paths[i].empty() && !this->names[i].empty()
            && (this->tiles[i]==16 || this->tiles[i]==32 || this->tiles[i]==64 || this->tiles[i]==128)
            && (this->training_warps[i]==4 || this->training_warps[i]==8)
            && this->shared_sizes[i]>=0 && this->shared_sizes[i]<=65536);
    }
    set_flag(OpFlags::_cpu,0);
    set_flag(OpFlags::_cuda,1);
    NanoVector rows{q->shape[0]*q->shape[1],q->shape[2]};
    if (saved.empty()) {
        result=create_output(NanoVector{q->shape[0],q->shape[2],q->shape[1],q->shape[3]},q->dtype());
        second=create_output(rows,ns_float32);
    } else {
        saved_output=saved[0]; lse=saved[1]; dout=saved[2];
        check_training_layout(saved_output); check_training_layout(dout);
        USER_CHECK(saved_output->shape==q->shape && dout->shape==q->shape
            && saved_output->dtype()==q->dtype() && dout->dtype()==q->dtype()
            && lse->shape==rows && lse->dtype()==ns_float32 && lse->is_contiguous());
        result=create_output(q->shape,q->dtype());
        second=create_output(k->shape,k->dtype());
        third=create_output(v->shape,v->dtype());
        delta=create_output(rows,ns_float32);
    }
}

void HipblasTritonCausalOp::run_training() {
    const auto& backend=backend_ops(BackendId::Rocm);
    int device=result->device_id;
    CHECK(device==backend.current_device());
    auto stream=static_cast<hipStream_t>(backend.compute_stream(device));
    int m=q->shape[2], n=k->shape[2], h=q->shape[1], g=h/k->shape[1];
    int bh=q->shape[0]*h;
    int strides[15];
    int i=0;
    for (Var* x : {q,k,v,saved_output,dout}) {
        if (!x) break;
        check_training_layout(x);
        for (int axis=0; axis<3; ++axis) strides[i++]=int(x->storage_stride(axis));
    }
    auto& c=training_cache();
    CHECK(c.pid==getpid());
    std::lock_guard<std::mutex> lock(c.mutex);
    // Training modules must outlive every captured graph referring to them.
    // No eviction or device synchronization on the training launch path.
    void* scratch=nullptr;
    // Validate actual addresses (including foreign and offset storage) at
    // launch, not at graph construction. FP32 row state is not specialized
    // for alignment. All narrow operands and runtime strides must qualify.
    bool aligned=true;
    for (Var* x : {q,k,v,saved_output,dout,result,second,third}) {
        if (!x || x->dtype()==ns_float32) continue;
        aligned &= reinterpret_cast<uintptr_t>(x->mem_ptr)%16==0;
        for (int axis=0; axis<3; ++axis)
            aligned &= x->storage_stride(axis)%8==0;
    }
    const bool capturing = graph_capture_active() || stream_capturing(stream);
    if (capturing) {
        const int stage_count = dout ? 3 : 1;
        for (int s = 0; s < stage_count; ++s) {
            const int stage = 2 * s + int(aligned);
            if (c.modules.find(Key(device, paths[stage], names[stage])) == c.modules.end()) {
                if (graph_capture_active()) {
                    graph_capture_refuse("HCU training attention module is not loaded", true);
                    return;
                }
                USER_CHECK(false)
                    << "HCU training attention requires warmed HSACO modules before stream capture";
            }
        }
    }
    auto launch=[&](int stage,int rows,int heads,void** params) {
        stage=2*stage+int(aligned);
        auto& mod=module_for(c,Key(device,paths[stage],names[stage]),true,capturing);
        if (capturing) mod.recorded = true;
        int tile=tiles[stage];
        check_hip(hipModuleLaunchKernel(mod.function,(rows+tile-1)/tile,heads,1,
            training_warps[stage]*64,1,1,shared_sizes[stage],stream,params,nullptr),"HCU Triton training attention launch");
    };
    void *qp=q->mem_ptr,*kp=k->mem_ptr,*vp=v->mem_ptr;
    void *rp=result->mem_ptr,*sp=second->mem_ptr;
    if (!dout) {
        void* args[]={&qp,&kp,&vp,&rp,&sp,&m,&n,&h,&g,
            &strides[0],&strides[1],&strides[2],&strides[3],&strides[4],&strides[5],
            &strides[6],&strides[7],&strides[8],&scale,&scratch,&scratch};
        launch(0,m,bh,args);
    } else {
        void *op=saved_output->mem_ptr,*lp=lse->mem_ptr,*dy=dout->mem_ptr;
        void *dp=delta->mem_ptr,*tp=third->mem_ptr;
        void* preprocess[]={&op,&dy,&dp,&m,&h,&strides[9],&strides[10],&strides[11],
            &strides[12],&strides[13],&strides[14],&scratch,&scratch};
        launch(0,m,bh,preprocess);
        void* dkdv[]={&qp,&kp,&vp,&dy,&lp,&dp,&sp,&tp,&m,&n,&h,&g,
            &strides[0],&strides[1],&strides[2],&strides[3],&strides[4],&strides[5],
            &strides[6],&strides[7],&strides[8],&strides[12],&strides[13],&strides[14],&scale,&scratch,&scratch};
        launch(1,n,bh/g,dkdv);
        void* dq[]={&qp,&kp,&vp,&dy,&lp,&dp,&rp,&m,&n,&h,&g,
            &strides[0],&strides[1],&strides[2],&strides[3],&strides[4],&strides[5],
            &strides[6],&strides[7],&strides[8],&strides[12],&strides[13],&strides[14],&scale,&scratch,&scratch};
        launch(2,m,bh,dq);
    }
}

void HipblasTritonCausalOp::infer_shape() {
    if (training) return;
    if (short_strided || token_output) result->set_shape(NanoVector{q->shape[0],q->shape[2],q->shape[1],q->shape[3]});
    else result->set_shape(q->shape);
}

void HipblasTritonCausalOp::run() {
    if (training) { run_training(); return; }
    const int bh = geometry(q,k,v,length,heads,group,bm,warps,shared,is_causal,short_strided,token_major,token_output,key_length,aligned_buffers);
    const auto& backend = backend_ops(BackendId::Rocm);
    const int device = result->device_id;
    CHECK(device == backend.current_device()) << "HCU attention wrong execution device";
    auto stream = static_cast<hipStream_t>(backend.compute_stream(device));
    auto& c = cache();
    CHECK(c.pid == getpid()) << "HCU device modules cannot be reused after fork";
    std::lock_guard<std::mutex> lock(c.mutex);
    const bool capturing = graph_capture_active() || stream_capturing(stream);
    const Key key(device,binary_path,kernel_name);
    if (capturing && c.modules.find(key) == c.modules.end()) {
        if (graph_capture_active()) {
            graph_capture_refuse("HCU attention module is not loaded", true);
            return;
        }
        USER_CHECK(false) << "HCU attention requires a warmed HSACO module before stream capture";
    }
    auto& loaded = module_for(c, key, false, capturing);
    if (capturing) loaded.recorded = true;
    // The installed HCU Triton 3.8 ABI supplies two trailing scratch pointers,
    // both null because the compiler metadata admitted only scratch-free code.
    void *qp=q->mem_ptr, *kp=k->mem_ptr, *vp=v->mem_ptr, *op=result->mem_ptr;
    // Live storage may be imported or offset even when its logical layout
    // is dense. Copy only misaligned operands, on the execution stream, into
    // aligned temporary storage retained by the graph allocator on capture.
    vector<Allocation> aligned_copies;
    if (aligned_buffers) {
        Var* operands[] = {q,k,v};
        int i = 0;
        for (void** ptr : {&qp, &kp, &vp}) {
            Var* x = operands[i++];
            if (reinterpret_cast<uintptr_t>(*ptr) % 16 == 0) continue;
            const size_t bytes = x->num * 2;
            aligned_copies.emplace_back(get_allocator(Device{BackendId::Rocm, device}, true), bytes);
            auto copy = aligned_copies.back().ptr;
            CHECK(reinterpret_cast<uintptr_t>(copy) % 16 == 0);
            check_hip(hipMemcpyAsync(copy, *ptr, bytes, hipMemcpyDeviceToDevice, stream),
                "HCU attention align buffer");
            *ptr = copy;
        }
        CHECK(reinterpret_cast<uintptr_t>(op) % 16 == 0);
    }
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
