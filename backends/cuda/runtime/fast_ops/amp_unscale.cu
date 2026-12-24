// Standalone AMP extension. The op maker needs a declaration and host
// translation unit, while only the launch code needs nvcc.
#ifdef __CUDACC__
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "core/common.h"
#include "helper_cuda.h"
#include "runtime/device.h"
#include "stream_compat.h"

namespace jittor {
namespace {
constexpr int batch = 128;
struct Batch {
    void* ptr[batch];
    int64_t size[batch];
    unsigned char type[batch];
};

// Extension builds enable fast math. Explicit round-to-nearest instructions
// keep subnormals in the reciprocal, promotion and product.
__device__ double widen(float x) {
    double y;
    asm("cvt.f64.f32 %0, %1;" : "=d"(y) : "f"(x));
    return y;
}

__device__ float multiply(float x, float inv) {
    float y;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(x), "f"(inv));
    return y;
}

__device__ double multiply(double x, float inv) {
    return x * widen(inv);
}

template<class T, int Width>
struct alignas(sizeof(T) * Width) Pack {
    T elements[Width];
};

template<class T, class F = float, int Width = 1>
__device__ void unscale(void* ptr, int64_t n, float inv, int* found) {
    auto* p = static_cast<Pack<T, Width>*>(ptr);
    bool invalid = false;
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
         i < n / Width; i += gridDim.x * blockDim.x) {
        auto pack = p[i];
        #pragma unroll
        for (int k = 0; k < Width; ++k) {
            F x = F(pack.elements[k]);
            invalid |= !isfinite(float(x));
            pack.elements[k] = T(multiply(x, inv));
        }
        p[i] = pack;
    }
    if (__syncthreads_or(invalid) && !threadIdx.x) atomicExch(found, 1);
}

__global__ void amp_unscale(Batch b, const float* scale, float inv, int* found) {
    if (scale) {
        double reciprocal = 1.0 / widen(*scale);
        asm("cvt.rn.f32.f64 %0, %1;" : "=f"(inv) : "d"(reciprocal));
    }
    const int j = blockIdx.y;
    void* p = b.ptr[j];
    const int64_t n = b.size[j];
    switch (b.type[j]) {
        case 0: unscale<float>(p, n, inv, found); break;
        case 1:
            // Wide loads amortize loop and addressing cost on large gradients.
            if (n >= 65536 && n % 8 == 0 && uintptr_t(p) % 16 == 0)
                unscale<__half, float, 8>(p, n, inv, found);
            else
                unscale<__half>(p, n, inv, found);
            break;
        case 2: unscale<__nv_bfloat16>(p, n, inv, found); break;
        case 3: unscale<double, double>(p, n, inv, found); break;
    }
}
} // namespace

void launch_amp_unscale(void** ptr, int64_t* sizes, unsigned char* types,
                        int count, const float* scale, float inv, int* found) {
    auto stream = cuda_compute_stream(current_device());
    checkCudaErrors(cudaMemsetAsync(found, 0, sizeof(int), stream));
    for (int start = 0; start < count; start += batch) {
        Batch b{};
        int m = std::min(batch, count - start);
        int64_t largest = 0;
        for (int j = 0; j < m; ++j) {
            b.ptr[j] = ptr[start+j];
            b.size[j] = sizes[start+j];
            b.type[j] = types[start+j];
            largest = std::max(largest, b.size[j]);
        }
        const int blocks = std::min<int64_t>((largest + 255) / 256, 4096 / m + 1);
        amp_unscale<<<dim3(blocks, m), 256, 0, stream>>>(b, scale, inv, found);
        checkCudaErrors(cudaGetLastError());
    }
}
} // namespace jittor
#else
#include "amp_unscale_op.h"
#include "core/var_storage.h"
#include "mem/allocator/foreign_allocator.h"
#include "runtime/executor_entry.h"
#include "bindings/pyjt/fast/py_fast_internal.h"

namespace jittor {
using namespace compat_fast_detail;
void launch_amp_unscale(void**, int64_t*, unsigned char*, int, const float*, float, int*);

static int amp_type(NanoString t) {
    if (t == ns_float32) return 0;
    if (t == ns_float16) return 1;
    if (t == ns_bfloat16) return 2;
    if (t == ns_float64) return 3;
    return -1;
}

static void launch_batch(const vector<Var*>& values, Var* scale, float inv, Var* found) {
    vector<void*> ptrs;
    vector<int64_t> sizes;
    vector<unsigned char> types;
    ptrs.reserve(values.size());
    sizes.reserve(values.size());
    types.reserve(values.size());
    for (auto* v : values) {
        ptrs.push_back(v->mem_ptr);
        sizes.push_back(v->num);
        types.push_back(amp_type(v->dtype()));
    }
    launch_amp_unscale(ptrs.data(), sizes.data(), types.data(), values.size(),
                       scale ? (const float*)scale->mem_ptr : nullptr, inv, (int*)found->mem_ptr);
}

AmpUnscaleOp::AmpUnscaleOp(vector<Var*>&& grads, vector<Var*>&& scales, float64 inv)
    : grads(grads), scale(scales.empty() ? nullptr : scales[0]), inv(inv) {
    set_flag(OpFlags::_cuda);
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_manual_set_vnbb);
    for (Var* g : grads) {
        auto* o = create_output(nullptr, g->dtype());
        o->set_stop_grad();
        outs.push_back(o);
    }
    found = create_output(NanoVector{1}, ns_int32);
    found->set_stop_grad();
}

void AmpUnscaleOp::infer_shape() {
    for (size_t i = 0; i < grads.size(); ++i) {
        outs[i]->set_shape(grads[i]->shape);
        outs[i]->share_with(grads[i]);
    }
    if (!ordered) {
        ordered = true;
        order_after_readers(this, grads);
    }
}

void AmpUnscaleOp::run() {
    // The executor selects the op's device before entering run().
    ASSERTop(current_device(), ==, found->device_id);
    launch_batch(outs, scale, inv, found);
}

PyObject* try_amp_unscale(PyObject* tensors, PyObject* scale_obj, double inv, bool allow_half) {
    // A contended entry drops the GIL. Acquire before borrowing any Var
    // pointers, since another thread could rebind their Python holders.
    // FastEagerCudaScope nests on this thread without dropping the GIL.
    ExecutorEntryScope entry;
    if (!PyList_CheckExact(tensors) || !PyList_GET_SIZE(tensors)
        || async_exec_inflight.load(std::memory_order_acquire)) Py_RETURN_NONE;
    PyObjHolder snapshot(PyList_AsTuple(tensors));
    if (!snapshot.obj) return nullptr;
    // Decline the whole batch before any write on a view, overlapping
    // storage, pending transfer or a gradient with differentiable history.
    vector<VarHolder*> holders;
    vector<Var*> grads, scales;
    unordered_set<Var*> seen;
    bool eager = scale_obj == Py_None && !keep_graph && !save_mem && !profiler_enable
        && !step_trace_active() && !graph_capture_active() && !state_capture_active();
    int device = -1;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(snapshot.obj); ++i) {
        auto* obj = PyTuple_GET_ITEM(snapshot.obj, i);
        if (!is_plain_frontend_var(obj) || has_blocking_torch_wrapper_state(obj)) Py_RETURN_NONE;
        auto* h = GET_RAW_PTR(VarHolder, obj);
        auto* v = h->var;
        if (!v || h->view || h->views || h->var_holder_next != h || v->is_meta || v->has_dynamic_shape()
            || (!runtime_flag_no_grad() && h->get_requires_grad())
            || v->flag(VarFlags::_execution_failed) || v->storage_offset_bytes
            || (v->storage && v->storage->ref_count() > 1)
            || (v->autograd_alias && v->autograd_alias->source)
            || v->share_src || v->share_next || !v->is_contiguous()
            || amp_type(v->dtype()) < 0 || !seen.insert(v).second
            || (!allow_half && v->dtype() == ns_float16)) Py_RETURN_NONE;
        if (!v->num) continue;
        // Independent DLPack imports can cover the same foreign bytes
        // without sharing either a Var or a storage control block.
        if (dynamic_cast<ForeignAllocator*>(v->allocator)) Py_RETURN_NONE;
        auto version = v->peek_storage_version();
        if (version && version->externally_visible.load(std::memory_order_relaxed))
            Py_RETURN_NONE;
        if (v->placement.explicit_backend ? v->placement.device.backend != BackendId::Cuda
                                         : !runtime_use_cuda()) Py_RETURN_NONE;
        int d = v->placement.explicit_backend ? v->placement.device.index : v->device_id;
        if (d < 0) d = current_device();
        if (device < 0) device = d;
        if (d != device) Py_RETURN_NONE;
        eager &= v->is_finished() && v->allocator && v->allocator->is_cuda()
            && v->mem_ptr && !v->capture_owners && v->_outputs.empty() && !v->flag(VarFlags::_kept);
        holders.push_back(h);
        grads.push_back(v);
    }
    if (grads.empty()) Py_RETURN_NONE;
    if (scale_obj != Py_None) {
        if (!PyObject_TypeCheck(scale_obj, &PyjtVarHolder.ht_type)) Py_RETURN_NONE;
        auto* s = GET_RAW_PTR(VarHolder, scale_obj)->var;
        if (s->num != 1 || s->dtype() != ns_float32 || seen.count(s)
            || (s->device_id >= 0 && s->device_id != device)
            || (s->placement.explicit_backend && s->placement.device.backend != BackendId::Cuda))
            Py_RETURN_NONE;
        scales.push_back(s);
    }
    // Only fully executed tensors with no readers can bypass the graph.
    // Captures always keep the scale and the flag as graph dependencies.
    // Select the gradient device for output construction too. Only direct
    // execution needs to acquire and release the compute stream here.
    FastEagerCudaScope scope(device, eager);
    if (eager) {
        if (!saved_storage_readers(grads).empty()) Py_RETURN_NONE;
        auto flag = alloc_cuda_var(NanoVector{1}, ns_int32, device);
        launch_batch(grads, nullptr, inv, flag.ptr);
        for (auto* h : holders) h->record_inplace_write();
        return to_py_object<VarHolder*>(new VarHolder(move(flag)));
    }
    static auto ctor = op_constructor<vector<VarPtr>, vector<Var*>&&, vector<Var*>&&, float64>("amp_unscale");
    auto outputs = ctor(move(grads), move(scales), inv);
    for (size_t i = 0; i < holders.size(); ++i) {
        VarHolder value(move(outputs[i]));
        holders[i]->update(&value);
    }
    return to_py_object<VarHolder*>(new VarHolder(move(outputs.back())));
}
} // namespace jittor
#endif
