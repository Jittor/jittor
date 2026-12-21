#include "miopen_rnn_inference_op.h"
#include "miopen_conv.h"
#include "core/executor.h"
#include "core/var.h"
#include "mem/allocator.h"
#include "runtime/backend.h"
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <array>
#include <climits>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

namespace jittor {
EXTERN_LIB void register_cleanup_callback(void (*cb)());
namespace {

constexpr size_t workspace_limit = 256ULL << 20;
constexpr size_t cache_limit = 64;
// device, mode, sequence length, batch, input width, hidden width, layers, bias
using Geometry = std::array<int, 8>;

// A missing SDK symbol is handled in the optional Python provider. Only an
// explicit SDK unsupported status is a normal capability miss. Bad parameters,
// allocation errors and actual execution errors are not silently masked.
bool supported_status(miopenStatus_t status, const char* operation) {
    if (status == miopenStatusNotImplemented || status == miopenStatusUnsupportedOp)
        return false;
    CHECK(status == miopenStatusSuccess) << operation << ": " << miopenGetErrorString(status);
    return true;
}

void check_miopen(miopenStatus_t status, const char* operation) {
    CHECK(status == miopenStatusSuccess) << operation << ": " << miopenGetErrorString(status);
}

void check_hip(hipError_t status, const char* operation) {
    CHECK(status == hipSuccess) << operation << ": " << hipGetErrorString(status);
}

void report_destroy(miopenStatus_t status, const char* operation) noexcept {
    if (status != miopenStatusSuccess)
        std::fprintf(stderr, "%s: %s\n", operation, miopenGetErrorString(status));
}

bool geometry_supported(const Geometry& g) {
    const int mode=g[1], t=g[2], b=g[3], i=g[4], h=g[5], l=g[6];
    if (g[0] < 0 || (mode != miopenLSTM && mode != miopenGRU)
            || t <= 0 || t > 16384 || b <= 0 || i <= 0 || h <= 0
            || h > INT_MAX/4 || l <= 0 || l > 64)
        return false;
    // All descriptor lengths/strides and dense geometry fit signed int32.
    if (int64(b)*i > INT_MAX || int64(b)*h > INT_MAX) return false;
    if (int64(t)*b*i > INT_MAX || int64(t)*b*h > INT_MAX || int64(l)*b*h > INT_MAX)
        return false;
    const int gates = mode == miopenLSTM ? 4 : 3;
    const int64 limit = workspace_limit / sizeof(float);
    // Limit parameter memory before SDK arithmetic so enormous widths are
    // declined without integer overflow or allocating descriptor workspace.
    if (int64(gates)*h > limit/i || int64(gates)*h > limit/h) return false;
    int64 total = int64(gates)*h*(int64(i) + h + 2LL*(l-1)*h + (g[7] ? 2LL*l : 0));
    return total <= limit;
}

struct TensorDescriptor {
    miopenTensorDescriptor_t ptr = nullptr;
    TensorDescriptor() = default;
    TensorDescriptor(const TensorDescriptor&) = delete;
    TensorDescriptor& operator=(const TensorDescriptor&) = delete;
    ~TensorDescriptor() {
        if (ptr) report_destroy(miopenDestroyTensorDescriptor(ptr), "MIOpen RNN tensor teardown");
    }
    bool create() {
        return supported_status(miopenCreateTensorDescriptor(&ptr), "miopenCreateTensorDescriptor");
    }
    template<size_t N>
    bool setup(const std::array<int, N>& dims) {
        if (!create()) return false;
        std::array<int, N> strides;
        strides[N-1] = 1;
        for (int k = int(N)-2; k >= 0; --k) strides[k] = strides[k+1]*dims[k+1];
        return supported_status(miopenSetTensorDescriptor(ptr, miopenFloat, int(N),
            dims.data(), strides.data()), "miopenSetTensorDescriptor");
    }
};

struct CopySpan {
    size_t parameter; // index into the live Torch-format Var list
    size_t source;    // byte offset in that parameter
    size_t target;    // byte offset in the SDK's flat weights
    size_t bytes;
};

struct Plan {
    miopenRNNDescriptor_t rnn = nullptr;
    TensorDescriptor x, y, h, weights;
    vector<miopenTensorDescriptor_t> xd, yd;
    vector<CopySpan> copies;
    size_t packed = 0, workspace = 0;
    bool available = false, zero_holes = false;
    uint64 touched = 0;

    ~Plan() {
        if (rnn) report_destroy(miopenDestroyRNNDescriptor(rnn), "MIOpen RNN descriptor teardown");
    }

    bool build(miopenHandle_t handle, const Geometry& g) {
        const int mode=g[1], t=g[2], b=g[3], i=g[4], hidden=g[5], layers=g[6];
        bool bias=g[7];
        const int gates = mode == miopenLSTM ? 4 : 3;
        // Jittor/Torch LSTM: i,f,g,o; MIOpen: i,f,o,g.
        // Jittor/Torch GRU: r,z,n; MIOpen: z,r,n.
        const std::array<int,4> order = mode == miopenLSTM
            ? std::array<int,4>{{0,1,3,2}} : std::array<int,4>{{1,0,2,0}};
        if (!supported_status(miopenCreateRNNDescriptor(&rnn), "miopenCreateRNNDescriptor")
            || !supported_status(miopenSetRNNDescriptor(rnn, hidden, layers,
                miopenRNNlinear, miopenRNNunidirection, static_cast<miopenRNNMode_t>(mode),
                bias ? miopenRNNwithBias : miopenRNNNoBias, miopenRNNdefault, miopenFloat),
                "miopenSetRNNDescriptor")
            || !x.setup(std::array<int,2>{{b,i}}) || !y.setup(std::array<int,2>{{b,hidden}})
            || !h.setup(std::array<int,3>{{layers,b,hidden}}) || !weights.create())
            return false;
        xd.assign(t, x.ptr);
        yd.assign(t, y.ptr);
        if (!supported_status(miopenGetRNNParamsSize(handle,rnn,x.ptr,&packed,miopenFloat),
                "miopenGetRNNParamsSize")
            || !supported_status(miopenGetRNNParamsDescriptor(handle,rnn,x.ptr,weights.ptr,miopenFloat),
                "miopenGetRNNParamsDescriptor")
            || !supported_status(miopenGetRNNWorkspaceSize(handle,rnn,t,xd.data(),&workspace),
                "miopenGetRNNWorkspaceSize"))
            return false;
        if (!packed || packed % sizeof(float) || packed > workspace_limit
            || workspace > workspace_limit-packed) return false;
        TensorDescriptor param;
        if (!param.create()) return false;
        for (int layer=0; layer<layers; ++layer) {
            const int incoming = layer == 0 ? i : hidden;
            const size_t first_param = size_t(layer)*(bias ? 4 : 2);
            for (int kind=0; kind<(bias?2:1); ++kind) {
                for (int source=0; source<2; ++source) {
                    const size_t elements = size_t(hidden)*(kind ? 1 : (source ? hidden : incoming));
                    const size_t bytes = elements*sizeof(float);
                    for (int gate=0; gate<gates; ++gate) {
                        int id = source*gates+gate;
                        size_t sdk_offset=0, sdk_bytes=0;
                        if (kind) {
                            if (!supported_status(miopenGetRNNLayerBiasOffset(rnn,layer,x.ptr,id,param.ptr,&sdk_offset),
                                    "miopenGetRNNLayerBiasOffset")
                                || !supported_status(miopenGetRNNLayerBiasSize(handle,rnn,layer,id,&sdk_bytes),
                                    "miopenGetRNNLayerBiasSize")) return false;
                        } else {
                            if (!supported_status(miopenGetRNNLayerParamOffset(rnn,layer,x.ptr,id,param.ptr,&sdk_offset),
                                    "miopenGetRNNLayerParamOffset")
                                || !supported_status(miopenGetRNNLayerParamSize(handle,rnn,layer,x.ptr,id,&sdk_bytes),
                                    "miopenGetRNNLayerParamSize")) return false;
                        }
                        // Admit exactly the packed, row-major gate matrix/bias
                        // layout validated against the independent recurrence.
                        int rank = 0, dims[2] = {}, strides[2] = {};
                        miopenDataType_t dtype;
                        if (!supported_status(miopenGetTensorDescriptorSize(param.ptr,&rank),
                                "miopenGetTensorDescriptorSize") || rank != (kind ? 1 : 2))
                            return false;
                        if (!supported_status(miopenGetTensorDescriptor(param.ptr,&dtype,dims,strides),
                                "miopenGetTensorDescriptor")) return false;
                        if (dtype != miopenFloat || dims[0] != hidden
                            || (kind ? strides[0] != 1
                                     : (dims[1] != (source ? hidden : incoming)
                                        || strides[0] != dims[1] || strides[1] != 1)))
                            return false;
                        // Get*Offset returns an ELEMENT index, Get*Size returns bytes.
                        CHECK(sdk_bytes == bytes && bytes <= packed
                            && sdk_offset <= (packed-bytes)/sizeof(float))
                            << "MIOpen RNN packed weight layout does not match the gate shape";
                        CopySpan span{first_param+size_t(kind*2+source),
                                      size_t(order[gate])*bytes, sdk_offset*sizeof(float), bytes};
                        // Combine adjacent gates with matching source/target layout.
                        if (!copies.empty()) {
                            auto& previous = copies.back();
                            if (previous.parameter == span.parameter
                                && previous.source+previous.bytes == span.source
                                && previous.target+previous.bytes == span.target) {
                                previous.bytes += span.bytes;
                                continue;
                            }
                        }
                        copies.push_back(span);
                    }
                }
            }
        }
        // Disallow overlapping SDK offsets and initialize any padding. A packed
        // layout is metadata only; it is reused across updated parameter values.
        std::sort(copies.begin(), copies.end(), [](const CopySpan& a, const CopySpan& b) {
            return a.target < b.target;
        });
        size_t previous_end = 0;
        for (const auto& span : copies) {
            CHECK(span.target >= previous_end && span.target+span.bytes <= packed)
                << "MIOpen RNN packed weight offsets overlap or exceed the allocation";
            if (span.target != previous_end) zero_holes = true;
            previous_end = span.target+span.bytes;
        }
        if (previous_end != packed) zero_holes = true;
        return true;
    }
};

struct Cache {
    std::mutex mutex;
    std::map<Geometry, std::unique_ptr<Plan>> plans;
    uint64 clock = 0;
    bool cleanup_registered = false;
};

Cache& cache() { static Cache value; return value; }
void clear_cache() {
    auto& c = cache();
    std::lock_guard<std::mutex> lock(c.mutex);
    c.plans.clear();
    c.clock = 0;
    c.cleanup_registered = false;
}

// Call with cache().mutex held and a stream-bound MIOpen handle. The op holds
// the plan only through the host API call; MIOpen descriptors are host objects.
Plan& plan_for(Cache& c, miopenHandle_t handle, const Geometry& g) {
    auto found = c.plans.find(g);
    if (found != c.plans.end()) {
        found->second->touched = ++c.clock;
        return *found->second;
    }
    if (!c.cleanup_registered) {
        register_cleanup_callback(&clear_cache);
        c.cleanup_registered = true;
    }
    if (c.plans.size() >= cache_limit) {
        auto oldest = std::min_element(c.plans.begin(), c.plans.end(), [](const auto& a, const auto& b) {
            return a.second->touched < b.second->touched;
        });
        c.plans.erase(oldest);
    }
    auto plan = std::unique_ptr<Plan>(new Plan);
    plan->available = plan->build(handle,g);
    plan->touched = ++c.clock;
    return *c.plans.emplace(g,move(plan)).first->second;
}

} // namespace

bool miopen_rnn_inference_available(int device, int mode, int seq, int batch,
    int input_size, int hidden_size, int num_layers, bool bias) {
    const Geometry g{{device,mode,seq,batch,input_size,hidden_size,num_layers,int(bias)}};
    if (!geometry_supported(g) || backend_ops(BackendId::Rocm).current_device() != device)
        return false;
    bool available = false;
    with_miopen_handle(device,[&](miopenHandle_t handle) {
        auto& c = cache();
        std::lock_guard<std::mutex> lock(c.mutex);
        available = plan_for(c,handle,g).available;
    });
    return available;
}

MiopenRnnInferenceOp::MiopenRnnInferenceOp(Var* x, vector<Var*>&& states,
        vector<Var*>&& parameters, int mode, int hidden_size, int num_layers, bool bias)
    : x(x), cy(nullptr), states(states), parameters(parameters), mode(mode), hidden_size(hidden_size),
      num_layers(num_layers), bias(bias) {
    USER_CHECK(x->dtype() == ns_float32 && x->shape.size() == 3
        && (mode == miopenLSTM || mode == miopenGRU))
        << "MIOpen RNN inference requires FP32 LSTM/GRU sequence-major input";
    USER_CHECK(hidden_size > 0 && hidden_size <= INT_MAX/4 && num_layers > 0 && num_layers <= 64)
        << "invalid MIOpen RNN state geometry";
    for (auto size : x->shape) USER_CHECK(size > 0 && size <= INT_MAX);
    int device = x->device_id;
    if (device < 0) device = backend_ops(BackendId::Rocm).current_device();
    const Geometry g{{device,mode,int(x->shape[0]),int(x->shape[1]),int(x->shape[2]),
                      hidden_size,num_layers,int(bias)}};
    USER_CHECK(geometry_supported(g)) << "invalid MIOpen RNN geometry";
    USER_CHECK(states.size() == (mode == miopenLSTM ? 2 : 1));
    const NanoVector hs{num_layers,x->shape[1],hidden_size};
    for (auto* state : states)
        USER_CHECK(state->dtype() == ns_float32 && state->shape == hs)
            << "MIOpen RNN initial state shape or dtype mismatch";
    const int gates = mode == miopenLSTM ? 4 : 3;
    const int stride = bias ? 4 : 2;
    USER_CHECK(parameters.size() == size_t(num_layers)*stride);
    for (int layer=0; layer<num_layers; ++layer) {
        const int incoming = layer == 0 ? int(x->shape[2]) : hidden_size;
        const NanoVector wi_shape{gates*hidden_size,incoming};
        const NanoVector wh_shape{gates*hidden_size,hidden_size};
        USER_CHECK(parameters[layer*stride]->shape == wi_shape
            && parameters[layer*stride+1]->shape == wh_shape);
        if (bias) {
            const NanoVector bs{gates*hidden_size};
            USER_CHECK(parameters[layer*stride+2]->shape == bs && parameters[layer*stride+3]->shape == bs);
        }
    }
    for (auto* param : parameters) USER_CHECK(param->dtype() == ns_float32);
    set_flag(OpFlags::_cpu,0);
    set_flag(OpFlags::_cuda,1);
    y = create_output(nullptr,ns_float32);
    hy = create_output(nullptr,ns_float32);
    if (mode == miopenLSTM) cy = create_output(nullptr,ns_float32);
}

void MiopenRnnInferenceOp::infer_shape() {
    y->set_shape(NanoVector{x->shape[0],x->shape[1],hidden_size});
    hy->set_shape(states[0]->shape);
    if (cy) cy->set_shape(states[1]->shape);
}

void MiopenRnnInferenceOp::run() {
    int device = y->device_id;
    const Geometry g{{device,mode,int(x->shape[0]),int(x->shape[1]),int(x->shape[2]),
                      hidden_size,num_layers,int(bias)}};
    auto stream = static_cast<hipStream_t>(backend_ops(BackendId::Rocm).compute_stream(device));
    with_miopen_handle(device,[&](miopenHandle_t handle) {
        auto& c = cache();
        std::lock_guard<std::mutex> lock(c.mutex);
        auto& plan = plan_for(c,handle,g);
        CHECK(plan.available) << "MIOpen RNN plan unavailable during execution";
        Allocation packed(runtime_executor().temp_allocator,plan.packed);
        Allocation workspace(runtime_executor().temp_allocator,plan.workspace);
        auto* w = static_cast<char*>(packed.ptr);
        if (plan.zero_holes)
            check_hip(hipMemsetAsync(w,0,plan.packed,stream),"MIOpen RNN zero packed weights");
        // Pack the live parameter storage on the same stream as the inference
        // call. No content cache or tensor data is stored in the plan.
        for (const auto& span : plan.copies) {
            auto* param = parameters[span.parameter];
            CHECK(span.source+span.bytes <= param->size);
            auto* source = static_cast<const char*>(param->mem_ptr)+span.source;
            check_hip(hipMemcpyAsync(w+span.target,source,span.bytes,hipMemcpyDeviceToDevice,stream),
                "MIOpen RNN copy packed parameter");
        }
        check_miopen(miopenRNNForwardInference(handle,plan.rnn,g[2],plan.xd.data(),x->mem_ptr,
            plan.h.ptr,states[0]->mem_ptr,plan.h.ptr,cy ? states[1]->mem_ptr : nullptr,
            plan.weights.ptr,w,plan.yd.data(),y->mem_ptr,plan.h.ptr,hy->mem_ptr,
            plan.h.ptr,cy ? cy->mem_ptr : nullptr,workspace.ptr,plan.workspace),
            "miopenRNNForwardInference");
    });
}

} // namespace jittor
