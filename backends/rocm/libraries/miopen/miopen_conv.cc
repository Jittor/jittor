#include "miopen_conv.h"
#include "hipblas/hipblas_wrapper.h"
#include "hipblas/convolution.h"
#include "core/executor.h"
#include "mem/allocator.h"
#include "runtime/backend.h"
#include "runtime/graph_capture.h"
#include "utils/log.h"
#include <hip/hip_runtime_api.h>
#include <miopen/miopen.h>
#include <miopen/version.h>
#include <array>
#include <chrono>
#include <climits>
#include <cstdio>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

// Find 2.0 was introduced in MIOpen 2.19. The Immediate path also builds
// against SDKs that predate it.
#if MIOPEN_VERSION_MAJOR > 2 || (MIOPEN_VERSION_MAJOR == 2 && MIOPEN_VERSION_MINOR >= 19)
#define JT_MIOPEN_HAS_FIND2 1
#include <dlfcn.h>
#include <type_traits>
#endif

namespace jittor {
EXTERN_LIB void register_cleanup_callback(void (*cb)());

namespace {

constexpr size_t workspace_limit = 256ULL << 20;
// Find needs space for all trial solvers, not just the eventual winner.
// Keep the steady-state/capture allocation limit unchanged.
constexpr size_t search_workspace_limit = 768ULL << 20;
constexpr size_t max_timed_solutions = 4;
// Do not start another speculative compile after the budget is spent.
// This cannot interrupt a compile already in progress inside MIOpen.
constexpr auto tuning_budget = std::chrono::milliseconds(100);

void check_miopen(miopenStatus_t status, const char* operation) {
    CHECK(status == miopenStatusSuccess)
        << operation << " failed: " << miopenGetErrorString(status);
}

void check_hip(hipError_t status, const char* operation) {
    CHECK(status == hipSuccess) << operation << ": " << hipGetErrorString(status);
}

bool unsupported(miopenStatus_t status) {
    return status == miopenStatusNotImplemented || status == miopenStatusUnsupportedOp;
}

miopenDataType_t tensor_type(NanoString dtype) {
    if (dtype == ns_float16) return miopenHalf;
    if (dtype == ns_bfloat16) return miopenBFloat16;
    return miopenFloat;
}

constexpr int max_rank = 5;
constexpr int max_spatial = max_rank - 2;

// MIOpen's tensor descriptor accepts int dimensions and strides. Check
// products before constructing the packed NCHW/NCDHW strides below.
bool packed_shape(const NanoVector& shape, int rank) {
    if (shape.size() != rank) return false;
    int64 count = 1;
    for (int i = 0; i < rank; ++i) {
        if (shape[i] <= 0 || shape[i] > INT_MAX / count) return false;
        count *= shape[i];
    }
    return true;
}

bool supported_geometry(const NanoVector& x, const NanoVector& w, const NanoVector& y,
        NanoString dtype, const NanoVector& stride, const NanoVector& padding,
        const NanoVector& dilation, int groups) {
    const int rank = x.size(), spatial = rank - 2;
    if ((rank != 4 && rank != 5) || !packed_shape(x, rank) || !packed_shape(w, rank)
        || !packed_shape(y, rank) || stride.size() != spatial || padding.size() != spatial
        || dilation.size() != spatial || (dtype != ns_float32 && dtype != ns_float16 && dtype != ns_bfloat16)
        || groups < 1 || x[0] != y[0] || x[1] != int64(groups) * w[1]
        || y[1] != w[0] || w[0] % groups) return false;
    for (int i = 0; i < spatial; ++i) {
        if (stride[i] <= 0 || stride[i] > INT_MAX || padding[i] < 0 || padding[i] > INT_MAX
            || dilation[i] <= 0 || dilation[i] > INT_MAX) return false;
        int64 extent = x[i+2] + 2 * padding[i] - dilation[i] * (w[i+2] - 1) - 1;
        if (extent < 0 || extent / stride[i] + 1 != y[i+2]) return false;
    }
    return true;
}

struct Descriptors {
    miopenTensorDescriptor_t x = nullptr, w = nullptr, y = nullptr;
    miopenConvolutionDescriptor_t conv = nullptr;

    ~Descriptors() {
        if (conv) miopenDestroyConvolutionDescriptor(conv);
        if (y) miopenDestroyTensorDescriptor(y);
        if (w) miopenDestroyTensorDescriptor(w);
        if (x) miopenDestroyTensorDescriptor(x);
    }

    void set_tensor(miopenTensorDescriptor_t& desc, const NanoVector& shape,
                    miopenDataType_t dtype) {
        check_miopen(miopenCreateTensorDescriptor(&desc), "miopenCreateTensorDescriptor");
        const int rank = shape.size();
        std::array<int, max_rank> dims, strides;
        int step = 1;
        for (int i = rank - 1; i >= 0; --i) {
            dims[i] = static_cast<int>(shape[i]);
            strides[i] = step;
            step *= dims[i];
        }
        check_miopen(miopenSetTensorDescriptor(desc, dtype, rank, dims.data(), strides.data()),
                     "miopenSetTensorDescriptor");
    }

    void init(const NanoVector& xs, const NanoVector& ws, const NanoVector& ys,
            miopenDataType_t dtype, const NanoVector& stride,
            const NanoVector& padding, const NanoVector& dilation, int groups) {
        set_tensor(x, xs, dtype);
        set_tensor(w, ws, dtype);
        set_tensor(y, ys, dtype);
        check_miopen(miopenCreateConvolutionDescriptor(&conv), "miopenCreateConvolutionDescriptor");
        const int spatial = xs.size() - 2;
        std::array<int, max_spatial> pads, steps, dilations;
        for (int i = 0; i < spatial; ++i) {
            pads[i] = static_cast<int>(padding[i]);
            steps[i] = static_cast<int>(stride[i]);
            dilations[i] = static_cast<int>(dilation[i]);
        }
        check_miopen(miopenInitConvolutionNdDescriptor(conv, spatial, pads.data(), steps.data(),
            dilations.data(), miopenConvolution), "miopenInitConvolutionNdDescriptor");
        if (groups != 1)
            check_miopen(miopenSetConvolutionGroupCount(conv, groups), "miopenSetConvolutionGroupCount");
    }
};

// Prefix: device, dtype, direction, groups, rank. Include all dimensions
// of every operand and every spatial parameter. Rank distinguishes packed
// 2-D and 3-D keys even when a depth dimension is one.
using Geometry = std::array<int64, 5 + 3 * max_rank + 3 * max_spatial>;

struct Solution {
    uint64_t id = 0;
    size_t workspace = 0;
};

#ifdef JT_MIOPEN_HAS_FIND2
// DTK exports the descriptor-local mode setter even when its headers do
// not declare it. Require the buffer-binding APIs as well, so older SDKs
// can stay on the existing Immediate path.
struct FindApi {
    template <class Fn> static Fn load(const char* name) {
        return reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT, name));
    }
    miopenStatus_t (*set_mode)(miopenConvolutionDescriptor_t, int) =
        load<decltype(set_mode)>("miopenSetConvolutionFindMode");
    miopenStatus_t (*bind_workspace)(miopenFindOptions_t, void*, size_t) =
        load<decltype(bind_workspace)>("miopenSetFindOptionPreallocatedWorkspace");
    miopenStatus_t (*bind_tensor)(miopenFindOptions_t, miopenTensorArgumentId_t, void*) =
        load<decltype(bind_tensor)>("miopenSetFindOptionPreallocatedTensor");

    explicit operator bool() const { return set_mode && bind_workspace && bind_tensor; }
};

const FindApi& find_api() {
    static const FindApi api;
    return api;
}

template <class Handle, miopenStatus_t (*Destroy)(Handle)>
struct FindDeleter {
    void operator()(Handle object) const noexcept { (void)Destroy(object); }
};

template <class Handle, miopenStatus_t (*Destroy)(Handle)>
using FindObject = std::unique_ptr<std::remove_pointer_t<Handle>, FindDeleter<Handle, Destroy>>;

struct FoundSolution {
    FindObject<miopenSolution_t, miopenDestroySolution> solution;
    size_t workspace = 0;
};
#endif

struct Plan {
    Descriptors descriptors;
#ifdef JT_MIOPEN_HAS_FIND2
    FoundSolution tuned;
#endif
    std::vector<Solution> candidates;
    Solution selected;
    bool available = false;
    bool settled = false;
    bool use_gemm = false;
};

void find_plan(miopenHandle_t handle, Plan& plan, MiopenDirection direction) {
    const auto& d = plan.descriptors;
    auto first = d.w, second = d.x, output = d.y;
    auto count_fn = miopenConvolutionForwardGetSolutionCount;
    auto solution_fn = miopenConvolutionForwardGetSolution;
    if (direction == MiopenDirection::BackwardData) {
        first = d.y; second = d.w; output = d.x;
        count_fn = miopenConvolutionBackwardDataGetSolutionCount;
        solution_fn = miopenConvolutionBackwardDataGetSolution;
    } else if (direction == MiopenDirection::BackwardWeights) {
        first = d.y; second = d.x; output = d.w;
        count_fn = miopenConvolutionBackwardWeightsGetSolutionCount;
        solution_fn = miopenConvolutionBackwardWeightsGetSolution;
    }
    size_t count = 0;
    auto status = count_fn(handle, first, second, d.conv, output, &count);
    if (unsupported(status)) return;
    check_miopen(status, "miopenConvolutionGetSolutionCount");
    if (!count) return;
    std::vector<miopenConvSolution_t> solutions(count);
    size_t found = 0;
    status = solution_fn(handle, first, second, d.conv, output,
        count, &found, solutions.data());
    if (unsupported(status)) return;
    check_miopen(status, "miopenConvolutionGetSolution");
    CHECK(found <= count);
    for (size_t i=0; i<found; ++i) {
        const auto& solution = solutions[i];
        if (solution.workspace_size > workspace_limit) continue;
        if (plan.candidates.size() == max_timed_solutions) break;
        plan.candidates.push_back({solution.solution_id, solution.workspace_size});
    }
    if (!plan.candidates.empty()) {
        plan.available = true;
        plan.selected = plan.candidates.front();
    }
}

struct HandleState {
    miopenHandle_t handle = nullptr;
    hipStream_t stream = nullptr;
};

struct State {
    std::mutex mutex;
    std::map<int, HandleState> handles;
    std::map<Geometry, unique_ptr<Plan>> plans;
    bool cleanup_registered = false;

    void shutdown() noexcept {
        std::lock_guard<std::mutex> lock(mutex);
        plans.clear();
        int previous = -1;
        bool restore = hipGetDevice(&previous) == hipSuccess;
        for (const auto& entry : handles) {
            if (!entry.second.handle) continue;
            if (hipSetDevice(entry.first) != hipSuccess) {
                std::fprintf(stderr, "MIOpen teardown: cannot select device %d\n", entry.first);
                continue;
            }
            auto status = miopenDestroy(entry.second.handle);
            if (status != miopenStatusSuccess)
                std::fprintf(stderr, "MIOpen teardown: %s\n", miopenGetErrorString(status));
        }
        handles.clear();
        cleanup_registered = false;
        if (restore && hipSetDevice(previous) != hipSuccess)
            std::fprintf(stderr, "MIOpen teardown: cannot restore device %d\n", previous);
    }
};

State& state() {
    static State instance;
    return instance;
}

void shutdown_miopen() { state().shutdown(); }

miopenHandle_t bind_handle(State& s, int device, hipStream_t stream) {
    if (!s.cleanup_registered) {
        register_cleanup_callback(&shutdown_miopen);
        s.cleanup_registered = true;
    }
    auto& entry = s.handles[device];
    if (!entry.handle) {
        check_miopen(miopenCreateWithStream(&entry.handle, stream), "miopenCreateWithStream");
        entry.stream = stream;
    } else if (entry.stream != stream) {
        check_miopen(miopenSetStream(entry.handle, stream), "miopenSetStream");
        entry.stream = stream;
    }
    return entry.handle;
}

bool stream_capturing(hipStream_t stream) {
    if (graph_capture_active()) return true;
    hipStreamCaptureStatus capture;
    check_hip(hipStreamIsCapturing(stream, &capture), "hipStreamIsCapturing");
    return capture != hipStreamCaptureStatusNone;
}

Plan* plan_for(State& s, hipStream_t stream, int device, const NanoVector& x,
    const NanoVector& w, const NanoVector& y, NanoString dtype, MiopenDirection direction,
    const NanoVector& stride, const NanoVector& padding, const NanoVector& dilation, int groups=1) {
    auto type = tensor_type(dtype);
    Geometry key = {{device, int(type), int(direction), groups, int64(x.size())}};
    auto out = key.begin() + 5;
    for (auto* values : {&x, &w, &y, &stride, &padding, &dilation})
        for (int i = 0; i < values->size(); ++i) *out++ = (*values)[i];
    auto found = s.plans.find(key);
    if (found != s.plans.end()) return found->second.get();
    // Even a query may initialize the SDK/handle. Do not do that while a
    // stream is recording, and do not cache a negative result for a miss.
    if (stream_capturing(stream)) return nullptr;
    unique_ptr<Plan> plan(new Plan);
    plan->descriptors.init(x, w, y, type, stride, padding, dilation, groups);
    find_plan(bind_handle(s, device, stream), *plan, direction);
    return s.plans.emplace(key, move(plan)).first->second.get();
}

miopenStatus_t launch_miopen(miopenHandle_t handle, const Descriptors& d,
    MiopenDirection direction, Solution solution, Var* x, Var* w, Var* y) {
    CHECK(solution.workspace <= workspace_limit);
    auto workspace = solution.workspace
        ? Allocation(runtime_executor().temp_allocator, solution.workspace) : Allocation();
    if (direction == MiopenDirection::Forward)
        return miopenConvolutionForwardImmediate(handle,
            d.w, w->mem_ptr, d.x, x->mem_ptr, d.conv, d.y, y->mem_ptr,
            workspace.ptr, solution.workspace, solution.id);
    if (direction == MiopenDirection::BackwardData)
        return miopenConvolutionBackwardDataImmediate(handle,
            d.y, y->mem_ptr, d.w, w->mem_ptr, d.conv, d.x, x->mem_ptr,
            workspace.ptr, solution.workspace, solution.id);
    return miopenConvolutionBackwardWeightsImmediate(handle,
        d.y, y->mem_ptr, d.x, x->mem_ptr, d.conv, d.w, w->mem_ptr,
        workspace.ptr, solution.workspace, solution.id);
}

#ifdef JT_MIOPEN_HAS_FIND2
// Keep Find 2.0's opaque solution paired with RunSolution; do not pass
// a solver or algorithm selected by Find to another execution API.
FoundSolution search_solution(miopenHandle_t handle, MiopenDirection direction,
    Var* x, Var* w, Var* y, const NanoVector& stride, const NanoVector& padding,
    const NanoVector& dilation, int groups) {
    const auto& api = find_api();
    // Amortize this extra search only on substantial dense 2-D work.
    constexpr int64 min_search_macs = 100000000;
    if (!api || groups != 1 || x->shape.size() != 4
        || y->num * (w->num / w->shape[0]) < min_search_macs) return {};
    Descriptors d;
    d.init(x->shape,w->shape,y->shape,tensor_type(x->dtype()),stride,padding,dilation,groups);
    constexpr int normal_find = 1; // miopenConvolutionFindModeNormal
    auto status = api.set_mode(d.conv, normal_find);
    if (unsupported(status)) return {};
    check_miopen(status, "miopenSetConvolutionFindMode");

    auto problem_direction = miopenProblemDirectionForward;
    size_t bytes = 0;
    if (direction == MiopenDirection::Forward)
        status = miopenConvolutionForwardGetWorkSpaceSize(handle,d.w,d.x,d.conv,d.y,&bytes);
    else if (direction == MiopenDirection::BackwardData) {
        problem_direction = miopenProblemDirectionBackward;
        status = miopenConvolutionBackwardDataGetWorkSpaceSize(handle,d.y,d.w,d.conv,d.x,&bytes);
    } else {
        problem_direction = miopenProblemDirectionBackwardWeights;
        status = miopenConvolutionBackwardWeightsGetWorkSpaceSize(handle,d.y,d.x,d.conv,d.w,&bytes);
    }
    if (unsupported(status)) return {};
    check_miopen(status, "MIOpen Normal Find workspace query");
    // DTK may launch trial solvers with the full queried workspace even
    // when the Find option limit is smaller. Never truncate this buffer.
    // A larger temporary search budget can expose faster low-workspace
    // solutions without increasing memory retained by graph capture.
    if (bytes > search_workspace_limit) {
        LOGvv << "MIOpen Normal Find skipped workspace" << int(direction)
              << x->shape << w->shape << bytes;
        return {};
    }

    miopenProblem_t raw_problem = nullptr;
    check_miopen(miopenCreateConvProblem(&raw_problem,d.conv,problem_direction), "miopenCreateConvProblem");
    FindObject<miopenProblem_t, miopenDestroyProblem> problem(raw_problem);
    miopenFindOptions_t raw_options = nullptr;
    check_miopen(miopenCreateFindOptions(&raw_options), "miopenCreateFindOptions");
    FindObject<miopenFindOptions_t, miopenDestroyFindOptions> options(raw_options);
    check_miopen(miopenSetFindOptionWorkspaceLimit(options.get(),bytes), "miopenSetFindOptionWorkspaceLimit");
    auto workspace = bytes ? Allocation(runtime_executor().temp_allocator,bytes) : Allocation();
    if (bytes)
        check_miopen(api.bind_workspace(options.get(),workspace.ptr,bytes), "miopenSetFindOptionPreallocatedWorkspace");
    auto bind = [&](miopenTensorArgumentId_t arg, miopenTensorDescriptor_t desc, Var* value) {
        check_miopen(miopenSetProblemTensorDescriptor(problem.get(),arg,desc), "miopenSetProblemTensorDescriptor");
        check_miopen(api.bind_tensor(options.get(),arg,value->mem_ptr), "miopenSetFindOptionPreallocatedTensor");
    };
    bind(miopenTensorConvolutionX,d.x,x);
    bind(miopenTensorConvolutionW,d.w,w);
    bind(miopenTensorConvolutionY,d.y,y);
    // Default options use non-exhaustive tuning and order results by time.
    // When searching above the execution budget, ask for alternatives so
    // the fastest *fitting* solution can still be considered.
    std::array<miopenSolution_t, max_timed_solutions> raw{};
    const size_t requested = bytes > workspace_limit ? raw.size() : 1;
    size_t found = 0;
    const auto start = std::chrono::steady_clock::now();
    status = miopenFindSolutions(handle,problem.get(),options.get(),raw.data(),&found,requested);
    std::array<FoundSolution, max_timed_solutions> results{};
    for (size_t i=0; i<raw.size(); ++i) results[i].solution.reset(raw[i]);
    if (unsupported(status)) return {};
    check_miopen(status, "miopenFindSolutions");
    CHECK(found <= requested);
    LOGvv << "MIOpen Normal Find search" << int(direction) << x->shape << w->shape
          << bytes << found << std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    for (size_t i=0; i<found; ++i) {
        auto& result = results[i];
        CHECK(result.solution);
        check_miopen(miopenGetSolutionWorkspaceSize(result.solution.get(),&result.workspace),
                     "miopenGetSolutionWorkspaceSize");
        if (result.workspace <= workspace_limit && result.workspace <= bytes)
            return std::move(result);
    }
    return {};
}

miopenStatus_t launch_tuned(miopenHandle_t handle, const FoundSolution& solution, Var* x, Var* w, Var* y) {
    CHECK(solution.workspace <= workspace_limit);
    auto workspace = solution.workspace
        ? Allocation(runtime_executor().temp_allocator,solution.workspace) : Allocation();
    miopenTensorArgument_t args[] = {{miopenTensorConvolutionX,nullptr,x->mem_ptr},
        {miopenTensorConvolutionW,nullptr,w->mem_ptr}, {miopenTensorConvolutionY,nullptr,y->mem_ptr}};
    return miopenRunSolution(handle,solution.solution.get(),3,args,workspace.ptr,solution.workspace);
}
#endif

bool pointwise(Var* w, const NanoVector& stride, const NanoVector& padding) {
    return w->shape[2] == 1 && w->shape[3] == 1 && stride[0] == 1 && stride[1] == 1
        && padding[0] == 0 && padding[1] == 0;
}

bool gemm_weights_supported(Var* x, Var* w, Var* y,
        const NanoVector& stride, const NanoVector& padding) {
    if (x->dtype() != ns_float32) return false;
    if (pointwise(w, stride, padding)) return true;
    int64 inner = w->num / w->shape[0], spatial = y->shape[2]*y->shape[3];
    return inner <= int64(workspace_limit/sizeof(float))/spatial;
}

// The one-batch columns layout is the existing native HIP convolution
// layout. Accumulate weight gradients directly, without a transposed copy
// of the activation or an expanded rank-7 tensor.
void launch_gemm_weights(Var* x, Var* w, Var* y, const NanoVector& stride,
    const NanoVector& padding, const NanoVector& dilation, hipStream_t stream) {
    int batch=x->shape[0], channels=x->shape[1], height=x->shape[2], width=x->shape[3];
    int oc=w->shape[0], kh=w->shape[2], kw=w->shape[3];
    int inner=channels*kh*kw, oh=y->shape[2], ow=y->shape[3], spatial=oh*ow;
    bool direct = pointwise(w, stride, padding);
    int64 count = int64(inner)*spatial;
    Allocation workspace(runtime_executor().temp_allocator, direct ? 0 : count*sizeof(float));
    auto handle = hipblas_bind_stream(w->device_id);
    const float alpha=1.f;
    for (int n=0; n<batch; ++n) {
        const float* input=x->ptr<float>() + int64(n)*channels*height*width;
        const float* columns=input;
        if (!direct) {
            auto* buffer=static_cast<float*>(workspace.ptr);
            check_hip(hip_conv_columns(input, buffer, count, channels, height, width,
                kh, kw, spatial, ow, 0, stride[0], stride[1], padding[0], padding[1],
                dilation[0], dilation[1], stream), "HIP weight-gradient columns");
            columns=buffer;
        }
        const float beta = n ? 1.f : 0.f;
        check_hipblas(hipblasSgemm(handle, HIPBLAS_OP_T, HIPBLAS_OP_N,
            inner, oc, spatial, &alpha, columns, spatial,
            y->ptr<float>()+int64(n)*oc*spatial, spatial, &beta,
            w->ptr<float>(), inner), "hipblas weight gradient");
    }
}

bool gemm_forward_supported(Var* x, Var* w, Var* y,
        const NanoVector& stride, const NanoVector& padding) {
    if (pointwise(w, stride, padding)) return true;
    int64 inner=w->num/w->shape[0], spatial=y->shape[2]*y->shape[3];
    int bytes=x->dtype() == ns_float32 ? 4 : 2;
    return inner <= int64(workspace_limit/bytes)/spatial/x->shape[0];
}

void launch_gemm_forward(Var* x, Var* w, Var* y,
    const NanoVector& stride, const NanoVector& padding, const NanoVector& dilation,
    hipStream_t stream) {
    int batch=x->shape[0], channels=x->shape[1], height=x->shape[2], width=x->shape[3];
    int oc=w->shape[0], kh=w->shape[2], kw=w->shape[3];
    int inner=channels*kh*kw, oh=y->shape[2], ow=y->shape[3], spatial=oh*ow;
    int64 plane=int64(inner)*spatial;
    bool direct=pointwise(w,stride,padding), fp32=x->dtype()==ns_float32;
    int bytes=fp32 ? 4 : 2;
    Allocation workspace(runtime_executor().temp_allocator, direct ? 0 : plane*batch*bytes);
    const void* columns=x->mem_ptr;
    if (!direct) {
        auto status = fp32
            ? hip_conv_columns(x->ptr<float>(),static_cast<float*>(workspace.ptr),
                plane*batch,channels,height,width,kh,kw,spatial,ow,0,
                stride[0],stride[1],padding[0],padding[1],dilation[0],dilation[1],stream)
            : hip_conv_columns_half(x->mem_ptr,workspace.ptr,plane*batch,channels,height,width,
                kh,kw,spatial,ow,0,stride[0],stride[1],padding[0],padding[1],
                dilation[0],dilation[1],x->dtype()==ns_bfloat16,stream);
        check_hip(status,"HIP forward columns");
        columns=workspace.ptr;
    }
    auto handle=hipblas_bind_stream(y->device_id);
    const float alpha=1.f,beta=0.f;
    if (fp32) {
        if (batch == 1)
            check_hipblas(hipblasSgemm(handle,HIPBLAS_OP_N,HIPBLAS_OP_N,spatial,oc,inner,
                &alpha,static_cast<const float*>(columns),spatial,w->ptr<float>(),inner,
                &beta,y->ptr<float>(),spatial),"hipblas convolution forward");
        else
            check_hipblas(hipblasSgemmStridedBatched(handle,HIPBLAS_OP_N,HIPBLAS_OP_N,
                spatial,oc,inner,&alpha,static_cast<const float*>(columns),spatial,plane,
                w->ptr<float>(),inner,0,&beta,y->ptr<float>(),spatial,int64(oc)*spatial,batch),
                "hipblas batched convolution forward");
    } else {
        auto type=x->dtype()==ns_bfloat16 ? hipblas_gemm_types::bf16 : hipblas_gemm_types::f16;
        if (batch == 1)
            check_hipblas(hipblasGemmEx(handle,HIPBLAS_OP_N,HIPBLAS_OP_N,
                spatial,oc,inner,&alpha,columns,type,spatial,w->mem_ptr,type,inner,&beta,
                y->mem_ptr,type,spatial,hipblas_gemm_types::compute_f32,HIPBLAS_GEMM_DEFAULT),
                "hipblas low precision convolution forward");
        else
            check_hipblas(hipblasGemmStridedBatchedEx(handle,HIPBLAS_OP_N,HIPBLAS_OP_N,
                spatial,oc,inner,&alpha,columns,type,spatial,plane,w->mem_ptr,type,inner,0,
                &beta,y->mem_ptr,type,spatial,int64(oc)*spatial,batch,
                hipblas_gemm_types::compute_f32,HIPBLAS_GEMM_DEFAULT),
                "hipblas batched low precision convolution forward");
    }
}

struct Events {
    hipEvent_t start = nullptr, end = nullptr;
    ~Events() {
        if (start) (void)hipEventDestroy(start);
        if (end) (void)hipEventDestroy(end);
    }
};

// Pointwise, unit-stride data adjoint: dX = dY * W in column-major
// spatial-by-channel layout. No col2im scatter or intermediate is needed.
void launch_gemm_pointwise_data(Var* x, Var* w, Var* y) {
    const int batch=x->shape[0], channels=x->shape[1], oc=y->shape[1];
    const int spatial=x->shape[2]*x->shape[3];
    const int64 input_stride=int64(spatial)*oc, output_stride=int64(spatial)*channels;
    auto handle=hipblas_bind_stream(x->device_id);
    const float alpha=1.f,beta=0.f;
    if (x->dtype() == ns_float32) {
        if (batch == 1)
            check_hipblas(hipblasSgemm(handle,HIPBLAS_OP_N,HIPBLAS_OP_T,spatial,channels,oc,
                &alpha,y->ptr<float>(),spatial,w->ptr<float>(),channels,&beta,x->ptr<float>(),spatial),
                "hipblas pointwise data adjoint");
        else
            check_hipblas(hipblasSgemmStridedBatched(handle,HIPBLAS_OP_N,HIPBLAS_OP_T,
                spatial,channels,oc,&alpha,y->ptr<float>(),spatial,input_stride,
                w->ptr<float>(),channels,0,&beta,x->ptr<float>(),spatial,output_stride,batch),
                "hipblas batched pointwise data adjoint");
    } else {
        auto type=x->dtype()==ns_bfloat16 ? hipblas_gemm_types::bf16 : hipblas_gemm_types::f16;
        if (batch == 1)
            check_hipblas(hipblasGemmEx(handle,HIPBLAS_OP_N,HIPBLAS_OP_T,spatial,channels,oc,
                &alpha,y->mem_ptr,type,spatial,w->mem_ptr,type,channels,&beta,x->mem_ptr,type,spatial,
                hipblas_gemm_types::compute_f32,HIPBLAS_GEMM_DEFAULT),"hipblas narrow pointwise data adjoint");
        else
            check_hipblas(hipblasGemmStridedBatchedEx(handle,HIPBLAS_OP_N,HIPBLAS_OP_T,
                spatial,channels,oc,&alpha,y->mem_ptr,type,spatial,input_stride,
                w->mem_ptr,type,channels,0,&beta,x->mem_ptr,type,spatial,output_stride,batch,
                hipblas_gemm_types::compute_f32,HIPBLAS_GEMM_DEFAULT),"hipblas batched narrow pointwise data adjoint");
    }
}

void launch_alternative(MiopenDirection direction, Var* x, Var* w, Var* y,
    const NanoVector& stride, const NanoVector& padding, const NanoVector& dilation,
    hipStream_t stream) {
    if (direction == MiopenDirection::Forward)
        launch_gemm_forward(x,w,y,stride,padding,dilation,stream);
    else if (direction == MiopenDirection::BackwardData)
        launch_gemm_pointwise_data(x,w,y);
    else
        launch_gemm_weights(x,w,y,stride,padding,dilation,stream);
}

// Called only on the first non-capture execution of a geometry. Every trial
// overwrites the direction's fresh output (MIOpen Immediate and GEMM beta=0),
// never the other two operands. The caller launches the winner once more.
void choose_method(Plan& plan, miopenHandle_t handle, MiopenDirection direction,
    Var* x, Var* w, Var* y, const NanoVector& stride, const NanoVector& padding,
    const NanoVector& dilation, hipStream_t stream, int groups) {
    const bool gemm_supported = groups == 1 && x->shape.size() == 4 &&
        (direction == MiopenDirection::Forward ? gemm_forward_supported(x,w,y,stride,padding)
        : direction == MiopenDirection::BackwardData ? pointwise(w,stride,padding)
        : gemm_weights_supported(x,w,y,stride,padding));
#ifdef JT_MIOPEN_HAS_FIND2
    auto tuned = search_solution(handle,direction,x,w,y,stride,padding,dilation,groups);
    const bool has_tuned = bool(tuned.solution);
#else
    constexpr bool has_tuned = false;
#endif
    if (plan.candidates.size() == 1 && !gemm_supported && !has_tuned) return;

    Events events;
    check_hip(hipEventCreate(&events.start), "hipEventCreate");
    check_hip(hipEventCreate(&events.end), "hipEventCreate");
    auto measure = [&](auto launch, bool optional) {
        auto status = launch(); // Compile and warm up outside the timing interval.
        if (optional && unsupported(status)) return std::numeric_limits<float>::infinity();
        check_miopen(status, "MIOpen convolution warmup");
        check_hip(hipEventRecord(events.start, stream), "hipEventRecord");
        for (int i=0; i<2; ++i) check_miopen(launch(), "MIOpen convolution timing");
        check_hip(hipEventRecord(events.end, stream), "hipEventRecord");
        check_hip(hipEventSynchronize(events.end), "hipEventSynchronize");
        float elapsed=0;
        check_hip(hipEventElapsedTime(&elapsed, events.start, events.end), "hipEventElapsedTime");
        return elapsed;
    };
    auto measure_solution = [&](Solution candidate, bool optional) {
        return measure([&] { return launch_miopen(handle,plan.descriptors,direction,candidate,x,w,y); }, optional);
    };
    float best = measure_solution(plan.selected, false);
    const auto start = std::chrono::steady_clock::now();
    // Retain the first library choice unless an improvement clears a small
    // margin. This avoids churn from event noise and favors the SDK ranking.
    for (size_t i=1; i<plan.candidates.size(); ++i) {
        if (std::chrono::steady_clock::now() - start >= tuning_budget) break;
        auto candidate = plan.candidates[i];
        float elapsed = measure_solution(candidate, true);
        LOGvv << "MIOpen convolution candidate" << int(direction) << x->shape << w->shape
              << candidate.id << candidate.workspace << elapsed;
        if (elapsed < best * .95f) {
            best = elapsed;
            plan.selected = candidate;
        }
    }
#ifdef JT_MIOPEN_HAS_FIND2
    if (has_tuned) {
        float elapsed = measure([&] { return launch_tuned(handle,tuned,x,w,y); }, true);
        LOGvv << "MIOpen Normal Find candidate" << int(direction) << x->shape << w->shape
              << tuned.workspace << elapsed << "vs" << best;
        if (elapsed < best * .95f) {
            best = elapsed;
            plan.tuned = std::move(tuned);
        }
    }
#endif
    if (gemm_supported) {
        float gemm = measure([&] {
            launch_alternative(direction,x,w,y,stride,padding,dilation,stream);
            return miopenStatusSuccess;
        }, false);
        plan.use_gemm = gemm < best * .9f;
#ifdef JT_MIOPEN_HAS_FIND2
        if (plan.use_gemm) plan.tuned.solution.reset();
#endif
    }
    LOGvv << "MIOpen convolution selected" << int(direction) << x->shape << w->shape
          << plan.selected.id << plan.selected.workspace << best << "GEMM" << plan.use_gemm;
}

} // namespace

void with_miopen_handle(int device, const std::function<void(miopenHandle_t)>& launch) {
    const auto& backend = backend_ops(BackendId::Rocm);
    ASSERTop(backend.current_device(), ==, device) << "MIOpen must run on its input device";
    auto stream = static_cast<hipStream_t>(backend.compute_stream(device));
    auto& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    launch(bind_handle(s, device, stream));
}

bool miopen_training_available(const NanoVector& x, const NanoVector& w,
    const NanoVector& y, NanoString dtype, int device,
    const NanoVector& stride, const NanoVector& padding, const NanoVector& dilation, int groups) {
    if (!supported_geometry(x, w, y, dtype, stride, padding, dilation, groups)) return false;
    const auto& backend = backend_ops(BackendId::Rocm);
    if (backend.current_device() != device) return false;
    auto stream = static_cast<hipStream_t>(backend.compute_stream(device));
    auto& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    for (auto direction : {MiopenDirection::Forward, MiopenDirection::BackwardData,
                           MiopenDirection::BackwardWeights}) {
        auto* plan = plan_for(s, stream, device, x,w,y,dtype,direction,stride,padding,dilation,groups);
        if (!plan || !plan->available) return false;
    }
    return true;
}

bool miopen_direction_available(MiopenDirection direction, const NanoVector& x, const NanoVector& w,
    const NanoVector& y, NanoString dtype, int device, const NanoVector& stride,
    const NanoVector& padding, const NanoVector& dilation, int groups) {
    if (!supported_geometry(x, w, y, dtype, stride, padding, dilation, groups)) return false;
    const auto& backend = backend_ops(BackendId::Rocm);
    if (backend.current_device() != device) return false;
    auto stream = static_cast<hipStream_t>(backend.compute_stream(device));
    auto& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    auto* plan = plan_for(s, stream, device, x, w, y, dtype, direction, stride, padding, dilation, groups);
    return plan && plan->available;
}

bool try_miopen_conv(Var* x, Var* weight, Var* y, MiopenDirection direction,
    const NanoVector& stride, const NanoVector& padding, const NanoVector& dilation, int groups) {
    if (x->dtype() != weight->dtype() || x->dtype() != y->dtype()
        || !x->is_contiguous() || !weight->is_contiguous() || !y->is_contiguous()
        || !supported_geometry(x->shape, weight->shape, y->shape, x->dtype(),
                               stride, padding, dilation, groups)) return false;
    int device = direction == MiopenDirection::Forward ? y->device_id
        : (direction == MiopenDirection::BackwardData ? x->device_id : weight->device_id);
    const auto& backend = backend_ops(BackendId::Rocm);
    ASSERTop(backend.current_device(), ==, device) << "MIOpen must run on its input device";
    auto stream = static_cast<hipStream_t>(backend.compute_stream(device));
    auto& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    auto* plan = plan_for(s, stream, device, x->shape,weight->shape,y->shape,
        x->dtype(),direction,stride,padding,dilation,groups);
    if (plan && !plan->available) return false;
    if (!plan || (!plan->settled && stream_capturing(stream))) {
        // Immediate mode can compile/load kernels on first launch, even if
        // the descriptors already passed the metadata availability query.
        // Let Jittor discard this recording and run the step outside capture;
        // external stream captures fall back to the caller's native path.
        if (!graph_capture_active()) return false;
        graph_capture_refuse("MIOpen convolution plan requires warmup", true);
        return true;
    }
    auto handle = bind_handle(s, device, stream);
    if (!plan->settled)
        choose_method(*plan,handle,direction,x,weight,y,stride,padding,dilation,stream,groups);
    if (plan->use_gemm)
        launch_alternative(direction,x,weight,y,stride,padding,dilation,stream);
#ifdef JT_MIOPEN_HAS_FIND2
    else if (plan->tuned.solution)
        check_miopen(launch_tuned(handle,plan->tuned,x,weight,y), "miopenRunSolution");
#endif
    else
        check_miopen(launch_miopen(handle,plan->descriptors,direction,plan->selected,x,weight,y),
                     "MIOpen convolution immediate launch");
    if (!plan->settled) {
        std::vector<Solution>().swap(plan->candidates);
        plan->settled = true;
    }
    return true;
}

bool try_miopen_conv_inference(Var* x, Var* weight, Var* y,
    const NanoVector& stride, const NanoVector& padding, const NanoVector& dilation) {
    return try_miopen_conv(x,weight,y,MiopenDirection::Forward,stride,padding,dilation);
}

} // namespace jittor
