#ifdef IS_ROCM
#include "hipfft_real_op.h"
#include "core/executor.h"
#include "core/var.h"
#include "mem/allocator.h"
#include "runtime/backend.h"
#include <hip/hip_runtime.h>
#include <hipfft/hipfft.h>
#include <climits>
#include <cstdio>
#include <dlfcn.h>
#include <list>
#include <mutex>
#include <tuple>

namespace jittor {
DECLARE_RUNTIME_FLAG(bool, no_grad);
namespace {

void check_fft(hipfftResult status, const char* call) {
    CHECK(status == HIPFFT_SUCCESS) << call << " returned hipFFT status " << int(status);
}

void check_hip(hipError_t status, const char* call) {
    CHECK(status == hipSuccess) << call << ": " << hipGetErrorString(status);
}

// Cache handle metadata only. The executor's ordered temporary allocator owns
// all work areas, so varying batch sizes do not retain device memory in plans.
using PlanKey = std::tuple<int, hipStream_t, int, int, bool, double>;

// Older hipFFT SDKs do not export the optional plan normalization API.
using ScalePlan = hipfftResult (*)(hipfftHandle, double);
ScalePlan scale_plan() {
    static const auto fn = reinterpret_cast<ScalePlan>(dlsym(RTLD_DEFAULT, "hipfftExtPlanScaleFactor"));
    return fn;
}
struct Plan {
    PlanKey key;
    hipfftHandle handle{};
    size_t work_bytes = 0;

    explicit Plan(const PlanKey& key) : key(key) {}
    ~Plan() {
        if (handle && hipfftDestroy(handle) != HIPFFT_SUCCESS)
            std::fprintf(stderr, "hipFFT plan destruction failed\n");
    }
};

struct Plans {
    static constexpr size_t capacity = 32;
    std::mutex mutex;
    std::list<std::unique_ptr<Plan>> entries;

    ~Plans() {
        int previous = -1;
        const bool restore = hipGetDevice(&previous) == hipSuccess;
        while (!entries.empty()) {
            auto& plan = entries.back();
            if (hipSetDevice(std::get<0>(plan->key)) != hipSuccess)
                plan->handle = {};
            entries.pop_back();
        }
        if (restore && hipSetDevice(previous) != hipSuccess)
            std::fprintf(stderr, "hipFFT teardown could not restore its original device\n");
    }

    Plan& get(const PlanKey& key) {
        for (auto it = entries.begin(); it != entries.end(); ++it) {
            if ((*it)->key == key) {
                entries.splice(entries.begin(), entries, it);
                return *entries.front();
            }
        }
        const auto stream = std::get<1>(key);
        hipStreamCaptureStatus capture;
        check_hip(hipStreamIsCapturing(stream, &capture), "hipStreamIsCapturing");
        USER_CHECK(capture == hipStreamCaptureStatusNone)
            << "hipFFT requires a warmed plan before stream capture";
        if (entries.size() == capacity) {
            int old_device = std::get<0>(entries.back()->key);
            const int device = std::get<0>(key);
            if (old_device != device) check_hip(hipSetDevice(old_device), "hipSetDevice");
            const auto result = hipStreamSynchronize(std::get<1>(entries.back()->key));
            if (result == hipSuccess) entries.pop_back();
            if (old_device != device) check_hip(hipSetDevice(device), "hipSetDevice");
            check_hip(result, "hipStreamSynchronize before hipFFT plan eviction");
        }
        auto plan = std::make_unique<Plan>(key);
        check_fft(hipfftCreate(&plan->handle), "hipfftCreate");
        check_fft(hipfftSetAutoAllocation(plan->handle, 0), "hipfftSetAutoAllocation");
        const double scale = std::get<5>(key);
        if (scale != 1.0) {
            USER_CHECK(scale_plan()) << "hipFFT plan normalization is unavailable";
            check_fft(scale_plan()(plan->handle, scale), "hipfftExtPlanScaleFactor");
        }
        const auto type = std::get<4>(key) ? HIPFFT_C2R : HIPFFT_R2C;
        check_fft(hipfftMakePlan1d(plan->handle, std::get<2>(key), type, std::get<3>(key),
                                 &plan->work_bytes), "hipfftMakePlan1d");
        check_fft(hipfftSetStream(plan->handle, stream), "hipfftSetStream");
        entries.emplace_front(std::move(plan));
        return *entries.front();
    }
};

Plans& plans() {
    static Plans cache;
    return cache;
}

} // namespace

bool hipfft_has_plan_scale() { return scale_plan() != nullptr; }

HipfftRealOp::HipfftRealOp(Var* input, int length, bool inverse, double scale)
    : input(input), length(length), inverse(inverse), scale(scale) {
    USER_CHECK(runtime_flag_no_grad() || input->is_stop_grad() || input->flag(VarFlags::_requires_grad_disabled))
        << "hipFFT real transform has no autograd kernel";
    USER_CHECK(input->dtype() == (inverse ? ns_complex64 : ns_float32))
        << "hipFFT requires a real float32 or complex64 spectrum";
    USER_CHECK(input->is_contiguous()) << "hipFFT requires dense transform rows";
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_cuda, 1);
    output = create_output(nullptr, inverse ? ns_float32 : ns_complex64);
}

void HipfftRealOp::infer_shape() {
    USER_CHECK(length > 0 && input->shape.size()) << "hipFFT requires a positive length";
    const auto& input_shape = input->shape;
    const int width = inverse ? length / 2 + 1 : length;
    USER_CHECK(input_shape[input_shape.size() - 1] == width && input->num > 0
               && input->num / width <= INT_MAX)
        << "hipFFT input and transform dimensions disagree or exceed the SDK capacity";
    NanoVector shape;
    for (int axis = 0; axis + 1 < input_shape.size(); ++axis)
        shape.push_back(input_shape[axis]);
    shape.push_back(inverse ? length : length / 2 + 1);
    output->set_shape(shape);
}

void HipfftRealOp::run() {
    static_assert(sizeof(hipfftComplex) == 2 * sizeof(float), "hipFFT complex layout mismatch");
    const int device = output->device_id;
    auto& backend = backend_ops(BackendId::Rocm);
    ASSERTop(backend.current_device(), ==, device) << "hipFFT must execute on the input device";
    auto stream = static_cast<hipStream_t>(backend.compute_stream(device));
    const int width = inverse ? length / 2 + 1 : length;
    const int rows = input->num / width;
    auto& cache = plans();
    std::lock_guard<std::mutex> lock(cache.mutex);
    auto& plan = cache.get(PlanKey{device, stream, length, rows, inverse, scale});
    auto* allocator = runtime_executor().temp_allocator;
    Allocation work(allocator, plan.work_bytes);
    if (plan.work_bytes)
        check_fft(hipfftSetWorkArea(plan.handle, work.ptr), "hipfftSetWorkArea");
    if (inverse) {
        // The vendor real inverse may use its complex input as scratch.
        const size_t bytes = size_t(input->num) * sizeof(hipfftComplex);
        Allocation preserved(allocator, bytes);
        check_hip(hipMemcpyAsync(preserved.ptr, input->mem_ptr, bytes, hipMemcpyDeviceToDevice, stream),
                  "hipMemcpyAsync for hipFFT C2R");
        check_fft(hipfftExecC2R(plan.handle, static_cast<hipfftComplex*>(preserved.ptr),
                               output->ptr<float>()), "hipfftExecC2R");
    } else {
        check_fft(hipfftExecR2C(plan.handle, input->ptr<float>(),
                               static_cast<hipfftComplex*>(output->mem_ptr)), "hipfftExecR2C");
    }
}

} // namespace jittor
#endif // IS_ROCM
