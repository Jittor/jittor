#include "hiprand_random_op.h"
#include "random.h"
#include "core/var.h"
#include "ops/composite/op_capability.h"
#include "runtime/async_exec.h"
#include "runtime/backend.h"
#include "runtime/device.h"
#include "runtime/executor_entry.h"
#include "runtime/graph_capture.h"
#include "runtime/init.h"
#include "runtime/rematerialization_scope.h"
#include "runtime/rng_state.h"
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>

namespace jittor {
namespace {
std::mutex& generator_mutex() {
    static std::mutex mutex;
    return mutex;
}

std::map<int, RandomGeneratorState>& device_generators() {
    static std::map<int, RandomGeneratorState> states;
    return states;
}

void reset_default_generators(int) {
    std::lock_guard<std::mutex> lock(generator_mutex());
    device_generators().clear();
}

struct SeedRegistration {
    SeedRegistration() { add_set_seed_callback(reset_default_generators); }
} seed_registration;

RandomGeneratorState& default_generator_locked(int device) {
    auto& states = device_generators();
    auto found = states.find(device);
    if (found == states.end())
        found = states.emplace(
            std::piecewise_construct,
            std::forward_as_tuple(device),
            std::forward_as_tuple(
                int64(runtime_rng_state().global_seed), device, BackendId::Rocm)).first;
    return found->second;
}

RegisterOpCapability<VarPtr, NanoVector, NanoString, NanoString, RandomGenerator*> random(
    BackendId::Rocm, OpCapability::Random, "hiprand_random", nullptr,
    {"float32", "float64"});
} // namespace

int64 curand_generator_offset(int device) {
    if (device < 0) device = current_device();
    if (device < 0) return 0;
    std::lock_guard<std::mutex> lock(generator_mutex());
    auto& states = device_generators();
    auto found = states.find(device);
    return found == states.end() ? 0 : found->second.cuda_offset;
}

uint64 curand_generator_seed(int device) {
    if (device < 0) device = current_device();
    std::lock_guard<std::mutex> lock(generator_mutex());
    if (device >= 0) {
        auto& states = device_generators();
        auto found = states.find(device);
        if (found != states.end())
            return uint64(found->second.seed_);
    }
    return runtime_rng_state().global_seed;
}

void curand_restore_state(int device, uint64 seed, int64 offset) {
    if (device < 0) device = current_device();
    USER_CHECK(device >= 0 && device < get_device_count())
        << "hiprand restore needs a visible device";
    USER_CHECK(offset >= 0) << "hiprand restore needs a nonnegative offset";
    std::lock_guard<std::mutex> lock(generator_mutex());
    auto& state = default_generator_locked(device);
    state.set_seed(int64(seed));
    state.cuda_offset = offset;
}

vector<int64> curand_reserve_philox(int64 increment) {
    if (!inside_executor() && !on_async_worker()) {
        async_exec_wait();
        ExecutorEntryScope lock;
        return curand_reserve_philox(increment);
    }
    if (increment < 0 || increment > std::numeric_limits<int64>::max() - 3)
        throw std::invalid_argument("Invalid HIP Philox reservation");
    increment = (increment + 3) / 4 * 4;
    const int device = current_device();
    if (device < 0 || device >= get_device_count())
        throw std::invalid_argument("HIP Philox needs a device");
    std::lock_guard<std::mutex> lock(generator_mutex());
    auto& state = default_generator_locked(device);
    if (increment > std::numeric_limits<int64>::max() - state.cuda_offset)
        throw std::overflow_error("HIP RNG offset exhausted");
    const int64 offset = state.cuda_offset;
    const int64 seed = state.seed_;
    state.cuda_offset += increment;
    return {seed, offset};
}

HiprandRandomOp::HiprandRandomOp(NanoVector shape, NanoString dtype, NanoString type,
                               RandomGenerator* generator) {
    USER_CHECK(dtype == ns_float32 || dtype == ns_float64)
        << "hiprand_random supports float32 and float64";
    USER_CHECK(type == ns_uniform || type == ns_normal)
        << "hiprand_random supports uniform and normal distributions";
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_cuda, 1);
    output = create_output(shape, dtype);
    normal = type == ns_normal;
    const int64 count = output->num;
    int64 values = count;
    if (normal || dtype == ns_float64)
        USER_CHECK(!__builtin_add_overflow(count, count & 1, &values))
            << "HIP random count overflows int64";
    int64 raw;
    USER_CHECK(!__builtin_mul_overflow(values, int64(dtype == ns_float64 ? 2 : 1), &raw))
        << "HIP random stream reservation overflows int64";
    from_generator = generator != nullptr;
    preserve_rng = !from_generator && rematerialization_preserves_rng();
    raw_count = raw;
    // Reserve at issue time, so lazy execution, reseeding and replay never
    // change the seed/counter span already owned by this draw.
    if (generator) {
        auto& state = *generator->state;
        USER_CHECK(state.device_id == output->device_id)
            << "HIP random generator must belong to the output device";
        const auto span = state.reserve_cuda(raw);
        seed = span.seed;
        offset = uint64(span.offset);
    } else {
        std::lock_guard<std::mutex> lock(generator_mutex());
        auto& state = default_generator_locked(output->device_id);
        USER_CHECK(state.device_id == output->device_id)
            << "HIP random generator must belong to the output device";
        const auto span = state.reserve_cuda(raw);
        seed = span.seed;
        offset = uint64(span.offset);
    }
}

void HiprandRandomOp::run() {
    auto stream = static_cast<hipStream_t>(
        backend_ops(BackendId::Rocm).compute_stream(output->device_id));
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    const auto query = hipStreamIsCapturing(stream, &capture);
    CHECK(query == hipSuccess) << "HIP random capture query: " << hipGetErrorString(query);
    if (graph_capture_active() || capture != hipStreamCaptureStatusNone) {
        constexpr auto reason = "hiprand_random cannot be recorded into a HIP graph";
        graph_capture_refuse(reason, false);
        USER_CHECK(false) << reason;
    }
    if (has_run && !from_generator && !preserve_rng) {
        std::lock_guard<std::mutex> lock(generator_mutex());
        auto& state = default_generator_locked(output->device_id);
        const auto span = state.reserve_cuda(raw_count);
        seed = span.seed;
        offset = uint64(span.offset);
    }
    has_run = true;
    const auto status = hiprand_generate(output->mem_ptr, output->num,
        output->dtype() == ns_float64, normal, seed, offset, stream);
    CHECK(status == hipSuccess) << "HIP random generation: " << hipGetErrorString(status);
}
} // namespace jittor
