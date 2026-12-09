#include "runtime/rocm_precompiled_ops.h"
#include <atomic>

namespace jittor {
#ifdef IS_ROCM
namespace {
std::atomic<RocmPrecompiledLaunch> launcher{nullptr};
thread_local int64 launches = 0;
}
RocmPrecompiledLaunch rocm_precompiled_launcher() {
    return launcher.load(std::memory_order_acquire);
}
void launch_rocm_precompiled(const RocmPrecompiledCall& call, void* stream) {
    const int status = rocm_precompiled_launcher()(call, stream);
    CHECK(status == 0) << "ROCm precompiled launch failed with HIP status" << status;
    ++launches;
}
#endif
void bind_rocm_precompiled_ops(int abi, uint64 address) {
#ifdef IS_ROCM
    CHECK(abi == rocm_precompiled_abi && address) << "Invalid ROCm precompiled ABI";
    auto fn = reinterpret_cast<RocmPrecompiledLaunch>(static_cast<uintptr_t>(address));
    auto expected = static_cast<RocmPrecompiledLaunch>(nullptr);
    CHECK(launcher.compare_exchange_strong(expected, fn) || expected == fn)
        << "ROCm precompiled launcher already bound";
#else
    (void)abi; (void)address;
    CHECK(false) << "ROCm precompiled ops require the ROCm backend";
#endif
}
int64 rocm_precompiled_launch_count() {
#ifdef IS_ROCM
    return launches;
#else
    return 0;
#endif
}
} // namespace jittor
