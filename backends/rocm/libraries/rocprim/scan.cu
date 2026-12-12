#include "scan.h"
#include <cstdint>
#include <rocprim/device/device_scan.hpp>
#include <rocprim/iterator/reverse_iterator.hpp>

namespace jittor {
namespace {
// Exact IEEE-754 binary64 round-to-nearest-even addition using pure 64-bit
// integer operations so devices with props.arch.hasDoubles == 0 (where DTK
// lowers device double arithmetic to 24-bit FP32) preserve full 53-bit FP64
// mantissa precision on GPU without falling back to the host.
struct Fp64Bits {
    uint64_t bits;
};

__host__ __device__ inline uint64_t soft_fp64_add_bits(uint64_t a, uint64_t b) {
    constexpr uint64_t SIGN_MASK = 1ULL << 63;
    constexpr uint64_t EXP_MASK  = 0x7ffULL << 52;
    constexpr uint64_t FRAC_MASK = (1ULL << 52) - 1;
    uint64_t sign_a = a >> 63, sign_b = b >> 63;
    uint64_t abs_a = a & ~SIGN_MASK, abs_b = b & ~SIGN_MASK;
    if (abs_a > EXP_MASK || abs_b > EXP_MASK)
        return (abs_a > EXP_MASK ? a : b) | (1ULL << 51);
    if (abs_a == EXP_MASK) {
        if (abs_b == EXP_MASK && sign_a != sign_b) return 0x7ff8000000000000ULL;
        return a;
    }
    if (abs_b == EXP_MASK) return b;
    if ((abs_a | abs_b) == 0) return a & b;
    if (abs_a == 0) return b;
    if (abs_b == 0) return a;
    if (abs_a == abs_b && sign_a != sign_b) return 0ULL;
    if (abs_a < abs_b) {
        uint64_t t = a; a = b; b = t;
        t = abs_a; abs_a = abs_b; abs_b = t;
        t = sign_a; sign_a = sign_b; sign_b = t;
    }
    const uint64_t res_sign = sign_a << 63;
    int exp_a = int((abs_a >> 52) & 0x7ff);
    int exp_b = int((abs_b >> 52) & 0x7ff);
    uint64_t sig_a = (abs_a & FRAC_MASK) << 3;
    uint64_t sig_b = (abs_b & FRAC_MASK) << 3;
    if (exp_a == 0) exp_a = 1; else sig_a |= (1ULL << 55);
    if (exp_b == 0) exp_b = 1; else sig_b |= (1ULL << 55);
    const int diff = exp_a - exp_b;
    if (diff >= 60) {
        sig_b = 1ULL;
    } else if (diff > 0) {
        const uint64_t sticky = (sig_b & ((1ULL << diff) - 1)) != 0 ? 1ULL : 0ULL;
        sig_b = (sig_b >> diff) | sticky;
    }
    uint64_t sig = (sign_a == sign_b) ? (sig_a + sig_b) : (sig_a - sig_b);
    if (sig >= (1ULL << 56)) {
        sig = (sig >> 1) | (sig & 1ULL);
        ++exp_a;
    } else if (sig < (1ULL << 55) && exp_a > 1) {
#ifdef __HIP_DEVICE_COMPILE__
        const int lz = __clzll(static_cast<long long>(sig)) - 8;
#else
        const int lz = __builtin_clzll(sig) - 8;
#endif
        const int shift = lz < (exp_a - 1) ? lz : (exp_a - 1);
        sig <<= shift;
        exp_a -= shift;
    }
    const uint64_t rem = sig & 7ULL;
    sig >>= 3;
    if (rem > 4 || (rem == 4 && (sig & 1ULL))) {
        ++sig;
        if (sig >= (1ULL << 53)) { sig >>= 1; ++exp_a; }
    }
    if (exp_a >= 0x7ff) return res_sign | EXP_MASK;
    if (sig < (1ULL << 52)) return res_sign | sig;
    return res_sign | (uint64_t(exp_a) << 52) | (sig & FRAC_MASK);
}

struct SoftFp64Plus {
    __host__ __device__ inline Fp64Bits operator()(const Fp64Bits& a, const Fp64Bits& b) const {
        return Fp64Bits{soft_fp64_add_bits(a.bits, b.bits)};
    }
};

template<class T, class BinaryOp = rocprim::plus<T>>
hipError_t scan_typed(void* workspace, size_t& bytes, const void* input,
                      void* output, size_t count, bool reverse, hipStream_t stream,
                      BinaryOp scan_op = BinaryOp()) {
    auto source = static_cast<const T*>(input);
    auto target = static_cast<T*>(output);
    if (reverse) {
        rocprim::reverse_iterator<const T*> first(source + count);
        rocprim::reverse_iterator<T*> destination(target + count);
        return rocprim::inclusive_scan(workspace, bytes, first, destination, count,
                                       scan_op, stream);
    }
    return rocprim::inclusive_scan(workspace, bytes, source, target, count,
                                   scan_op, stream);
}
} // namespace

hipError_t rocprim_scan(void* workspace, size_t& workspace_bytes,
                       const void* input, void* output, size_t count,
                       RocprimScanType dtype, bool reverse, hipStream_t stream,
                       bool native_fp64) {
    switch (dtype) {
        case RocprimScanType::Float32:
            return scan_typed<float>(workspace, workspace_bytes, input, output, count, reverse, stream);
        case RocprimScanType::Float64:
            if (!native_fp64)
                return scan_typed<Fp64Bits, SoftFp64Plus>(workspace, workspace_bytes, input, output,
                                                          count, reverse, stream);
            return scan_typed<double>(workspace, workspace_bytes, input, output, count, reverse, stream);
        case RocprimScanType::Int32:
            return scan_typed<int32_t>(workspace, workspace_bytes, input, output, count, reverse, stream);
        case RocprimScanType::Int64:
            return scan_typed<int64_t>(workspace, workspace_bytes, input, output, count, reverse, stream);
    }
    return hipErrorInvalidValue;
}

} // namespace jittor
