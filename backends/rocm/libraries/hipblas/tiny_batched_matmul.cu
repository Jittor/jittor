#include "tiny_batched_matmul.h"

namespace jittor {
namespace {
__global__ void tiny_batched_matmul_kernel(const float* a, const float* b, float* c,
    unsigned m, unsigned n, unsigned k, unsigned mn, unsigned count, bool trans_a, bool trans_b) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned batch = i / mn, local = i % mn;
    const unsigned row = local / n, col = local % n;
    const float* ap = a + batch * m * k + (trans_a ? row : row * k);
    const float* bp = b + batch * k * n + (trans_b ? col * k : col);
    const unsigned as = trans_a ? m : 1, bs = trans_b ? 1 : n;
    float acc = 0.f;
    for (unsigned l = 0; l < k; ++l)
        acc = fmaf(ap[l * as], bp[l * bs], acc);
    c[i] = acc;
    return;
}
} // namespace

hipError_t launch_tiny_batched_matmul(const float* a, const float* b, float* c,
    unsigned m, unsigned n, unsigned k, unsigned count, bool trans_a, bool trans_b,
    hipStream_t stream) {
    constexpr unsigned threads = 256;
    tiny_batched_matmul_kernel<<<(count + threads - 1) / threads, threads, 0, stream>>>(
        a, b, c, m, n, k, m*n, count, trans_a, trans_b);
    return hipGetLastError();
}
} // namespace jittor
