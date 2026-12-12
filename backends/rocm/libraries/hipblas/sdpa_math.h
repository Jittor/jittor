#pragma once
#include <hip/hip_runtime_api.h>
#include <cstdint>

namespace jittor {

// Storage dtype IDs shared by the host op and the HIP cast kernels.
enum class SdpaStorage : int { Float32, Float16, BFloat16 };

// A count of zero means the corresponding already-FP32 operand needs no copy.
hipError_t hip_sdpa_prepare(const void* q, const void* k, const void* v,
    float* qout, float* kout, float* vout, int64_t qnum, int64_t knum, int64_t vnum,
    float qscale, float kscale, SdpaStorage dtype, hipStream_t stream);
hipError_t hip_sdpa_cast_output(const float* input, void* output, int64_t count,
    SdpaStorage dtype, hipStream_t stream);
// Dense [B,H,Lq,Lk] scores with an optional FP32 additive mask or a bool
// keep mask. Singleton mask axes have zero strides. Fully masked rows get
// zero weights.
hipError_t hip_sdpa_softmax(float* scores, int64_t rows, int width,
    int queries, int heads, const void* mask, bool keep_mask, int64_t sb, int64_t sh,
    int64_t sq, int64_t sk, hipStream_t stream);
// Score rows have full key width, but QK populated only the visible prefix.
// The causal suffix is read as the legacy finite mask value -1e30, without
// touching the uninitialized score memory. PV still reads all key/value rows.
hipError_t hip_sdpa_causal_softmax(float* scores, int64_t rows, int width,
    int queries, int query_start, hipStream_t stream);

// Copy [heads, channels, queries] to dense [heads, queries, channels].
hipError_t hip_sdpa_transpose_training_output(const float* source, float* output,
    int heads, int queries, int channels, hipStream_t stream);
// FP32 accumulators are transposed and cast to their requested narrow storage.
hipError_t hip_sdpa_transpose_cast_output(const float* source, void* output,
    int heads, int queries, int channels, SdpaStorage dtype, hipStream_t stream);

// Broadcast keep-mask at full batch/head coordinates; head_offset points to
// the current score tile. The mask is read from live device storage.
struct TrainingBoolMask {
    const bool* data;
    int heads, head_offset;
    int64_t sb, sh, sq, sk;
};
hipError_t hip_sdpa_training_rows(float* scores, const float* probabilities,
    int rows, int width, int queries, bool causal, hipStream_t stream,
    TrainingBoolMask mask={}, bool wave64_rows=false);

// Row-major logical [batch,head,token,channel], with an input pointer already
// relative to its first logical element. The pack destination is dense FP32.
struct TrainingPackOperand {
    const void* source;
    float* output;
    int64_t sb, sh, sl, sd;
    int length, channels;
    SdpaStorage dtype;
    float scale;
};
hipError_t hip_sdpa_training_prepare(TrainingPackOperand q, TrainingPackOperand k,
    TrainingPackOperand v, TrainingPackOperand dy, int h, int offset, int count,
    hipStream_t stream);

// Convert the FP32 results only after each full product. Gradient scales
// are independent of GEMM alpha and maintain the canonical operation order.
struct TrainingResult {
    const float* source;
    void* output;
    int64_t elements;
    float scale;
    SdpaStorage dtype;
};
hipError_t hip_sdpa_training_finish(TrainingResult q, TrainingResult k, TrainingResult v,
    hipStream_t stream);

} // namespace jittor
