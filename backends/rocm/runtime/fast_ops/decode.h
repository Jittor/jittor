#pragma once

#if !defined(__HIPCC__)
#include <Python.h>
#endif
#include <cstdint>
#include <hip/hip_runtime_api.h>

namespace jittor {
namespace rocm_decode {

constexpr int token_tile = 128;
constexpr int max_splits = 128;
constexpr char rms_capsule[] = "jittor.rocm_decode.rms";

enum class Type { Float, Half, BFloat, Bool, None };

struct Layout4 {
    int64_t stride[4];
};

struct Attention {
    Layout4 q, k, v, mask;
    int heads, group, length, width, value_width;
    int chunk, splits;
    float q_scale, k_scale, score_scale;
    Type mask_type;
    bool causal;
};

void sdpa(const void* q, const void* k, const void* v, const void* mask,
          void* output, float* scratch, int heads, Type type, Attention args, hipStream_t stream);

struct Cat {
    Layout4 a, b;
    uint32_t extent[4];
    uint32_t count, left, right;
    int dim;
};

void cat2(const void* a, const void* b, void* output, int bytes, bool dense,
          Cat args, hipStream_t stream);

void rms(const void* x, const void* w, void* output, int rows, int width,
         float eps, hipStream_t stream);

} // namespace rocm_decode

#if !defined(__HIPCC__)
// @pyjt(sdpa_decode)
PyObject* rocm_fast_sdpa_decode(PyObject* q, PyObject* k, PyObject* v, PyObject* mask,
                                bool causal, PyObject* scale, bool gqa);

// @pyjt(pending_sdpa)
PyObject* rocm_pending_sdpa(PyObject* q, PyObject* k, PyObject* v, PyObject* scale,
                            bool gqa, PyObject* source, PyObject* types);

// @pyjt(cat2)
PyObject* rocm_fast_cat2(PyObject* tensors, int64_t dim);

// @pyjt(rms_launcher)
PyObject* rocm_fast_rms_launcher();
#endif

} // namespace jittor

#if !defined(__HIPCC__)
#include "decode_ops.cc"
#endif
