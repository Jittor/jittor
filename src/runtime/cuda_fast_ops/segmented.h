#pragma once
#include "core/common.h"

namespace jittor {

enum SegmentMode { SegSum, SegMean, SegMax, SegMin, SegSoftmax };

#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(IS_ROCM)
// input is x (forward) or dy (backward). Only extrema need saved x,
// and only extrema and softmax need saved y. dtype: f32/f16/bf16/f64.
EXTERN_LIB void cuda_fast_segmented(const void* input, const void* offsets,
    const void* x, const void* y, void* result, int64_t tokens, int64_t segments,
    int64_t width, int dtype, bool wide_offsets, int mode, bool backward);
#endif

} // namespace jittor
