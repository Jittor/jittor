// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include <cstdint>
#include "core/common.h"

namespace jittor {

enum TupleReduceMode {
    TupleWelford = 0,
    TupleLogSumExp = 1,
    TupleArgMax = 2,
    TupleArgMin = 3,
};

// Shared dtype codes for TupleReduceOp <-> tuple_reduce.cu:
// 0=float32, 1=float16, 2=bfloat16, 3=float64,
// 4=int8, 5=uint8, 6=int16, 7=uint16, 8=int32, 9=uint32, 10=int64, 11=uint64, 12=bool
#if defined(IS_CUDA) && !defined(IS_COREX) && !defined(IS_ROCM)
EXTERN_LIB void cuda_fast_tuple_reduce_fwd(
    const void* x, void* out0, void* out1,
    int64_t outer, int64_t dim_size, int64_t inner,
    int dtype, int mode, bool unbiased);

EXTERN_LIB void cuda_fast_tuple_reduce_bwd(
    const void* dout, const void* saved0, const void* saved1, void* dx,
    int64_t outer, int64_t dim_size, int64_t inner,
    int dtype, int mode, int out_slot, bool unbiased);
#endif

} // namespace jittor
