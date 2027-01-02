// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// Maintainers: Jittor core maintainers.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "core/var.h"
#include "ops/philox_op.h"
#include "type/philox_compute.h"

namespace jittor {

void PhiloxOp::jit_run() {
    auto* __restrict__ yp = y->ptr<T>();
    uint64 seed_value = jittor::PhiloxOp::get_seed(y->input());
    uint64 offset_value = jittor::PhiloxOp::get_offset(y->input());
    @if(DIST==2,
        float64 param_value = jittor::PhiloxOp::get_param(y->input());
    )
    index_t num = y->num;
    for (index_t i=0; i<num; i++) {
        @if(DIST==0,
            @if(@strcmp(@T,float64)==0,
                yp[i] = jittor::philox_uniform_f64(seed_value, offset_value, (uint64)i);
            ,
            @if(@strcmp(@T,float16)==0,
                yp[i] = (T)(jittor::philox_uniform_f16_f32(seed_value, offset_value, (uint64)i));
            ,
            @if(@strcmp(@T,bfloat16)==0,
                yp[i] = (T)(jittor::philox_uniform_bf16_f32(seed_value, offset_value, (uint64)i));
            ,
                yp[i] = (T)(jittor::philox_uniform_f32(seed_value, offset_value, (uint64)i));
            )))
        ,
        @if(DIST==1,
            @if(@strcmp(@T,float64)==0,
                yp[i] = jittor::philox_normal_f64(seed_value, offset_value, (uint64)i);
            ,
                yp[i] = (T)(jittor::philox_normal_f32(seed_value, offset_value, (uint64)i));
            )
        ,
            @if(@strcmp(@T,float16)==0 || @strcmp(@T,bfloat16)==0 || @strcmp(@T,float32)==0,
                yp[i] = (T)(jittor::philox_bernoulli_f32(seed_value, offset_value, (uint64)i, param_value));
            ,
                yp[i] = (T)(jittor::philox_bernoulli_i32(seed_value, offset_value, (uint64)i, param_value));
            )
        ))
    }
}

} // namespace jittor
