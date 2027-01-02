// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// Maintainers: Jittor core maintainers.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "core/var.h"
#include "ops/philox_op.h"

namespace jittor {

// Kernel template: philox_op.jit.cc

PhiloxOp::PhiloxOp(NanoVector shape, uint64 seed, uint64 offset, int dist,
                   NanoString dtype, float64 param)
    : shape(shape), seed(seed), offset(offset), dist(dist), param(param) {
    USER_CHECK(dist == Uniform || dist == Normal || dist == Bernoulli)
        << "philox: dist must be 0 (Uniform), 1 (Normal), or 2 (Bernoulli), got" << dist;
    if (dist == Uniform || dist == Normal) {
        USER_CHECK(dtype == ns_float32 || dtype == ns_float64
                   || dtype == ns_float16 || dtype == ns_bfloat16)
            << "philox uniform/normal requires float16, bfloat16, float32, or float64, got" << dtype;
    } else {
        USER_CHECK(dtype == ns_float32 || dtype == ns_float64
                   || dtype == ns_float16 || dtype == ns_bfloat16
                   || dtype == ns_bool || dtype == ns_int32 || dtype == ns_int64
                   || dtype == ns_uint8 || dtype == ns_int8)
            << "philox bernoulli unsupported dtype" << dtype;
    }
    set_flag(OpFlags::_cpu);
    set_flag(OpFlags::_cuda);
    // Zero-input fusible generator: OpType::broadcast fuses into every
    // elementwise and reduction consumer, enables stateless recomputation
    // across consumers without global-memory mask roundtrips, and tells
    // LoopVarAnalyzePass to derive loop extents from output(0).
    set_type(OpType::broadcast);
    y = create_output(shape, dtype);
    y->set_stop_grad();
}

uint64 PhiloxOp::get_seed(Op* op) {
    return static_cast<PhiloxOp*>(op)->seed;
}

uint64 PhiloxOp::get_offset(Op* op) {
    return static_cast<PhiloxOp*>(op)->offset;
}

float64 PhiloxOp::get_param(Op* op) {
    return static_cast<PhiloxOp*>(op)->param;
}

void PhiloxOp::infer_shape() {
    y->set_shape(shape);
}

void PhiloxOp::jit_prepare(JK& jk) {
    jk << "«T:" << y->dtype()
       << "«DIST=" << JK::hex(dist)
       << "«DIM=" << JK::hex(y->shape.size());
}

} // namespace jittor
