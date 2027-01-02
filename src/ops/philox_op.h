// ***************************************************************
// Copyright (c) 2026 Jittor. All Rights Reserved.
// Maintainers: Jittor core maintainers.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"

namespace jittor {

struct PhiloxOp : Op {
    enum Dist : int {
        Uniform = 0,
        Normal = 1,
        Bernoulli = 2,
    };

    Var* y;
    NanoVector shape;
    uint64 seed;
    uint64 offset;
    int dist;
    float64 param;

    /** Stateless counter-based Philox4x32-10 PRNG meta-operator.

    * [in] shape: output tensor shape
    * [in] seed: 64-bit unsigned RNG key (runtime parameter, omitted from JIT key)
    * [in] offset: 64-bit unsigned stream offset (runtime parameter, omitted from JIT key)
    * [in] dist: 0=Uniform [0,1), 1=Normal N(0,1), 2=Bernoulli(param)
    * [in] dtype: output dtype
    * [in] param: distribution parameter (Bernoulli probability p)
     */
    PhiloxOp(NanoVector shape, uint64 seed=0, uint64 offset=0, int dist=0,
             NanoString dtype=ns_float32, float64 param=0.5);

    static uint64 get_seed(Op* op);
    static uint64 get_offset(Op* op);
    static float64 get_param(Op* op);

    const char* name() const override { return "philox"; }
    void infer_shape() override;
    DECLARE_jit_run;
};

} // namespace jittor
