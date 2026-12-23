// ***************************************************************
// Copyright (c) 2023 Jittor.  All Rights Reserved.
// Maintainers: Dun Liang <randonlang@gmail.com>.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include <cstring>
#include "core/op.h"
#include "core/var_slices.h"

namespace jittor {

struct SetitemOp : Op {
    VarSlices vs;
    VarSlices raw_vs;
    // map i to related var slice
    NanoVector i_to_vs;
    // map i to related o
    NanoVector i_to_o;
    NanoVector o_shape;
    int first_oid_of_var, var_dim;
    int bmask;
    NanoString op;
    bool has_const_val = false;
    bool pending_dynamic_infer = false;
    NanoString const_dtype;
    // Provenance for the one-dimensional additive Scatter path. The exact
    // index Var and upper bound are attached to this SetitemOp so the ACL
    // preflight can match them back to its VarSlice and base allocation.
    Var* acl_strided_grad_base;
    Var* acl_strided_grad_values;
    Var* acl_strided_grad_index;
    Var* acl_strided_grad_output;
    int64 acl_strided_grad_index_bound = -1;
    int64 const_bits = 0;
    bool needs_shape_reinfer() const override { return pending_dynamic_infer || pending_dynamic_inputs; }
    bool needs_concrete_shapes_for_grad() const override;

    SetitemOp(Var* x, VarSlices&& slices, Var* y, NanoString op=ns_void);
    SetitemOp(Var* x, VarSlices&& slices, int64 const_bits, NanoString const_dtype, NanoString op=ns_void);

    template<class T>
    inline T const_scalar() const {
        T v{};
        std::memcpy(&v, &const_bits, sizeof(T));
        return v;
    }
    
    const char* name() const override { return "setitem"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    void grads(Var** dout, VarPtr* dins) override;
    void infer_shape() override;
#ifdef HAS_ACCELERATOR
    static void configure_accelerator_codegen(Codegen& codegen);
#endif
    void graph_optimize() override;
    DECLARE_jit_run;
};

// Called only for internally generated indices already proved to be in
// [0, bound). The ACL preflight rechecks the exact graph inputs and storage.
void mark_acl_gradient_scatter(Var* base, Var* values, Var* index, Var* result, int64 bound);

} // jittor
