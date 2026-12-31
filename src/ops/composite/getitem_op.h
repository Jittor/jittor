// ***************************************************************
// Copyright (c) 2023 Jittor.  All Rights Reserved.
// Maintainers: Dun Liang <randonlang@gmail.com>.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#pragma once
#include "core/op.h"
#include "core/var_slices.h"
#include "utils/stack_vector.h"

namespace jittor {

void infer_index_slices(Var* input, VarSlices& slices, int& first_var_axis, int& var_rank,
                        StackVector<>& input_to_slice, StackVector<>& input_to_output,
                        StackVector<>& output_shape);

void append_index_slice_key(JK& jk, NanoString dtype, const VarSlices& slices,
                            int first_var_axis, int var_rank, const NanoVector& input_to_slice,
                            const NanoVector& input_to_output, const NanoVector& output_shape);

struct GetitemOp : Op {
    static constexpr bool accepts_storage_strides = true;
    bool is_storage_view() const override { return storage_view; }
    bool supports_eager_storage_view() const override {
        return storage_view && _outputs.size() == 1
            && !ns.get(_inplace) && !flag(OpFlags::_custom_flag);
    }
    static constexpr jittor::NanoString::Flags _inplace = (jittor::NanoString::Flags)0;
    VarSlices vs;
    VarSlices raw_vs;
    // map i to related var slice
    NanoVector i_to_vs;
    // map i to related o
    NanoVector i_to_o;
    NanoVector o_shape;
    int first_oid_of_var, var_dim;
    bool storage_view = false;
    bool pending_dynamic_infer = false;
    bool needs_shape_reinfer() const override { return pending_dynamic_infer || pending_dynamic_inputs; }
    bool has_unresolved_storage_layout() const override {
        if (!needs_shape_reinfer()) return false;
        // A 2-output GetitemOp's second output aliases `x` even when tensor-indexed.
        if (_outputs.size() > 1) return true;
        for (int i = 0; i < vs.n; ++i)
            if (vs.slices[i].is_var()) return false;
        return true;
    }

    GetitemOp(Var* x, VarSlices&& slices);
    // @attrs(multiple_outputs)
    GetitemOp(Var* x, VarSlices&& slices, int _);
    
    const char* name() const override { return "getitem"; }
    VarPtr grad(Var* out, Var* dout, Var* v, int v_index) override;
    /** `acc` with this op's gradient added in place of the slice: the
        gradient grad() returns, plus `acc`, without the zero-filled
        input-sized buffer and the add that summing the two would take. */
    VarPtr grad_into(Var* acc, Var* dout);
    void grads(Var** dout, VarPtr* dins) override;
    void infer_shape() override;
    void run() override;
    bool can_fast_cuda_gather();
    static bool can_read_broadcast_indices(const Var* x, const VarSlices& slices);
#ifdef HAS_ACCELERATOR
    static void configure_accelerator_codegen(Codegen& codegen);
#endif
    void graph_optimize() override;
    DECLARE_jit_run;

    void infer_slices(
        StackVector<>& __restrict__ i_to_vs, 
        StackVector<>& __restrict__ i_to_o,
        StackVector<>& __restrict__ out_shape
    );
};

// Host-only scheduling is shared with backend codegen and its CPU unit tests.
EXTERN_LIB void cuda_loop_schedule(NanoVector shape, int* masks, int* dimensions);

} // jittor
