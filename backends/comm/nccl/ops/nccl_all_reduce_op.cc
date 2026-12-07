// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.  
//     Guoye Yang <498731903@qq.com>. 
//     Dun Liang <randonlang@gmail.com>. 
// All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "core/var.h"
#include "nccl_all_reduce_op.h"
#include "utils/str_utils.h"

#include <nccl.h>
#include <cuda_runtime.h>
#include "helper_cuda.h"
#include "nccl_wrapper.h"
#include "ops/op_register.h"
namespace jittor {

#ifndef JIT

static auto nccl_all_reduce =
    op_constructor<VarPtr, Var*, int, string>("nccl_all_reduce");

NcclAllReduceOp::NcclAllReduceOp(Var* x, int group_id, string op)
    : x(x), group_id(group_id), op(move(op)) {
    USER_CHECK(this->op == "sum" || this->op == "prod"
            || this->op == "min" || this->op == "max")
        << "Unsupported NCCL all_reduce op:" << this->op;
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_cuda, 1);
    y = create_output(nullptr, x->dtype());
}

void NcclAllReduceOp::infer_shape() {
    y->set_shape(x->shape);
}

VarPtr NcclAllReduceOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    USER_CHECK(op == "sum")
        << "NCCL non-sum all_reduce does not support autograd:" << op;
    return nccl_all_reduce(dout, group_id, op);
}

void NcclAllReduceOp::jit_prepare(JK& jk) {
    jk << "«Tx:" << x->dtype();
    jk << "«Op:" << op;
}

#else // JIT
#ifdef JIT_cuda

void NcclAllReduceOp::jit_run() {
    // dtype -> ncclDataType_t goes through the single table in
    // nccl_wrapper.cc (see runtime/collective_dtype.h).
    @define(REDUCE_OP,
        @if(@strcmp(@Op,sum)==0, ncclSum)
        @if(@strcmp(@Op,prod)==0, ncclProd)
        @if(@strcmp(@Op,max)==0, ncclMax)
        @if(@strcmp(@Op,min)==0, ncclMin)
    )
    auto* __restrict__ xp = x->ptr<Tx>();
    auto* __restrict__ yp = y->ptr<Tx>();
    auto stream = nccl_stream_begin();
    checkCudaErrors(ncclAllReduce(
        xp, yp, y->num, nccl_dtype(x->dtype()), @REDUCE_OP,
        nccl_process_group_comm(group_id), stream));
    nccl_stream_end(x, y);
}

#endif
#endif // JIT

} // jittor
