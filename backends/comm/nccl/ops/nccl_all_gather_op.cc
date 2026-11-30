// ***************************************************************
// Copyright (c) 2023 Jittor. All Rights Reserved.  
//     Guoye Yang <498731903@qq.com>. 
//     Dun Liang <randonlang@gmail.com>. 
// All Rights Reserved.
// This file is subject to the terms and conditions defined in
// file 'LICENSE.txt', which is part of this source code package.
// ***************************************************************
#include "core/var.h"
#include "nccl_all_gather_op.h"
#include "utils/str_utils.h"

#include <nccl.h>
#include <cuda_runtime.h>
#include "helper_cuda.h"
#include "nccl_wrapper.h"
#include "ops/op_register.h"
namespace jittor {

#ifndef JIT

static auto nccl_reduce_scatter =
    op_constructor<VarPtr, Var*, int>("nccl_reduce_scatter");

NcclAllGatherOp::NcclAllGatherOp(Var* x, int group_id)
    : NcclAllGatherOp(x, group_id, false) {}

NcclAllGatherOp::NcclAllGatherOp(Var* x, int group_id, bool defer_join)
    : x(x), group_id(group_id), defer_join(defer_join) {
    set_flag(OpFlags::_cpu, 0);
    set_flag(OpFlags::_cuda, 1);
    if (defer_join) set_flag(OpFlags::_must_stay_pending);
    y = create_output(nullptr, x->dtype());
}

void NcclAllGatherOp::infer_shape() {
    auto* in = input(0);
    auto* out = output(0);
    NanoVector yshape;
    yshape.push_back(nccl_process_group_size(group_id) * in->shape[0]);
    for (int i=1; i<in->shape.size(); i++)
        yshape.push_back(in->shape[i]);
    out->set_shape(yshape);
}

VarPtr NcclAllGatherOp::grad(Var* out, Var* dout, Var* v, int v_index) {
    return nccl_reduce_scatter(dout, group_id);
}

void NcclAllGatherOp::jit_prepare(JK& jk) {
    jk << "«Tx:" << x->dtype();
}

#else // JIT
#ifdef JIT_cuda

void NcclAllGatherOp::jit_run() {
    // dtype -> ncclDataType_t goes through the single table in
    // nccl_wrapper.cc (see runtime/collective_dtype.h).
    // Always read current Op edges: IR replay can replace inputs/outputs.
    Var* in = input(0);
    Var* out = output(0);
    if (!in->num) return;
    auto dtype = nccl_dtype(in->dtype());
    auto comm = nccl_process_group_comm(group_id);
    if (defer_join) {
        nccl_bucket_begin_deferred(completion.get());
        try {
            auto stream = nccl_stream_begin(true);
            checkCudaErrors(ncclAllGather(
                in->mem_ptr, out->mem_ptr, in->num, dtype, comm, stream));
            nccl_stream_end(in, out);
        } catch (...) {
            nccl_bucket_end();
            nccl_comm_wait();
            throw;
        }
        nccl_bucket_end();
        return;
    }
    auto stream = nccl_stream_begin();
    checkCudaErrors(ncclAllGather(
        in->mem_ptr, out->mem_ptr, in->num, dtype, comm, stream));
    nccl_stream_end(in, out);
}

#endif
#endif // JIT

} // jittor
