#pragma once
#include <acl/acl.h>
#include <acl/acl_op_compiler.h>
#include <Python.h>
#include <pystate.h>
#include <algorithm>
#include <queue>
#include <set>
#include "core/common.h"
#include "core/op.h"
#include "acl_jittor.h"
#include "ops/composite/random_op.h"
#include "ops/reduce_op.h"
#include "ops/binary_op.h"
#include "ops/broadcast_to_op.h"
#include "ops/composite/transpose_op.h"
#include "ops/composite/array_op.h"
#include "ops/composite/code_op.h"
#include "core/fused_op.h"
#include "ops/unary_op.h"
#include "ops/ternary_op.h"
#include "core/executor.h"
#include "runtime/device.h"
#include "mem/allocator.h"
#include "codegen/op_compiler.h"
#include "ops/op_register.h"
#include "codegen/opt/tuner_manager.h"
#include "utils/str_utils.h"
#include "aclnn/aclnn.h"
#include "bmm_op_acl.h"

namespace jittor
{
    BatchMatMulOpRunner::BatchMatMulOpRunner() : BaseOpRunner("BatchMatMul")
    {
    }
    // CANN's batched matmul is rank-3 only, while the attention shapes every
    // transformer writes are rank-4 ([batch, heads, tokens, width]). The extra
    // axes are pure batching over a contiguous buffer, so fold them into the
    // leading dimension when building the descriptor. Doing it here rather
    // than in the Python builder keeps the reshape out of the graph entirely.
    static void collapse_batch_dims(std::vector<int64_t> &shape)
    {
        if (shape.size() <= 3) return;
        int64_t batch = 1;
        for (size_t i = 0; i + 2 < shape.size(); i++) batch *= shape[i];
        const auto rows = shape[shape.size() - 2], cols = shape.back();
        shape.resize(3);
        shape[0] = batch;
        shape[1] = rows;
        shape[2] = cols;
    }

    void BatchMatMulOpRunner::setupInputDesc()
    {
        auto input_num = in_.size();
        scratch->prepare(inputShapes, scratch->savedInputs, input_num);
        for (size_t i = 0; i < input_num; ++i)
        {
            auto &shape = inputShapes[i];
            const auto &dims = in_[i]->shape;
            shape.resize(dims.size());
            for (int j = 0; j < dims.size(); ++j) shape[j] = dims[j];
            collapse_batch_dims(shape);
        }
        for (int idx = 0; idx < input_num; idx++)
        {
            inputTensors.push_back(nullptr);
            if ((idx == 0 && (trans_a || jt_name == "bmm_trans_0"))
                    || (idx == 1 && (trans_b || jt_name == "bmm_trans_1")))
            {
                auto ret = AcquireFakeTransAclTensor(scratch->descriptors, inputShapes[idx], in_[idx]->mem_ptr, in_[idx]->size, get_dtype(in_[idx]->dtype()), &inputTensors[idx], use_nchw, in_[idx]);
                if (ret != ACL_SUCCESS) LOGf << name << ": transposed input tensor creation failed. ERROR:" << ret;
            }
            else
            {
                auto ret = AcquireAclTensor(scratch->descriptors, inputShapes[idx], in_[idx]->mem_ptr, in_[idx]->size, get_dtype(in_[idx]->dtype()), &inputTensors[idx], use_nchw, in_[idx]);
                if (ret != ACL_SUCCESS) LOGf << name << ": input tensor creation failed. ERROR:" << ret;
            }
        }
    }
    void BatchMatMulOpRunner::setupOutputDesc()
    {
        auto output_num = out_.size();
        scratch->prepare(outputShapes, scratch->savedOutputs, output_num);
        for (size_t i = 0; i < output_num; ++i)
        {
            auto &shape = outputShapes[i];
            const auto &dims = out_[i]->shape;
            shape.resize(dims.size());
            for (int j = 0; j < dims.size(); ++j) shape[j] = dims[j];
            collapse_batch_dims(shape);
        }
        for (int idx = 0; idx < output_num; idx++)
        {
            outputTensors.push_back(nullptr);
            auto ret = AcquireAclTensor(scratch->descriptors, outputShapes[idx], out_[idx]->mem_ptr, out_[idx]->size,
                                       get_dtype(out_[idx]->dtype()), &outputTensors[idx],
                                       use_nchw, out_[idx]);
            if (ret != ACL_SUCCESS) LOGf << name << ": output tensor creation failed. ERROR:" << ret;
        }
    }

    void BatchMatMulOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        acl_check_fp32_cube(cube_math_type, in_[0]->dtype(), "BatchMatMul");
        ret = aclnnBatchMatMulGetWorkspaceSize(inputTensors[0], inputTensors[1], outputTensors[0], cube_math_type, &workspaceSize, &executor);
        launch(ret, aclnnBatchMatMul, true);
    }
}
