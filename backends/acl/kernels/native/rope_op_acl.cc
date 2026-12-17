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
#include "aclnnop/aclnn_rotary_position_embedding_grad.h"
#include "aclnnop/aclnn_apply_rotary_pos_emb.h"
#include "rope_op_acl.h"

namespace jittor
{
    RotaryPositionEmbeddingOpRunner::RotaryPositionEmbeddingOpRunner()
        : BaseOpRunner("RotaryPositionEmbedding")
    {
    }

    void RotaryPositionEmbeddingOpRunner::executeOp(
        AclOpRegistry::const_iterator &it)
    {
        if (inputTensors.size() == 4 && outputTensors.size() == 2)
        {
            // Fused Q+K RoPE: in0=q[B,S,Nq,D], in1=k[B,S,Nk,D], in2=cos[B,S,1,D], in3=sin[B,S,1,D]
            if (out_[0]->mem_ptr != in_[0]->mem_ptr)
            {
                auto c0 = aclrtMemcpyAsync(out_[0]->mem_ptr, out_[0]->size,
                    in_[0]->mem_ptr, in_[0]->size, ACL_MEMCPY_DEVICE_TO_DEVICE, aclstream);
                CHECK(c0 == ACL_SUCCESS);
            }
            if (out_[1]->mem_ptr != in_[1]->mem_ptr)
            {
                auto c1 = aclrtMemcpyAsync(out_[1]->mem_ptr, out_[1]->size,
                    in_[1]->mem_ptr, in_[1]->size, ACL_MEMCPY_DEVICE_TO_DEVICE, aclstream);
                CHECK(c1 == ACL_SUCCESS);
            }
            ret = aclnnApplyRotaryPosEmbGetWorkspaceSize(
                outputTensors[0], outputTensors[1], inputTensors[2], inputTensors[3],
                1, &workspaceSize, &executor);
            if (ret == ACL_SUCCESS)
            {
                launch(ret, aclnnApplyRotaryPosEmb, true);
                return;
            }
            // Fallback to two aclnnRotaryPositionEmbedding calls
            ret = aclnnRotaryPositionEmbeddingGetWorkspaceSize(
                inputTensors[0], inputTensors[2], inputTensors[3], 0,
                outputTensors[0], &workspaceSize, &executor);
            launch(ret, aclnnRotaryPositionEmbedding, false);
            ret = aclnnRotaryPositionEmbeddingGetWorkspaceSize(
                inputTensors[1], inputTensors[2], inputTensors[3], 0,
                outputTensors[1], &workspaceSize, &executor);
            launch(ret, aclnnRotaryPositionEmbedding, true);
            return;
        }
        ret = aclnnRotaryPositionEmbeddingGetWorkspaceSize(
            inputTensors[0], inputTensors[1], inputTensors[2], 0,
            outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnRotaryPositionEmbedding, true);
    }

    RotaryPositionEmbeddingGradOpRunner::RotaryPositionEmbeddingGradOpRunner()
        : BaseOpRunner("RotaryPositionEmbeddingGrad")
    {
    }

    void RotaryPositionEmbeddingGradOpRunner::executeOp(
        AclOpRegistry::const_iterator &it)
    {
        ret = aclnnRotaryPositionEmbeddingGradGetWorkspaceSize(
            inputTensors[0], inputTensors[1], inputTensors[2], inputTensors[3],
            0, outputTensors[0], outputTensors[1], outputTensors[2],
            &workspaceSize, &executor);
        launch(ret, aclnnRotaryPositionEmbeddingGrad, true);
    }

}
