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
#include "concat_op_acl.h"

namespace jittor
{
    ConcatOpRunner::ConcatOpRunner() : BaseOpRunner("Concat")
    {
    }

    void ConcatOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto input_num = in_.size();
        USER_CHECK(input_num > 0) << "ACL Concat requires at least one input tensor";
        std::vector<aclTensor *> concatTensorList;
        concatTensorList.reserve(input_num);
        for (size_t i = 0; i < input_num; i++)
        {
            concatTensorList.push_back(inputTensors[i]);
        }
        // aclDestroyTensorList also destroys every aclTensor* inside the list;
        // detach inputTensors before destruction so BaseOpRunner::cleanupDesc
        // never recycles or double-destroys already-freed descriptors.
        struct TensorListGuard {
            aclTensorList *list = nullptr;
            std::vector<aclTensor *> *owned = nullptr;
            ~TensorListGuard() {
                if (list) {
                    if (owned) std::fill(owned->begin(), owned->end(), nullptr);
                    aclDestroyTensorList(list);
                }
            }
        } concatTensorListGuard{
            aclCreateTensorList(concatTensorList.data(), input_num),
            &inputTensors,
        };
        USER_CHECK(concatTensorListGuard.list != nullptr) << "ACL Concat tensor list creation failed";
        auto attr = dynamic_cast<ConcatAttr *>(op_attr.get());
        ret = aclnnCatGetWorkspaceSize(concatTensorListGuard.list, attr->dim, outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnCat, true);
        return;
    }

    SplitWithSizeOpRunner::SplitWithSizeOpRunner() : BaseOpRunner("SplitWithSize")
    {
    }

    void SplitWithSizeOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        auto output_num = out_.size();
        auto attr = dynamic_cast<SplitWithSizeAttr *>(op_attr.get());
        auto splitSize = aclCreateIntArray(attr->splitSize.data(), attr->splitSize.size());
        auto tensorList = aclCreateTensorList(&outputTensors[0], output_num);
        ret = aclnnSplitWithSizeGetWorkspaceSize(inputTensors[0], splitSize, attr->dim, tensorList, &workspaceSize, &executor);

        launch(ret, aclnnSplitWithSize, true);
        return;
    }

}
