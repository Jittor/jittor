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
#include "stack_op_acl.h"

namespace jittor
{
    StackOpRunner::StackOpRunner() : BaseOpRunner("Stack")
    {
        payload_copy = true;
    }

    void StackOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        checkPayloadTypes();
        if (!out_[0]->num) return;
        auto input_num = in_.size();
        std::vector<aclTensor *> stackTensorList = {};
        for (int i = 0; i < input_num; i++)
        {
            stackTensorList.push_back(inputTensors[i]);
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
        } stackTensorListGuard{
            aclCreateTensorList(stackTensorList.data(), input_num),
            &inputTensors,
        };
        USER_CHECK(stackTensorListGuard.list != nullptr) << "ACL Stack tensor list creation failed";
        auto attr = dynamic_cast<ConcatAttr *>(op_attr.get());
        ret = aclnnStackGetWorkspaceSize(stackTensorListGuard.list, attr->dim, outputTensors[0], &workspaceSize, &executor);

        launch(ret, aclnnStack, true);

        return;
    }

}
