#pragma once
#include <acl/acl.h>
#include <acl/acl_op_compiler.h>
#include <Python.h>
#include <pystate.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <queue>
#include <set>
#include <vector>
#include "core/common.h"
#include "core/op.h"
#include "acl_jittor.h"
#include "acl_runtime.h"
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
#include "transpose_op_acl.h"

namespace jittor
{
    TransposeOpRunner::TransposeOpRunner() : BaseOpRunner("Transpose")
    {
        payload_copy = true;
    }

    void TransposeOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        checkPayloadTypes();
        if (!out_[0]->num) return;
        auto attr = dynamic_cast<ReduceAttr *>(op_attr.get());
        CHECK(attr);

        aclIntArray *dim = aclCreateIntArray(attr->axes.data(), attr->axes.size());
        struct DimGuard
        {
            aclIntArray *dim = nullptr;
            ~DimGuard() { if (dim) aclDestroyIntArray(dim); }
        } dim_guard{dim};
        ret = aclnnPermuteGetWorkspaceSize(
            inputTensors[0], dim, outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnPermute, true);
        return;
    }

}
