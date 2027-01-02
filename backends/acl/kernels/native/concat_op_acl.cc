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
        payload_copy = true;
    }

    void ConcatOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        checkPayloadTypes();
        if (!out_[0]->num) return;
        auto input_num = in_.size();
        USER_CHECK(input_num > 0) << "ACL Concat requires at least one input tensor";
        auto tensors = take_tensor_list(
            aclCreateTensorList(inputTensors.data(), input_num), inputTensors);
        auto attr = dynamic_cast<ConcatAttr *>(op_attr.get());
        USER_CHECK(attr && attr->tensorNum == static_cast<int64_t>(input_num))
            << "ACL Concat requires matching tensor count";
        ret = aclnnCatGetWorkspaceSize(tensors.get(), attr->dim, outputTensors[0], &workspaceSize, &executor);
        launch(ret, aclnnCat, true);
        return;
    }

    SplitWithSizeOpRunner::SplitWithSizeOpRunner() : BaseOpRunner("SplitWithSize")
    {
        payload_copy = true;
    }

    void SplitWithSizeOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        checkPayloadTypes();
        if (!in_[0]->num) return;
        auto output_num = out_.size();
        auto attr = dynamic_cast<SplitWithSizeAttr *>(op_attr.get());
        USER_CHECK(attr && output_num && attr->splitSize.size() == output_num)
            << "ACL SplitWithSize requires one size per output";
        auto splitSize = make_acl_int_array(attr->splitSize);
        auto tensors = take_tensor_list(
            aclCreateTensorList(outputTensors.data(), output_num), outputTensors);
        ret = aclnnSplitWithSizeGetWorkspaceSize(
            inputTensors[0], splitSize.get(), attr->dim, tensors.get(), &workspaceSize, &executor);
        launch(ret, aclnnSplitWithSize, true);
        return;
    }

}
