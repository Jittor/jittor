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
#include "setitem_op_acl.h"
#include "getitem_op_acl.h"

namespace jittor
{
    InplaceMaskedScatterOpRunner::InplaceMaskedScatterOpRunner() : BaseOpRunner("InplaceMaskedScatter")
    {
        payload_copy = true;
    }

    void InplaceMaskedScatterOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        // inputs: base(0), mask(1), value(2); output: out(0).
        // Copy base -> out on aclstream first (base is a tracked input, so its
        // data is materialized before this runs), then masked-scatter in place.
        // Previously the base (x.clone()) was a write-only output whose copy was
        // an untracked dependency -> non-masked elements could read a stale
        // buffer (wrong, run-order-dependent results).
        USER_CHECK(in_[0]->dtype() == out_[0]->dtype() && in_[2]->dtype() == out_[0]->dtype()
                   && in_[1]->dtype() == ns_bool && in_[0]->shape == out_[0]->shape
                   && in_[0]->is_contiguous() && out_[0]->is_contiguous())
            << "Invalid ACL masked scatter input";
        if (!out_[0]->num) return;
        if (out_[0]->mem_ptr != in_[0]->mem_ptr) {
            auto copied = aclrtMemcpyAsync(out_[0]->mem_ptr, out_[0]->size,
                in_[0]->mem_ptr, in_[0]->size, ACL_MEMCPY_DEVICE_TO_DEVICE, aclstream);
            CHECK(copied == ACL_SUCCESS) << "Masked scatter base copy failed: " << copied;
        }
        ret = aclnnInplaceMaskedScatterGetWorkspaceSize(outputTensors[0], inputTensors[1], inputTensors[2], &workspaceSize, &executor);

        launch(ret, aclnnInplaceMaskedScatter, true);
        return;
    }

    IndexPutImplOpRunner::IndexPutImplOpRunner() : BaseOpRunner("IndexPutImpl")
    {
        payload_copy = true;
    }

    void IndexPutImplOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        // inputs: base(0), value(1), index0(2), index1(3), ...; output: out(0).
        // Copy base -> out on aclstream first (base is a tracked input, so its
        // data is materialized before this runs), then index-put in place on
        // out. Previously the base was a write-only `x.clone()` output whose
        // clone shares the base allocation, so the index-put mutated the base
        // buffer out of order; on view write-through (`x[:] = result`) the
        // native setitem planner then correctly rejects the self-overlapping
        // copy.
        USER_CHECK(in_.size() >= 3 && in_[0]->dtype() == out_[0]->dtype()
                   && in_[1]->dtype() == out_[0]->dtype() && in_[0]->shape == out_[0]->shape
                   && in_[0]->is_contiguous() && out_[0]->is_contiguous())
            << "Invalid ACL IndexPut input";
        if (!out_[0]->num) return;
        for (size_t i = 2; i < in_.size(); ++i) {
            const auto dt = in_[i]->dtype();
            USER_CHECK(dt == ns_int32 || dt == ns_int64 || dt == ns_bool) << "Invalid ACL IndexPut dtype";
        }
        auto indexTensorListInput = take_index_list(inputTensors, 2);
        if (out_[0]->mem_ptr != in_[0]->mem_ptr) {
            auto copied = aclrtMemcpyAsync(out_[0]->mem_ptr, out_[0]->size,
                in_[0]->mem_ptr, in_[0]->size, ACL_MEMCPY_DEVICE_TO_DEVICE, aclstream);
            CHECK(copied == ACL_SUCCESS) << "IndexPut base copy failed: " << copied;
        }
        ret = aclnnIndexPutImplGetWorkspaceSize(outputTensors[0], indexTensorListInput.get(),
            inputTensors[1], false, /*unsafe=*/false, &workspaceSize, &executor);

        launch(ret, aclnnIndexPutImpl, true);
        return;
    }

}
