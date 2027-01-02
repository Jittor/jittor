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
#include "where_op_acl.h"
#include "ops/composite/where_op.h"

namespace jittor
{
    WhereOpRunner::WhereOpRunner() : BaseOpRunner("Where")
    {
    }

    void WhereOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        ret = aclnnSWhereGetWorkspaceSize(inputTensors[0], inputTensors[1], inputTensors[2], outputTensors[0], &workspaceSize, &executor);

        launch(ret, aclnnSWhere, true);
        return;
    }

    NonzeroOpRunner::NonzeroOpRunner() : BaseOpRunner("Nonzero")
    {
    }

    void NonzeroOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        ret = aclnnNonzeroGetWorkspaceSize(inputTensors[0], outputTensors[0], &workspaceSize, &executor);

        launch(ret, aclnnNonzero, true);
        return;
    }


    // Coordinate where creates one variable per axis with an unknown
    // length. CANN returns a single, dynamically sized matrix of int64.
    void NonzeroOpRunner::coordinates(Op* base)
    {
        auto* op = static_cast<WhereOp*>(base);
        auto* cond = op->cond;
        const int64_t rank = cond->shape.size();
        const int64_t capacity = cond->num;
        if (!capacity || !rank) {
            for (int64_t axis = 0; axis < rank; ++axis)
                op->outs[axis]->set_shape({0});
            return;
        }

        USER_CHECK(capacity > 0 && capacity <= INT64_MAX / rank / int64_t(sizeof(int64_t)))
            << "Invalid ACL where input size";
        auto& pool = scratch->descriptors;
        ScopedRecycledTensor input{&pool, nullptr}, matrix{&pool, nullptr};
        std::vector<int64_t> shape(rank);
        for (int64_t i = 0; i < rank; ++i) shape[i] = cond->shape[i];
        auto status = AcquireAclTensor(pool, shape, cond->mem_ptr, cond->size,
            get_dtype(cond->dtype()), &input.tensor, false, cond);
        INTERNAL_ASSERT(status == ACL_SUCCESS && input.tensor) << "ACL where input descriptor";

        ScopedDeviceScratch tmp;
        const int64_t storage_len = capacity * rank;
        tmp.init(runtime_executor().allocator, storage_len * sizeof(int64_t), "ACL where");
        status = AcquireAclTensor(pool, {capacity, rank}, tmp.ptr, tmp.size,
            ACL_INT64, &matrix.tensor);
        INTERNAL_ASSERT(status == ACL_SUCCESS && matrix.tensor) << "ACL where index descriptor";
        ret = aclnnNonzeroGetWorkspaceSize(input.tensor, matrix.tensor, &workspaceSize, &executor);
        launch(ret, aclnnNonzero, false);

        // Only the shape crosses the stream boundary. The coordinates
        // stay on device, including when a narrower index type is requested.
        const auto synced = aclrtSynchronizeStream(aclstream);
        USER_CHECK(synced == ACL_SUCCESS) << "ACL where synchronization failed:" << synced;
        int64_t* dims = nullptr;
        uint64_t ndim = 0;
        status = aclGetViewShape(matrix.tensor, &dims, &ndim);
        std::unique_ptr<int64_t[]> owned_dims(dims);
        USER_CHECK(status == ACL_SUCCESS && dims && ndim == 2 && dims[1] == rank
                && dims[0] >= 0 && dims[0] <= capacity)
            << "Invalid ACL Nonzero coordinate matrix shape";
        const int64_t count = dims[0];
        for (int64_t axis = 0; axis < rank; ++axis) {
            Var* out = op->outs[axis];
            out->set_shape({count});
            if (!count) continue;
            if (!out->mem_ptr) {
                INTERNAL_ASSERT(out->alloc(runtime_executor().allocator))
                    << "ACL where output allocation failed";
            }
            ScopedRecycledTensor column{&pool, nullptr}, dst{&pool, nullptr};
            column.tensor = aclCreateTensor(&count, 1, ACL_INT64, &rank, axis,
                aclFormat::ACL_FORMAT_ND, &storage_len, 1, tmp.ptr);
            INTERNAL_ASSERT(column.tensor) << "ACL where index column";
            const auto dtype = get_dtype(out->dtype());
            status = AcquireAclTensor(pool, {count}, out->mem_ptr, out->size, dtype, &dst.tensor);
            INTERNAL_ASSERT(status == ACL_SUCCESS && dst.tensor) << "ACL where output descriptor";
            if (dtype == ACL_INT64) {
                ret = aclnnInplaceCopyGetWorkspaceSize(dst.tensor, column.tensor, &workspaceSize, &executor);
                launch(ret, aclnnInplaceCopy, true);
            } else {
                ret = aclnnCastGetWorkspaceSize(column.tensor, dtype, dst.tensor, &workspaceSize, &executor);
                launch(ret, aclnnCast, true);
            }
        }
    }
}
