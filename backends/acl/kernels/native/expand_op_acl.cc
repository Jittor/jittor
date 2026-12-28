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
#include "expand_op_acl.h"

namespace jittor
{
    ExpandOpRunner::ExpandOpRunner() : BaseOpRunner("ternary")
    {
        use_nchw = false;
    }

    void ExpandOpRunner::setInputShapeOverride(const NanoVector &shape, uint32 bmask, uint32 kdim_mask)
    {
        input_shape_override = shape;
        bcast_mask = bmask;
        keepdims_mask = kdim_mask;
        has_input_shape_override = true;
    }

    bool ExpandOpRunner::reinterpretComplex64AsInt64() const
    {
        // CANN aclnnExpand does not implement DT_COMPLEX64. Expand is a pure
        // elementwise broadcast copy without arithmetic, so reinterpret 8-byte
        // complex64 buffers as 8-byte int64 (identical element size/strides).
        return in_.size() == 1 && out_.size() == 1
            && in_[0]->dtype() == ns_complex64
            && out_[0]->dtype() == ns_complex64;
    }

    void ExpandOpRunner::setupInputDesc()
    {
        const bool c64_as_i64 = reinterpretComplex64AsInt64();
        if ((!has_input_shape_override && !c64_as_i64) || in_.size() != 1)
        {
            BaseOpRunner::setupInputDesc();
            return;
        }
        const bool flattened = flattenDenseElementwise();
        inputShapes.resize(1);
        inputTensors.resize(1, nullptr);
        inputTensors[0] = nullptr;
        Var *v = in_[0];
        const aclDataType dt = c64_as_i64 ? ACL_INT64 : get_dtype(v->dtype());
        auto &shape = inputShapes[0];
        if (flattened)
        {
            shape.assign(1, v->num);
            auto status = AcquireAclTensor(scratch->descriptors, shape, v->mem_ptr, v->size,
                                           dt, &inputTensors[0], use_nchw, nullptr);
            if (status != ACL_SUCCESS) LOGf << name << ": input tensor creation failed. ERROR:" << status;
            return;
        }
        if (!has_input_shape_override)
        {
            shape.resize(v->shape.size());
            for (int j = 0; j < v->shape.size(); ++j)
                shape[j] = v->shape[j];
            auto status = AcquireAclTensor(scratch->descriptors, shape, v->mem_ptr, v->size,
                                           dt, &inputTensors[0], use_nchw, v);
            if (status != ACL_SUCCESS) LOGf << name << ": input tensor creation failed. ERROR:" << status;
            return;
        }
        shape.resize(input_shape_override.size());
        for (int j = 0; j < input_shape_override.size(); ++j)
            shape[j] = input_shape_override[j];
        if (v->is_contiguous())
        {
            auto status = AcquireAclTensor(scratch->descriptors, shape, v->mem_ptr, v->size,
                                           dt, &inputTensors[0], use_nchw, nullptr);
            if (status != ACL_SUCCESS) LOGf << name << ": input tensor creation failed. ERROR:" << status;
            return;
        }
        // Non-contiguous input: derive expanded-view strides directly from the
        // var's immutable shape/strides and broadcast masks without mutating v->shape.
        const size_t rank = shape.size();
        USER_CHECK(rank <= 16) << "ACL descriptor rank is above the supported maximum:" << rank;
        int64_t strides[16];
        int xi = static_cast<int>(v->shape.size()) - 1;
        for (int axis = static_cast<int>(rank) - 1; axis >= 0; --axis)
        {
            if ((bcast_mask >> axis) & 1u)
            {
                if ((keepdims_mask >> axis) & 1u)
                {
                    INTERNAL_ASSERT(xi >= 0) << "Expand input keepdims axis out of range";
                    strides[axis] = v->storage_stride(xi--);
                }
                else
                {
                    strides[axis] = 0;
                }
            }
            else
            {
                INTERNAL_ASSERT(xi >= 0) << "Expand input axis out of range";
                strides[axis] = v->storage_stride(xi--);
            }
        }
        INTERNAL_ASSERT(xi == -1) << "Expand input dropped storage dimensions";
        int64_t packed_storage = v->storage_span_bytes() / v->dsize();
        aclFormat format = use_nchw
            ? (rank == 5 ? aclFormat::ACL_FORMAT_NCDHW : aclFormat::ACL_FORMAT_NCHW)
            : aclFormat::ACL_FORMAT_ND;
        inputTensors[0] = aclCreateTensor(shape.data(), rank, dt, strides, 0,
                                          format, &packed_storage, 1, v->mem_ptr);
        if (!inputTensors[0]) LOGf << name << ": input tensor creation failed.";
    }

    void ExpandOpRunner::setupOutputDesc()
    {
        if (!reinterpretComplex64AsInt64())
        {
            BaseOpRunner::setupOutputDesc();
            return;
        }
        const bool flattened = flattenDenseElementwise();
        outputShapes.resize(1);
        outputTensors.resize(1, nullptr);
        outputTensors[0] = nullptr;
        Var *v = out_[0];
        auto &shape = outputShapes[0];
        if (flattened)
        {
            shape.assign(1, v->num);
        }
        else
        {
            shape.resize(v->shape.size());
            for (int j = 0; j < v->shape.size(); ++j)
                shape[j] = v->shape[j];
        }
        auto status = AcquireAclTensor(scratch->descriptors, shape, v->mem_ptr, v->size,
                                       ACL_INT64, &outputTensors[0], use_nchw,
                                       flattened ? nullptr : v);
        if (status != ACL_SUCCESS) LOGf << name << ": output tensor creation failed. ERROR:" << status;
    }

    void ExpandOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        aclIntArray *size = nullptr;
        size = aclCreateIntArray(&outputShapes[0][0], outputShapes[0].size());
        ret = aclnnExpandGetWorkspaceSize(inputTensors[0], size, outputTensors[0], &workspaceSize, &executor);

        launch(ret, aclnnExpand, false);

        aclDestroyIntArray(size);

        return;
    }
}
