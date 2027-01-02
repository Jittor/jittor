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
#include <aclnnop/aclnn_fill_scalar.h>

namespace jittor
{
    ExpandOpRunner::ExpandOpRunner() : BaseOpRunner("ternary")
    {
        payload_copy = true;
        use_nchw = false;
    }

    void ExpandOpRunner::setInputShapeOverride(const NanoVector &shape, uint32 bmask, uint32 kdim_mask)
    {
        input_shape_override = shape;
        bcast_mask = bmask;
        keepdims_mask = kdim_mask;
        has_input_shape_override = true;
    }

    void ExpandOpRunner::setupInputDesc()
    {
        if (!has_input_shape_override || in_.size() != 1)
        {
            BaseOpRunner::setupInputDesc();
            return;
        }
        const bool flattened = flattenDenseElementwise();
        inputShapes.resize(1);
        inputTensors.resize(1, nullptr);
        inputTensors[0] = nullptr;
        Var *v = in_[0];
        auto &shape = inputShapes[0];
        if (flattened)
        {
            shape.assign(1, v->num);
            auto status = AcquireAclTensor(scratch->descriptors, shape, v->mem_ptr, v->size,
                                           acl_payload_dtype(v), &inputTensors[0], use_nchw, nullptr);
            if (status != ACL_SUCCESS) LOGf << name << ": input tensor creation failed. ERROR:" << status;
            return;
        }
        if (v->dtype() == ns_complex64) {
            USER_CHECK(input_shape_override.size() <= 8) << "ACL Expand requires rank <= 8";
            int64_t elements = 1;
            for (int i = 0; i < input_shape_override.size(); ++i) {
                const int64_t extent = input_shape_override[i];
                USER_CHECK(extent > 0 && elements <= INT64_MAX / extent)
                    << "Invalid ACL Expand shape";
                elements *= extent;
            }
            USER_CHECK(elements == v->num) << "ACL Expand input size mismatch";
        }
        shape.resize(input_shape_override.size());
        for (int j = 0; j < input_shape_override.size(); ++j)
            shape[j] = input_shape_override[j];
        if (v->is_contiguous())
        {
            auto status = AcquireAclTensor(scratch->descriptors, shape, v->mem_ptr, v->size,
                                           acl_payload_dtype(v), &inputTensors[0], use_nchw, nullptr);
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
        inputTensors[0] = aclCreateTensor(shape.data(), rank, acl_payload_dtype(v), strides, 0,
                                          format, &packed_storage, 1, v->mem_ptr);
        if (!inputTensors[0]) LOGf << name << ": input tensor creation failed.";
    }

    void ExpandOpRunner::executeOp(AclOpRegistry::const_iterator &it)
    {
        const bool fill = has_host_payload;
        has_host_payload = false;
        checkPayloadTypes();
        if (!out_[0]->num) return;
        if (fill) {
            USER_CHECK(out_[0]->dtype() == ns_complex64 && out_[0]->is_contiguous())
                << "ACL complex64 fill requires dense complex64 output";
            std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> value(
                aclCreateScalar(&host_payload, ACL_INT64), aclDestroyScalar);
            USER_CHECK(value) << "ACL complex64 fill scalar creation failed";
            ret = aclnnInplaceFillScalarGetWorkspaceSize(outputTensors[0], value.get(),
                                                         &workspaceSize, &executor);
            launch(ret, aclnnInplaceFillScalar, true);
            return;
        }
        auto *size = aclCreateIntArray(outputShapes[0].data(), outputShapes[0].size());
        ScopedIntArrayGuard guard{size};
        USER_CHECK(size) << "ACL Expand shape creation failed";
        ret = aclnnExpandGetWorkspaceSize(inputTensors[0], size, outputTensors[0], &workspaceSize, &executor);

        launch(ret, aclnnExpand, false);

        return;
    }
}
